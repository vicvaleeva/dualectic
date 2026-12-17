"""Host round trips of the model's step: after a warm-up, forward on a new cell with the same
mesh shapes makes no host read and no tensor from host data outside the allow-list, fused and in
training.

Probed: aten.lift_fresh, aten._local_scalar_dense, _linalg_check_errors, ops with value-dependent
shapes, device copies, and the Python-level reads, conversions and device-less factories."""

import traceback
from collections import Counter

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._device import _device_constructors
from torch.utils._python_dispatch import TorchDispatchMode

import dualectic.longrange.rings
from dualectic.decomposition import basis
from dualectic.decomposition.basis import RadialBasis
from dualectic.kernels import contraction, gather
from dualectic.longrange import contract, meshplan, stack
from dualectic.model import ALPHA, ETA, Dualectic
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import neighbour_list

F64 = torch.float64
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64) / ETA
CELLS = (1.21 * TRICLINIC, 1.21 * 1.001 * TRICLINIC)  # same mesh shapes (asserted)
CUTOFF = 4.0

# Allow-list: meshplan.plan copies cell and eta to the host once per step; nothing in backward.
ALLOWED_IN_BACKWARD: set[tuple[str, str]] = set()

_ATEN = torch.ops.aten
_READS = {
    _ATEN.lift_fresh.default: "lift_fresh",
    _ATEN.lift_fresh_copy.default: "lift_fresh",
    _ATEN._local_scalar_dense.default: "scalar_read",
    _ATEN._linalg_check_errors.default: "check_errors",
    _ATEN.nonzero.default: "nonzero",
    _ATEN.masked_select.default: "masked_select",
    _ATEN.is_nonzero.default: "is_nonzero",
    _ATEN.equal.default: "equal",
    _ATEN._unique2.default: "unique",
    _ATEN.unique_dim.default: "unique",
    _ATEN.unique_consecutive.default: "unique",
    _ATEN.bincount.default: "bincount",
}
_COPIES = (_ATEN._to_copy.default, _ATEN.copy_.default)
_INDEXED = (_ATEN.index.Tensor, _ATEN.index_put.default, _ATEN.index_put_.default)
_REPEATS = (_ATEN.repeat_interleave.Tensor, _ATEN.repeat_interleave.self_Tensor)
_METHODS = ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__bool__", "__index__")
_FACTORIES = ("tensor", "as_tensor", "from_numpy")


def _place() -> str:
    """Innermost package frame and, in backward, the autograd node."""
    frames = [f for f in traceback.extract_stack() if "/src/dualectic/" in f.filename]
    node = torch._C._current_autograd_node()
    where = f"{frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}" if frames else "?"
    return where if node is None else f"{where} [{node.name()}]"


class _Probe(TorchDispatchMode):
    """Counts host round trips by kind and place."""

    def __init__(self):
        super().__init__()
        self.events: Counter = Counter()
        self.paused = False

    def note(self, kind: str) -> None:
        if not self.paused:
            node = torch._C._current_autograd_node()
            name = None if node is None else node.name()
            if (kind, name) not in ALLOWED_IN_BACKWARD:
                self.events[(kind, _place())] += 1

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        kind = _READS.get(func)
        if func in _REPEATS and kwargs.get("output_size") is None:
            kind = "repeat_interleave"
        if func in _INDEXED and any(i is not None and i.dtype == torch.bool for i in args[1]):
            kind = "boolean_index"
        if func in _COPIES:
            source = args[1] if func is _ATEN.copy_.default else args[0]
            target = args[0] if func is _ATEN.copy_.default else kwargs.get("device")
            target = target.device if isinstance(target, torch.Tensor) else target
            if target is not None and source.device.type != torch.device(target).type:
                kind = "transfer"
        if kind:
            self.note(kind)
        return func(*args, **kwargs)

    def watch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Installs the Python-level wrappers (undone by monkeypatch)."""

        def wrap(holder: object, name: str, kind: str, counts=lambda *a, **k: True) -> None:
            original = getattr(holder, name)

            def wrapper(*args, **kwargs):
                if counts(*args, **kwargs):
                    self.note(kind)
                return original(*args, **kwargs)

            monkeypatch.setattr(holder, name, wrapper)

        for name in _METHODS:
            wrap(torch.Tensor, name, "read." + name)
        for name in _FACTORIES:
            wrap(torch, name, "create." + name)

        def moves(tensor, *args, **kwargs) -> bool:
            return "device" in kwargs or any(isinstance(a, (str, torch.device)) for a in args)

        wrap(torch.Tensor, "to", "move.to", moves)


class _Factories(TorchFunctionMode):
    """Probes factories called without a device."""

    def __init__(self, probe: _Probe):
        super().__init__()
        self.probe, self.factories = probe, _device_constructors()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self.factories and kwargs.get("device") is None:
            self.probe.note("default_device." + func.__name__)
        return func(*args, **kwargs)


def _model(n_max: int, with_ace: bool, dtype: torch.dtype) -> tuple[Dualectic, dict]:
    """l_max 2, CP rank 16, optional ACE, on the 14-atom triclinic cell."""
    g = torch.Generator().manual_seed(0)
    ace = ACE(2, 4, 4, 2, 3, 2, CUTOFF, torch.Generator().manual_seed(0)) if with_ace else None
    model = Dualectic(RadialBasis(l_max=2), n_max=n_max, rank=16, ace=ace).to(dtype)
    x = (torch.rand(14, 3, generator=g, dtype=F64) @ TRICLINIC).to(dtype)
    if with_ace:
        return model, {"positions": x, "species": torch.randint(0, 2, (14,), generator=g)}
    return model, {"positions": x, "alpha": (ALPHA * (0.5 + torch.rand(14, generator=g))).to(dtype)}


def _edges(model: Dualectic, inputs: dict, cell: torch.Tensor | None):
    """ACE neighbour list, or None."""
    return None if model.ace is None else neighbour_list(inputs["positions"], cell, CUTOFF)


def _step(model: Dualectic, inputs: dict, cell: torch.Tensor | None, edges, create_graph: bool):
    """One forward, and with create_graph a training backward."""
    e, f, s = model(cell=cell, create_graph=create_graph, edges=edges, **inputs)
    if create_graph:
        (e + f.square().sum() + (0 if s is None else s.square().sum())).backward()


def _probe(
    monkeypatch, n_max, with_ace, create_graph, dtype, finite=False, fused="auto"
) -> Counter:
    """Events of a second step after a warm-up; asserts one meshplan.plan per step."""
    model, first = _model(n_max, with_ace, dtype)
    model.fused = fused
    second = {**first, "positions": 1.001 * first["positions"]}
    cells = [None, None] if finite else [c.to(dtype) for c in CELLS]
    edges = [_edges(model, x, c) for x, c in zip((first, second), cells, strict=True)]
    probe, plans, plan = _Probe(), [], meshplan.plan

    def paused(*args):
        probe.paused = True
        out = plan(*args)
        probe.paused = False
        plans.append(out[1])
        return out

    monkeypatch.setattr(meshplan, "plan", paused)
    _step(model, first, cells[0], edges[0], create_graph)
    probe.watch(monkeypatch)
    with probe, _Factories(probe):
        _step(model, second, cells[1], edges[1], create_graph)
    probe.paused = True
    assert plans == [] if finite else len(plans) == 2 and plans[0] == plans[1]
    return probe.events


CASES = [
    pytest.param(4, ace, graph, F64, False, id=f"n4-{'ace' if ace else 'alpha'}-{p}")
    for ace in (False, True)
    for graph, p in ((False, "fused"), (True, "training"))
] + [
    pytest.param(4, True, graph, dtype, finite, id=f"n4-ace-{name}-{graph}")
    for graph in (False, True)
    for dtype, finite, name in ((torch.float32, False, "float32"), (F64, True, "finite"))
]


@pytest.mark.parametrize("n_max, with_ace, create_graph, dtype, finite", CASES)
def test_second_step_has_no_host_round_trip(
    monkeypatch, n_max, with_ace, create_graph, dtype, finite
):
    """No event outside the allow-list across n_max, ACE, fused, training, float32 and finite
    systems."""
    assert _probe(monkeypatch, n_max, with_ace, create_graph, dtype, finite) == Counter()


def test_warp_extras_have_no_host_round_trip(monkeypatch):
    """The same with "warp+ace+spread", float32."""
    pytest.importorskip("warp")
    events = _probe(monkeypatch, 4, True, False, torch.float32, fused="warp+ace+spread")
    assert events == Counter()


CARELESS = {
    "list": (lambda b: torch.tensor([0.0], device=b.device), {"create.tensor", "lift_fresh"}),
    "default_device": (lambda b: torch.zeros(1, dtype=b.dtype).to(b), {"default_device.zeros"}),
    "item": (lambda b: b.sum().item() * 0, {"read.item", "scalar_read"}),
}


@pytest.mark.parametrize("name", CARELESS)
def test_probe_sees_a_host_round_trip(monkeypatch, name):
    """The probe detects injected round trips."""
    site_sums, (extra, kinds) = dualectic.longrange.rings.site_sums, CARELESS[name]

    def careless(base, channels, factors):
        return site_sums(base, channels, factors) + extra(base)

    monkeypatch.setattr(dualectic.longrange.rings, "site_sums", careless)
    events = _probe(monkeypatch, 3, False, False, F64)
    assert {kind for kind, _ in events} == kinds
    assert all(place.startswith("rings.py") for _, place in events)


def test_tables_are_bounded_and_built_outside_inference_mode():
    """Table caches are bounded and usable with autograd after inference_mode."""
    caches = [stack.dense, stack.stack, contract._dots, basis._onb, gather._tables]
    assert all(c.cache_info().maxsize is not None for c in caches)
    for c in caches:
        c.cache_clear()
    contraction._PLANS.clear()
    for with_ace in (False, True):
        model, inputs = _model(4, with_ace, F64)
        for cell in (CELLS[0], None):
            with torch.inference_mode():
                model.energy(cell=cell, fused=True, **inputs)
            for create_graph in (False, True):
                _step(model, inputs, cell, _edges(model, inputs, cell), create_graph)


def _places(events: Counter, kind: str) -> set[str]:
    """Files of the events of kind."""
    return {place.split(":")[0] for k, place in events if k == kind}


@pytest.mark.parametrize("with_ace", [True, False], ids=["ace", "alpha"])
def test_calculator_step(monkeypatch, with_ace):
    """An eager calculator step makes only the expected transfers: inputs, meshplan.plan,
    results, and the ACE list compaction."""
    from ase.calculators.calculator import all_changes
    from test_calculator import _ace, _named, _sheared

    from dualectic.calculator import Calculator

    model = Dualectic(RadialBasis(l_max=2), n_max=4, rank=16, ace=_ace() if with_ace else None)
    keys = {"species": ["C", "H"]} if with_ace else {"alpha": {"C": 10.0, "H": 6.0}}
    atoms = _sheared(_named("force32"))
    atoms.symbols = ["C", "H"] * 16
    calc, properties = Calculator(model, **keys), ["energy", "forces", "stress"]
    calc.calculate(atoms, properties, all_changes)
    atoms.positions += 0.01
    probe = _Probe()
    probe.watch(monkeypatch)
    with probe, _Factories(probe):
        calc.calculate(atoms, properties, all_changes)
    probe.paused = True
    events = probe.events
    assert _places(events, "create.tensor") == {"calculator.py"}
    assert len({p for k, p in events if k == "create.tensor"}) == 1
    assert len({p for k, p in events if k == "read.cpu"}) == 2
    assert _places(events, "read.cpu") == {"calculator.py", "meshplan.py"}
    reads = {k.split(".")[0] for k, _ in events}
    assert reads <= {"create", "lift_fresh", "read", "scalar_read", "nonzero"}
    assert not any(k.startswith(("move", "default_device")) for k, _ in events)
    hosts = {p.split(":")[0] for _, p in events}
    assert hosts == ({"calculator.py", "meshplan.py"} | ({"neighbours.py"} if with_ace else set()))
    if with_ace:
        assert _places(events, "nonzero") == {"neighbours.py"}
        assert len({p for k, p in events if k == "read.__bool__"}) == 1
    monkeypatch.undo()
    atoms.symbols = ["H", "C"] * 16
    calc.calculate(atoms, properties, all_changes)
    fresh = Calculator(model, **keys)
    fresh.calculate(atoms, properties, all_changes)
    for k in properties:
        assert np.array_equal(calc.results[k], fresh.results[k])
