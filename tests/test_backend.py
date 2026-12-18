"""Tests of the inference backends ("warp", "auto") against the PyTorch kernels, and of
kernels.resolve, backend and extras. Warp tests skip without warp."""

import importlib
import itertools
import pickle
import sys
from collections import Counter

import pytest
import torch
from test_host_traffic import CELLS, _edges, _Factories, _model, _Probe

from dualectic import kernels
from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.kernels import contraction
from dualectic.longrange import meshplan, stack
from dualectic.longrange.mesh import mesh_base
from dualectic.longrange.rings import ring_energy
from dualectic.model import ALPHA, ETA, Dualectic
from dualectic.shortrange.ace import ACE
from dualectic.systems import padded

F64, F32 = torch.float64, torch.float32
SLOW = pytest.mark.slow
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64) / ETA


def _inputs(with_ace: bool, dtype: torch.dtype) -> tuple[torch.Tensor, list, dict]:
    """14 atoms in TRICLINIC, the cell and a slab padded by 12 Angstrom, and keywords, in dtype."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(14, 3, generator=g, dtype=F64) @ TRICLINIC
    alpha = ALPHA * (0.5 + torch.rand(14, generator=g, dtype=F64))
    species = torch.randint(0, 2, (14,), generator=g)
    cells = [TRICLINIC, padded(x, TRICLINIC, (True, True, False), 12.0)]
    given = {"species": species} if with_ace else {"alpha": alpha.to(dtype)}
    return x.to(dtype), [c.to(dtype) for c in cells], given


def _ace() -> ACE:
    return ACE(2, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(1))


def _differences(a, b) -> tuple[float, float, float]:
    """Energy (relative), forces (of b's RMS force) and stress (of its largest entry)."""
    (e, f, s), (e2, f2, s2) = ([t.double() for t in o] for o in (a, b))
    rms = f2.pow(2).mean().sqrt()
    return (
        abs(e / e2 - 1).item(),
        ((f - f2).abs().max() / rms).item(),
        ((s - s2).abs().max() / s2.abs().max()).item(),
    )


@pytest.mark.parametrize(
    ("l_max", "dtype"),
    [
        pytest.param(l, d, id=f"l{l}-{str(d)[6:]}-ace", marks=SLOW if l == 8 else ())
        for l, d in itertools.product((4, 8), (F64, F32))
    ],
)
def test_warp_equals_pytorch_kernels(l_max: int, dtype: torch.dtype):
    """fused="warp" against fused=True with the ACE on cell and slab: float64 within 1e-13, 1e-12,
    1e-12; float32 within 8e-7, 6e-5, 2e-5 (energy, forces, stress)."""
    pytest.importorskip("warp")
    model = Dualectic(RadialBasis(l_max=l_max), rank=16, ace=_ace())
    model.to(dtype)
    x, cells, given = _inputs(True, dtype)
    bounds = (1e-13, 1e-12, 1e-12) if dtype == F64 else (8e-7, 6e-5, 2e-5)
    for cell in cells:
        model.fused = True
        reference = model(x, cell, **given)
        model.fused = "warp"
        out = model(x, cell, **given)
        assert all(t.dtype == dtype for t in out)
        assert all(d < b for d, b in zip(_differences(out, reference), bounds, strict=True))


def test_wrong_values_raise(monkeypatch):
    """Invalid fused raises ValueError; "warp" off CPU and CUDA raises ValueError, without
    warp-lang ImportError; True and False never import warp."""
    basis = RadialBasis(l_max=2)
    model = Dualectic(basis)
    x, cells, given = _inputs(False, F64)
    with pytest.raises(ValueError, match="fused = 'Warp'"):
        Dualectic(basis, fused="Warp")
    with pytest.raises(ValueError, match="fused = 1"):
        model.fused = 1
    assert model.fused == "auto"
    for call in (
        lambda: model.energy(x, cells[0], fused=None, **given),
        lambda: model.energy(x, None, fused="cuda", **given),
        lambda: mesh_base(x, given["alpha"], cells[0], basis, fused="warp "),
        lambda: ring_energy(torch.zeros(1, 1, 9), x[:1, 0], channels(3, 2), [[]], fused=0),
    ):
        with pytest.raises(ValueError, match="the values are False, True"):
            call()
    meta = [t.to("meta") for t in (x, given["alpha"], cells[0])]
    with pytest.raises(ValueError, match="CPU and on CUDA, not on meta"):
        mesh_base(*meta, basis, fused="warp")
    base, chans = torch.zeros(1, basis.n_rad, 9, device="meta"), channels(3, 2)
    with pytest.raises(ValueError, match="CPU and on CUDA, not on meta"):
        ring_energy(base, meta[1][:1], chans, [[torch.zeros(1)]], fused="warp")
    monkeypatch.setitem(sys.modules, "warp", None)
    for name in ("gather_warp", "contraction_warp"):
        monkeypatch.delitem(sys.modules, f"dualectic.kernels.{name}", raising=False)
    model.fused = "warp"
    with pytest.raises(ImportError, match="needs warp-lang"):
        model(x, cells[0], **given)
    with pytest.raises(ImportError, match="needs warp-lang"):
        ring_energy(torch.zeros(base.shape), x[:1, 0], chans, [[torch.zeros(1)]], fused="warp")
    for fused in (True, "auto"):
        model.fused = fused
        model(x, cells[0], **given)


def _outputs(model: Dualectic, x, cell, given: dict, plan) -> list:
    """Energy, forces, stress; the same with create_graph plus parameter gradients; energy and
    long_range_energy."""
    e, f, s = model(x, cell, **given, create_graph=True, plan=plan)
    loss = e + f.square().sum() + s.square().sum()
    grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
    alpha = ALPHA * torch.ones(len(x), dtype=x.dtype)
    return [
        *model(x, cell, **given, plan=plan),
        *(e.detach(), f.detach(), s.detach(), *grads),
        model.energy(x, cell, fused=model.fused, plan=plan, **given),
        model.long_range_energy(x, alpha, cell, model.fused, plan),
    ]


@pytest.mark.parametrize("fused", [False, True, "warp"])
def test_plan_given_equals_plan_made(fused):
    """plan=model.plan(cell) equals no plan bit for bit (also a plan of a cell 1.001 times
    smaller, with create_graph and backward); a plan of a finite system or other meshes raises
    ValueError."""
    if fused == "warp":
        pytest.importorskip("warp")
    model = Dualectic(RadialBasis(l_max=2), ace=_ace(), fused=fused)
    x, cells, given = _inputs(True, F64)
    for cell, made in ((CELLS[1], CELLS[0]), (cells[1], cells[1])):
        plan = model.plan(made)
        assert plan[1] == model.plan(cell)[1]
        got, expected = (_outputs(model, x, cell, given, p) for p in (plan, None))
        assert all(u is v or torch.equal(u, v) for u, v in zip(got, expected, strict=True))
    with pytest.raises(ValueError, match="no plan"):
        model(x, None, **given, plan=plan)
    with pytest.raises(ValueError, match="not one of this model"):
        Dualectic(RadialBasis(l_max=2), n_max=2)(x, cells[0], alpha=x[:, 0], plan=plan)


def finite_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch.floor, Tensor.floor and the Warp spread and gather entries assert finite input, the
    numbers cast to indices (a cast of NaN is undefined: 0 on arm64, INT_MIN on x86-64)."""

    def checked(f, name: str):
        def wrapper(u, *args, **kwargs):
            assert torch.isfinite(u).all(), f"non-finite coordinates reach {name}"
            return f(u, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(torch, "floor", checked(torch.floor, "torch.floor"))
    monkeypatch.setattr(torch.Tensor, "floor", checked(torch.Tensor.floor, "Tensor.floor"))
    for name in ("gather_warp", "spread_warp"):
        try:
            module = importlib.import_module(f"dualectic.kernels.{name}")
        except ImportError:
            continue
        monkeypatch.setattr(module, "meshes", checked(module.meshes, f"{name}.meshes"))


@pytest.mark.parametrize("fused", [False, True, "warp", "warp+ace+spread+product"])
def test_plan_of_another_lattice_gives_nan(monkeypatch, fused):
    """A plan of another lattice gives NaN energy, forces and stress (cell and slab, with the
    ACE) with finite mesh coordinates (finite_indices); the same lattice in another basis gives
    the same results bit for bit."""
    if isinstance(fused, str):
        pytest.importorskip("warp")
    finite_indices(monkeypatch)
    model = Dualectic(RadialBasis(l_max=2), ace=_ace(), fused=fused)
    x, cells, given = _inputs(True, F64)
    for cell, periodic in ((TRICLINIC, None), (cells[1], (True, True, False))):
        for other in (2 * cell, cell / 2):
            out = model(x, cell, **given, plan=model.plan(other), periodic=periodic)
            assert all(t.isnan().all() for t in out)
    model = Dualectic(RadialBasis(l_max=2), fused=fused)
    x, cells, given = _inputs(False, F64)
    reference = model(x, TRICLINIC, **given)
    a, b, c = TRICLINIC
    plan = model.plan(torch.stack([a, b + 3 * a, c - 2 * b]))
    out = model(x, TRICLINIC, **given, plan=plan)
    assert all(torch.equal(u, v) for u, v in zip(out, reference, strict=True))


@pytest.mark.parametrize(("fused", "dtype"), [(True, F64), ("warp", F32)])
def test_plan_given_has_no_host_round_trip(monkeypatch, fused, dtype: torch.dtype):
    """With plan and edges passed, a second step makes no host read or host copy."""
    if fused == "warp":
        pytest.importorskip("warp")
    model, first = _model(4, True, dtype)
    model.fused = fused
    second = {**first, "positions": 1.001 * first["positions"]}
    cells = [c.to(dtype) for c in CELLS]
    plan = model.plan(cells[0])
    edges = [_edges(model, x, c) for x, c in zip((first, second), cells, strict=True)]
    model(cell=cells[0], edges=edges[0], plan=plan, **first)
    planned, real = [], meshplan.plan
    monkeypatch.setattr(meshplan, "plan", lambda *a: planned.append(1) or real(*a))
    probe = _Probe()
    probe.watch(monkeypatch)
    with probe, _Factories(probe):
        model(cell=cells[1], edges=edges[1], plan=plan, **second)
    probe.paused = True
    assert planned == [] and probe.events == Counter()


@pytest.mark.parametrize("stacked", [False, True])
def test_budget_between_calls(monkeypatch, stacked: bool):
    """Changing contraction.BUDGET between calls changes K2 chunks but not plans, and outputs
    within 1e-14, 1e-13, 1e-13, on the dense and stacked routes."""
    monkeypatch.setattr(stack, "STACKED", stacked)
    model = Dualectic(RadialBasis(l_max=2))
    x, cells, given = _inputs(False, F64)
    name = "_stacked_chunk" if stacked else "_chunk"
    sizes: list[int] = []
    real = getattr(contraction, name)
    monkeypatch.setattr(contraction, name, lambda a, *r: sizes.append(len(a)) or real(a, *r))
    reference = model(x, cells[0], **given)
    plans = {key: id(p) for key, p in contraction._PLANS.items()}
    assert sizes == [14, 14]
    sizes.clear()
    monkeypatch.setattr(contraction, "BUDGET", 1)
    out = model(x, cells[0], **given)
    assert sizes == [1] * 28 and {key: id(p) for key, p in contraction._PLANS.items()} == plans
    bounds = (1e-14, 1e-13, 1e-13)
    assert all(d < b for d, b in zip(_differences(out, reference), bounds, strict=True))


CPU, CUDA, MPS = (torch.device(d) for d in ("cpu", "cuda", "mps"))


@pytest.mark.parametrize(
    ("fused", "device", "usable", "dtype", "l_max", "expected"),
    [
        (False, CUDA, True, F64, 8, (False, False)),
        (True, CUDA, True, F32, 4, (True, True)),
        ("warp", CPU, False, F64, 4, ("warp", "warp")),
        ("auto", CPU, True, F64, 8, (True, True)),
        ("auto", MPS, True, F32, 4, (True, True)),
        ("auto", CUDA, False, F32, 4, (True, True)),
        ("auto", CUDA, True, F32, 4, ("warp", "warp")),
        ("auto", CUDA, True, F32, 8, ("warp", "warp")),
        ("auto", CUDA, True, F64, 6, ("warp", "warp")),
        ("auto", CUDA, True, F64, 7, (True, "warp")),
        ("auto", CUDA, True, F64, 8, (True, "warp")),
    ],
)
def test_resolve(monkeypatch, fused, device, usable, dtype, l_max, expected):
    """kernels.resolve per value, device, warp availability, dtype and l_max; the warp check runs
    only for "auto" on CUDA."""
    looks: list[int] = []
    monkeypatch.setattr(kernels, "warp_usable", lambda: looks.append(1) or usable)
    assert kernels.TORCH_K1 == {F64: 7}
    got = kernels.resolve(fused, device, dtype, l_max)
    assert got == expected and all(type(k) is type(e) for k, e in zip(got, expected, strict=True))
    assert looks == ([1] if fused == "auto" and device.type == "cuda" else [])


def test_resolve_reads_the_rule(monkeypatch):
    """kernels.TORCH_K1 is read at each call."""
    monkeypatch.setattr(kernels, "warp_usable", lambda: True)
    monkeypatch.setattr(kernels, "TORCH_K1", {})
    assert kernels.resolve("auto", CUDA, F64, 8) == ("warp", "warp")
    monkeypatch.setattr(kernels, "TORCH_K1", {F32: 5})
    got = [kernels.resolve("auto", CUDA, d, l)[0] for d, l in ((F32, 4), (F32, 5), (F64, 8))]
    assert got == ["warp", True, "warp"]


def test_backend_values():
    """kernels.backend accepts three values per kernel and four for the model; anything else
    raises ValueError, also in mesh_base and ring_energy."""
    for value in (False, True, "warp", "auto"):
        assert kernels.backend(value, kernel=False) is value
    for value in (False, True, "warp"):
        assert kernels.backend(value) is value
    for value in (1, 0, None, "Auto", "cuda", "mixed"):
        with pytest.raises(ValueError, match='"warp" and "auto"'):
            kernels.backend(value, kernel=False)
        with pytest.raises(ValueError, match='"warp" and "auto"'):
            kernels.resolve(value, CUDA, F64, 4)
    x, cells, given = _inputs(False, F64)
    calls = (
        kernels.backend,
        lambda f: mesh_base(x, given["alpha"], cells[0], RadialBasis(l_max=2), fused=f),
        lambda f: ring_energy(torch.zeros(1, 1, 9), x[:1, 0], channels(3, 2), [[]], fused=f),
    )
    for value, call in itertools.product(("auto", 1), calls):
        with pytest.raises(ValueError, match='the values are False, True and "warp"$'):
            call(value)


def test_extras(monkeypatch):
    """Extras after "+": ignored by resolve; kernels.extras returns them, adding AUTO_EXTRAS
    (all of EXTRAS by default) for "auto" on CUDA with warp; "radial" is unknown."""
    assert kernels.EXTRAS == ("ace", "spread", "product", "rings", "pair")
    assert kernels.AUTO_EXTRAS == set(kernels.EXTRAS)
    for value in ("warp+ace", "warp+spread", "auto+ace+spread", "auto+spread+ace"):
        assert kernels.backend(value, kernel=False) is value
        with pytest.raises(ValueError, match='the values are False, True and "warp"$'):
            kernels.backend(value)
    for value in ("ace", "auto+", "auto+fused", "True+ace", "+ace", "auto+ace+", "auto+radial"):
        with pytest.raises(ValueError, match='"warp" and "auto"'):
            kernels.backend(value, kernel=False)
        with pytest.raises(ValueError):
            kernels.extras(value, CUDA)
    monkeypatch.setattr(kernels, "warp_usable", lambda: True)
    assert kernels.extras("auto", CUDA) == set(kernels.EXTRAS)
    assert kernels.extras("auto", CPU) == frozenset()
    assert kernels.extras("auto+product", CPU) == frozenset()
    assert kernels.extras("warp", CUDA) == frozenset()
    monkeypatch.setattr(kernels, "AUTO_EXTRAS", frozenset())
    assert kernels.resolve("warp+ace", CPU, F64, 4) == ("warp", "warp")
    assert kernels.resolve("auto+ace+spread", CUDA, F32, 4) == ("warp", "warp")
    assert kernels.resolve("auto+ace", CPU, F32, 4) == (True, True)
    assert kernels.extras("warp+ace+spread", CPU) == {"ace", "spread"}
    assert kernels.extras("auto+ace", CPU) == frozenset()
    assert kernels.extras("auto+ace", CUDA) == {"ace"}
    for value in (False, True, "warp", "auto"):
        assert kernels.extras(value, CUDA) == frozenset()
    monkeypatch.setattr(kernels, "AUTO_EXTRAS", frozenset({"spread"}))
    assert kernels.extras("auto", CUDA) == {"spread"} and kernels.extras("auto", CPU) == set()
    assert kernels.extras("warp", CUDA) == frozenset()
    monkeypatch.setattr(kernels, "warp_usable", lambda: False)
    assert kernels.extras("auto+ace", CUDA) == frozenset()


def test_auto_without_engine_query(monkeypatch):
    """Without torch._C._will_engine_execute_node "auto" leaves "product" out."""
    monkeypatch.setattr(kernels, "warp_usable", lambda: True)
    monkeypatch.delattr(torch._C, "_will_engine_execute_node", raising=False)
    assert not kernels.engine_query()
    assert kernels.extras("auto", CUDA) == set(kernels.EXTRAS) - {"product"}
    assert kernels.extras("auto+product", CUDA) == set(kernels.EXTRAS)


def test_warp_usable():
    """The installed warp-lang is found and "auto" on CUDA takes the Warp K2."""
    pytest.importorskip("warp")
    kernels.warp_usable.cache_clear()
    assert kernels.warp_usable()
    assert kernels.resolve("auto", CUDA, F64, 4)[1] == "warp"


@pytest.mark.parametrize("fused", [False, True, "warp", "auto"])
def test_kernels_per_value(monkeypatch, fused):
    """Kernels called per value of fused on the CPU; none with create_graph."""
    import dualectic.kernels.gather
    import dualectic.longrange.rings

    targets = [(dualectic.kernels.gather, "gather", ("K1", True))]
    targets += [(dualectic.longrange.rings, "site_sums", ("K2", True))]
    if fused == "warp":
        gather_warp = pytest.importorskip("dualectic.kernels.gather_warp")
        contraction_warp = pytest.importorskip("dualectic.kernels.contraction_warp")
        targets += [(gather_warp, "rungs", ("K1", "warp"))]
        targets += [(contraction_warp, "site_sums", ("K2", "warp"))]
    calls: list[tuple[str, object]] = []
    for module, name, tag in targets:
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, f=real, t=tag: calls.append(t) or f(*a))
    model = Dualectic(RadialBasis(l_max=2), ace=_ace(), fused=fused)
    x, cells, given = _inputs(True, F64)
    model(x, cells[0], **given)
    k1, k2 = kernels.resolve(fused, x.device, x.dtype, 2)
    if fused is False:
        assert calls == []
    else:
        assert set(calls) == {("K1", k1), ("K2", k2)} and calls.count(("K2", k2)) == 2
    calls.clear()
    model(x, cells[0], create_graph=True, **given)
    assert calls == []


def test_default_model():
    """The default ("auto") model has the same state_dict keys as fused True, pickles with equal
    outputs bit for bit, and keeps its backend through Module.to."""
    basis = RadialBasis(l_max=2)
    model, explicit = Dualectic(basis, ace=_ace()), Dualectic(basis, ace=_ace(), fused=True)
    assert model.fused == "auto"
    assert list(model.state_dict()) == list(explicit.state_dict())
    assert list(model.state_dict())[:3] == ["eta", "omega0", "series"]
    x, cells, given = _inputs(True, F64)
    copy = pickle.loads(pickle.dumps(model))
    assert copy.fused == "auto"
    out, again = model(x, cells[0], **given), copy(x, cells[0], **given)
    assert all(torch.equal(u, v) for u, v in zip(out, again, strict=True))
    assert model.to(F32).fused == "auto"


class _Hide:
    """A sys.meta_path finder that hides warp and records the attempts."""

    def __init__(self):
        self.tries: list[str] = []

    def find_spec(self, name: str, path=None, target=None):
        if name == "warp" or name.startswith("warp."):
            self.tries.append(name)
            raise ModuleNotFoundError(f"No module named {name!r} (hidden by the test)", name=name)
        return None


@pytest.fixture
def hidden(monkeypatch):
    """warp hidden and the kernels.warp_usable cache cleared before and after."""
    hide = _Hide()
    monkeypatch.setattr(sys, "meta_path", [hide, *sys.meta_path])
    for name in ("warp", "dualectic.kernels.gather_warp", "dualectic.kernels.contraction_warp"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    kernels.warp_usable.cache_clear()
    yield hide
    kernels.warp_usable.cache_clear()


def test_without_warp(hidden):
    """Without warp: "auto" runs on the CPU without importing warp and resolves to PyTorch on
    CUDA; "warp" raises ImportError naming warp-lang."""
    model = Dualectic(RadialBasis(l_max=2))
    x, cells, given = _inputs(False, F64)
    model(x, cells[0], **given)
    assert hidden.tries == []
    assert kernels.resolve("auto", CUDA, F32, 4) == (True, True) and hidden.tries == ["warp"]
    assert kernels.resolve("auto", CUDA, F32, 4) == (True, True) and hidden.tries == ["warp"]
    model.fused = "warp"
    with pytest.raises(ImportError, match=r'fused="warp" needs warp-lang'):
        model(x, cells[0], **given)


def test_extras_call_their_kernels(monkeypatch):
    """Each extra runs its Warp kernel: "ace" edges_warp.edge_sums, "spread" spread_warp.meshes,
    "product" product_warp.sites, "rings" rings_warp.site_sums, "pair" pair_warp.sums; "warp"
    alone none of them."""
    pytest.importorskip("warp")
    from dualectic.kernels import edges_warp, pair_warp, product_warp, rings_warp, spread_warp

    calls: list[str] = []
    for name, (holder, attr) in {
        "ace": (edges_warp, "edge_sums"),
        "spread": (spread_warp, "meshes"),
        "product": (product_warp, "sites"),
        "rings": (rings_warp, "site_sums"),
        "pair": (pair_warp, "sums"),
    }.items():
        real = getattr(holder, attr)
        monkeypatch.setattr(
            holder, attr, lambda *a, f=real, n=name, **k: calls.append(n) or f(*a, **k)
        )
    x, cells, given = _inputs(True, F64)
    every = "warp+ace+spread+product+rings+pair"
    for fused, names in (("warp", set()), (every, set(kernels.EXTRAS))):
        calls.clear()
        Dualectic(RadialBasis(l_max=2), ace=_ace(), fused=fused)(x, cells[0], **given)
        assert set(calls) == names
    # a call that rings_warp.worth leaves to K2: the same energy and forces without site_sums
    model = Dualectic(RadialBasis(l_max=2), ace=_ace(), fused=every)
    want = model(x, cells[0], **given)
    calls.clear()
    monkeypatch.setattr(rings_warp, "worth", lambda base, orders: len(orders) != 2)
    found = model(x, cells[0], **given)
    assert "rings" not in calls and set(calls) == set(kernels.EXTRAS) - {"rings"}
    assert abs(found[0] / want[0] - 1) < 1e-12
    assert (found[1] - want[1]).abs().max() < 1e-10 * want[1].abs().max()
