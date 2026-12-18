"""Tests of dualectic.capture and Calculator(capture=True) on the CPU, with a stand-in graph for
replay. Sheared 32-atom bulk cell, float64 unless stated. Margin 0 (the plan of the cell itself)
where results are compared with the eager calculator to rounding."""

import gc
import math
import warnings
import weakref

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress
from ase.units import Bohr
from test_calculator import _ace, _named, _sheared, _slab
from test_host_traffic import _Factories, _Probe
from torch import nn

from dualectic import capture
from dualectic.calculator import Calculator
from dualectic.decomposition.basis import RadialBasis
from dualectic.longrange import pair
from dualectic.model import Dualectic as Model
from dualectic.shortrange.neighbours import neighbour_list

F64, F32 = torch.float64, torch.float32
L2 = RadialBasis(l_max=2)
# energy, forces (of their RMS), stress (of its largest entry)
BOUNDS = {F64: (1e-12, 1e-12, 1e-12), F32: (8e-7, 6e-5, 2e-5)}
# captured (plan with capture.MARGIN) against the eager calculator (its own plan): mesh accuracy
MESH = {F64: (1e-9, 1e-6, 5e-9), F32: BOUNDS[F32]}
CASES = [(True, F64), (False, F32)]


def _model(ace: bool, dtype: torch.dtype = F64) -> Model:
    """l_max 2, CP rank 16, n_max 4, optionally the small ACE."""
    return Model(L2, n_max=4, rank=16, ace=_ace() if ace else None).to(dtype)


def _calculator(model: Model, capture: bool, margin: float = 0.0) -> Calculator:
    keys = {"species": ["C", "H"]} if model.ace is not None else {"alpha": 10.0}
    calc = Calculator(model, capture=capture, **keys)
    if capture:
        calc.replay.margin, calc.replay.moved = margin, True  # the margin from the first plan on
    return calc


def _bulk() -> Atoms:
    atoms = _sheared(_named("force32"))
    atoms.symbols = ["C", "H"] * 16
    return atoms


def _results(calc: Calculator, atoms: Atoms) -> dict:
    """calc.results after a forces request."""
    atoms.calc = calc
    atoms.get_forces()
    return calc.results


def _same_plan(model: Model, atoms: Atoms, plan: tuple) -> dict:
    """Energy, forces and stress (Voigt) of an eager model call with plan."""
    dtype = model.eta.dtype
    x, cell = (torch.tensor(a, dtype=dtype) for a in (atoms.positions, atoms.cell.array))
    if model.ace is not None:
        labels = torch.tensor([["C", "H"].index(s) for s in atoms.get_chemical_symbols()])
        keys = {"species": labels, "edges": neighbour_list(x, cell, model.ace.cutoff)}
    else:
        keys = {"alpha": torch.full((len(atoms),), 10.0 * Bohr**3, dtype=dtype)}
    e, f, s = (t.double().numpy() for t in model(x, cell, plan=plan, **keys))
    return {"energy": float(e), "forces": f, "stress": full_3x3_to_voigt_6_stress(s)}


def _check(got: dict, want: dict, dtype: torch.dtype, bounds: dict = BOUNDS) -> None:
    be, bf, bs = bounds[dtype]
    f, s = want["forces"], want["stress"]
    assert abs(got["energy"] / want["energy"] - 1) <= be
    assert np.abs(got["forces"] - f).max() <= bf * np.sqrt(np.mean(f**2))
    assert np.abs(got["stress"] - s).max() <= bs * np.abs(s).max()


def test_padding_exact():
    """Padded and unpadded edges agree to 1e-14; padding edges are at least 2 cutoffs long."""
    model = _model(True)
    atoms = _bulk()
    x, cell = (torch.tensor(a, dtype=F64) for a in (atoms.positions, atoms.cell.array))
    species = torch.tensor([0, 1] * 16)
    edges = neighbour_list(x, cell, model.ace.cutoff)
    s = capture.shift(cell, model.ace.cutoff)
    assert torch.linalg.vector_norm(s.double() @ cell) >= 2 * model.ace.cutoff
    padded = capture.pad(edges, len(edges[0]) + 40, s)
    params = list(model.parameters())

    def outputs(e: tuple) -> list[torch.Tensor]:
        energy = model.energy(x, cell, species, edges=e)
        return [*model(x, cell, species, edges=e), *torch.autograd.grad(energy, params)]

    for a, b in zip(outputs(padded), outputs(edges), strict=True):
        assert torch.isfinite(a).all()
        assert (a - b).abs().max() <= 1e-14 * b.abs().max().clamp(min=1e-300)


@pytest.mark.parametrize(("ace", "dtype"), CASES, ids=["ace-f64", "long_range-f32"])
def test_sequence(ace: bool, dtype: torch.dtype):
    """Over 12 steps capture=True (capture.MARGIN) equals an eager call with its plan (BOUNDS) and
    the eager calculator (MESH) through each recapture event; a strain inside the margin keeps the
    recording; a third re-plan in a row disables capture with one warning."""
    model = _model(ace, dtype)
    captured, eager = _calculator(model, True, capture.MARGIN), _calculator(model, False)
    atoms, rng = _bulk(), np.random.default_rng(7)
    events = {2: "compress", 4: "strain", 6: "atom", 7: "fused", 8: "grow", 9: "grow", 10: "grow"}
    expected = [1, 1] + [1 + ace] * 4 + [2 + ace, 3 + ace, 4 + ace] + [5 + ace] * 3
    held, copies = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(12):
            atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)
            event = events.get(step)
            if event == "compress":
                centre = atoms.cell.array.sum(0) / 2
                atoms.positions = centre + 0.6 * (atoms.positions - centre)
            elif event in ("strain", "grow"):
                scale = 1.02 if event == "strain" else 1.08
                atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
            elif event == "atom":
                del atoms[-1]
            elif event == "fused":
                model.fused = False
            got, want = _results(captured, atoms), _results(eager, atoms)
            if step < 10:
                _check(got, _same_plan(model, atoms, captured.replay._step.plan), dtype)
            _check(got, want, dtype, MESH if step < 10 else BOUNDS)
            assert captured.replay.captures == expected[step], step
            assert captured.replay.on == (step < 10)
            assert not captured.replay.replayed
            held.append(dict(got))
            copies.append({k: np.copy(v) for k, v in got.items()})
    assert [str(w.message) for w in caught if "capture" in str(w.message)] == [
        "capture turned off: the cell left the plan at 3 consecutive calls"
    ]
    for h, c in zip(held, copies, strict=True):
        assert all(np.array_equal(h[k], c[k]) for k in c)


def _strains() -> list[np.ndarray]:
    """Deformations of the cell rows: isotropic -3 % to +3 %, anisotropic, sheared."""
    out = [np.eye(3) * (1 + e) for e in (-0.03, -0.015, 0.015, 0.03)]
    for d in ((0.03, -0.03, 0.01), (-0.03, 0.02, 0.03), (0.02, 0.03, -0.03)):
        out.append(np.diag(1 + np.array(d)))
    for g in (0.02, -0.03):
        out.append(np.eye(3) + g * np.array([[0, 1, 0], [0, 0, -0.5], [1 / 3, 0, 0]]))
    return out


@pytest.mark.parametrize(("ace", "dtype"), CASES, ids=["ace-f64", "long_range-f32"])
def test_strained_cells(monkeypatch: pytest.MonkeyPatch, ace: bool, dtype: torch.dtype):
    """Cells strained within capture.MARGIN (positions moved along) replay one recording: equal to
    an eager call with its plan (BOUNDS) and to the eager calculator (MESH); a cell beyond the
    margin records exactly once more."""
    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", _recorded)
    model = _model(ace, dtype)
    captured, eager = _calculator(model, True, capture.MARGIN), _calculator(model, False)
    base, rng = _bulk(), np.random.default_rng(4)
    _check(_results(captured, base.copy()), _results(eager, base.copy()), dtype, MESH)
    plan = captured.replay._step.plan
    for m in [*_strains(), np.eye(3) * 1.06]:
        atoms = base.copy()
        atoms.set_cell(base.cell.array @ m.T, scale_atoms=True)
        atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)
        got = _results(captured, atoms)
        assert captured.replay.replayed
        _check(got, _same_plan(model, atoms, captured.replay._step.plan), dtype)
        _check(got, _results(eager, atoms), dtype, MESH)
    assert captured.replay.captures == 2 and captured.replay._step.plan is not plan


def test_cell_leaves_the_plan():
    """Step.fits refuses a shear that changes U, a shrink by more than SHRINK margins, a cell
    whose U is no longer recovered (the old plan gives NaN) and a short padding edge; Replay then
    records again."""
    model = _model(True)
    calc, atoms = _calculator(model, True, capture.MARGIN), _bulk()
    _results(calc, atoms)
    step, rows = calc.replay._step, atoms.cell.array
    sheared = rows @ (np.eye(3) + 0.9 * np.eye(3, k=1)).T
    shrunk = rows * 0.9
    assert step.fits(rows * 1.04) and step.fits(rows * 0.95)
    assert not step.fits(sheared) and not step.fits(shrunk) and not step.fits(rows * 1.06)
    assert not step.fits(rows * 0.6)
    x, cell = torch.tensor(atoms.positions * 0.6), torch.tensor(rows * 0.6)
    assert model(x, cell, torch.tensor([0, 1] * 16), plan=step.plan)[0].isnan()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capture, "REACH", 5.0)  # the padding edge m |a_0| < REACH cutoff / grow
        assert not step.fits(rows * 1.01)
    for cells, captures in ((sheared, 2), (sheared * 0.9, 3)):
        atoms.set_cell(cells, scale_atoms=True)
        got = _results(calc, atoms)
        assert calc.replay.captures == captures and np.isfinite(got["forces"]).all()
        _check(got, _results(_calculator(model, False), atoms), F64, MESH)


def test_margin_once_the_cell_moves():
    """The first recording plans the cell as it is and gives the numbers of an eager call; the
    first cell that leaves it records again with the margin, which then serves strained cells."""
    model = _model(False)
    calc, atoms = Calculator(model, alpha=10.0, capture=True), _bulk()
    got = _results(calc, atoms)
    assert calc.replay._step.margin == 0.0 and not calc.replay.moved
    _check(got, _results(_calculator(model, False), atoms), F64)
    rows = atoms.cell.array
    for scale in (0.99, 1.02):
        atoms.set_cell(rows * scale, scale_atoms=True)
        got = _results(calc, atoms)
        assert calc.replay.captures == 2 and calc.replay._step.margin == capture.MARGIN
        _check(got, _results(_calculator(model, False), atoms), F64, MESH)
    assert calc.replay.moved


def test_hexagonal_ties():
    """A hexagonal cell whose a and b lengths fluctuate by 0.3 % (a lateral barostat) changes the
    cell's own reduction at the tie but keeps one recording: equal to an eager call with its plan
    (BOUNDS) and to the eager calculator (MESH)."""
    model, cell = _model(False), np.array([[9.0, 0, 0], [-4.5, 4.5 * 3**0.5, 0], [0, 0, 9.0]])
    rng = np.random.default_rng(5)
    frac = np.array([[i / 3, j / 3, k / 4] for i in range(3) for j in range(3) for k in range(4)])
    base = Atoms("P36", scaled_positions=frac + rng.normal(scale=0.02, size=frac.shape), cell=cell)
    base.pbc = True
    captured, eager = _calculator(model, True, capture.MARGIN), _calculator(model, False)
    _results(captured, base.copy())
    for s in ((0.997, 1.003), (1.003, 0.997), (1.002, 0.999), (0.998, 1.0)):
        atoms = base.copy()
        atoms.set_cell(cell * np.array([*s, 1.0])[:, None], scale_atoms=True)
        got = _results(captured, atoms)
        _check(got, _same_plan(model, atoms, captured.replay._step.plan), F64)
        _check(got, _results(eager, atoms), F64, MESH)
    assert captured.replay.captures == 1


def test_stress_at_a_strained_cell():
    """At a strained cell replayed with the plan of the first, the stress is (1/V) dE/d epsilon
    of the captured energy (central differences of the six strains)."""
    model = _model(True)
    calc, base = _calculator(model, True, capture.MARGIN), _bulk()
    _results(calc, base.copy())
    atoms = base.copy()
    atoms.set_cell(base.cell.array @ _strains()[-1].T, scale_atoms=True)
    stress, h, numeric = _results(calc, atoms)["stress"], 1e-5, []
    for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        e = []
        for sign in (1, -1):
            eps = np.zeros((3, 3))
            eps[a, b] = eps[b, a] = sign * h / (1 if a == b else 2)
            moved = atoms.copy()
            moved.set_cell(atoms.cell.array @ (np.eye(3) + eps).T, scale_atoms=True)
            e.append(_results(calc, moved)["energy"])
        numeric.append((e[0] - e[1]) / (2 * h) / atoms.get_volume())
    assert calc.replay.captures == 1
    assert np.abs(np.array(numeric) - stress).max() <= 1e-6 * np.abs(stress).max()


class _Graph:
    """Stand-in CUDA graph: replay reruns the call into the static outputs."""

    def __init__(self, fn, outputs):
        self.fn, self.outputs = fn, outputs

    def replay(self) -> None:
        for o, t in zip(self.outputs, self.fn(), strict=True):
            o.copy_(t)


def _recorded(fn, device):
    out = fn()
    return _Graph(fn, out), out


def test_replay_does_not_alias(monkeypatch: pytest.MonkeyPatch):
    """Replayed results equal capture=False and are not aliased by later steps; a slab is not
    replayed."""
    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", _recorded)
    model = _model(True)
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms, rng, held, copies = _bulk(), np.random.default_rng(8), [], []
    for _ in range(4):
        atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)
        got = _results(captured, atoms)
        _check(got, _results(eager, atoms), F64)
        assert captured.replay.replayed and captured.replay.captures == 1
        held.append(dict(got))
        copies.append({k: np.copy(v) for k, v in got.items()})
    for h, c in zip(held, copies, strict=True):
        assert all(np.array_equal(h[k], c[k]) for k in c)
    slab = _slab()
    slab.symbols = ["C", "H"] * 9
    _results(captured, slab)
    assert not captured.replay.replayed


def test_tables_held(monkeypatch: pytest.MonkeyPatch):
    """A recorded Step holds the cached tables its graph reads, also after a cache is cleared."""
    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", _recorded)
    calc = _calculator(_model(False), True, capture.MARGIN)
    _results(calc, _bulk())
    step = calc.replay._step
    table = pair._tables(step.plan[1][-1], pair.ORDER, torch.device("cpu"))
    pair._tables.cache_clear()
    assert any(t is table for t in step.tables)
    assert pair._tables(step.plan[1][-1], pair.ORDER, torch.device("cpu")) is not table


def test_failed_capture(monkeypatch: pytest.MonkeyPatch):
    """A failing capture warns once and the calculator falls back to eager results."""
    calls = []

    def failing(fn, device):
        calls.append(1)
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", failing)
    model = _model(True)
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms = _bulk()
    with pytest.warns(UserWarning, match="capture failed.*RuntimeError: operation not permitted"):
        _check(_results(captured, atoms), _results(eager, atoms), F64)
    assert "not permitted" in captured.replay.error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for scale in (1.0, 0.999):  # the same cell, then a shrunk one (margin 0: a re-plan)
            atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
            atoms.positions += 0.01
            _check(_results(captured, atoms), _results(eager, atoms), F64)
            assert not captured.replay.replayed and captured.replay.on
    assert len(calls) == capture.ATTEMPTS == 2 and captured.replay.captures == 2
    assert len(captured.replay.failures) == 2


class _Finalised:
    """Reference cycle that logs its collection."""

    def __init__(self, log: list):
        self.log, self.cycle = log, self

    def __del__(self):
        self.log.append("collected")


def test_retry_after_a_failed_capture(monkeypatch: pytest.MonkeyPatch):
    """A recording that fails once is released and the retry succeeds."""
    attempts, released = [], []

    def flaky(fn, device):
        attempts.append(weakref.ref(fn.__self__))
        if len(attempts) == 1:
            raise RuntimeError("operation not permitted when stream is capturing")
        assert attempts[0]() is None  # the first attempt's Step is gone
        return _recorded(fn, device)

    real = capture.release
    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", flaky)
    monkeypatch.setattr(capture, "release", lambda d: released.append(d) or real(d))
    model = _model(True)
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms = _bulk()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(3):
            atoms.positions += 0.01
            _check(_results(captured, atoms), _results(eager, atoms), F64)
            assert captured.replay.replayed
    replay = captured.replay
    assert len(attempts) == 2 and len(released) == 1 and replay.captures == 1
    assert replay.error is None and replay.failures == [
        "RuntimeError: operation not permitted when stream is capturing"
    ]


@pytest.mark.parametrize("enabled", [True, False])
def test_collector_off_while_recording(monkeypatch: pytest.MonkeyPatch, enabled: bool):
    """The garbage collector is off while recording and restored afterwards, also on error."""
    log: list[str] = []
    refuse: list[bool] = []

    def recorder(fn, device):
        log.append(f"recording, collector {'on' if gc.isenabled() else 'off'}")
        _Finalised(log)
        keep = [[] for _ in range(20 * gc.get_threshold()[0])]  # enough for a collection
        log.append(f"recorded {len(keep) > 0}")
        if refuse:
            raise RuntimeError("capture refused")
        return _recorded(fn, device)

    monkeypatch.setattr(capture, "capturable", lambda device: True)
    monkeypatch.setattr(capture, "graph", recorder)
    calc, atoms = _calculator(_model(False), True), _bulk()
    (gc.enable if enabled else gc.disable)()
    try:
        _Finalised(log)  # garbage before the capture
        _results(calc, atoms)
        state = gc.isenabled()
        gc.collect()
        assert log == ["collected", "recording, collector off", "recorded True", "collected"]
        assert state == enabled and calc.replay.replayed
        atoms.set_cell(atoms.cell.array * 0.999, scale_atoms=True)  # a new capture, refused
        refuse.append(True)
        with pytest.warns(
            UserWarning, match="capture failed 2 times.*RuntimeError: capture refused"
        ):
            _results(calc, atoms)
        assert gc.isenabled() == enabled and not calc.replay.replayed
    finally:
        gc.enable()


def test_parameters_after_capture():
    """In-place parameter changes need no recapture; eta, replaced parameters and Module.to
    recapture."""
    model = _model(True)
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms = _bulk()
    _check(_results(captured, atoms), _results(eager, atoms), F64)
    changes = [
        lambda: model.ace.readout.mul_(1.1),
        lambda: model.eta.mul_(1.01),
        lambda: setattr(model.ace, "readout", nn.Parameter(model.ace.readout * 0.9)),
        lambda: model.to(F64).omega0.mul_(1.1),
    ]
    for change, captures in zip(changes, [1, 2, 3, 4], strict=True):
        before = _results(eager, atoms)["energy"]
        with torch.no_grad():
            change()
        atoms.positions += 0.01
        want = _results(eager, atoms)
        assert want["energy"] != before
        _check(_results(captured, atoms), want, F64)
        assert captured.replay.captures == captures


def test_no_host_traffic(monkeypatch: pytest.MonkeyPatch):
    """A captured Step call and its test of a new cell make no host round trip."""
    calc, atoms = _calculator(_model(True), True, capture.MARGIN), _bulk()
    _results(calc, atoms)
    step, rows = calc.replay._step, atoms.cell.array * 1.02
    x, cell = torch.tensor(atoms.positions * 1.02 + 0.01), torch.tensor(rows)
    edges = neighbour_list(x, cell, calc.model.ace.cutoff)
    probe = _Probe()
    probe.watch(monkeypatch)
    with probe, _Factories(probe):
        assert step.fits(rows)
        step(x, cell, edges)
    assert probe.events == {}


def test_not_periodic():
    """A padded slab is not captured and equals capture=False."""
    model = Model(L2, n_max=2, ace=_ace(), long_range=False)
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms = _slab()
    atoms.symbols = ["C", "H"] * 9
    got, want = _results(captured, atoms), _results(eager, atoms)
    assert got["energy"] == want["energy"] and np.array_equal(got["forces"], want["forces"])
    assert captured.replay.captures == 0 and captured.replay.on


def test_capacity():
    """Capacity is GROWTH times the edges of the setting call."""
    calc, atoms = _calculator(_model(True), True), _bulk()
    _results(calc, atoms)
    n = len(neighbour_list(torch.tensor(atoms.positions), torch.tensor(atoms.cell.array), 4.0)[0])
    assert calc.replay._step.capacity == math.ceil(capture.GROWTH * n)


def test_warp_backends():
    """ "warp" under capture equals capture=False."""
    pytest.importorskip("warp")
    model = _model(True)
    model.fused = "warp"
    captured, eager = _calculator(model, True), _calculator(model, False)
    atoms, rng = _bulk(), np.random.default_rng(3)
    for _ in range(3):
        atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)
        _check(_results(captured, atoms), _results(eager, atoms), F64)
    assert captured.replay.captures == 1


@pytest.mark.slow
def test_barostat_run():
    """40 steps of IsotropicMTKNPT on 32 P atoms: the cell shrinks by about 2 % in length on two
    recordings (the cell's own plan, then one with the margin); capture=True follows
    capture=False within 1e-8 A."""
    from ase import units
    from ase.md.nose_hoover_chain import IsotropicMTKNPT

    from simulations.common import thermalize
    from simulations.structures import atoms_per_A3, p4_liquid

    runs = []
    for capture_on in (False, True):
        atoms = p4_liquid(8, atoms_per_A3(1.5), 0)
        thermalize(atoms, 1000.0, np.random.default_rng(0))
        atoms.calc = Calculator(_model(False), alpha=25.0, capture=capture_on)
        fs = units.fs
        dyn = IsotropicMTKNPT(atoms, fs, 1000.0, 0.3 * units.GPa, 100 * fs, 200 * fs)
        volume = atoms.get_volume()
        dyn.run(40)
        runs.append((atoms.positions.copy(), atoms.get_volume() / volume, atoms.calc))
    (x, v, _), (y, w, calc) = runs
    assert calc.replay.captures == 2 and 0.9 < v < 0.97
    assert np.abs(x - y).max() <= 1e-8 and abs(v - w) <= 1e-10
