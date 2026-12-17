"""Tests of dualectic.train: frames, reference energies, the loss and its gradient, the readout
solve, full-batch fits (_fit, here), the worker pool and the training loop. Angstrom and eV."""

import math
import pickle
import types
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from torch import Tensor

from dualectic import train
from dualectic.decomposition.basis import RadialBasis
from dualectic.model import ALPHA, ETA, OMEGA0, Dualectic
from dualectic.reference import energy_forces_stress
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import neighbour_list
from dualectic.train import batches, core, data
from dualectic.train.loop import Settings, run
from dualectic.train.pool import Pool
from tests.systems import random_packing

F64 = torch.float64
L2 = RadialBasis(l_max=2)
CELL = 4.2  # edge of the cubic cell, Angstrom


def _ace(seed: int, n_species: int = 2) -> ACE:
    """A small ACE (4 channels, l_max 2, order 3, cutoff 4 Angstrom)."""
    return ACE(n_species, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(seed))


def _structure(seed: int, n: int, periodic: bool, symbols: tuple[str, ...] = ("H", "C")) -> Atoms:
    """n atoms 1.3 Angstrom apart, a cluster or a cubic cell of edge CELL."""
    rng = np.random.default_rng(seed)
    box = (CELL if periodic else 4.0,) * 3
    x = random_packing(rng, box, n, 1.3, (periodic,) * 3).numpy()
    chosen = [symbols[i] for i in rng.integers(0, len(symbols), n)]
    return Atoms(chosen, x, cell=np.diag(box) if periodic else None, pbc=periodic)


def _labelled(
    atoms: Atoms, energy: float, forces: np.ndarray, stress: np.ndarray | None = None
) -> Atoms:
    results = {"energy": energy, "forces": np.asarray(forces)}
    if stress is not None:
        results["stress"] = np.asarray(stress)
    atoms.calc = SinglePointCalculator(atoms, **results)
    return atoms


def _teacher_frames(teacher: Dualectic, seeds: range) -> list[train.Frame]:
    """Clusters of 8 atoms labelled by the teacher."""
    out = []
    for s in seeds:
        atoms = _structure(s, 8, False)
        (f,) = data.labelled([_labelled(atoms, 0.0, np.zeros((8, 3)))], ["H", "C"])
        e, forces, _ = teacher(f.positions, None, f.species)
        out.append(f._replace(energy=e, forces=forces))
    return out


def _linear_readout(
    model: Dualectic,
    frames: Sequence[train.Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence,
) -> None:
    """Set the energy readout to the loss minimiser with all else fixed (gelsd, least norm).

    Rows: every energy, force and stress component (strain as in Dualectic.forward).
    """
    ace = model.ace
    with torch.no_grad():
        ace.readout[..., 0] = 0
    rows, rhs = [], []
    for f, edge in zip(frames, edges, strict=True):
        c = math.sqrt(f.weight / len(frames))
        for (a, y), s in zip(
            core._readout_rows(model, f, e0, edge, True), core._scales(weights, f), strict=False
        ):
            rows.append(c * s * a)
            rhs.append(c * s * y)
    a, y = torch.cat(rows).cpu(), torch.cat(rhs).cpu()
    solution = torch.linalg.lstsq(a, y[:, None], driver="gelsd").solution
    with torch.no_grad():
        ace.readout[..., 0] = solution.view(ace.readout.shape[:2]).to(ace.readout.device)


def _fit(
    model: Dualectic,
    frames: Sequence[train.Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    evaluations: int,
) -> list[float]:
    """Full-batch L-BFGS (step 0.1, strong Wolfe) for about evaluations loss evaluations, the
    energy readout solved before every evaluation and at the end; the loss of every evaluation."""
    optimiser = torch.optim.LBFGS(
        model.parameters(),
        lr=0.1,
        max_iter=evaluations,
        max_eval=evaluations,
        tolerance_grad=0,
        tolerance_change=0,
        line_search_fn="strong_wolfe",
    )
    losses, edges = [], core._lists(model, frames)

    def closure() -> Tensor:
        if model.short_range:
            _linear_readout(model, frames, e0, weights, edges)
        optimiser.zero_grad()
        total = e0.new_zeros(())
        for f, edge in zip(frames, edges, strict=True):
            value = core.loss(model, [f], e0, weights, [edge]) / len(frames)
            value.backward()
            total = total + value.detach()
        losses.append(total.item())
        return total

    optimiser.step(closure)
    if model.short_range:
        _linear_readout(model, frames, e0, weights, edges)
    return losses


def _evaluate(
    model: Dualectic | None, frames: Sequence[train.Frame], e0: Tensor
) -> tuple[float, float]:
    """RMSE of the energy per atom and of the force components; model None: e0, zero forces."""
    se, sf, nf = 0.0, 0.0, 0
    for f in frames:
        if model is None:
            e, forces = 0.0, torch.zeros_like(f.forces)
        else:
            e, forces, _ = model(f.positions, f.cell, f.species)
        se += (((e + e0[f.species].sum() - f.energy) / len(f.species)) ** 2).item()
        sf += (forces - f.forces).pow(2).sum().item()
        nf += forces.numel()
    return math.sqrt(se / len(frames)), math.sqrt(sf / nf)


def test_frames():
    """Frames are read as given; finite systems have no cell; slabs are refused."""
    rng = np.random.default_rng(0)
    cell_atoms = _structure(1, 4, True)
    stress = rng.normal(size=6)
    forces = rng.normal(size=(4, 3))
    bulk, cluster = data.labelled(
        [
            _labelled(cell_atoms, -1.5, forces, stress),
            _labelled(_structure(2, 3, False), 2.0, np.zeros((3, 3))),
        ],
        ["H", "C"],
    )
    assert torch.equal(bulk.positions, torch.tensor(cell_atoms.positions))
    assert bulk.species.tolist() == [int(s == "C") for s in cell_atoms.get_chemical_symbols()]
    assert torch.equal(bulk.cell, CELL * torch.eye(3, dtype=F64))
    assert bulk.energy.item() == -1.5 and torch.equal(bulk.forces, torch.tensor(forces))
    xx, yy, zz, yz, xz, xy = stress
    expected = torch.tensor([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=F64)
    assert torch.equal(bulk.stress, expected)
    assert cluster.cell is None and cluster.stress is None
    slab = _structure(3, 3, True)
    slab.pbc = (True, True, False)
    with pytest.raises(ValueError):
        data.labelled([_labelled(slab, 0.0, np.zeros((3, 3)))], ["H", "C"])


def test_reference_energies():
    """Planted per-species shifts are recovered; one composition gives the least-norm solution.
    Least squares (LAPACK gelsd) is accurate relative to the solution's norm, not per entry (H's
    shift is 150 times smaller than O's): 1e-12 of the largest shift and of the mean energy."""
    planted = torch.tensor([-13.6, -1029.5, -2041.3], dtype=F64)
    atoms = [_structure(s, 3 + s % 4, False, ("H", "C", "O")) for s in range(8)]
    for a in atoms:
        z = torch.tensor([("H", "C", "O").index(s) for s in a.get_chemical_symbols()])
        _labelled(a, planted[z].sum().item(), np.zeros((len(a), 3)))
    frames = data.labelled(atoms, ["H", "C", "O"])
    error = (core.reference_energies(frames, 3) - planted).abs().max()
    assert error < 1e-12 * planted.abs().max()
    same = [frames[0]._replace(energy=torch.tensor(-100.0 - s, dtype=F64)) for s in range(3)]
    counts = torch.bincount(same[0].species, minlength=3).to(F64)
    e0 = core.reference_energies(same, 3)
    assert abs(counts @ e0 + 101.0) < 1e-12 * 101.0
    least_norm = counts * (counts @ e0) / (counts @ counts)
    assert (e0 - least_norm).abs().max() < 1e-12 * e0.abs().max()


def test_loss_and_gradient_by_hand():
    """The loss (1/2) sum_b [w_E delta_b^2 + w_F mean(D_b^2)] + (w_S / 2) mean(S^2) (rel 1e-12),
    its derivative in omega0 by hand (rel 1e-10), and a directional derivative by differences
    (rel 1e-7)."""
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(1))
    long_only = Dualectic(L2, n_max=3, rank=None, ace=model.ace, short_range=False)
    e0 = torch.tensor([-3.0, -150.0], dtype=F64)
    weights = (2.0, 0.7, 0.3)
    rng = np.random.default_rng(2)
    structures = [_structure(4, 5, False), _structure(5, 4, True)]
    frames, expected, hand = [], 0.0, 0.0
    for atoms in structures:
        (f,) = data.labelled([_labelled(atoms, 0.0, np.zeros((len(atoms), 3)))], ["H", "C"])
        e, forces, stress = model(f.positions, f.cell, f.species)
        n = len(atoms)
        delta, d_f = rng.normal(), torch.tensor(rng.normal(size=(n, 3)))
        d_s = None if f.cell is None else torch.tensor(rng.normal(size=(3, 3)))
        frames.append(
            f._replace(
                energy=e + e0[f.species].sum() - n * delta,
                forces=forces - d_f,
                stress=None if d_s is None else stress - d_s,
            )
        )
        expected += weights[0] * delta**2 + weights[1] * d_f.pow(2).mean().item()
        u, v, s = long_only(f.positions, f.cell, f.species)
        u, v = u / model.omega0.item(), v / model.omega0.item()
        hand += 2 * weights[0] * delta * u.item() / n + 2 * weights[1] * (d_f * v).mean().item()
        if d_s is not None:
            expected += weights[2] * d_s.pow(2).mean().item()
            hand += 2 * weights[2] * (d_s * s).mean().item() / model.omega0.item()
    value = core.loss(model, frames, e0, weights)
    assert abs(value.item() / (expected / 2) - 1) < 1e-12
    assert [n for n, _ in model.named_parameters()][1] == "omega0"
    params = list(model.parameters())
    grads = torch.autograd.grad(value, params)
    assert abs(grads[1].item() / (hand / 2) - 1) < 1e-10

    g = torch.Generator().manual_seed(3)
    direction = [torch.randn(p.shape, generator=g, dtype=F64) for p in params]
    h = 1e-5

    def shifted(sign: float) -> float:
        with torch.no_grad():
            for p, d in zip(params, direction, strict=True):
                p.add_(sign * h * d)
        out = core.loss(model, frames, e0, weights).item()
        with torch.no_grad():
            for p, d in zip(params, direction, strict=True):
                p.sub_(sign * h * d)
        return out

    fd = (shifted(1) - shifted(-1)) / (2 * h)
    analytic = sum((gr * d).sum() for gr, d in zip(grads, direction, strict=True)).item()
    assert abs(analytic / fd - 1) < 1e-7


def test_lists_built_once_per_frame(monkeypatch: pytest.MonkeyPatch):
    """One neighbour list per frame; given lists change no bit."""
    model = Dualectic(L2, n_max=2, rank=None, ace=_ace(2))
    frames = data.labelled(
        [_labelled(_structure(9, 6, p), 0.5, np.ones((6, 3))) for p in (False, True)], ["H", "C"]
    )
    e0, weights = torch.tensor([-3.0, -150.0], dtype=F64), (1.0, 1.0, 0.0)
    edges = [neighbour_list(f.positions, f.cell, model.ace.cutoff) for f in frames]
    assert torch.equal(
        core.loss(model, frames, e0, weights, edges), core.loss(model, frames, e0, weights)
    )
    calls = []
    monkeypatch.setattr(core, "neighbour_list", lambda *a: calls.append(1) or neighbour_list(*a))
    losses = _fit(model, frames, e0, weights, 3)
    assert len(losses) >= 3 and len(calls) == len(frames)


def test_teacher_student():
    """A student fit lowers the loss 1000-fold and held-out errors; reruns are bit for bit."""
    teacher = Dualectic(L2, n_max=3, rank=None, ace=_ace(10))
    frames = _teacher_frames(teacher, range(20, 30))
    held_out = _teacher_frames(teacher, range(30, 33))
    e0 = core.reference_energies(frames, 2)
    base_e, base_f = _evaluate(None, frames, e0)
    weights = (1 / base_e**2, 1 / base_f**2, 0.0)
    student = Dualectic(L2, n_max=3, rank=None, ace=_ace(11))
    before = core.loss(student, frames, e0, weights).item()
    errors = _evaluate(student, held_out, e0)
    losses = _fit(student, frames, e0, weights, 10)
    after = _evaluate(student, held_out, e0)
    again = _fit(Dualectic(L2, n_max=3, rank=None, ace=_ace(11)), frames, e0, weights, 3)
    assert again == losses[: len(again)]
    assert losses[-1] < before / 1000 and losses[-1] < losses[0] / 2
    assert after[0] < errors[0] / 10 and after[1] < errors[1]


@pytest.mark.slow
def test_long_range_fits_pseudo_mbd():
    """Fit to pseudo-MBD labels: loss falls 10-fold, eta approaches ETA."""
    frames = []
    for s in range(3):
        atoms = _structure(40 + s, 8, False, ("C",))
        x = torch.tensor(atoms.positions)
        alpha = torch.full((8,), ALPHA, dtype=F64)
        e, f, _ = energy_forces_stress(x, alpha, torch.full((8,), OMEGA0, dtype=F64), ETA)
        frames += data.labelled([_labelled(atoms, e.item(), f.numpy())], ["C"])
    e0 = torch.zeros(1, dtype=F64)
    base_e, base_f = _evaluate(None, frames, e0)
    weights = (1 / base_e**2, 1 / base_f**2, 0.0)
    model = Dualectic(
        L2,
        n_max=4,
        rank=None,
        ace=_ace(12, 1),
        eta=1.3 * ETA,
        omega0=0.6 * OMEGA0,
        short_range=False,
    )
    start = [p.detach().clone() for p in (model.omega0, model.series)]
    before = core.loss(model, frames, e0, weights).item()
    losses = _fit(model, frames, e0, weights, 15)
    assert losses[-1] < before / 10
    assert abs(model.eta.item() - ETA) < 0.3 * ETA / 4
    for p, p0 in zip((model.omega0, model.series), start, strict=True):
        assert not torch.equal(p.detach(), p0)


def _mixed_frames(seed: int, count: int) -> list[train.Frame]:
    """count frames, clusters and cells alternating, random labels and weights."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        periodic = k % 2 == 1
        atoms = _structure(seed * 100 + k, 4 if periodic else 6, periodic)
        stress = rng.normal(size=6) * 0.01 if periodic else None
        labelled = _labelled(atoms, rng.normal(), rng.normal(size=(len(atoms), 3)), stress)
        (f,) = data.labelled([labelled], ["H", "C"])
        out.append(f._replace(weight=float(rng.uniform(0.5, 1.5)), group=f"g{k % 3}"))
    return out


def test_solve_readout_matches_least_squares():
    """Factored solve equals the direct least squares (rel 1e-12)."""
    frames = _mixed_frames(1, 8)
    e0 = torch.tensor([-3.0, -150.0], dtype=F64)
    weights = (2.0, 0.7, 0.3)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(1))
    edges = core._lists(model, frames)

    def value_and_gradient() -> tuple[float, float]:
        value = core.loss(model, frames, e0, weights)
        (g,) = torch.autograd.grad(value, model.ace.readout)
        return value.item(), g[..., 0].norm().item()

    _linear_readout(model, frames, e0, weights, edges)
    direct, _ = value_and_gradient()
    with torch.no_grad():
        model.ace.readout[..., 0] = 0
    zero, start = value_and_gradient()
    core.solve_readout(model, frames, e0, weights, edges, force_frames=8)
    solved, gradient = value_and_gradient()
    assert abs(solved / direct - 1) < 1e-12 and gradient < 1e-10 * start
    core.solve_readout(model, frames, e0, weights, edges, force_frames=2)
    assert value_and_gradient()[0] < zero


def test_folded_rows_and_ridge():
    """Rows folded in pieces give the least-squares solution of all rows; with a ridge, the
    ridge solution on columns of unit norm."""
    g = torch.Generator().manual_seed(0)
    a = torch.randn(40, 6, generator=g, dtype=F64)
    y = torch.randn(40, generator=g, dtype=F64)
    folded = core.Folded(6)
    for i in range(0, 40, 3):
        folded.add(a[i : i + 3], y[i : i + 3])
    direct = torch.linalg.lstsq(a, y[:, None]).solution[:, 0]
    assert torch.allclose(folded.solution(), direct, rtol=1e-12, atol=1e-14)
    a = a * torch.tensor([1e4, 1.0, 1.0, 1e-3, 1.0, 1.0], dtype=F64)
    folded = core.Folded(6)
    folded.add(a, y)
    unit = a / torch.linalg.vector_norm(a, dim=0)
    shift = 1e-3 * torch.linalg.svdvals(unit)[0] ** 2
    ridge = torch.linalg.solve(unit.T @ unit + shift * torch.eye(6, dtype=F64), unit.T @ y)
    ridge = ridge / torch.linalg.vector_norm(a, dim=0)
    assert torch.allclose(folded.solution(1e-3), ridge, rtol=1e-10, atol=0)
    few = core.Folded(6)
    few.add(a[:4], y[:4])
    least_norm = torch.linalg.lstsq(a[:4], y[:4, None], driver="gelsd").solution[:, 0]
    assert torch.allclose(few.solution(), least_norm, rtol=1e-11, atol=1e-13)


def test_batched_solve_equals_single_frames():
    """batches.solve_readout gives the readout of core.solve_readout (with a ridge, so that
    the comparison of coefficients is well conditioned)."""
    frames = _mixed_frames(1, 6)
    e0, weights = torch.tensor([-3.0, -150.0], dtype=F64), (2.0, 0.7, 0.3)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(1))
    edges = core._lists(model, frames)
    for ridge in (1e-3, 1e-2):
        core.solve_readout(model, frames, e0, weights, edges, 4, ridge)
        single = model.ace.readout.detach().clone()
        chunks = [[0, 1], [2], [3], [4, 5]]
        batches.solve_readout(model, frames, e0, weights, edges, 4, chunks, ridge=ridge)
        worst = (model.ace.readout - single).abs().max() / single.abs().max()
        assert worst < 1e-7, (ridge, float(worst), float(single.abs().max()))


def test_series_weights():
    """n s_n - 1| <= delta; 1/n at delta 0; the chain rule matches
    autograd."""
    theta = torch.tensor([-30.0, 0.3, 2.0], dtype=F64, requires_grad=True)
    s = core.series_weights(theta, 0.1)
    n = torch.arange(2, 5, dtype=F64)
    assert ((n * s - 1).abs() <= 0.1 + 1e-15).all()
    assert torch.equal(core.series_weights(theta.detach(), 0.0), 1 / n)
    g = torch.tensor([0.4, -1.0, 2.0], dtype=F64)
    (expected,) = torch.autograd.grad(s, theta, g)
    assert torch.allclose(core.series_theta_gradient(theta.detach(), 0.1, g), expected)
    c = torch.tensor([1.023, 1.107, 0.7], dtype=F64)
    s = core.series_weights(theta, 0.1, c)
    assert ((n * s / c - 1).abs() <= 0.1 + 1e-15).all()
    (expected,) = torch.autograd.grad(s, theta, g)
    assert torch.allclose(core.series_theta_gradient(theta.detach(), 0.1, g, c), expected)


def test_save_load(tmp_path):
    """load restores the saved model bit for bit; other format versions are refused."""
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(4))
    with torch.no_grad():
        model.eta.mul_(1.1)
        model.series.copy_(torch.tensor([0.45, 0.3], dtype=F64))
    e0 = torch.tensor([-3.0, -150.0], dtype=F64)
    path = tmp_path / "m.pt"
    train.save(path, model, ["H", "C"], e0, {"dataset": "test", "epoch": 3})
    loaded, species, e0_loaded, meta = train.load(path)
    assert core.spec(loaded) == core.spec(model)
    assert species == ["H", "C"] and torch.equal(e0_loaded, e0) and meta["epoch"] == 3
    (f,) = _mixed_frames(5, 2)[1:]
    for a, b in zip(
        model(f.positions, f.cell, f.species), loaded(f.positions, f.cell, f.species), strict=True
    ):
        assert torch.equal(a, b)
    single, *_ = train.load(path, dtype=torch.float32)
    assert single.eta.dtype == torch.float32 and single.ace.readout.dtype == torch.float32
    payload = torch.load(path, weights_only=True)
    payload["version"] = core.FORMAT + 1
    torch.save(payload, tmp_path / "other.pt")
    with pytest.raises(ValueError):
        train.load(tmp_path / "other.pt")


def test_pool_gradients():
    """Pool sums equal core.accumulate (one worker bit for bit, two within 2 (B - 1) eps sum
    |g_b|); workers restart; errors propagate."""
    frames = _mixed_frames(2, 6)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(3))
    e0, weights = torch.tensor([-3.0, -150.0], dtype=F64), (2.0, 0.7, 0.3)
    edges = core._lists(model, frames)
    total = core.accumulate(model, frames, e0, weights, edges).item()
    reference = {n: p.grad.clone() for n, p in model.named_parameters()}
    bound = {n: torch.zeros_like(g) for n, g in reference.items()}
    for f, edge in zip(frames, edges, strict=True):
        model.zero_grad()
        core.accumulate(model, [f], e0, weights, [edge])
        for n, p in model.named_parameters():
            bound[n] += p.grad.abs() * 2 * (len(frames) - 1) * torch.finfo(F64).eps
    spec, state, threads = core.spec(model), model.state_dict(), torch.get_num_threads()
    with Pool(spec, frames, e0, weights, 1, threads=threads) as pool:
        value, grads = pool.gradient(state, range(6))
        assert value == total
        assert all(torch.equal(grads[n], g) for n, g in reference.items())
        pool.kill(0)
        again = pool.gradient(state, range(6))
        assert pool.restarts == 1 and again[0] == value
        assert all(torch.equal(again[1][n], g) for n, g in reference.items())
        with pytest.raises(RuntimeError, match="IndexError"):
            pool.gradient(state, [99])
    with Pool(spec, frames, e0, weights, 2, threads=1) as pool:
        value, grads = pool.gradient(state, range(6))
    assert abs(value - total) <= 1e-14 * abs(total)
    for n, g in reference.items():
        assert ((grads[n] - g).abs() <= bound[n]).all(), n


def _run(tmp_path, name: str, epochs: int, workers: int = 0, resume: bool = False, **kw):
    frames = _mixed_frames(3, 8)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(5))
    e0 = core.reference_energies(frames[:6], 2)
    settings = Settings(epochs=epochs, batch_size=2, solve_frames=2, seed=4, **kw)
    history = run(
        model,
        ["H", "C"],
        frames,
        range(6),
        range(6, 8),
        e0,
        settings,
        tmp_path / name,
        resume,
        workers,
        threads=torch.get_num_threads(),
        log=lambda line: None,
    )
    return model, history


def _same(a: Dualectic, b: Dualectic) -> bool:
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_loop_restart_is_exact(tmp_path):
    """A stopped and resumed run of one stage equals an uninterrupted one bit for bit."""
    full, history = _run(tmp_path, "full", 3, stage2=0)
    _run(tmp_path, "split", 2, stage2=0)
    resumed, again = _run(tmp_path, "split", 3, resume=True, stage2=0)
    assert _same(full, resumed)
    assert [h["val"] for h in history] == [h["val"] for h in again]
    assert len(history) == 4 and history[-1]["val"]["loss"] < history[0]["val"]["loss"]
    n = torch.arange(2, 4, dtype=F64)
    assert ((n * full.series.detach() - 1).abs() <= 0.1).all()
    train.load(tmp_path / "full" / "best.pt")


def test_loop_early_stop(tmp_path):
    """Zero learning rates, one stage: the run stops after patience epochs."""
    model, history = _run(
        tmp_path,
        "stop",
        10,
        stage2=0,
        lr=0.0,
        lr_readout=0.0,
        lr_long_range=0.0,
        lr_series=0.0,
        patience=2,
    )
    assert [h["epoch"] for h in history] == [0, 1, 2]
    assert torch.equal(model.series.detach(), 1 / torch.arange(2, 4, dtype=F64))


def test_batched_pieces_equal_single_calls(monkeypatch):
    """Batched calls equal single-frame calls, rel 1e-10."""
    frames = _mixed_frames(1, 8)
    e0, weights = torch.tensor([-3.0, -150.0], dtype=F64), (2.0, 0.7, 0.3)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(1))
    edges = core._lists(model, frames)
    single = core.accumulate(model, frames, e0, weights, edges)
    expected = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    terms = batches.accumulate(model, frames, e0, weights, edges)
    assert abs(terms.sum() / single - 1) < 1e-12
    for n, p in model.named_parameters():
        assert (p.grad - expected[n]).abs().max() <= 1e-10 * expected[n].abs().max(), n
    one = [core.frame_errors(model, f, e0, e) for f, e in zip(frames, edges, strict=True)]
    for a, b in zip(one, batches.errors(model, frames, e0, edges), strict=True):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True) and a[2] == b[2]
    with torch.no_grad():
        model.ace.readout[..., 0] = 0
    b = batches.collate(frames, edges)
    for derivatives, block in ((False, 64), (True, 64), (True, 7)):
        monkeypatch.setattr(batches, "BLOCK", block)
        rows = batches.readout_rows(model, b, e0, derivatives)
        for k, f in enumerate(frames):
            for (a1, y1), (a2, y2) in zip(
                core._readout_rows(model, f, e0, edges[k], derivatives), rows[k], strict=True
            ):
                assert torch.allclose(a1, a2, rtol=1e-10, atol=1e-12 * a1.abs().max())
                assert torch.allclose(y1, y2, rtol=1e-10, atol=1e-12 * y1.abs().max())


def test_readout_rows_halve_block_on_out_of_memory(monkeypatch):
    """Batched passes over more than 5 coefficients run out of memory: blocks 16, 8, then 4 for
    the rest of the call, rows equal to block 4; at one coefficient the error is raised."""
    frames = _mixed_frames(1, 2)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(1))
    with torch.no_grad():
        model.ace.readout[..., 0] = 0
    b = batches.collate(frames, core._lists(model, frames))
    e0 = torch.tensor([-3.0, -150.0], dtype=F64)
    monkeypatch.setattr(batches, "BLOCK", 4)
    expected = batches.readout_rows(model, b, e0, True)
    grad, seen, bound = torch.autograd.grad, [], 5

    def failing(*args, **kwargs):
        if kwargs.get("is_grads_batched"):
            seen.append(len(args[2]))
            if len(args[2]) > bound:
                raise torch.OutOfMemoryError("test")
        return grad(*args, **kwargs)

    monkeypatch.setattr(batches.torch.autograd, "grad", failing)
    monkeypatch.setattr(batches, "BLOCK", 16)
    rows = batches.readout_rows(model, b, e0, True)
    assert seen == [16, 8] + [4] * 16 + [2]  # 66 coefficients
    for r1, r2 in zip(expected, rows, strict=True):
        for (a1, y1), (a2, y2) in zip(r1, r2, strict=True):
            assert torch.equal(a1, a2) and torch.equal(y1, y2)
    seen.clear()
    bound = 0
    with pytest.raises(torch.OutOfMemoryError):
        batches.readout_rows(model, b, e0, True)
    assert seen == [16, 8, 4, 2, 1]


def test_draw_and_chunks_keep_buckets():
    """Every frame once per epoch; batches stay in one bucket; draws depend on (seed, epoch)."""
    bucket = [0, 1, 0, 2, 1, 0, 0, 2, 1, 0]
    indices = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    drawn = batches.draw(indices, bucket, 3, 4, 1)
    assert sorted(i for b in drawn for i in b) == indices
    assert all(len(b) <= 3 and len({bucket[i] for i in b}) == 1 for b in drawn)
    assert drawn == batches.draw(indices, bucket, 3, 4, 1) != batches.draw(indices, bucket, 3, 4, 2)
    cut = batches.chunks(indices, bucket, 2)
    assert sorted(i for c in cut for i in c) == indices
    assert all(len(c) <= 2 and len({bucket[i] for i in c}) == 1 for c in cut)


def test_loop_batched_equals_one_at_a_time(tmp_path):
    """Batched loop equals per-frame loop: parameters 1e-9, loss 1e-7."""
    batched, h1 = _run(tmp_path, "batched", 1)
    single, h2 = _run(tmp_path, "single", 1, batched=False)
    for p, q in zip(batched.parameters(), single.parameters(), strict=True):
        assert (p - q).abs().max() <= 1e-9 * q.abs().max()
    assert abs(h1[-1]["val"]["loss"] / h2[-1]["val"]["loss"] - 1) < 1e-7


def test_loop_stops_on_non_finite_loss(tmp_path):
    """NaN labels stop the run before the first step, naming the frames."""
    frames = _mixed_frames(3, 8)
    e0 = core.reference_energies(frames[:6], 2)
    nan = torch.tensor(float("nan"), dtype=F64)
    frames = [f._replace(energy=nan) if k < 6 else f for k, f in enumerate(frames)]
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(5))
    before = [p.detach().clone() for p in model.parameters()]
    settings = Settings(epochs=1, batch_size=8, solve_frames=0, seed=4, weights=(1.0, 1.0, 1.0))
    with pytest.raises(FloatingPointError, match=r"no step taken.*: \d \(g\d, [46] atoms\)"):
        run(model, ["H", "C"], frames, range(6), range(6, 8), e0, settings, tmp_path, log=len)
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))


def test_loop_names_non_finite_solve_and_validation(tmp_path):
    """NaN labels in the solve or validation stop the run naming the frame."""
    frames = _mixed_frames(3, 8)
    e0 = core.reference_energies(frames[:6], 2)
    nan = frames[5].forces.clone()
    nan[1, 2] = float("nan")
    given = Settings(epochs=1, batch_size=8, solve_frames=6, seed=4, weights=(1.0, 1.0, 1.0))
    for k, match, settings in (
        (5, r"loss weights.*index: 5 \(g2", Settings(epochs=1, solve_frames=6, seed=4)),
        (5, r"readout solve: non-finite rows of frame 5 \(g2", given),
        (7, r"validation.*7 \(g1", given),
    ):
        bad = [
            f._replace(forces=nan if k == 5 else f.forces * nan.sum()) if j == k else f
            for j, f in enumerate(frames)
        ]
        model = Dualectic(L2, n_max=3, rank=None, ace=_ace(5))
        with pytest.raises(FloatingPointError, match=match):
            run(
                model,
                ["H", "C"],
                bad,
                range(6),
                range(6, 8),
                e0,
                settings,
                tmp_path / match[:5],
                log=len,
            )


def test_run_keeps_a_set_series(tmp_path):
    """run starts from the model's series; one outside delta is refused."""
    frames = _mixed_frames(3, 8)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(5))
    series = torch.tensor([1.05 / 2, 0.93 / 3], dtype=F64)
    with torch.no_grad():
        model.series.copy_(series)
    e0 = core.reference_energies(frames[:6], 2)
    zero = {"lr": 0.0, "lr_readout": 0.0, "lr_long_range": 0.0, "lr_series": 0.0}
    settings = Settings(epochs=1, batch_size=4, solve_frames=0, seed=4, **zero)
    run(model, ["H", "C"], frames, range(6), range(6, 8), e0, settings, tmp_path / "a", log=len)
    assert torch.allclose(model.series.detach(), series, rtol=1e-15, atol=0)
    # a series at the bound, as series_weights gives it, is a few ulp outside: still accepted
    at_bound = core.series_weights(torch.tensor([40.0, -40.0], dtype=F64), 0.05)
    with torch.no_grad():
        model.series.copy_(at_bound)
    at_delta = Settings(**{**vars(settings), "delta": 0.05})
    run(model, ["H", "C"], frames, range(6), range(6, 8), e0, at_delta, tmp_path / "c", log=len)
    assert torch.equal(model.series.detach(), at_bound)
    with torch.no_grad():
        model.series.copy_(torch.tensor([1.2 / 2, 1 / 3], dtype=F64))
    with pytest.raises(ValueError, match="outside the bound"):
        run(model, ["H", "C"], frames, range(6), range(6, 8), e0, settings, tmp_path / "b")


def test_centre_of_the_series(tmp_path):
    """The bound delta is taken around Settings.centre; a resumed run keeps the centre of its
    checkpoint, 1 for a checkpoint without one, and equals the uninterrupted run."""
    frames = _mixed_frames(3, 8)
    e0 = core.reference_energies(frames[:6], 2)
    centre = (1.03, 0.6)
    n = torch.arange(2, 4, dtype=F64)

    def fit(directory, epochs, start, **kw):
        model = Dualectic(L2, n_max=3, rank=None, ace=_ace(5))
        with torch.no_grad():
            model.series.copy_(torch.tensor(start, dtype=F64) / n)
        s = Settings(
            epochs=epochs, batch_size=4, solve_frames=0, lr_series=3.0, warmup=0, stage2=0, **kw
        )
        run(model, ["H", "C"], frames, range(6), range(6, 8), e0, s, directory, True, log=len)
        return n * model.series.detach()

    whole = fit(tmp_path / "a", 3, centre, centre=centre)
    c = torch.tensor(centre, dtype=F64)
    assert ((whole / c - 1).abs() <= 0.1 + 1e-12).all() and not torch.allclose(whole, c)
    fit(tmp_path / "b", 1, centre, centre=centre)
    assert torch.equal(fit(tmp_path / "b", 3, centre, centre=None), whole)  # the checkpoint's
    with pytest.raises(ValueError, match="outside the bound"):
        fit(tmp_path / "c", 1, centre)
    with pytest.raises(ValueError, match="2 weights"):
        fit(tmp_path / "d", 1, centre, centre=(1.0,))
    # a checkpoint written before the centre existed
    plain = fit(tmp_path / "e", 3, (1.0, 1.0))
    fit(tmp_path / "f", 1, (1.0, 1.0))
    path = tmp_path / "f" / "checkpoint.pt"
    state = torch.load(path, weights_only=True)
    del state["centre"]
    torch.save(state, path)
    assert torch.equal(fit(tmp_path / "f", 3, centre, centre=centre), plain)


@pytest.mark.slow
def test_pool_timeout():
    """A silent worker is restarted and the call fails naming the timeout."""
    frames = _mixed_frames(2, 2)
    model = Dualectic(L2, n_max=3, rank=None, ace=_ace(3))
    e0 = torch.tensor([-3.0, -150.0], dtype=F64)
    spec = core.spec(model)
    with Pool(spec, frames, e0, (1.0, 1.0, 1.0), 1, max_restarts=1, timeout=2.0) as pool:
        with pytest.raises(RuntimeError, match="no answer within 2.0 s"):
            pool._call([pickle.dumps(("sleep", 60.0))])
        assert pool.restarts == 1


def test_solve_chunks_are_limited_in_atoms():
    """batches.limited cuts chunks in order at the atom limit; a frame above it stays alone."""
    from dualectic.train import batches

    frames = [types.SimpleNamespace(species=[0] * n) for n in (3, 3, 3, 10, 2, 2)]
    assert batches.limited([[0, 1, 2], [3, 4, 5]], frames, 6) == [[0, 1], [2], [3], [4, 5]]
    assert batches.limited([[0, 1, 2]], frames, 100) == [[0, 1, 2]]


def test_batches_are_limited_in_atoms():
    """batch_atoms cuts the batches of an epoch; every frame is drawn once."""
    from dualectic.train import loop

    frames = _mixed_frames(3, 12)
    s = loop.Settings(batch_size=6, batch_atoms=max(len(f.species) for f in frames) * 2)
    bucket = [0] * len(frames)
    free = loop._draw(range(len(frames)), bucket, loop.Settings(batch_size=6), 0, frames)
    cut = loop._draw(range(len(frames)), bucket, s, 0, frames)
    assert sorted(i for b in cut for i in b) == list(range(len(frames)))
    assert [i for b in cut for i in b] == [i for b in free for i in b] and len(cut) > len(free)
    assert all(sum(len(frames[i].species) for i in b) <= s.batch_atoms for b in cut)
