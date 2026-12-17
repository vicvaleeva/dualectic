"""Tests of dualectic.longrange.pair: the mesh pair term against the direct sum
rings.pair_energy, derivatives, invariances, scaling in eta, float32. Units eta = 1."""

import itertools
import weakref
from functools import partial

import numpy as np
import pytest
import torch

from dualectic import memory
from dualectic.kernels import spread as spreading
from dualectic.longrange.pair import _kernel, _table, mesh_pair_energy
from dualectic.longrange.rings import PAIR_K_CUT, pair_energy, pair_kernel_hat
from dualectic.systems import padded
from tests.systems import random_packing, reference_systems

F64 = torch.float64
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)
NARROW = torch.tensor([[1.3, 0.0, 0.0], [0.4, 1.2, 0.0], [-0.2, 0.3, 1.5]], dtype=F64)
S_MAX = 0.5 * 1.25**12  # of the reference basis


def _weights(n: int, seed: int = 3) -> torch.Tensor:
    return 0.5 + torch.rand(n, generator=torch.Generator().manual_seed(seed), dtype=F64)


def _cells() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Reference systems as padded cells, plus TRICLINIC, a dilute cube and NARROW."""
    out = {}
    for name, (x, cell, flags) in reference_systems().items():
        out[name] = (x, cell if all(flags) else padded(x, cell, flags, 5 * S_MAX))
    out["triclinic"] = (
        torch.rand(14, 3, generator=torch.Generator().manual_seed(0), dtype=F64) @ TRICLINIC,
        TRICLINIC,
    )
    out["very_dilute"] = (
        random_packing(np.random.default_rng(1), [7.0] * 3, 8),
        7 * torch.eye(3, dtype=F64),
    )
    out["one_atom"] = (torch.tensor([[0.3, 0.1, -0.2]], dtype=F64), NARROW)
    return out


@pytest.fixture(scope="module")
def cells():
    return _cells()


def _efs(fn, x, w, cell):
    """Energy, forces -dE/dx and stress (1/Omega) dE/d epsilon."""
    x = x.clone().requires_grad_()
    eps = torch.zeros(3, 3, dtype=x.dtype, requires_grad=True)
    deform = torch.eye(3, dtype=x.dtype) + (eps + eps.mT) / 2
    e = fn(x @ deform.mT, w, cell @ deform.mT)
    gx, ge = torch.autograd.grad(e, (x, eps))
    return e.detach(), -gx, ge / torch.linalg.det(cell).abs()


def _mesh(x, w, cell):
    return mesh_pair_energy(x, w, cell)


def _direct(x, w, cell):
    return pair_energy(x, w, 1.0, cell)


def _errors(a, b) -> tuple[float, float, float]:
    """Energy, force and stress errors of a against b."""
    (e, f, s), (e0, f0, s0) = a, b
    scale = f0.pow(2).mean().sqrt() if len(f0) > 1 else e0.abs()
    return (
        abs(e / e0 - 1).item(),
        ((f - f0).abs().max() / scale).item(),
        ((s - s0).abs().max() / s0.abs().max()).item(),
    )


def test_kernel_table():
    """The Hermite table equals pair_kernel_hat within 2e-15 of psi_2-hat(0) and is zero beyond
    PAIR_K_CUT."""
    _table.cache_clear()
    with torch.inference_mode():
        _table(torch.device("cpu"))
    k = torch.linspace(0, PAIR_K_CUT, 40001, dtype=F64, requires_grad=True)
    exact = pair_kernel_hat(k)
    table = _kernel(k * k)
    assert (table - exact).abs().max() < 2e-15 * exact[0]
    assert torch.autograd.grad(table.sum(), k)[0].isfinite().all()
    assert _kernel(torch.tensor([PAIR_K_CUT + 0.01, 30.0], dtype=F64) ** 2).abs().max() == 0


SLOW = (
    "bulk5",
    "bulk6",
    "slab5x3",
    "slab6x4",
    "cluster64",
    "cluster216",
    "dilute64",
    "dilute27",
    "force32",
    "very_dilute",
)
FAST = ("bulk4", "slab6x2", "triclinic", "one_atom")


@pytest.mark.parametrize("name", [*FAST, *(pytest.param(n, marks=pytest.mark.slow) for n in SLOW)])
def test_against_direct_sum(cells, name):
    """Energy 1e-9, forces 1e-8 of the RMS, stress 1e-8."""
    x, cell = cells[name]
    w = _weights(len(x))
    e, f, s = _errors(_efs(_mesh, x, w, cell), _efs(_direct, x, w, cell))
    assert e < 1e-9 and f < 1e-8 and s < 1e-8


@pytest.mark.slow
def test_cost_accuracy():
    """The force error falls with order and spacing."""
    x, cell, _ = reference_systems()["dilute27"]
    w = _weights(27)
    exact = _efs(_direct, x, w, cell)
    forces = []
    for order, spacing in ((12, 0.15), (14, 0.15), (14, 0.125)):
        got = _efs(partial(mesh_pair_energy, spacing=spacing, order=order), x, w, cell)
        forces.append(_errors(got, exact)[1])
    assert forces[0] > 1e-8 > forces[1] > 10 * forces[2]


def test_many_images():
    """A cell narrower than the stencil: the bounds of the direct-sum test."""
    x = torch.tensor([[0.1, 0.2, 0.3], [0.7, 0.5, 1.0]], dtype=F64)
    cell = 1.2 * torch.eye(3, dtype=F64)
    w = _weights(2)
    e, f, s = _errors(_efs(_mesh, x, w, cell), _efs(_direct, x, w, cell))
    assert e < 1e-9 and f < 1e-8 and s < 1e-8


def test_one_atom_supercell():
    """One atom: no force; the supercell scales the energy."""
    x = torch.tensor([[0.3, 0.1, -0.2]], dtype=F64)
    w = torch.tensor([1.3], dtype=F64)
    e, f, s = _efs(_mesh, x, w, NARROW)
    assert f.abs().max() < 1e-10 * e
    shifts = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=F64) @ NARROW
    e8, _, s8 = _efs(_mesh, x + shifts, w.repeat(8), 2 * NARROW)
    assert abs(e8 / (8 * e) - 1) < 1e-12
    assert (s8 - s).abs().max() < 1e-10 * s.abs().max()


def test_self_term():
    """The self term removes the mean self-alias energy (1e-10)."""
    cell = 1.5 * torch.eye(3, dtype=F64)
    w = torch.tensor([1.3], dtype=F64)
    places = torch.tensor(list(itertools.product(range(6), repeat=3)), dtype=F64) * 0.125 / 6
    energies = torch.stack([mesh_pair_energy(p[None], w, cell, 1.0, 0.125, 6) for p in places])
    exact = pair_energy(torch.zeros(1, 3, dtype=F64), w, 1.0, cell)
    assert (energies.max() - energies.min()) / exact > 1e-7
    assert abs(energies.mean() / exact - 1) < 1e-10


def test_weights_over_decades(cells):
    """Weights over four decades: the direct-sum bounds."""
    for name in ("bulk4", "dilute27"):
        x, cell = cells[name]
        u = torch.rand(len(x), generator=torch.Generator().manual_seed(7), dtype=F64)
        w = 10 ** (4 * u - 2)
        e, f, s = _errors(_efs(_mesh, x, w, cell), _efs(_direct, x, w, cell))
        assert e < 1e-9 and f < 1e-8 and s < 1e-8


def test_finite_differences(cells):
    """Forces and stress equal differences, 3e-8."""
    x, cell = cells["triclinic"]
    w = _weights(14)
    e, f, s = _efs(_mesh, x, w, cell)
    rms, volume, h = f.pow(2).mean().sqrt(), torch.linalg.det(cell).abs(), 1e-4
    with torch.no_grad():
        for i, a in ((0, 0), (3, 2), (7, 1)):
            step = torch.zeros(14, 3, dtype=F64)
            step[i, a] = h
            fd = (_mesh(x + step, w, cell) - _mesh(x - step, w, cell)) / (2 * h)
            assert abs(f[i, a] + fd) < 3e-8 * rms
        for a, b in ((0, 0), (0, 2), (1, 1), (2, 1)):
            eps = torch.zeros(3, 3, dtype=F64)
            eps[a, b] += h / 2
            eps[b, a] += h / 2
            plus, minus = torch.eye(3, dtype=F64) + eps, torch.eye(3, dtype=F64) - eps
            fd = _mesh(x @ plus.mT, w, cell @ plus.mT) - _mesh(x @ minus.mT, w, cell @ minus.mT)
            assert abs(s[a, b] - fd / (2 * h * volume)) < 3e-8 * s.abs().max()


def test_gradcheck():
    """gradcheck and gradgradcheck."""
    inputs = [
        torch.tensor([[0.1, 0.2, 0.3], [1.2, 0.4, 0.9], [0.5, 1.5, 1.7]], dtype=F64),
        _weights(3),
        0.8 * TRICLINIC,
        torch.tensor(1.1, dtype=F64),
    ]
    inputs = [t.clone().requires_grad_() for t in inputs]

    def energy(x, w, cell, eta):
        return mesh_pair_energy(x, w, cell, eta)

    assert torch.autograd.gradcheck(energy, inputs)
    assert torch.autograd.gradgradcheck(energy, inputs)


def _rotation(seed: int) -> torch.Tensor:
    q, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=F64)
    )
    return q * torch.linalg.det(q)


def test_invariances(cells):
    """Translation, rotation, permutation, basis and supercell invariance."""
    x, cell = cells["triclinic"]
    w = _weights(14)
    e, f, s = _efs(_mesh, x, w, cell)
    for shift in ([0.37, -1.21, 2.9], [0.075, 0.075, 0.075]):
        got = _errors(_efs(_mesh, x + torch.tensor(shift, dtype=F64), w, cell), (e, f, s))
        assert got[0] < 1e-12 and got[1] < 1e-8 and got[2] < 1e-10
    rot = _rotation(4)
    perm = torch.randperm(14, generator=torch.Generator().manual_seed(5))
    basis = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, -1.0, 1.0]], dtype=F64)
    for y, v, c, back in (
        (x @ rot.mT, w, cell @ rot.mT, lambda g: g @ rot),
        (x[perm], w[perm], cell, lambda g: g[perm.argsort()]),
        (x, w, basis @ cell, lambda g: g),
    ):
        e2, f2, _ = _efs(_mesh, y, v, c)
        assert abs(e2 / e - 1) < 1e-14
        assert (back(f2) - f).abs().max() < 1e-13 * f.abs().max()
    big = torch.cat([x, x + cell[0]])
    e2, f2, s2 = _efs(_mesh, big, w.repeat(2), cell * torch.tensor([[2.0], [1.0], [1.0]]))
    got = _errors((e2 / 2, f2[:14], s2), (e, f, s))
    assert got[0] < 1e-12 and got[1] < 1e-8 and got[2] < 1e-10


def test_mesh_change():
    """Meshes either side of a shape change agree within 3e-13."""
    x = random_packing(np.random.default_rng(2), [3.0] * 3, 20, d_min=0.7)
    w = torch.ones(20, dtype=F64)
    cell = 3 * torch.eye(3, dtype=F64)
    exact = pair_energy(x, w, 1.0, cell)
    coarse, fine = (mesh_pair_energy(x, w, cell, 1.0, h) for h in (0.1501, 0.1499))
    assert abs(coarse / fine - 1) < 3e-13
    assert abs(coarse / exact - 1) < 3e-13 and abs(fine / exact - 1) < 3e-14


@pytest.mark.parametrize("eta", [0.4, 1.7])
def test_scaling_in_eta(cells, eta: float):
    """E_2^(eta)(r, cell, w) = eta^6 E_2^(1)(eta r, eta cell, w), 1e-14."""
    x, cell = cells["triclinic"]
    w = _weights(14)
    e = mesh_pair_energy(x / eta, w, cell / eta, eta)
    assert abs(e / (eta**6 * mesh_pair_energy(x, w, cell)) - 1) < 1e-14


@pytest.mark.parametrize(
    "edge",
    [
        4,
        pytest.param(8, marks=pytest.mark.slow),
        pytest.param(16, marks=pytest.mark.slow),
        "dilute",
    ],
)
def test_float32(edge):
    """float32: energy 1e-7, forces 2e-6, stress 3e-7."""
    if edge == "dilute":
        x, cell, _ = reference_systems()["dilute27"]
    else:
        x = random_packing(np.random.default_rng(edge), [edge] * 3, edge**3)
        cell = edge * torch.eye(3, dtype=F64)
    x, cell = x.float(), cell.float()
    w = _weights(len(x)).float()
    single = _efs(_mesh, x, w, cell)
    assert all(t.dtype == torch.float32 for t in single)
    double = _efs(_mesh, x.double(), w.double(), cell.double())
    e, f, s = _errors(tuple(t.double() for t in single), double)
    assert e < 1e-7 and f < 2e-6 and s < 3e-7


def test_spread_chunks_summed_as_they_come(monkeypatch: pytest.MonkeyPatch):
    """Chunked spreading holds at most two chunk meshes."""
    shape, order = (6, 7, 5), 8
    g = torch.Generator().manual_seed(13)
    u, w = 30 * torch.rand(20, 3, generator=g, dtype=F64), _weights(20)
    one = spreading.spread(u, w, shape, order)
    live, peak = set(), [0]

    def counted(*args):
        q = apply(*args)
        live.add(id(q))
        weakref.finalize(q, live.discard, id(q))
        peak[0] = max(peak[0], len(live))
        return q

    apply = spreading._Spread.apply
    monkeypatch.setattr(spreading._Spread, "apply", counted)
    monkeypatch.setitem(memory.BUDGET, "cpu", 2 * 4 * order**3)
    assert torch.allclose(spreading.spread(u, w, shape, order), one, rtol=1e-14, atol=1e-15)
    assert peak[0] == 2
