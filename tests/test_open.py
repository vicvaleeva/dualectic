"""Tests of dualectic.longrange.freespace and Calculator(free_space=True), the default: the pair
term with the non-periodic directions in free space against direct sums and lattice sums of the
model's dimer energy, derivatives, and the padded path. Angstrom and eV unless in units eta = 1."""

import math

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress

from dualectic import calculator
from dualectic.calculator import Calculator
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coupling import coupling
from dualectic.longrange.freespace import free_pair_energy
from dualectic.model import Dualectic as Model
from tests.systems import random_packing

F64 = torch.float64
UNIT = 2.5  # 1/eta in Angstrom
L2, L4 = RadialBasis(l_max=2), RadialBasis(l_max=4)
# Angstrom between the parts: bound on the relative error of the interaction, set by the mesh's
# absolute error (1e-11 of a chain's own energy at the default spacing)
DISTANCES = {20.0: 1e-5, 40.0: 1e-5, 80.0: 3e-5, 120.0: 5e-4}


def _pair_model() -> Model:
    """The pair term alone (n_max 2)."""
    return Model(L2, n_max=2, rank=None)


def _scale(model: Model) -> float:
    """Model energy of a dimer over ||T_eta||_F^2 at its separation: E_2 terms to eV."""
    dimer = Atoms("C2", positions=[[0, 0, 0], [7.0, 0, 0]])
    dimer.calc = Calculator(model, alpha=10.0, direct=True)
    t = coupling(torch.tensor([7.0, 0, 0], dtype=F64), 1 / UNIT)
    return dimer.get_potential_energy() / float((t * t).sum())


def _psi(u: torch.Tensor) -> torch.Tensor:
    """||T_eta(u)||_F^2 at vectors u [..., 3] in Angstrom."""
    t = coupling(u, 1 / UNIT)
    return (t * t).sum((-2, -1))


def _interaction(calc: Calculator, two: Atoms, parts: list[Atoms]) -> float:
    """E(two) - sum of E(parts)."""
    e = []
    for atoms in [two, *parts]:
        atoms.calc = calc
        e.append(atoms.get_potential_energy())
    return e[0] - sum(e[1:])


def test_finite_against_direct_sums():
    """Two clusters of 10 atoms 2, 50 and 150 Angstrom apart: energy, forces and interaction of
    the free-space mesh against the model's direct sums; total within 1e-11, interaction within
    1e-5 up to 50 Angstrom and 2e-3 at 150 (the absolute mesh error, 1e-13 of the total)."""
    rng = np.random.default_rng(4)
    a, b = (random_packing(rng, [2.2] * 3, 10, periodic=(False,) * 3).numpy() for _ in range(2))
    model = _pair_model()
    free, direct = (
        Calculator(model, alpha=10.0, free_space=True),
        Calculator(model, alpha=10.0, direct=True),
    )
    for gap, tol in ((2.0, 1e-5), (50.0, 1e-5), (150.0, 2e-3)):
        shift = np.array([gap / UNIT + 2.2, 0.3, -0.2])
        parts = [Atoms("C10", positions=a * UNIT), Atoms("C10", positions=(b + shift) * UNIT)]
        two = parts[0] + parts[1]
        two.calc = free
        e, f = two.get_potential_energy(), two.get_forces()
        two.calc = direct
        assert e == pytest.approx(two.get_potential_energy(), rel=1e-11)
        assert np.abs(f - two.get_forces()).max() < 1e-9 * np.abs(f).max()
        ratio = _interaction(free, two, parts) / _interaction(direct, two, parts)
        assert ratio == pytest.approx(1.0, abs=tol)


def test_wire_against_lattice_sum():
    """Two one-atom chains of period 2.5 Angstrom, 20 to 120 Angstrom apart: interaction per period
    against the sum of the dimer energy over 16001 periods, within DISTANCES (default path: 1 %
    at 40 Angstrom, sign change by 80)."""
    model = _pair_model()
    scale, calc = _scale(model), Calculator(model, alpha=10.0, free_space=True)
    cell = [[0, 0, 0], [0, 0, 0], [0, 0, 2.5]]
    one = Atoms("C", cell=cell, pbc=[False, False, True])
    k = torch.arange(-8000, 8001, dtype=F64)
    for r, tol in DISTANCES.items():
        two = Atoms("C2", positions=[[0, 0, 0], [r, 0, 0]], cell=cell, pbc=[False, False, True])
        u = torch.stack([torch.full_like(k, r), 0 * k, 2.5 * k], -1)
        exact = scale * float(_psi(u).sum())
        assert _interaction(calc, two, [one, one.copy()]) / exact == pytest.approx(1, abs=tol)


def test_slab_against_lattice_sum():
    """Two square one-atom planes of period 2.5 Angstrom, 20 and 120 Angstrom apart: interaction
    per cell against the plane lattice sum of the dimer energy within 600 Angstrom plus the
    continuum beyond, within DISTANCES."""
    model = _pair_model()
    scale, calc = _scale(model), Calculator(model, alpha=10.0, free_space=True)
    cell, pbc = [[2.5, 0, 0], [0, 2.5, 0], [0, 0, 0]], [True, True, False]
    one = Atoms("C", cell=cell, pbc=pbc)
    m = torch.arange(-241, 242, dtype=F64) * 2.5
    grid = torch.stack(torch.meshgrid(m, m, indexing="ij"), -1).reshape(-1, 2)
    grid = grid[(grid * grid).sum(-1) <= 600.0**2]
    radius2 = len(grid) * 2.5**2 / math.pi  # of the disc of the kept points' area
    for r in (20.0, 120.0):
        tol = DISTANCES[r]
        two = Atoms("C2", positions=[[0, 0, 0], [0.7, 1.1, r]], cell=cell, pbc=pbc)
        u = torch.cat(
            [grid + torch.tensor([0.7, 1.1], dtype=F64), torch.full_like(grid[:, :1], r)], 1
        )
        tail = 2 * math.pi / 2.5**2 * 6 / (4 * (radius2 + r * r) ** 2)
        exact = scale * (float(_psi(u).sum()) + tail)
        assert _interaction(calc, two, [one, one.copy()]) / exact == pytest.approx(1, abs=tol)


@pytest.mark.parametrize(
    ("flags", "box"),
    [
        ((True, True, False), [3.1, 2.9, 2.0]),
        ((False, False, True), [2.0, 2.4, 3.3]),
        ((False,) * 3, [2.5] * 3),
    ],
)
def test_derivatives(monkeypatch: pytest.MonkeyPatch, flags, box):
    """Forces and stress (all six components where a direction is periodic: the virial along the
    open ones) of the model with orders 2 to 4 against central differences, float64, slab, wire
    and finite system; bound 1e-6."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    x = random_packing(np.random.default_rng(6), box, 12, periodic=flags).numpy()
    atoms = Atoms("C12", positions=x * UNIT, cell=np.diag(box) * UNIT, pbc=flags)
    atoms.calc = Calculator(Model(L4, rank=None), alpha=10.0, free_space=True)
    forces = atoms.get_forces()
    fd = calculate_numerical_forces(atoms, 1e-4, iatoms=[0, 5])
    assert np.abs(fd - forces[[0, 5]]).max() < 1e-6 * np.abs(forces).max()
    if any(flags):
        stress = atoms.get_stress()
        s = calculate_numerical_stress(atoms, 1e-5, voigt=False)
        voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        assert np.abs(voigt - stress).max() < 1e-6 * np.abs(stress).max()


@pytest.mark.parametrize(
    ("flags", "cell"),
    [
        pytest.param((False,) * 3, torch.eye(3, dtype=F64) * 2, marks=pytest.mark.slow),
        ((False, False, True), torch.tensor([[1.0, 0, 0], [0, 1, 0], [0.2, 0.1, 1.3]], dtype=F64)),
        ((True, True, False), torch.tensor([[1.6, 0, 0.2], [0.4, 1.5, 0], [0, 0, 1.0]], dtype=F64)),
    ],
)
def test_second_derivatives(flags, cell):
    """free_pair_energy is twice differentiable in positions, weights, cell and eta (gradcheck
    and gradgradcheck, units eta = 1)."""
    g = torch.Generator().manual_seed(2)
    x = (1.5 * torch.rand(4, 3, generator=g, dtype=F64)).requires_grad_()
    w = (0.5 + torch.rand(4, generator=g, dtype=F64)).requires_grad_()
    eta = torch.tensor(0.9, dtype=F64, requires_grad=True)
    inputs = (x, w, cell.clone().requires_grad_(), eta)

    def fn(x, w, c, eta):
        return free_pair_energy(x, w, c, flags, eta)

    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-7, rtol=1e-5)
    assert torch.autograd.gradgradcheck(fn, inputs, eps=1e-6, atol=1e-6, rtol=1e-4)


def test_forward_create_graph():
    """Dualectic.forward(create_graph=True, periodic=...) keeps the graph: d sum(F^2) / d eta
    against central differences, pair term alone."""
    model = _pair_model()
    x = random_packing(np.random.default_rng(8), [3.0, 3.0, 2.0], 10, periodic=(True, True, False))
    x = x * UNIT
    cell = torch.diag(torch.tensor([3.0, 3.0, 30.0], dtype=F64)) * UNIT
    alpha = torch.full((10,), 1.5, dtype=F64)
    flags = (True, True, False)

    def loss() -> torch.Tensor:
        _, f, _ = model.forward(x, cell, alpha=alpha, create_graph=True, periodic=flags)
        return (f * f).sum()

    (grad,) = torch.autograd.grad(loss(), model.eta)
    h, eta = 1e-5, float(model.eta.detach())
    with torch.no_grad():
        model.eta.fill_(eta + h)
    up = float(loss().detach())
    with torch.no_grad():
        model.eta.fill_(eta - h)
    down = float(loss().detach())
    with torch.no_grad():
        model.eta.fill_(eta)
    assert float(grad) == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_default_and_periodic_ignored():
    """free_space is the default and changes nothing for three periodic directions; the padded
    path (free_space=False) still carries the image error that it removes (wire of two chains
    60 Angstrom apart)."""
    model = _pair_model()
    x = random_packing(np.random.default_rng(9), [3.0] * 3, 20).numpy() * UNIT
    bulk = Atoms("C20", positions=x, cell=np.eye(3) * 3 * UNIT, pbc=True)
    e = []
    assert Calculator(model, alpha=10.0).free_space
    for free in (False, True):
        bulk.calc = Calculator(model, alpha=10.0, free_space=free)
        e.append((bulk.get_potential_energy(), bulk.get_forces(), bulk.get_stress()))
    assert all(np.array_equal(a, b) for a, b in zip(*e, strict=True))
    cell = [[0, 0, 0], [0, 0, 0], [0, 0, 2.5]]
    two = Atoms("C2", positions=[[0, 0, 0], [60.0, 0, 0]], cell=cell, pbc=[False, False, True])
    one = Atoms("C", cell=cell, pbc=[False, False, True])
    with pytest.warns(UserWarning, match="images across the vacuum"):
        padded = _interaction(
            Calculator(model, alpha=10.0, free_space=False), two, [one, one.copy()]
        )
    free = _interaction(Calculator(model, alpha=10.0), two, [one, one.copy()])
    assert padded / free == pytest.approx(0.965, abs=2e-3)


def test_free_pair_energy_translation_and_float32():
    """Energy invariant under a translation by 1e3 / eta, and float32 positions give a float32
    result equal to the float64 one within 1e-6 (units eta = 1)."""
    g = torch.Generator().manual_seed(4)
    x, w = (
        4 * torch.rand(12, 3, generator=g, dtype=F64),
        0.5 + torch.rand(12, generator=g, dtype=F64),
    )
    cell, flags = torch.diag(torch.tensor([1.7, 1.0, 1.0], dtype=F64)), (True, False, False)
    e = free_pair_energy(x, w, cell, flags)
    assert float(free_pair_energy(x + 1e3, w, cell, flags)) == pytest.approx(float(e), rel=1e-10)
    e32 = free_pair_energy(x.float(), w.float(), cell.float(), flags)
    assert e32.dtype == torch.float32 and float(e32) == pytest.approx(float(e), rel=1e-6)


@pytest.mark.parametrize(
    ("flags", "cell"),
    [
        ((False, False, True), [[0, 0, 0], [0, 0, 0], [0.3, 0.2, 1.5]]),
        ((True, False, True), [[1.5, 0, 0.1], [0, 0, 0], [0.2, 0.3, 1.3]]),
        ((False,) * 3, [[0.0] * 3] * 3),
    ],
)
def test_zero_open_rows_gradients(flags, cell):
    """Open rows of zero length: finite cell gradients, zero on the open rows and equal on the
    periodic rows to those with open rows of length 10 (units eta = 1)."""
    g = torch.Generator().manual_seed(3)
    x, w = 2 * torch.rand(5, 3, generator=g, dtype=F64), 0.5 + torch.rand(5, generator=g, dtype=F64)
    zero = torch.tensor(cell, dtype=F64)
    full = zero.clone()
    opened = [a for a in range(3) if not flags[a]]
    full[opened] = 10 * torch.linalg.qr(torch.rand(3, 3, generator=g, dtype=F64))[0][opened]
    grads = []
    for c in (zero, full):
        c = c.clone().requires_grad_()
        e = free_pair_energy(x.requires_grad_(), w, c, flags)
        grads.append(torch.autograd.grad(e, c, allow_unused=True, materialize_grads=True)[0])
    assert grads[0].isfinite().all() and (grads[0][opened] == 0).all()
    assert torch.allclose(grads[0], grads[1], rtol=1e-8, atol=1e-10)
