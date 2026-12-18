"""Tests of dualectic.longrange.rings against quadratures, real-space twins and the exact rings
of dualectic.reference; the scaling law in eta; pseudo-MBD; order 5."""

import itertools
import math

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import erf, erfc

from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import compute, load, project
from dualectic.decomposition.compress import load as load_factors
from dualectic.decomposition.coupling import coupling
from dualectic.decomposition.patterns import classes, shift, weights
from dualectic.longrange import rings
from dualectic.longrange.contract import pair_channels
from dualectic.longrange.fields import cluster_base, reciprocal_base
from dualectic.longrange.rings import (
    PAIR_K_CUT,
    kappa,
    long_range_energy,
    pair_energy,
    pair_kernel_hat,
    ring_energy,
)
from dualectic.reference import (
    bloch_matrix,
    coupling_matrices,
    dipole_matrix,
    energy,
    kgrid,
    ring_sums,
)
from tests.systems import reference_systems

F64 = torch.float64
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)
L4, L8 = RadialBasis(l_max=4), RadialBasis(l_max=8)


@pytest.fixture(scope="module")
def systems():
    return reference_systems()


@pytest.fixture(scope="module")
def bulk4_sums(systems):
    """ring_sums E_2..E_4 of bulk4 on the shifted grids 4^3, 6^3, 8^3."""
    positions, cell, _ = systems["bulk4"]
    w = torch.ones(64, dtype=F64)
    return {
        n: ring_sums(*coupling_matrices(positions, 1.0, cell, (n,) * 3), w, 4)[0] for n in (4, 6, 8)
    }


def _cluster(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in a cube, density 1, minimum distance 0.8, weights in [0.5, 1.5]."""
    g = torch.Generator().manual_seed(seed)
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) * n ** (1 / 3)
        if all((p - q).norm() >= 0.8 for q in points):
            points.append(p)
    return torch.stack(points), 0.5 + torch.rand(n, generator=g, dtype=F64)


def _triclinic(n: int = 14, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in TRICLINIC, density 0.8, minimum distance 0.8, weights in [0.5, 1.5]."""
    g = torch.Generator().manual_seed(seed)
    shifts = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=F64) @ TRICLINIC
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) @ TRICLINIC
        if all((p - q + shifts).norm(dim=-1).min() >= 0.8 for q in points):
            points.append(p)
    return torch.stack(points), 0.5 + torch.rand(n, generator=g, dtype=F64)


def _exact(order: int, positions: torch.Tensor, w: torch.Tensor, eta: float = 1.0):
    """Tr[(W T)^n] of a finite system by a dense matrix power."""
    s = w.sqrt().repeat_interleave(3)
    m = s[:, None] * dipole_matrix(positions, eta) * s[None, :]
    return torch.trace(torch.linalg.matrix_power(m, order))


def _decomposed(order, positions, w, basis, cell=None, eta=1.0, assigned=True):
    """Decomposed E_n (shipped table or unassigned kernel)."""
    if cell is None:
        base = cluster_base(positions, w, basis, eta)
    else:
        base = reciprocal_base(positions, w, cell, basis, eta)
    c = load(order, basis) if assigned else compute(order, basis, assigned=False)
    return ring_energy(base, w, channels(order, basis.l_max), c, eta)


def _richardson(sums: list[torch.Tensor], grids: tuple[int, int], power: float) -> torch.Tensor:
    """The limit of a + b n^-power from the values at the two grids."""
    (a, b), (n, m) = sums, grids
    return b + (b - a) / ((m / n) ** power - 1)


# ---------------------------------------------------------------------------------------------
# frequencies and the pair kernel


def test_kappa():
    """kappa_n = int_0^inf (1 + x^2)^-n dx against closed forms."""
    assert kappa(2) == pytest.approx(math.pi / 4, rel=1e-15)
    assert kappa(3) == pytest.approx(3 * math.pi / 16, rel=1e-15)
    assert kappa(4) == pytest.approx(5 * math.pi / 32, rel=1e-15)
    for n in range(2, 12):
        value = quad(lambda x, n=n: (1 + x * x) ** -n, 0, np.inf, epsabs=0, epsrel=1e-13)[0]
        assert kappa(n) == pytest.approx(value, rel=1e-12)


def _damping_mp(x):
    return mp.erf(x) - 2 * x / mp.sqrt(mp.pi) * (1 + mp.mpf(2) / 3 * x * x) * mp.exp(-x * x)


def test_pair_kernel_hat_against_radial_transform():
    """psi_2-hat(k) = 4 pi int 6 D(u)^2 / u^6 j_0(k u) u^2 du by mpmath; psi_2-hat(0) = (3/2)
    tau^2. Within 1e-15 of psi_2-hat(0), 1e-13 relative for k <= 7."""
    ks = (0.3, 1.0, 2.0, 3.7, 7.0, 12.0)
    got = pair_kernel_hat(torch.tensor((0.0, *ks), dtype=F64))
    zero = 16 / 3 * math.sqrt(math.pi / 2)
    assert got[0].item() == pytest.approx(zero, rel=1e-15)
    for k, g in zip(ks, got[1:].tolist(), strict=True):
        with mp.workdps(20):
            k = mp.mpf(k)
            head = mp.quad(
                lambda u, k=k: 24 * mp.pi * _damping_mp(u) ** 2 / u**4 * mp.sin(k * u) / (k * u),
                mp.linspace(0, 12, 25),
            )
            tail = mp.quadosc(
                lambda u, k=k: 24 * mp.pi * mp.sin(k * u) / (k * u**5), [12, mp.inf], omega=k
            )
            expected = float(head + tail)
        assert abs(g - expected) < 1e-15 * zero
        assert k > 7 or abs(g - expected) < 1e-13 * abs(expected)
    k = torch.linspace(0.0, 6.0, 7, dtype=F64)
    for eta in (0.4, 2.5):
        assert torch.allclose(
            pair_kernel_hat(k, eta), eta**3 * pair_kernel_hat(k / eta), rtol=1e-14, atol=0
        )


def _psi2(u: np.ndarray) -> np.ndarray:
    """6 D(u)^2 / u^6 in closed form, u >= 0.5."""
    d = erf(u) - 2 * u / math.sqrt(math.pi) * (1 + 2 * u * u / 3) * np.exp(-u * u)
    return 6 * d * d / u**6


def _twin(positions, w, cell, radius: float = 24.0, width: float = 4.0) -> float:
    """Real-space pair term: sum_ij w_i w_j sum_L psi_2(d) erfc((d - radius) / width) / 2, plus
    the smooth tail (W^2 / Omega) int psi_2 (1 - window)."""
    pos, w, cell = positions.numpy(), w.numpy(), cell.numpy()
    far = radius + 6 * width
    reach = [math.ceil(far * float(h)) + 1 for h in np.linalg.norm(np.linalg.inv(cell), axis=0)]
    shifts = np.array(list(itertools.product(*(range(-m, m + 1) for m in reach)))) @ cell
    total = 0.0
    for j in range(len(pos)):
        d = np.linalg.norm(pos[:, None] - pos[j] + shifts[None], axis=-1)
        keep = (d > 0) & (d < far)
        wk = np.broadcast_to(w[:, None], d.shape)[keep]
        total += w[j] * (wk * _psi2(d[keep]) * erfc((d[keep] - radius) / width) / 2).sum()
    tail = quad(
        lambda r: (1 + erf((r - radius) / width)) / 2 * _psi2(r) * 4 * math.pi * r * r,
        0.5,
        far,
        points=[radius],
        epsabs=0,
        epsrel=1e-13,
        limit=200,
    )[0]
    return total + w.sum() ** 2 / abs(np.linalg.det(cell)) * (tail + 8 * math.pi / far**3)


def test_pair_energy_of_a_cluster():
    """Direct pair sum against psi_2 in closed form and Tr[(W T)^2] (rel 1e-13)."""
    positions, w = _cluster(30, 1)
    e = pair_energy(positions, w)
    d = np.linalg.norm(positions.numpy()[:, None] - positions.numpy()[None], axis=-1)
    off = ~np.eye(30, dtype=bool)
    expected = (np.outer(w.numpy(), w.numpy())[off] * _psi2(d[off])).sum()
    assert e.item() == pytest.approx(expected, rel=1e-13)
    assert e.item() == pytest.approx(_exact(2, positions, w).item(), rel=1e-13)


def test_pair_energy_of_cells_against_real_space_twin():
    """Reciprocal pair sum of the triclinic cell equals its real-space twin within 1e-10; the
    error falls with the cut."""
    positions, w = _triclinic()
    twin = _twin(positions, w, TRICLINIC)
    e = pair_energy(positions, w, 1.0, TRICLINIC).item()
    assert abs(e / twin - 1) < 1e-10
    errors = [
        abs(pair_energy(positions, w, 1.0, TRICLINIC, k).item() / e - 1) for k in (12, 14, 16)
    ]
    assert errors[0] > 1e-8 and errors[0] > 50 * errors[1] > 2500 * errors[2]
    assert abs(pair_energy(positions, w, 1.0, TRICLINIC, PAIR_K_CUT + 4).item() / e - 1) < 1e-15


def test_pair_energy_chunks_and_gradients(monkeypatch):
    """Chunked wave vectors give the same pair term; gradcheck and gradgradcheck."""
    positions, w = _triclinic(6, 1)
    e = pair_energy(positions, w, 1.0, TRICLINIC)
    monkeypatch.setattr(rings, "_CHUNK", 500)
    assert abs(pair_energy(positions, w, 1.0, TRICLINIC) / e - 1) < 1e-14
    inputs = [positions, w, TRICLINIC.clone(), torch.tensor(1.1, dtype=F64)]
    inputs = [x.clone().requires_grad_() for x in inputs]
    assert torch.autograd.gradcheck(lambda x, u, c, h: pair_energy(x, u, h, c, 8.0), inputs)
    assert torch.autograd.gradgradcheck(
        lambda x: pair_energy(x, w, 1.0, TRICLINIC, 8.0), inputs[:1]
    )
    assert torch.autograd.gradcheck(lambda x, u, h: pair_energy(x, u, h), inputs[:2] + inputs[3:])
    assert torch.autograd.gradgradcheck(lambda x: pair_energy(x, w), inputs[:1])


def test_pair_energy_against_k_converged_reference(systems, bulk4_sums):
    """k-average of Tr[(W T(kappa))^2] converges to the pair term (2e-7 on 8^3)."""
    positions, cell, _ = systems["bulk4"]
    e = pair_energy(positions, torch.ones(64, dtype=F64), 1.0, cell)
    errors = [abs(bulk4_sums[n][0] / e - 1).item() for n in (4, 6, 8)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 2e-7


# ---------------------------------------------------------------------------------------------
# pivot assignment with exact kernels


@pytest.mark.parametrize("order", [3, 4, 5])
def test_cyclic_shifts_and_kept_patterns(order: int):
    """Lemma lem:cyclic_shift: all shifts of a pattern give the same energy; the kept patterns
    (Definition def:kept) reproduce Tr[(W T)^n] within 1e-11."""
    positions, w = _cluster(30, order)
    n = positions.shape[0]
    blocks = {
        near: coupling(positions[:, None] - positions[None, :], 1.0, "near" if near else "far")
        for near in (True, False)
    }
    s = w.repeat_interleave(3)
    m = {near: s[:, None] * b.transpose(1, 2).reshape(3 * n, 3 * n) for near, b in blocks.items()}

    def per_pivot(xi):
        prod = m[xi[0]]
        for x in xi[1:]:
            prod = prod @ m[x]
        return torch.diagonal(prod).view(n, 3).sum(-1)

    full = _exact(order, positions, w)
    assigned = 0
    for cls in classes(order):
        sites = [per_pivot(xi) for xi in cls]
        totals = [x.sum() for x in sites]
        for xi, x in zip(cls, sites, strict=True):
            assert abs(totals[cls.index(shift(xi))] - x.sum()) < 1e-12 * abs(full)
        # a pattern and its reversal give the same energy per pivot; other shifts do not
        for xi, x in zip(cls, sites, strict=True):
            if xi in (cls[0], cls[0][::-1]):
                assert (x - sites[0]).abs().max() < 1e-12 * sites[0].abs().max()
            else:
                assert (x - sites[0]).abs().max() > 1e-3 * sites[0].abs().max()
        lam = weights(order)
        assigned = assigned + sum(
            float(lam.get(xi, 0)) * t for xi, t in zip(cls, totals, strict=True)
        )
    assert abs(assigned / full - 1) < 1e-11


# ---------------------------------------------------------------------------------------------
# decomposed rings of clusters


def test_rotation_and_reflection_of_a_cluster():
    """An orthogonal map changes E_3, E_4 by less than 1e-12 relative."""
    positions, w = _cluster(30, 5)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(5), dtype=F64))
    q = q * torch.sign(torch.linalg.det(q)) * torch.tensor([1.0, 1.0, -1.0], dtype=F64)
    assert torch.linalg.det(q) < 0
    for order in (3, 4):
        e = _decomposed(order, positions, w, L8)
        turned = _decomposed(order, positions @ q.mT, w, L8)
        assert abs(turned / e - 1) < 1e-12


def _errors(order, positions, basis, assigned=True):
    """Per cent errors of E_n and its RMS force against the exact ring."""
    w = torch.ones(positions.shape[0], dtype=F64)
    x = positions.clone().requires_grad_()
    exact = _exact(order, x, w)
    (fx,) = torch.autograd.grad(exact, x)
    x = positions.clone().requires_grad_()
    e = _decomposed(order, x, w, basis, assigned=assigned)
    (f,) = torch.autograd.grad(e, x)
    rms = (f - fx).pow(2).mean().sqrt() / fx.pow(2).mean().sqrt()
    return 100 * (e / exact - 1).item(), 100 * rms.item()


def test_regression_cluster64(systems):
    """Regression: per cent errors of orders 3 and 4 on cluster64, with and without pivot
    assignment."""
    positions = systems["cluster64"][0]
    e, f = _errors(4, positions, L4)
    assert (round(e, 3), round(f, 2)) == (-0.486, 1.83)
    e, f = _errors(4, positions, L8)
    assert (round(e, 3), round(f, 3)) == (0.037, 0.122)
    assert round(_errors(4, positions, L4, assigned=False)[0], 1) == -1.1
    for basis, energy_error, force_error in ((L4, -0.0999, 0.876), (L8, 0.0113, 0.173)):
        e, f = _errors(3, positions, basis)
        assert abs(e - energy_error) < 1e-4 and abs(f - force_error) < 1e-3
    e, f = _errors(3, positions, L4, assigned=False)
    assert abs(e - 0.788) < 1e-3 and abs(f - 4.48) < 1e-2


@pytest.mark.slow
def test_regression_cluster216(systems):
    """Regression: per cent errors of orders 3 and 4 on cluster216."""
    positions = systems["cluster216"][0]
    w = torch.ones(216, dtype=F64)
    exact = {n: _exact(n, positions, w) for n in (3, 4)}

    def error(order, basis, assigned=True):
        return 100 * (_decomposed(order, positions, w, basis, assigned=assigned) / exact[order] - 1)

    assert round(error(4, L4).item(), 3) == -0.422
    assert round(error(4, L8).item(), 3) == 0.013
    assert round(error(4, L4, assigned=False).item(), 1) == -1.1
    assert abs(error(3, L4).item() + 0.0374) < 1e-4
    assert abs(error(3, L8).item() - 0.0060) < 1e-4


# ---------------------------------------------------------------------------------------------
# periodic cells


def test_bulk4_against_k_converged_reference(systems, bulk4_sums):
    """E_3, E_4 of bulk4 against ring_sums extrapolated in n^-5: the regression errors within
    2e-4 per cent."""
    positions, cell, _ = systems["bulk4"]
    w = torch.ones(64, dtype=F64)
    sums = [bulk4_sums[6], bulk4_sums[8]]
    change = (sums[1] / sums[0] - 1).abs()
    exact = _richardson(sums, (6, 8), 5)
    measured = {(3, 4): 0.0126, (3, 8): 0.0327, (4, 4): -0.0761, (4, 8): 0.0823}
    for (order, l_max), expected in measured.items():
        basis = RadialBasis(l_max=l_max)
        error = 100 * (_decomposed(order, positions, w, basis, cell) / exact[order - 2] - 1).item()
        assert abs(error - expected) < 2e-4
        assert change[order - 2] < 1e-5 and 100 * change[order - 2] < 0.02 * abs(error)


@pytest.mark.slow
def test_triclinic_cell_against_k_converged_reference():
    """E_3, E_4 of a triclinic cell against ring_sums extrapolated in n^-3: the regression errors
    within 1e-3 per cent."""
    positions, w = _triclinic()
    sums = [
        ring_sums(*coupling_matrices(positions, 1.0, TRICLINIC, (n,) * 3), w, 4)[0]
        for n in (12, 14)
    ]
    exact = _richardson(sums, (12, 14), 3)
    assert abs(exact[0] / pair_energy(positions, w, 1.0, TRICLINIC) - 1) < 2e-7
    measured = {(3, 4): -0.0865, (3, 8): 0.0104, (4, 4): -0.2752, (4, 8): 0.0953}
    for (order, l_max), expected in measured.items():
        basis = RadialBasis(l_max=l_max)
        e = _decomposed(order, positions, w, basis, TRICLINIC)
        assert abs(100 * (e / exact[order - 2] - 1).item() - expected) < 1e-3


def test_supercell(systems):
    """A 2 x 1 x 1 supercell gives the same E_n per atom (1e-12)."""
    positions, cell, _ = systems["bulk4"]
    w = 0.5 + torch.rand(64, generator=torch.Generator().manual_seed(8), dtype=F64)
    big = torch.cat([positions, positions + cell[0]])
    big_cell = cell * torch.tensor([[2.0], [1.0], [1.0]], dtype=F64)
    ww = w.repeat(2)
    pairs = pair_energy(positions, w, 1.0, cell), pair_energy(big, ww, 1.0, big_cell)
    assert abs(pairs[1] / (2 * pairs[0]) - 1) < 1e-13
    for order in (3, 4):
        one = _decomposed(order, positions, w, L4, cell)
        two = _decomposed(order, big, ww, L4, big_cell)
        assert abs(two / (2 * one) - 1) < 1e-12


def test_one_atom_cell_coincident_indices():
    """One atom per cell: order 4 needs the self term w_j phi(0) of the base; E_3, E_4 within 0.1
    % and 0.3 % of ring_sums."""
    eta, cell = 1.3, torch.diag(torch.tensor([1.6, 1.7, 1.8], dtype=F64)) / 1.3
    positions, w = torch.tensor([[0.3, 0.3, 0.3]], dtype=F64), torch.tensor([1.3], dtype=F64)
    sums = [
        ring_sums(*coupling_matrices(positions, eta, cell, (n,) * 3), w, 4)[0] for n in (12, 16)
    ]
    exact = _richardson(sums, (12, 16), 3)
    assert abs(pair_energy(positions, w, eta, cell) / exact[0] - 1) < 3e-5
    errors = [
        (_decomposed(n, positions, w, L8, cell, eta) / exact[n - 2] - 1).item() for n in (3, 4)
    ]
    assert abs(errors[0]) < 1e-3 and abs(errors[1]) < 3e-3


def _strained(energy_of, positions, cell, strain):
    """energy_of after the symmetric strain (strain + strain^T) / 2."""
    deform = torch.eye(3, dtype=F64) + (strain + strain.mT) / 2
    return energy_of(positions @ deform.mT, cell @ deform.mT)


def test_forces_and_stress_of_a_cell():
    """Forces and stress equal central differences (1e-6) and approach the exact rings: energy
    1e-3, forces 2 %, stress 2e-3."""
    positions, w = _triclinic(6, 2)
    alpha, omega0, eta = 0.15 * w, 0.43, 1.2
    rings_ = [(channels(n, 4), load(n, L4)) for n in (3, 4)]
    kappas, kw = kgrid((6, 6, 6))
    s = alpha.sqrt().repeat_interleave(3)
    pref = [-omega0 * kappa(n) / (2 * math.pi * n) for n in (2, 3, 4)]

    def model(x, cell):
        base = reciprocal_base(x, alpha, cell, L4, eta)
        return long_range_energy(x, alpha, omega0, eta, base, rings_, cell)

    def exact(x, cell):
        total = 0
        for k, wk in zip(kappas, kw, strict=True):
            m = s[:, None] * bloch_matrix(x, cell, k, eta) * s[None, :]
            m2 = m @ m
            traces = (m2.diagonal().sum(), (m2 @ m).diagonal().sum(), (m2 * m2.mT).sum())
            total = total + wk * sum(p * t.real for p, t in zip(pref, traces, strict=True))
        return total

    out = {}
    for name, f in (("model", model), ("exact", exact)):
        x = positions.clone().requires_grad_()
        strain = torch.zeros(3, 3, dtype=F64, requires_grad=True)
        e = _strained(f, x, TRICLINIC, strain)
        out[name] = (e.detach(), *torch.autograd.grad(e, (x, strain)))
    e, gx, gs = out["model"]
    h, zero = 1e-4, torch.zeros(3, 3, dtype=F64)
    with torch.no_grad():
        for i, a in ((0, 0), (3, 2)):
            step = torch.zeros(6, 3, dtype=F64)
            step[i, a] = h
            fd = _strained(model, positions + step, TRICLINIC, zero)
            fd = (fd - _strained(model, positions - step, TRICLINIC, zero)) / (2 * h)
            assert abs(gx[i, a] / fd - 1) < 1e-6
        for a, b in ((0, 0), (0, 2), (1, 1)):
            step = torch.zeros(3, 3, dtype=F64)
            step[a, b] = h
            fd = _strained(model, positions, TRICLINIC, step)
            fd = (fd - _strained(model, positions, TRICLINIC, -step)) / (2 * h)
            assert abs(gs[a, b] / fd - 1) < 1e-6
    ex, fx, sx = out["exact"]
    assert abs(e / ex - 1) < 1e-3
    assert (gx - fx).pow(2).mean().sqrt() < 0.02 * fx.pow(2).mean().sqrt()
    assert (gs - sx).abs().max() < 2e-3 * sx.abs().max()


# ---------------------------------------------------------------------------------------------
# the scaling law and the equal-frequency energy


def test_scaling_in_eta():
    """E_n^(eta)(r, cell, w) = eta^(3n) E_n^(1)(eta r, eta cell, w) and E_LR^(eta)(r, alpha) =
    E_LR^(1)(eta r, eta^3 alpha), rel 1e-12, eta 2.5."""
    eta = 2.5
    positions, w = _cluster(16, 9)
    for order in (2, 3, 4):
        ratio = _exact(order, positions / eta, w, eta) / _exact(order, positions, w)
        assert ratio.item() == pytest.approx(eta ** (3 * order), rel=1e-12)
    lr = _model(positions / eta, w, 0.43, eta, L4), _model(positions, eta**3 * w, 0.43, 1.0, L4)
    assert lr[0].item() == pytest.approx(lr[1].item(), rel=1e-12)
    tri, w_tri = _triclinic()
    for x, ww, cell in ((positions, w, None), (tri, w_tri, TRICLINIC)):
        scaled = None if cell is None else cell / eta
        ratio = pair_energy(x / eta, ww, eta, scaled) / pair_energy(x, ww, 1.0, cell)
        assert ratio.item() == pytest.approx(eta**6, rel=1e-12)
        for order in (3, 4):
            ratio = _decomposed(order, x / eta, ww, L4, scaled, eta)
            ratio = ratio / _decomposed(order, x, ww, L4, cell)
            assert ratio.item() == pytest.approx(eta ** (3 * order), rel=1e-12)


def _model(positions, alpha, omega0, eta, basis):
    """long_range_energy of a cluster, orders 2 to 4."""
    base = cluster_base(positions, alpha, basis, eta)
    rings = [(channels(n, basis.l_max), load(n, basis)) for n in (3, 4)]
    return long_range_energy(positions, alpha, omega0, eta, base, rings)


def test_equal_frequency_energy_against_pseudo_mbd():
    """sum_n -(omega0 kappa_n / (2 pi n)) Tr[M^n] converges to pseudo-MBD (1e-12); orders 2 to 4
    of the model match the exact ones (1e-5)."""
    positions, w = _cluster(40, 10)
    alpha, omega0 = 0.15 * w, 0.43
    matrices, kw = coupling_matrices(positions, 1.0)
    reference = energy(matrices, kw, alpha, torch.full((40,), omega0, dtype=F64))
    sums, interval = ring_sums(matrices, kw, alpha, 40)
    assert -1 < interval[0] and interval[1] < 1
    terms = torch.stack(
        [-omega0 * kappa(n) / (2 * math.pi * n) * sums[n - 2] for n in range(2, 41)]
    )
    partial = terms.cumsum(0)
    assert abs(partial[-1] / reference - 1) < 1e-12
    gaps = (partial - reference).abs()
    assert all(b < a for a, b in itertools.pairwise(gaps[:10]))
    exact = partial[2]
    model = _model(positions, alpha, omega0, 1.0, L8)
    rings = model - terms[0]
    assert abs(rings / (exact - terms[0]) - 1) < 2e-4
    assert abs(model / exact - 1) < 1e-5
    assert abs((reference - model) / (reference - exact) - 1) < 0.01


def test_differentiable_in_alpha_omega0_eta():
    """Linear in omega0; derivatives in alpha and eta equal central differences (rel 1e-8)."""
    positions, w = _cluster(10, 11)
    alpha = (0.15 * w).requires_grad_()
    omega0 = torch.tensor(0.43, dtype=F64, requires_grad=True)
    eta = torch.tensor(1.2, dtype=F64, requires_grad=True)
    basis = RadialBasis(l_max=2)
    e = _model(positions, alpha, omega0, eta, basis)
    da, do, de = torch.autograd.grad(e, (alpha, omega0, eta))
    assert do.item() == pytest.approx(e.item() / 0.43, rel=1e-14)
    h = 1e-5
    with torch.no_grad():
        fd = (
            _model(positions, alpha, 0.43, 1.2 + h, basis)
            - _model(positions, alpha, 0.43, 1.2 - h, basis)
        ) / (2 * h)
        assert de.item() == pytest.approx(fd.item(), rel=1e-8)
        step = torch.zeros(10, dtype=F64)
        step[3] = h
        fd = (
            _model(positions, alpha + step, 0.43, 1.2, basis)
            - _model(positions, alpha - step, 0.43, 1.2, basis)
        ) / (2 * h)
        assert da[3].item() == pytest.approx(fd.item(), rel=1e-8)


def test_float32():
    """float32 in, float32 out, within 1e-5 of float64."""
    positions, w = _triclinic()
    basis = RadialBasis(l_max=4)
    for cell in (None, TRICLINIC):
        a = pair_energy(positions, w, 1.0, cell)
        b = pair_energy(positions.float(), w.float(), 1.0, None if cell is None else cell.float())
        assert b.dtype == torch.float32 and abs(b.double() / a - 1) < 1e-5
    base = reciprocal_base(positions, w, TRICLINIC, basis)
    for order in (3, 4):
        chans, c = channels(order, 4), load(order, basis)
        a = ring_energy(base, w, chans, c)
        b = ring_energy(base.float(), w.float(), chans, c)
        assert b.dtype == torch.float32 and abs(b.double() / a - 1) < 1e-5


# ---------------------------------------------------------------------------------------------
# order 5: pair channels, the shipped factors, the exact trace

RANK5 = 12  # the rank of the shipped order-5 factors
L2 = RadialBasis(l_max=2)


@pytest.fixture(scope="module")
def order5_l2() -> list[torch.Tensor]:
    """Order-5 coefficients at l_max = 2."""
    return project(5, L2, weights(5))


def test_order5_of_a_cluster(order5_l2):
    """E_5: pair channels equal four-index channels (1e-12), scaling in eta, and the regression
    values."""
    positions, w = _cluster(20, 12)
    base = cluster_base(positions, w, L2)
    pairs = pair_channels(2)
    full = ring_energy(base, w, pairs, order5_l2)
    assert abs(ring_energy(base, w, channels(5, 2), order5_l2) / full - 1) < 1e-12
    eta = 1.3
    scaled = ring_energy(cluster_base(positions / eta, w, L2, eta), w, pairs, order5_l2, eta)
    assert scaled.item() == pytest.approx(eta**15 * full.item(), rel=1e-12)
    compressed = ring_energy(base, w, pairs, load_factors(5, L2, RANK5))
    assert round(100 * (full / _exact(5, positions, w) - 1).item(), 3) == 2.077
    assert round(100 * (compressed / full - 1).item(), 3) == -0.439


def test_order5_gradients():
    """gradcheck of the compressed E_5."""
    factors, pairs = load_factors(5, L2, RANK5), pair_channels(2)
    positions, w = _cluster(6, 13)
    inputs = [x.clone().requires_grad_() for x in (positions, w, torch.tensor(1.1, dtype=F64))]
    assert torch.autograd.gradcheck(
        lambda x, u, h: ring_energy(cluster_base(x, u, L2, h), u, pairs, factors, h), inputs
    )
    positions, w = _triclinic(5, 3)
    inputs = [x.clone().requires_grad_() for x in (positions, w, TRICLINIC.clone())]
    assert torch.autograd.gradcheck(
        lambda x, u, c: ring_energy(reciprocal_base(x, u, c, L2), u, pairs, factors), inputs
    )


def test_order5_float32():
    """float32 E_5 within 1e-5 of float64."""
    factors, pairs = load_factors(5, L4, RANK5), pair_channels(4)
    positions, w = _triclinic()
    for base in (cluster_base(positions, w, L4), reciprocal_base(positions, w, TRICLINIC, L4)):
        a = ring_energy(base, w, pairs, factors)
        b = ring_energy(base.float(), w.float(), pairs, factors)
        assert b.dtype == torch.float32 and abs(b.double() / a - 1) < 1e-5


def test_long_range_energy_with_order5():
    """Orders 2 to 5 within 2e-4 of the exact orders; regression of the truncation error."""
    positions, w = _cluster(40, 10)
    alpha, omega0 = 0.15 * w, 0.43
    matrices, kw = coupling_matrices(positions, 1.0)
    reference = energy(matrices, kw, alpha, torch.full((40,), omega0, dtype=F64))
    sums, _ = ring_sums(matrices, kw, alpha, 5)
    terms = [-omega0 * kappa(n) / (2 * math.pi * n) * sums[n - 2] for n in range(2, 6)]
    rings_ = [(channels(n, 8), load(n, L8)) for n in (3, 4)]
    rings_.append((pair_channels(4), load_factors(5, L4, RANK5)))
    base = cluster_base(positions, alpha, L8)
    model = long_range_energy(positions, alpha, omega0, 1.0, base, rings_)
    assert abs(model / sum(terms) - 1) < 2e-4
    assert round(abs(100 * (reference - sum(terms[:3])) / reference).item(), 3) == 0.572
    assert round(abs(100 * (reference - model) / reference).item(), 3) == 0.269


@pytest.mark.slow
def test_order5_regression_at_l_max_4(systems):
    """Regression of E_5 at l_max = 4, uncompressed and at rank 12, against the exact ring."""
    c, pairs = project(5, L4, weights(5)), pair_channels(4)
    positions = systems["cluster64"][0]
    w = torch.ones(64, dtype=F64)
    out = [(cluster_base(positions, w, L4), w, 1.0, _exact(5, positions, w))]
    positions, cell, _ = systems["bulk4"]
    sums = [ring_sums(*coupling_matrices(positions, 1.0, cell, (n,) * 3), w, 5)[0] for n in (8, 10)]
    out.append((reciprocal_base(positions, w, cell, L4), w, 1.0, _richardson(sums, (8, 10), 5)[3]))
    eta = 0.7
    positions, w = _cluster(24, 911)
    positions = positions / eta
    out.append((cluster_base(positions, w, L4, eta), w, eta, _exact(5, positions, w, eta)))
    errors, changes = [], []
    for base, w, eta, exact in out:
        full = ring_energy(base, w, pairs, c, eta)
        errors.append(round(100 * (full / exact - 1).item(), 3))
        compressed = ring_energy(base, w, pairs, load_factors(5, L4, RANK5), eta)
        changes.append(round(100 * (compressed / full - 1).item(), 3))
    assert errors == [-0.185, 0.236, 0.064]
    assert changes == [0.118, -0.069, -0.841]


def test_ring_energy_fused():
    """fused=True (kernel K2) equals the plain path: energy 1e-13, derivatives 1e-12."""
    positions, w = _cluster(10, 21)
    eta = torch.tensor(1.1, dtype=F64)
    inputs = [t.clone().requires_grad_() for t in (positions, w, eta)]
    rings_ = [(channels(n, 4), load_factors(n, L4, 16)) for n in (3, 4)]
    rings_.append((pair_channels(4), load_factors(5, L4, RANK5)))
    for chans, factors in rings_:
        base = cluster_base(inputs[0], inputs[1], L4, inputs[2])
        out = [ring_energy(base, inputs[1], chans, factors, inputs[2], f) for f in (True, False)]
        assert abs(out[0] / out[1] - 1) < 1e-13
        grads = [torch.autograd.grad(e, inputs, retain_graph=True) for e in out]
        for g, h in zip(*grads, strict=True):
            assert (g - h).abs().max() < 1e-12 * h.abs().max()
    chans, c = channels(3, 4), load(3, L4)
    base = cluster_base(inputs[0], inputs[1], L4, inputs[2])
    e = ring_energy(base, inputs[1], chans, c, inputs[2], fused=True)
    assert e == ring_energy(base, inputs[1], chans, c, inputs[2])
    (g,) = torch.autograd.grad(e, inputs[0], create_graph=True)
    assert torch.autograd.grad(g[0, 0], inputs[0])[0].abs().max() > 0
