"""Tests of dualectic.reference (pseudo-MBD): Eq. eq:mbd_sum, Lemma lem:cycles_from_stars, Bloch
matrices, k-grids, forces and stress, for bulk cells and slabs. The q_z integral of
_slab_closed_form is that of 2D Ewald sums (D. E. Parry, Surf. Sci. 49, 433 (1975))."""

import math

import numpy as np
import pytest
import torch
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import erf, erfc, erfcx

from dualectic.reference import (
    _blocks,
    _first_order,
    bloch_matrix,
    coupling_matrices,
    dipole_matrix,
    energy,
    energy_forces_stress,
    kgrid,
    ring_sums,
)

F64 = torch.float64
ETA = 1.3
CUBIC = 3.0 * np.eye(3)
TRICLINIC = np.array([[3.1, 0.0, 0.0], [0.7, 2.9, 0.0], [-0.4, 0.6, 3.3]])


def _packing(n: int, cell: np.ndarray, dmin: float, seed: int) -> np.ndarray:
    """n random points in the cell, minimum-image distance at least dmin."""
    rng, points = np.random.default_rng(seed), np.zeros((0, 3))
    inv = np.linalg.inv(cell)
    while len(points) < n:
        p = rng.random(3) @ cell
        d = (points - p) @ inv
        d = (d - d.round()) @ cell
        if np.all((d * d).sum(-1) >= dmin**2):
            points = np.vstack([points, p])
    return points


def _cluster(n: int = 14, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random cluster, density eta^3, minimum distance 0.8/eta."""
    pos = _packing(n, (n / ETA**3) ** (1 / 3) * np.eye(3), 0.8 / ETA, seed)
    rng = np.random.default_rng(seed + 100)
    alpha = rng.uniform(0.15, 0.35, n) / ETA**3
    omega = rng.uniform(0.5, 2.0, n)
    return (torch.tensor(a, dtype=F64) for a in (pos, alpha, omega))


def _damping(x: np.ndarray) -> np.ndarray:
    """D(x) in closed form, for eta r >= 0.8."""
    return erf(x) - 2 * x / math.sqrt(math.pi) * (1 + 2 * x * x / 3) * np.exp(-x * x)


def _dipole_numpy(pos: np.ndarray, eta: float) -> np.ndarray:
    """T_eta(r_i - r_j), pair by pair."""
    n = len(pos)
    t = np.zeros((n, 3, n, 3))
    for i in range(n):
        for j in range(n):
            if i != j:
                r = pos[i] - pos[j]
                d = np.linalg.norm(r)
                t[i, :, j, :] = _damping(eta * d) * (3 * np.outer(r, r) / d**2 - np.eye(3)) / d**3
    return t.reshape(3 * n, 3 * n)


def _frequency_rule(m: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre rule after omega = scale tan(theta)."""
    x, w = leggauss(m)
    theta = (x + 1) * math.pi / 4
    return scale * np.tan(theta), w * math.pi / 4 * scale / np.cos(theta) ** 2


def _spectra(t: np.ndarray, alpha: np.ndarray, omega: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Eigenvalues of A^(1/2) T A^(1/2) per frequency node, [nodes, 3N]."""
    out = []
    for w in nodes:
        s = np.repeat(np.sqrt(alpha * omega**2 / (omega**2 + w * w)), 3)
        out.append(np.linalg.eigvalsh(s[:, None] * t * s[None, :]))
    return np.array(out)


def test_finite_matrix_matches_pairwise_closed_form():
    pos, _, _ = _cluster()
    t = dipole_matrix(pos, ETA)
    assert np.abs(t.numpy() - _dipole_numpy(pos.numpy(), ETA)).max() < 1e-14 * t.abs().max().item()
    assert torch.equal(t, t.mT)


def test_energy_equals_frequency_integral_of_log_determinant():
    """E = (1/(2 pi)) int_0^inf ln det(I - A(i w) T) dw (Eq. eq:mbd_sum), rel 1e-12; the ring
    series converges to E."""
    pos, alpha, omega = _cluster()
    matrices, weights = coupling_matrices(pos, ETA)
    e = energy(matrices, weights, alpha, omega).item()
    t, a, w = _dipole_numpy(pos.numpy(), ETA), alpha.numpy(), omega.numpy()
    scale = float(np.exp(np.log(w).mean()))
    values = []
    for m in (24, 48, 96):
        nodes, weights_q = _frequency_rule(m, scale)
        values.append(weights_q @ np.log1p(-_spectra(t, a, w, nodes)).sum(-1) / (2 * math.pi))
    assert abs(values[2] - values[1]) < 1e-15 * abs(e)  # the quadrature has converged
    assert abs(values[1] - values[0]) < 1e-14 * abs(e)
    assert abs(e - values[2]) < 1e-12 * abs(e)

    # the n = 1 term vanishes; the partial sums of the ring series converge to E
    mu0 = _spectra(t, a, w, [0.0])[0]
    assert abs(mu0.sum()) < 1e-14 * np.abs(mu0).sum()
    assert np.abs(mu0).max() < 0.6
    nodes, weights_q = _frequency_rule(48, scale)
    mu = _spectra(t, a, w, nodes)
    partial = np.cumsum([-(weights_q @ (mu**n).sum(-1)) / (2 * math.pi * n) for n in range(2, 61)])
    error = np.abs(partial - e) / abs(e)
    assert error[0] < 0.2
    assert error[38] < 1e-9  # n_max = 40
    assert error[-1] < 1e-12
    assert np.all(error[10::10][1:] < error[10::10][:-1])


def test_equal_frequencies_closed_forms():
    """E = (omega0/2) sum_p (sqrt(1 - mu_p) - 1), E^(n) = -(omega0 kappa_n / (2 pi n)) sum mu^n,
    against quadrature (rel 1e-13)."""
    pos, alpha, _ = _cluster(seed=3)
    omega0 = 0.43
    omega = torch.full_like(alpha, omega0)
    matrices, weights = coupling_matrices(pos, ETA)
    t, a = _dipole_numpy(pos.numpy(), ETA), alpha.numpy()
    mu = _spectra(t, a, np.full(len(a), omega0), [0.0])[0]
    e = energy(matrices, weights, alpha, omega).item()
    assert e == pytest.approx(omega0 / 2 * (np.sqrt(1 - mu) - 1).sum(), rel=1e-13)

    kappa = [math.sqrt(math.pi) * math.gamma(n - 0.5) / (2 * math.gamma(n)) for n in range(2, 7)]
    assert kappa[1] == pytest.approx(3 * math.pi / 16, rel=1e-15)
    assert kappa[2] == pytest.approx(5 * math.pi / 32, rel=1e-15)
    sums, interval = ring_sums(matrices, weights, alpha, 6)
    assert interval.tolist() == pytest.approx([mu.min(), mu.max()], abs=1e-14)
    nodes, weights_q = _frequency_rule(64, omega0)
    spectra = _spectra(t, a, np.full(len(a), omega0), nodes)
    for n in range(2, 7):
        closed = -omega0 * kappa[n - 2] / (2 * math.pi * n) * sums[n - 2].item()
        quadrature = -(weights_q @ (spectra**n).sum(-1)) / (2 * math.pi * n)
        assert closed == pytest.approx(quadrature, rel=1e-13)


def test_ring_sums_equal_dense_traces():
    """Tr[(W T)^n] = sum_p mu_p^n (Eq. eq:trace_is_ring_energy); Tr[W T] = 0."""
    pos, _, _ = _cluster()
    w = torch.tensor(np.random.default_rng(5).uniform(0.5, 1.5, len(pos)), dtype=F64)
    matrices, weights = coupling_matrices(pos, ETA)
    sums, interval = ring_sums(matrices, weights, w, 6)
    wt = torch.tensor(np.repeat(w.numpy(), 3)[:, None] * _dipole_numpy(pos.numpy(), ETA))
    assert abs(torch.trace(wt).item()) == 0
    for n in range(2, 7):
        dense = torch.trace(wt.matrix_power(n)).item()
        assert sums[n - 2].item() == pytest.approx(dense, rel=1e-12)
    assert interval[0] < 0 < interval[1]


def test_kgrid():
    for n, count in (((1, 1, 1), 1), ((2, 2, 2), 4), ((3, 3, 3), 14), ((3, 2, 4), 12)):
        kappa, weights = kgrid(n)
        assert len(kappa) == count
        assert weights.sum().item() == pytest.approx(1, abs=1e-15)
        full = {tuple((k * 2 * torch.tensor(n)).round().long().tolist()) for k in kappa}
        full |= {tuple((2 * torch.tensor(n) - torch.tensor(k)).tolist()) for k in full}
        expected = {tuple(2 * m + 1 for m in ms) for ms in np.ndindex(*n)}
        assert full == expected
        assert torch.all(weights * math.prod(n) == torch.where(torch.all(kappa == 0.5, -1), 1, 2))
    assert kgrid((1, 1, 1))[0].tolist() == [[0.5, 0.5, 0.5]]


def _direct_bloch(pos: np.ndarray, cell: np.ndarray, kappa: np.ndarray, k_cut: float) -> np.ndarray:
    """Bloch matrix by the plain reciprocal sum."""
    recip = 2 * math.pi * np.linalg.inv(cell).T
    n = np.stack(np.meshgrid(*[np.arange(-12, 13)] * 3, indexing="ij"), -1).reshape(-1, 3)
    q = (kappa + n) @ recip
    q = q[np.linalg.norm(q, axis=1) <= k_cut]
    k2 = (q * q).sum(-1)
    that = -4 * math.pi * (q[:, :, None] * q[:, None, :] / k2[:, None, None] - np.eye(3) / 3)
    that *= np.exp(-k2 / (4 * ETA**2))[:, None, None]
    phase = np.exp(1j * np.einsum("ga,ija->gij", q, pos[:, None] - pos[None, :]))
    out = np.einsum("gab,gij->iajb", that, phase) / abs(np.linalg.det(cell))
    return out.reshape(3 * len(pos), 3 * len(pos))


@pytest.mark.parametrize("kappa", [(0.5, 0.5, 0.5), (0.25, 0.5, 0.125)])
def test_bloch_matrix(kappa):
    cell = TRICLINIC
    pos = _packing(4, cell, 0.8 / ETA, 7)
    k = torch.tensor(kappa, dtype=F64)
    t = bloch_matrix(torch.tensor(pos), torch.tensor(cell), k, ETA)
    real = all(2 * c == round(2 * c) for c in kappa)
    assert t.dtype == (F64 if real else torch.complex128)
    assert (t - t.mH).abs().max() < 1e-14 * t.abs().max()
    t16 = bloch_matrix(torch.tensor(pos), torch.tensor(cell), k, ETA, 16.0)
    assert (t - t16).abs().max() < 1e-14
    direct = _direct_bloch(pos, cell, np.array(kappa), 16 * ETA)
    assert np.abs(t.numpy() - direct).max() < 1e-14 * np.abs(direct).max()
    if real:
        assert np.abs(direct.imag).max() < 1e-15


def _ewald_bloch(pos: np.ndarray, cell: np.ndarray, kappa: np.ndarray, gamma: float) -> np.ndarray:
    """Bloch matrix by the split T_eta = (T_eta - T_gamma) + T_gamma, real plus reciprocal space."""

    def tail(x):  # 1 - D(x), without cancellation
        return erfc(x) + 2 * x / math.sqrt(math.pi) * (1 + 2 * x * x / 3) * np.exp(-x * x)

    reach = int(7 / gamma / np.min(np.linalg.svd(cell)[1])) + 2
    n = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    lat, bloch = n @ cell, np.exp(-2j * math.pi * n @ kappa)
    q = (kappa + n) @ (2 * math.pi * np.linalg.inv(cell).T)
    q = q[np.linalg.norm(q, axis=1) <= 13 * gamma]
    k2 = (q * q).sum(-1)
    that = -4 * math.pi * (q[:, :, None] * q[:, None, :] / k2[:, None, None] - np.eye(3) / 3)
    that *= np.exp(-k2 / (4 * gamma**2))[:, None, None] / abs(np.linalg.det(cell))
    out = np.zeros((len(pos), 3, len(pos), 3), complex)
    for i, j in np.ndindex(len(pos), len(pos)):
        r = pos[i] - pos[j] + lat
        d = np.linalg.norm(r, axis=1)
        keep = d > 0
        r, d = r[keep], d[keep]
        f = (tail(gamma * d) - tail(ETA * d)) / d**3 * bloch[keep]
        angular = 3 * r[:, :, None] * r[:, None, :] / (d * d)[:, None, None] - np.eye(3)
        out[i, :, j] = np.einsum("l,lab->ab", f, angular)
        out[i, :, j] += np.einsum("gab,g->ab", that, np.exp(1j * q @ (pos[i] - pos[j])))
    return out.reshape(3 * len(pos), 3 * len(pos))


@pytest.mark.parametrize(
    "pos, kappa",
    [
        ([[0.3, -0.2, 0.7]], (0.17, 0.31, -0.23)),
        ([[0.1, 0.2, 0.3], [4.2, 1.5, -2.2]], (0.17, 0.31, -0.23)),
        ([[0.1, 0.2, 0.3], [1.2, 0.9, 1.1]], (0.5, 0.0, 0.5)),
    ],
    ids=["one-atom", "two-atoms-outside-cell", "two-atoms-real"],
)
def test_bloch_matrix_against_ewald_split(pos, kappa):
    """Reciprocal sum of T_eta equals sum_L T_eta(r + L) exp(-i kappa.L)."""
    pos, kappa = np.array(pos), np.array(kappa)
    t = bloch_matrix(torch.tensor(pos), torch.tensor(TRICLINIC), torch.tensor(kappa), ETA).numpy()
    for gamma in (0.3 * ETA, 0.5 * ETA):
        ewald = _ewald_bloch(pos, TRICLINIC, kappa, gamma)
        assert np.abs(t - ewald).max() < 1e-13 * np.abs(t).max()


def test_scaling_in_eta_and_dtype():
    """T_eta(r) = eta^3 T_1(eta r); float32 in, float32 or complex64 out."""
    pos, cell = torch.tensor(_packing(3, CUBIC, 0.8, 9)), torch.tensor(CUBIC)
    for kappa in ((0.5, 0.5, 0.5), (0.25, 0.75, 0.5)):
        k = torch.tensor(kappa, dtype=F64)
        one = bloch_matrix(pos, cell, k, 1.0)
        two = bloch_matrix(pos / 2, cell / 2, k, 2.0)
        assert torch.allclose(two, 8 * one, rtol=0, atol=1e-14)
        single = bloch_matrix(pos.float(), cell.float(), k.float(), 1.0)
        assert single.dtype == (torch.float32 if kappa[0] == 0.5 else torch.complex64)
        assert torch.allclose(single.to(one.dtype), one, rtol=0, atol=1e-5)
    assert dipole_matrix(pos.float(), 1.0).dtype == torch.float32


def _lattice_pair_sum(
    pos: np.ndarray, cell: np.ndarray, w: np.ndarray, radius: float, width: float
) -> float:
    """sum_{i,j,L} w_i w_j ||T_eta(r_ij + L)||_F^2 with the window 1 - s(r), s(r) = (1 + erf((r -
    radius)/width))/2, plus the uniform-density tail."""

    def kernel(d):
        return 6 * _damping(ETA * d) ** 2 / d**6

    far = radius + 7 * width
    reach = int(far / np.min(np.linalg.svd(cell)[1])) + 2
    n = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1)
    lat = n.reshape(-1, 3) @ cell
    total = 0.0
    for i in range(len(pos)):
        d = np.linalg.norm(pos[i] - pos[:, None, :] + lat[None], axis=-1)
        keep = (d < far) & (d > 0)
        dk, wk = d[keep], np.broadcast_to(w[:, None], d.shape)[keep]
        total += w[i] * (wk * kernel(dk) * erfc((dk - radius) / width) / 2).sum()
    tail = quad(
        lambda r: (1 + erf((r - radius) / width)) / 2 * kernel(r) * 4 * math.pi * r * r,
        radius / 4,
        far,
        points=[radius - 3 * width, radius, radius + 3 * width],
        epsabs=0,
        epsrel=1e-13,
        limit=200,
    )[0]
    tail += 8 * math.pi / far**3  # beyond far the window is 1 and D = 1 to double precision
    return total + w.sum() ** 2 / abs(np.linalg.det(cell)) * tail


def _pair_cell() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """27 atoms in a cube of edge 3/eta."""
    cell = 3 / ETA * np.eye(3)
    pos = _packing(27, cell, 0.8 / ETA, 11)
    return pos, cell, np.random.default_rng(12).uniform(0.5, 1.5, 27) / ETA**3


@pytest.mark.slow
def test_pair_term_lattice_sum_is_converged():
    pos, cell, w = _pair_cell()
    sums = [_lattice_pair_sum(pos, cell, w, r, h) for r, h in ((18, 2.5), (20, 3))]
    assert abs(sums[1] - sums[0]) < 1e-12 * sums[1]


@pytest.mark.slow
def test_pair_term_k_average_converges_to_lattice_sum():
    """k-average of Tr[(W T)^2] converges to the lattice sum like n^-5."""
    pos, cell, w = _pair_cell()
    exact = _lattice_pair_sum(pos, cell, w, 20, 3)
    grids, errors = (2, 4, 6, 8), []
    for n in grids:
        matrices, weights = coupling_matrices(torch.tensor(pos), ETA, torch.tensor(cell), (n,) * 3)
        sums, _ = ring_sums(matrices, weights, torch.tensor(w), 2)
        errors.append(abs(sums[0].item() - exact) / exact)
    assert errors[0] < 3e-3
    assert errors[-1] < 2.5e-6
    for i in range(3):
        assert errors[i + 1] < errors[i] * (grids[i] / grids[i + 1]) ** 4.5


def test_supercell_folding():
    """A 2x2x2 supercell on n^3 equals the cell on (2n)^3 per atom, triclinic."""
    cell = TRICLINIC
    pos = _packing(3, cell, 0.8 / ETA, 13)
    rng = np.random.default_rng(14)
    alpha, omega = rng.uniform(0.05, 0.1, 3), rng.uniform(0.5, 2.0, 3)
    shifts = np.array(list(np.ndindex(2, 2, 2))) @ cell
    sup = (pos[None] + shifts[:, None]).reshape(-1, 3)
    for n in (1, 2):
        values = []
        for p, c, g, copies in ((pos, cell, 2 * n, 1), (sup, 2 * cell, n, 8)):
            matrices, weights = coupling_matrices(torch.tensor(p), ETA, torch.tensor(c), (g,) * 3)
            a, o = (torch.tensor(np.tile(v, copies)) for v in (alpha, omega))
            e = energy(matrices, weights, a, o) / copies
            values.append((e, ring_sums(matrices, weights, a, 6)[0] / copies))
        (e1, s1), (e2, s2) = values
        assert abs(e1 - e2) < 1e-11 * abs(e1)
        assert torch.allclose(s1, s2, rtol=1e-11, atol=0)


def _central(f, x: np.ndarray, h: float) -> np.ndarray:
    """Five-point central differences of f in every component."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (8 * (f(x + e) - f(x - e)) - f(x + 2 * e) + f(x - 2 * e)) / (12 * h)
    return g


def test_forces_finite_differences_cluster():
    pos, alpha, omega = _cluster()
    e, forces, stress = energy_forces_stress(pos, alpha, omega, ETA)
    assert stress is None
    assert e.item() == pytest.approx(energy(*coupling_matrices(pos, ETA), alpha, omega).item())

    def f(x):
        return energy(*coupling_matrices(torch.tensor(x), ETA), alpha, omega).item()

    # the rounding of E (about 1e-15 of sum omega) divided by h |F|
    fd = -_central(f, pos.numpy(), 1e-3)
    assert np.abs(forces.numpy() - fd).max() < 1e-8 * np.abs(fd).max()
    assert forces.sum(0).abs().max() < 1e-14 * forces.abs().max() * len(pos)


def test_forces_and_stress_finite_differences_periodic():
    """Forces and stress against differences, 1e-8 of the largest component."""
    grid, k_cut = (2, 1, 3), 20.0
    cell = TRICLINIC
    pos = _packing(4, cell, 0.8 / ETA, 15)
    rng = np.random.default_rng(16)
    alpha = torch.tensor(rng.uniform(0.1, 0.3, 4))
    omega = torch.tensor(rng.uniform(0.5, 2.0, 4))

    def f(x, c):
        matrices, weights = coupling_matrices(torch.tensor(x), ETA, torch.tensor(c), grid, k_cut)
        return energy(matrices, weights, alpha, omega).item()

    e, forces, stress = energy_forces_stress(
        torch.tensor(pos), alpha, omega, ETA, torch.tensor(cell), grid, k_cut
    )
    assert e.item() == pytest.approx(f(pos, cell), rel=1e-14)
    fd = -_central(lambda x: f(x, cell), pos, 1e-3)
    assert np.abs(forces.numpy() - fd).max() < 1e-8 * np.abs(fd).max()
    assert forces.sum(0).abs().max() < 1e-13 * forces.abs().max()

    def strained(eps):
        deform = np.eye(3) + (eps + eps.T) / 2
        return f(pos @ deform.T, cell @ deform.T)

    fd_stress = _central(strained, np.zeros((3, 3)), 1e-3) / abs(np.linalg.det(cell))
    assert np.abs(stress.numpy() - fd_stress).max() < 1e-8 * np.abs(fd_stress).max()
    assert torch.allclose(stress, stress.mT, rtol=0, atol=1e-15)


@pytest.mark.parametrize("real", [True, False])
def test_first_order_gradient(real: bool):
    """_first_order has the gradient of Re sum_ab <P_ab, B_ab> in the vectors, the positions and
    the weights."""
    gen = torch.Generator().manual_seed(3)
    q, x = (torch.randn(n, 3, generator=gen, dtype=torch.float64) for n in (40, 7))
    t = torch.rand(40, generator=gen, dtype=torch.float64)
    dtype = torch.float64 if real else torch.complex128
    pairs = [torch.randn(7, 7, generator=gen, dtype=dtype) for _ in range(6)]
    pairs = [p + p.mH for p in pairs]
    leaves = [v.requires_grad_() for v in (q, x, t)]
    blocks = _blocks(q, x, t, real)
    full = sum((p.conj() * b).sum().real for p, b in zip(pairs, blocks, strict=True))
    expected = torch.autograd.grad(full, leaves)
    got = torch.autograd.grad(_first_order(pairs, q, x, t), leaves)
    for g, e in zip(got, expected, strict=True):
        assert torch.allclose(g, e, rtol=1e-12, atol=1e-12 * float(e.abs().max()))


@pytest.mark.parametrize("grid", [(1, 1, 1), (2, 1, 2)])
def test_without_stress(grid):
    """stress=False: the same energy and forces, no stress."""
    gen = torch.Generator().manual_seed(5)
    cell = torch.tensor(TRICLINIC, dtype=F64)
    x = torch.tensor(_packing(6, TRICLINIC, 1.1, 2), dtype=F64)
    alpha = 0.1 + 0.05 * torch.rand(6, generator=gen, dtype=F64)
    omega = 0.4 + 0.2 * torch.rand(6, generator=gen, dtype=F64)
    e, f, s = energy_forces_stress(x, alpha, omega, ETA, cell, grid)
    e0, f0, s0 = energy_forces_stress(x, alpha, omega, ETA, cell, grid, stress=False)
    assert s is not None and s0 is None
    assert e0 == e and torch.allclose(f0, f, rtol=1e-12, atol=1e-14)


def test_forces_and_stress_symmetries():
    """Rotations rotate forces and stress; one atom per cell has no force; simple cubic has an
    isotropic stress."""
    pos = _packing(4, TRICLINIC, 0.8 / ETA, 15)
    rng = np.random.default_rng(16)
    alpha, omega = (torch.tensor(rng.uniform(lo, hi, 4)) for lo, hi in ((0.1, 0.3), (0.5, 2.0)))
    e, forces, stress = energy_forces_stress(
        torch.tensor(pos), alpha, omega, ETA, torch.tensor(TRICLINIC), (2, 1, 3)
    )
    c, s = math.cos(0.7), math.sin(0.7)
    rot = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=F64) @ torch.tensor(
        [[1, 0, 0], [0, c, s], [0, -s, c]], dtype=F64
    )
    moved = pos + np.array([[2, -1, 3], [0, 0, 0], [-1, 0, 0], [0, 4, -2]]) @ TRICLINIC
    e2, forces2, stress2 = energy_forces_stress(
        torch.tensor(moved) @ rot.mT, alpha, omega, ETA, torch.tensor(TRICLINIC) @ rot.mT, (2, 1, 3)
    )
    assert abs(e2 - e) < 1e-12 * abs(e)  # a small difference of sums of frequencies
    assert (forces2 - forces @ rot.mT).abs().max() < 1e-12 * forces.abs().max()
    assert (stress2 - rot @ stress @ rot.mT).abs().max() < 1e-12 * stress.abs().max()

    one = torch.tensor([[0.3, 0.1, -0.2]], dtype=F64)
    _, f1, s1 = energy_forces_stress(
        one, alpha[:1], omega[:1], ETA, torch.tensor(0.8 * TRICLINIC), (3, 3, 3)
    )
    area = abs(np.linalg.det(0.8 * TRICLINIC)) ** (2 / 3)  # force = stress x area
    assert f1.abs().max() < 1e-13 * s1.abs().max() * area

    cell = 1.6 * np.eye(3)
    lattice = 0.8 * np.array(list(np.ndindex(2, 2, 2)), dtype=float)
    alpha, omega = torch.full((8,), 0.15, dtype=F64), torch.full((8,), 0.7, dtype=F64)
    _, f8, s8 = energy_forces_stress(
        torch.tensor(lattice), alpha, omega, ETA, torch.tensor(cell), (2, 2, 2)
    )
    assert f8.abs().max() < 1e-13 * s8.abs().max() * 1.6**2
    assert (s8 - s8.trace() / 3 * torch.eye(3, dtype=F64)).abs().max() < 1e-14 * s8.trace()

    def scaled(x):
        matrices, weights = coupling_matrices(
            torch.tensor(lattice * (1 + x)), ETA, torch.tensor(cell * (1 + x)), (2, 2, 2)
        )
        return energy(matrices, weights, alpha, omega).item()

    # the dense crystal is strongly curved, hence the small step
    fd = _central(scaled, np.zeros(1), 3e-4)[0] / (3 * np.linalg.det(cell))
    assert s8[0, 0].item() == pytest.approx(fd, rel=1e-9)


def test_not_positive_definite_raises():
    pos, alpha, omega = _cluster()
    matrices, weights = coupling_matrices(pos, ETA)
    _, interval = ring_sums(matrices, weights, 4 * alpha, 2)
    assert interval[1] > 1
    with pytest.raises(ValueError, match="not positive definite"):
        energy(matrices, weights, 4 * alpha, omega)
    with pytest.raises(ValueError, match="not positive definite"):
        energy_forces_stress(pos, 4 * alpha, omega, ETA)


# Slabs: two periodic directions. The in-plane cell is oblique, and the third row of SLAB
# matters only through |det cell|.
SLAB = np.array([[2.7, 0.0, 0.0], [0.9, 2.5, 0.0], [0.6, -0.4, 7.0]]) / ETA
PLANE = (True, True, False)


def _slab_packing(n: int, height: float, dmin: float, seed: int) -> np.ndarray:
    """n random points over the in-plane cell of SLAB, heights in [0, height]."""
    rng, points = np.random.default_rng(seed), np.zeros((0, 3))
    a, inv = SLAB[:2, :2], np.linalg.inv(SLAB[:2, :2])
    while len(points) < n:
        p = np.append(rng.random(2) @ a, rng.random() * height)
        d = points - p
        f = d[:, :2] @ inv
        d[:, :2] = (f - f.round()) @ a
        if np.all((d * d).sum(-1) >= dmin**2):
            points = np.vstack([points, p])
    return points


def _plane_lattice(cell: np.ndarray, periodic: tuple[bool, ...]):
    """Periodic rows, area, unit normal and plane reciprocal rows."""
    a = cell[list(periodic)]
    normal = np.cross(a[0], a[1])
    area = np.linalg.norm(normal)
    return a, area, normal / area, 2 * math.pi * np.linalg.solve(a @ a.T, a)


def _slab_closed_form(
    pos: np.ndarray, cell: np.ndarray, periodic: tuple[bool, ...], kappa: np.ndarray, gamma: float
) -> np.ndarray:
    """(1/A) sum_G exp(i p.rho_ij) F(p, z_ij) of T_gamma, with the q_z integral in closed form.
    With E_pm = exp(pm p z) erfc(p / 2 gamma pm gamma z), S = E_+ + E_-, D = E_+ - E_- and g =
    (gamma / sqrt(pi)) exp(-p^2 / 4 gamma^2 - gamma^2 z^2):

    F = -pi p p^T S / p + i pi D (p n^T + n p^T) + (pi p S - 8 pi g / 3) n n^T
        + 4 pi g (I - n n^T) / 3.

    E_pm is evaluated as erfcx(x) exp(-p^2 / 4 gamma^2 - gamma^2 z^2) for x >= 0."""
    a, area, normal, recip = _plane_lattice(cell, periodic)
    m = np.stack(np.meshgrid(*[np.arange(-30, 31)] * 2, indexing="ij"), -1).reshape(-1, 2)
    p_all = (kappa[list(periodic)] + m) @ recip
    z = pos @ normal
    zij, rij = z[:, None] - z[None, :], pos[:, None] - pos[None, :]
    nn = np.outer(normal, normal)
    out = np.zeros((len(pos), 3, len(pos), 3), complex)
    for p in p_all[np.linalg.norm(p_all, axis=1) < 14 * gamma]:
        pn = np.linalg.norm(p)
        gauss = np.exp(-((pn / (2 * gamma)) ** 2) - (gamma * zij) ** 2)
        e = []
        for sign in (1, -1):
            x = pn / (2 * gamma) + sign * gamma * zij
            e.append(
                np.where(
                    x >= 0, erfcx(abs(x)) * gauss, np.exp(sign * pn * zij) * erfc(np.minimum(x, 0))
                )
            )
        s, d = e[0] + e[1], e[0] - e[1]
        g = gamma / math.sqrt(math.pi) * gauss
        f = (
            np.einsum("ab,ij->iajb", -math.pi * np.outer(p, p) / pn, s)
            + np.einsum(
                "ab,ij->iajb", 1j * math.pi * (np.outer(p, normal) + np.outer(normal, p)), d
            )
            + np.einsum("ab,ij->iajb", nn, math.pi * pn * s - 8 * math.pi / 3 * g)
            + np.einsum("ab,ij->iajb", np.eye(3) - nn, 4 * math.pi / 3 * g)
        )
        out += f * np.exp(1j * rij @ p)[:, None, :, None]
    return (out / area).reshape(3 * len(pos), 3 * len(pos))


def _ewald_slab(
    pos: np.ndarray, cell: np.ndarray, periodic: tuple[bool, ...], kappa: np.ndarray, gamma: float
) -> np.ndarray:
    """Plane-lattice sum of T_eta by the Ewald split with _slab_closed_form."""

    def tail(x):  # 1 - D(x), without cancellation
        return erfc(x) + 2 * x / math.sqrt(math.pi) * (1 + 2 * x * x / 3) * np.exp(-x * x)

    a = cell[list(periodic)]
    reach = int(7 / gamma / np.min(np.linalg.svd(a)[1])) + 2
    n = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1).reshape(-1, 2)
    lat, bloch = n @ a, np.exp(-2j * math.pi * n @ kappa[list(periodic)])
    out = np.zeros((len(pos), 3, len(pos), 3), complex)
    for i, j in np.ndindex(len(pos), len(pos)):
        r = pos[i] - pos[j] + lat
        d = np.linalg.norm(r, axis=1)
        keep = d > 0
        r, d = r[keep], d[keep]
        f = (tail(gamma * d) - tail(ETA * d)) / d**3 * bloch[keep]
        angular = 3 * r[:, :, None] * r[:, None, :] / (d * d)[:, None, None] - np.eye(3)
        out[i, :, j] = np.einsum("l,lab->ab", f, angular)
    out = out.reshape(3 * len(pos), 3 * len(pos))
    return out + _slab_closed_form(pos, cell, periodic, kappa, gamma)


@pytest.mark.parametrize(
    "periodic, kappa",
    [
        (PLANE, (0.17, -0.31, 0.5)),
        (PLANE, (0.02, 0.01, 0.5)),
        ((True, False, True), (0.5, 0.5, 0.0)),
        ((False, True, True), (0.5, 0.31, 0.5)),
    ],
    ids=["heights", "small-kappa", "real-second-open", "complex-first-open"],
)
def test_slab_bloch_matrix_against_ewald_split(periodic, kappa):
    """Slab Bloch matrix equals the plane-lattice sum of T_eta within 1e-13 of max |T|."""
    pos = _slab_packing(3, 2.5 / ETA, 0.8 / ETA, 21)
    pos[1:2] += SLAB[0] - 2 * SLAB[1]  # outside the cell
    order = [a for a in range(3) if periodic[a]] + [a for a in range(3) if not periodic[a]]
    cell = np.empty((3, 3))
    cell[order] = SLAB
    k = np.array(kappa)
    t = bloch_matrix(torch.tensor(pos), torch.tensor(cell), torch.tensor(k), ETA, periodic=periodic)
    real = all(2 * c == round(2 * c) for c, p in zip(kappa, periodic, strict=True) if p)
    assert t.dtype == (F64 if real else torch.complex128)
    assert (t - t.mH).abs().max() < 1e-14 * t.abs().max()
    t = t.numpy()
    for gamma in (0.3 * ETA, 0.5 * ETA):
        ewald = _ewald_slab(pos, cell, periodic, k, gamma)
        assert np.abs(t - ewald).max() < 1e-13 * np.abs(t).max()
    if real:
        assert np.abs(ewald.imag).max() < 1e-14 * np.abs(t).max()


def test_slab_is_the_limit_of_thick_vacuum():
    """A 3D cell tends to the slab like exp(-|kappa| n_z L_z); finest below 1e-10."""
    pos = torch.tensor(_slab_packing(3, 1.5 / ETA, 0.8 / ETA, 22))
    slab = bloch_matrix(
        pos, torch.tensor(SLAB), torch.tensor([0.25, 0.25, 0.5], dtype=F64), ETA, periodic=PLANE
    )
    cell = torch.tensor(SLAB)
    cell[2] = torch.tensor([0, 0, 6 / ETA])
    errors = []
    for nz in (1, 2, 4, 6):
        kz = [(2 * m + 1) / (2 * nz) for m in range(nz)]
        bulk = (
            sum(bloch_matrix(pos, cell, torch.tensor([0.25, 0.25, k], dtype=F64), ETA) for k in kz)
            / nz
        )
        errors.append(((bulk - slab).abs().max() / slab.abs().max()).item())
    assert errors[0] > 1e-2
    assert all(b < 0.02 * a for a, b in zip(errors[:-1], errors[1:], strict=True))
    assert errors[-1] < 1e-10


def _slab_pair_sum(pos: np.ndarray, w: np.ndarray, radius: float, width: float) -> float:
    """Plane-lattice analogue of _lattice_pair_sum."""

    def kernel(d):
        return 6 * _damping(ETA * d) ** 2 / d**6

    a, area, _, _ = _plane_lattice(SLAB, PLANE)
    far = radius + 7 * width
    reach = int(far / np.min(np.linalg.svd(a)[1])) + 2
    n = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1)
    lat = n.reshape(-1, 2) @ a
    total, tail = 0.0, 0.0
    for i in range(len(pos)):
        r = pos[i] - pos[:, None, :] + lat[None]
        rho, d = np.linalg.norm(r[..., :2], axis=-1), np.linalg.norm(r, axis=-1)
        keep = (rho < far) & (d > 0)
        wk = np.broadcast_to(w[:, None], d.shape)[keep]
        total += w[i] * (wk * kernel(d[keep]) * erfc((rho[keep] - radius) / width) / 2).sum()
        for j in range(len(pos)):
            z = pos[i, 2] - pos[j, 2]
            v = quad(
                lambda x, z=z: (
                    (1 + erf((x - radius) / width)) * math.pi * x * kernel(math.hypot(x, z))
                ),
                radius / 4,
                far,
                points=[radius - 3 * width, radius, radius + 3 * width],
                epsabs=0,
                epsrel=1e-13,
                limit=200,
            )[0]
            tail += w[i] * w[j] * (v + 3 * math.pi / (far * far + z * z) ** 2)  # beyond far, D = 1
    return total + tail / area


def _patch_rings(pos: np.ndarray, w: np.ndarray, radius: float) -> np.ndarray:
    """(E_2, E_3, E_4) with rings limited to images within radius; error ~ radius^-4."""
    a = SLAB[:2]
    reach = int(radius / np.min(np.linalg.svd(a)[1])) + 2
    n = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1).reshape(-1, 2)
    n = n[np.argsort(np.abs(n).sum(1), kind="stable")]  # the cell itself first
    points = (pos[None] + (n @ a)[:, None]).reshape(-1, 3)
    keep = np.linalg.norm((points - pos.mean(0))[:, :2], axis=1) < radius
    keep[: len(pos)] = True
    s = torch.tensor(np.repeat(np.sqrt(np.tile(w, len(n))[keep]), 3))
    m = s[:, None] * dipole_matrix(torch.tensor(points[keep]), ETA) * s[None, :]
    rows = m[: 3 * len(pos)]
    square = rows @ m
    return np.array([(rows * rows).sum(), (square * rows).sum(), (square * square).sum()])


@pytest.mark.slow
def test_slab_rings_converge_to_lattice_sums():
    """Slab k-averages converge like n^-3: E_2 to the pair sum (1e-6), E_3, E_4 to finite patches
    (2e-5)."""
    pos = _slab_packing(8, 1.6 / ETA, 0.8 / ETA, 3)
    w = np.random.default_rng(4).uniform(0.5, 1.5, 8) / ETA**3
    pair = _slab_pair_sum(pos, w, 16, 2.5)
    assert _slab_pair_sum(pos, w, 20, 3) == pytest.approx(pair, rel=1e-13)
    sums = {}
    for n in (8, 12, 16, 24):
        matrices, weights = coupling_matrices(
            torch.tensor(pos), ETA, torch.tensor(SLAB), (n, n, 1), periodic=PLANE
        )
        sums[n] = ring_sums(matrices, weights, torch.tensor(w), 4)[0].numpy()
    errors = [sums[n][0] / pair - 1 for n in (8, 12, 16, 24)]
    assert errors[-1] == pytest.approx(-5.0e-5, rel=0.02)
    rate = math.log(errors[-2] / errors[-1]) / math.log(24 / 16)
    assert rate == pytest.approx(3, abs=0.1)
    exact = sums[24] + (sums[24] - sums[16]) / ((24 / 16) ** 3 - 1)
    assert abs(exact[0] / pair - 1) < 1e-6
    small, large = (_patch_rings(pos, w, r / ETA) for r in (16, 22))
    patch = large + (large - small) / ((22 / 16) ** 4 - 1)
    assert patch[0] == pytest.approx(pair, rel=3e-6)
    assert np.abs(patch / exact - 1).max() < 2e-5
    assert np.all(np.abs(large / exact - 1) > 5 * np.abs(patch / exact - 1))


def test_slab_supercell_folding_and_time_reversal():
    """2x2 in-plane folding; the time-reversal grid equals the full average."""
    pos = _slab_packing(3, 1.2 / ETA, 0.8 / ETA, 23)
    rng = np.random.default_rng(24)
    alpha, omega = rng.uniform(0.05, 0.1, 3), rng.uniform(0.5, 2.0, 3)
    shifts = np.array(list(np.ndindex(2, 2, 1))) @ SLAB
    sup, cell2 = (pos[None] + shifts[:, None]).reshape(-1, 3), SLAB * [[2], [2], [1]]
    for n in (1, 2):
        values = []
        for p, c, g, copies in ((pos, SLAB, 2 * n, 1), (sup, cell2, n, 4)):
            matrices, weights = coupling_matrices(
                torch.tensor(p), ETA, torch.tensor(c), (g, g, 1), periodic=PLANE
            )
            a, o = (torch.tensor(np.tile(v, copies)) for v in (alpha, omega))
            e = energy(matrices, weights, a, o) / copies
            values.append((e, ring_sums(matrices, weights, a, 6)[0] / copies))
        (e1, s1), (e2, s2) = values
        assert abs(e1 - e2) < 1e-12 * abs(e1)
        assert torch.allclose(s1, s2, rtol=1e-12, atol=0)

    kappa = [
        torch.tensor([(2 * i + 1) / 6, (2 * j + 1) / 8, 0.5], dtype=F64)
        for i, j in np.ndindex(3, 4)
    ]
    full = [
        bloch_matrix(torch.tensor(pos), torch.tensor(SLAB), k, ETA, periodic=PLANE) for k in kappa
    ]
    a = torch.tensor(alpha)
    reduced = ring_sums(
        *coupling_matrices(torch.tensor(pos), ETA, torch.tensor(SLAB), (3, 4, 1), periodic=PLANE),
        a,
        6,
    )[0]
    assert torch.allclose(
        reduced, ring_sums(full, torch.full((12,), 1 / 12, dtype=F64), a, 6)[0], rtol=1e-13, atol=0
    )


def _slab_system():
    pos = _slab_packing(4, 1.5 / ETA, 0.8 / ETA, 25)
    rng = np.random.default_rng(26)
    alpha, omega = (torch.tensor(rng.uniform(lo, hi, 4)) for lo, hi in ((0.1, 0.3), (0.5, 2.0)))
    return pos, alpha, omega


def test_slab_forces_and_stress_finite_differences():
    """Slab forces and stress against differences, 1e-8."""
    pos, alpha, omega = _slab_system()
    grid = (2, 3, 1)

    def f(x, c):
        matrices, weights = coupling_matrices(
            torch.tensor(x), ETA, torch.tensor(c), grid, periodic=PLANE
        )
        return energy(matrices, weights, alpha, omega).item()

    e, forces, stress = energy_forces_stress(
        torch.tensor(pos), alpha, omega, ETA, torch.tensor(SLAB), grid, periodic=PLANE
    )
    assert e.item() == pytest.approx(f(pos, SLAB), rel=1e-14)
    fd = -_central(lambda x: f(x, SLAB), pos, 1e-3)
    assert np.abs(forces.numpy() - fd).max() < 1e-8 * np.abs(fd).max()
    assert forces.sum(0).abs().max() < 1e-13 * forces.abs().max()

    def strained(eps):
        deform = np.eye(3) + (eps + eps.T) / 2
        return f(pos @ deform.T, SLAB @ deform.T)

    fd_stress = _central(strained, np.zeros((3, 3)), 1e-3) / abs(np.linalg.det(SLAB))
    assert np.abs(stress.numpy() - fd_stress).max() < 1e-8 * np.abs(fd_stress).max()
    assert torch.allclose(stress, stress.mT, rtol=0, atol=1e-15)


def test_slab_symmetries():
    """Rotations rotate, translations change nothing; the third row matters only through |det
    cell|."""
    pos, alpha, omega = _slab_system()

    def run(x, cell):
        return energy_forces_stress(
            torch.tensor(x), alpha, omega, ETA, torch.tensor(cell), (2, 3, 1), periodic=PLANE
        )

    e, forces, stress = run(pos, SLAB)
    c, s = math.cos(0.7), math.sin(0.7)
    about_normal = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    general = about_normal @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    moved = pos + np.array([[1, -2, 0], [0, 0, 0], [0, 3, 0], [-1, 0, 0]]) @ SLAB + [0, 0, 3.7]
    for rot in (about_normal, general):
        e2, forces2, stress2 = run(moved @ rot.T, SLAB @ rot.T)
        rot = torch.tensor(rot)
        assert abs(e2 - e) < 2e-15 * omega.sum()
        assert (forces2 - forces @ rot.mT).abs().max() < 1e-12 * forces.abs().max()
        assert (stress2 - rot @ stress @ rot.mT).abs().max() < 1e-12 * stress.abs().max()

    other = SLAB.copy()
    other[2] = [0.0, 0.0, 2 * np.linalg.det(SLAB) / np.linalg.det(SLAB[:2, :2])]
    e3, forces3, stress3 = run(pos, other)
    assert abs(e3 - e) < 1e-15 * abs(e)
    assert (forces3 - forces).abs().max() < 1e-15 * forces.abs().max()
    assert (2 * stress3 - stress).abs().max() < 1e-15 * stress.abs().max()


def test_slab_is_a_padded_cell_with_thick_vacuum():
    """Slab equals a 3D cell with thick vacuum, up to the images at 2 L_z."""
    pos, alpha, omega = _slab_system()
    cell = SLAB.copy()
    cell[2] = [0.0, 0.0, 48 / ETA]
    slab = energy_forces_stress(
        torch.tensor(pos), alpha, omega, ETA, torch.tensor(cell), (3, 3, 1), periodic=PLANE
    )
    bulk = energy_forces_stress(torch.tensor(pos), alpha, omega, ETA, torch.tensor(cell), (3, 3, 2))
    assert abs(slab[0] - bulk[0]) < 2e-15 * omega.sum()
    for a, b in zip(slab[1:], bulk[1:], strict=True):
        assert (a - b).abs().max() < 1e-13 * a.abs().max()


def test_open_directions_raise():
    pos = torch.tensor(_slab_packing(2, 1.0, 0.8 / ETA, 27))
    with pytest.raises(NotImplementedError):
        coupling_matrices(pos, ETA, torch.tensor(SLAB), periodic=(True, False, False))
    with pytest.raises(ValueError, match="1 point"):
        coupling_matrices(pos, ETA, torch.tensor(SLAB), (2, 2, 2), periodic=PLANE)
    finite = coupling_matrices(pos, ETA, torch.tensor(SLAB), periodic=(False,) * 3)
    assert torch.equal(finite[0][0], dipole_matrix(pos, ETA))
