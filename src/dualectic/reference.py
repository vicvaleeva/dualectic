"""The pseudo-MBD reference: the energy of Eq. eq:mbd_sum by diagonalisation, and the exact ring
sums E_n[psi_n] = Tr_Omega[(W T)^n] of Lemma lem:cycles_from_stars, finite and periodic.

Matrices are 3N x 3N, row 3 i + a for atom i and component a. A crystal (cell rows a_i) uses
Bloch matrices T(kappa)_ij = sum_L T_eta(r_i - r_j + L) exp(-i kappa.L) on a shifted
Monkhorst-Pack grid, averaged over the grid; kappa is fractional in the reciprocal basis b_i
(a_i.b_j = 2 pi delta_ij). alpha_j(i omega) = alpha_j omega_j^2 / (omega_j^2 + omega^2);
A0 = diag(alpha_j) x I_3, F = diag(omega_j) x I_3, M = A0^(1/2) T A0^(1/2), C = F (I - M) F.

Periodic flags (p_1, p_2, p_3) refer to the cell rows. All three: crystal. None
(or cell None): finite. Exactly two (slab): plane lattice of rows a, b, area A =
|a x b|, normal n, and T(kappa)_ij = (1/A) sum_G exp(i p.rho_ij) integral dq_z /
(2 pi) T-hat_eta(p + q_z n) exp(i q_z z_ij), p = kappa + G, z = n.r; the third
row enters only through |det cell|. One periodic direction is not implemented.

Work in float64; float32 inputs return float32.
"""

import math

import torch
from torch import Tensor

from dualectic.decomposition.basis import gauss_legendre
from dualectic.decomposition.coupling import coupling, radial_hat

Periodic = tuple[bool, bool, bool]
_BULK = (True, True, True)


def kgrid(
    n: tuple[int, int, int], dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> tuple[Tensor, Tensor]:
    """Shifted Monkhorst-Pack kappa = sum_i ((2 m_i + 1) / (2 n_i)) b_i, reduced by time reversal.

    Fractional kappa [K, 3] and weights [K] summing to 1; kappa = 0 never occurs. Of kappa and
    -kappa one is kept with twice the weight.
    """
    size = torch.tensor(n, device=device)
    m = torch.cartesian_prod(*(torch.arange(k, device=device) for k in n))
    stride = torch.tensor([n[1] * n[2], n[2], 1], device=device)
    own, partner = (m * stride).sum(-1), ((size - 1 - m) * stride).sum(-1)
    keep = own <= partner
    weights = (2 - (own == partner)[keep].to(dtype)) / math.prod(n)
    return (2 * m[keep] + 1).to(dtype) / (2 * size), weights


def _wave_vectors(cell: Tensor, kappa: Tensor, k_cut: float) -> tuple[Tensor, Tensor, bool]:
    """q = kappa + G [NG, 3] with |q| <= k_cut, and the volume Omega = |det cell| per vector.

    If 2 kappa is in the reciprocal lattice, only one of each pair +-q is returned, real = True.
    """
    recip = 2 * math.pi * torch.linalg.inv(cell).mT
    with torch.no_grad():
        reach = (k_cut / (2 * math.pi) * cell.norm(dim=1)).tolist()
        box = [
            torch.arange(math.floor(-k - r), math.ceil(-k + r) + 1, device=cell.device)
            for k, r in zip(kappa.tolist(), reach, strict=True)
        ]
        f = kappa + torch.cartesian_prod(*box).to(kappa.dtype)
        keep = ((f @ recip) ** 2).sum(-1) <= k_cut**2
        real = bool((2 * kappa == (2 * kappa).round()).all())
        if real:
            h = (2 * f).round().long()
            base = 2 * h.abs().max() + 1
            keep &= (h[:, 0] * base + h[:, 1]) * base + h[:, 2] > 0
    return f[keep] @ recip, torch.linalg.det(cell).abs(), real


def _nodes(p: Tensor, k_cut: float, extent: float) -> Tensor:
    """Gauss-Legendre node counts in s for the q_z integral of _slab_vectors at in-plane p [NG].

    16 + 8 s_max + (0.5 + 0.05 s_max) Q extent, rounded up to a multiple of 4, with
    Q = (k_cut^2 - p^2)^(1/2) and s_max = asinh(Q / p).
    """
    big = (k_cut * k_cut - p * p).sqrt()
    s = torch.asinh(big / p)
    return 4 * torch.ceil((16 + 8 * s + (0.5 + 0.05 * s) * big * extent) / 4).long()


def _slab_vectors(
    positions: Tensor, cell: Tensor, kappa: Tensor, k_cut: float, periodic: Periodic
) -> tuple[Tensor, Tensor, bool]:
    """q = p + q_z n [NQ, 3] and volumes [NQ] such that sum_q T-hat(q) exp(i q.r) / volume is the
    plane-lattice sum.

    p = kappa + G, |p| < k_cut; q_z = p sinh(s), s in [-s_max, s_max], with _nodes nodes. If
    2 kappa is in the plane reciprocal lattice, only q_z > 0 is returned and real = True.
    """
    a = cell[torch.tensor(periodic, device=cell.device)]
    normal = torch.linalg.cross(a[0], a[1])
    area = normal.norm()
    normal = normal / area
    recip = 2 * math.pi * torch.linalg.solve(a @ a.mT, a)
    k = kappa[torch.tensor(periodic, device=kappa.device)]
    with torch.no_grad():
        reach = (k_cut / (2 * math.pi) * a.norm(dim=1)).tolist()
        box = [
            torch.arange(math.floor(-c - r), math.ceil(-c + r) + 1, device=cell.device)
            for c, r in zip(k.tolist(), reach, strict=True)
        ]
        f = k + torch.cartesian_prod(*box).to(kappa.dtype)
        f = f[((f @ recip) ** 2).sum(-1) < k_cut**2]
        z = positions @ normal
        counts = _nodes((f @ recip).norm(dim=-1), k_cut, float(z.max() - z.min()))
        real = bool((2 * k == (2 * k).round()).all())
    p = f @ recip
    q, volume = [], []
    for n in counts.unique().tolist():
        x, w = gauss_legendre((-1.0, 1.0), n, p.dtype, p.device)
        if real:
            x, w = x[n // 2 :], w[n // 2 :]
        pg = p[counts == n]
        pn = pg.norm(dim=-1, keepdim=True)
        s_max = torch.asinh((k_cut * k_cut - pn * pn).sqrt() / pn)
        q.append((pg[:, None] + (pn * torch.sinh(s_max * x))[..., None] * normal).reshape(-1, 3))
        volume.append(2 * math.pi * area / (s_max * w * pn * torch.cosh(s_max * x)).reshape(-1))
    return torch.cat(q), torch.cat(volume), real


_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _blocks(q: Tensor, positions: Tensor, t: Tensor, real: bool) -> list[Tensor]:
    """Blocks (a, b) of _PAIRS, [N, N] each, of bloch_matrix from the vectors q."""
    k2 = (q * q).sum(-1)
    phase = q @ positions.mT
    c, s = phase.cos(), phase.sin()
    out = []
    for a, b in _PAIRS:
        d = (t * (3 * q[:, a] * q[:, b] - (k2 if a == b else 0)))[:, None]
        dc = d * c
        m = c.mT @ dc + s.mT @ (d * s)
        if not real:
            x = s.mT @ dc
            m = torch.complex(m, x - x.mT)
        out.append(m)
    return out


def _first_order(pairs: list[Tensor], q: Tensor, positions: Tensor, t: Tensor) -> Tensor:
    """A scalar with the gradient of Re sum_ab <P_ab, B_ab> in q, positions and t; B_ab the blocks
    of _blocks, P_ab [N, N] Hermitian.

    B_ab[i, j] = sum_q d_q exp(i (phi_qi - phi_qj)), phi = q.r, d as in _blocks: with w_qi =
    exp(i phi_qi) (exp(-i phi_q) P_ab)_i the derivatives are Re sum_i w_qi in d_q and -2 d_q
    Im w_qi in phi_qi, held fixed here and multiplied by d and phi.
    """
    phase = q @ positions.mT
    k2 = (q * q).sum(-1)
    d = [t * (3 * q[:, a] * q[:, b] - (k2 if a == b else 0)) for a, b in _PAIRS]
    with torch.no_grad():
        u = torch.polar(torch.ones_like(phase), phase)
        in_phase, in_d = 0, []
        for p, dab in zip(pairs, d, strict=True):
            w = u * (u.conj() @ p.to(u.dtype))
            in_d.append(w.sum(1).real)
            in_phase = in_phase - 2 * dab[:, None] * w.imag
        del u, w
    return (in_phase * phase).sum() + sum((g * x).sum() for g, x in zip(in_d, d, strict=True))


def _chunks(
    positions: Tensor,
    cell: Tensor,
    kappa: Tensor,
    eta: float | Tensor,
    k_cut: float,
    periodic: Periodic,
) -> list[tuple[Tensor, Tensor, bool]]:
    """The vectors q of bloch_matrix with their weights T-hat_eta(q) / (q^2 Omega), in chunks of
    max(3 N, 2048), and whether the matrix is real."""
    if sum(periodic) == 3:
        q, volume, real = _wave_vectors(cell, kappa, k_cut * float(eta))
    elif sum(periodic) == 2:
        q, volume, real = _slab_vectors(positions, cell, kappa, k_cut * float(eta), periodic)
    else:
        raise NotImplementedError(
            f"Bloch matrices with {sum(periodic)} periodic directions are not implemented"
        )
    k2 = (q * q).sum(-1)
    t = (2 if real else 1) * radial_hat(k2.sqrt(), eta) / (k2 * volume)
    size = max(3 * positions.shape[0], 2048)
    return [(qc, tc, real) for qc, tc in zip(q.split(size), t.split(size), strict=True)]


def bloch_matrix(
    positions: Tensor,
    cell: Tensor,
    kappa: Tensor,
    eta: float | Tensor,
    k_cut: float = 12.0,
    periodic: Periodic = _BULK,
) -> Tensor:
    """T(kappa)_ij = (1/Omega) sum_G T-hat_eta(q) exp(i
    q.(r_i - r_j)), q = kappa + G, |q| <= k_cut eta.

    Definition def:damped_dipole_coupling. positions [N, 3], cell [3, 3], fractional kappa [3] not
    in the reciprocal lattice; slabs use _slab_vectors. NotImplementedError for one periodic
    direction. With u = c - i s = exp(-i q.r_i), blocks are c^T D c + s^T D s + i (X - X^T), X = s^T
    D c, D = diag(T-hat_ab(q)). Real symmetric if 2 kappa is in the reciprocal lattice, else
    Hermitian. No self term: the sum reproduces T_eta(0) = 0. Chunks of max(3 N, 2048) vectors.
    """
    n = positions.shape[0]
    block = [0] * len(_PAIRS)
    for qc, tc, real in _chunks(positions, cell, kappa, eta, k_cut, periodic):
        block = [x + y for x, y in zip(block, _blocks(qc, positions, tc, real), strict=True)]
    block = dict(zip(_PAIRS, block, strict=True))
    rows = torch.stack(
        [torch.stack([block[min(a, b), max(a, b)] for b in range(3)]) for a in range(3)]
    )
    return rows.permute(2, 0, 3, 1).reshape(3 * n, 3 * n)


def dipole_matrix(positions: Tensor, eta: float | Tensor) -> Tensor:
    """3N x 3N matrix with blocks T_eta(r_i - r_j)
    (Definition def:damped_dipole_coupling); T_eta(0) = 0."""
    n = positions.shape[0]
    blocks = coupling(positions[:, None] - positions[None, :], eta)
    return blocks.transpose(1, 2).reshape(3 * n, 3 * n)


def _kpoints(
    grid: tuple[int, int, int], periodic: Periodic, dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    """kgrid(grid), which must have one point along every non-periodic direction."""
    if any(n != 1 for n, p in zip(grid, periodic, strict=True) if not p):
        raise ValueError(f"grid {grid} must have 1 point along the non-periodic directions")
    return kgrid(grid, dtype, device)


def coupling_matrices(
    positions: Tensor,
    eta: float | Tensor,
    cell: Tensor | None = None,
    grid: tuple[int, int, int] = (1, 1, 1),
    k_cut: float = 12.0,
    periodic: Periodic = _BULK,
) -> tuple[list[Tensor], Tensor]:
    """Matrices T and weights: [dipole_matrix] with weight
    1 if finite, else Bloch matrices on kgrid(grid).

    ValueError if grid has more than one point along a non-periodic direction.
    """
    if cell is None or not any(periodic):
        return [dipole_matrix(positions, eta)], positions.new_ones(1)
    kappa, weights = _kpoints(grid, periodic, positions.dtype, positions.device)
    return [bloch_matrix(positions, cell, k, eta, k_cut, periodic) for k in kappa], weights


def _oscillator(t: Tensor, alpha: Tensor, omega: Tensor) -> Tensor:
    """C = F (I - M) F = F^2 - (F A0^(1/2)) T (F A0^(1/2))."""
    c = (omega * alpha.sqrt()).repeat_interleave(3)
    out = -c[:, None] * t * c[None, :]
    out.diagonal().add_((omega * omega).repeat_interleave(3))
    return out


def _check_definite(lam: Tensor, k: int) -> None:
    """Raise ValueError if C (so I - M) is not positive definite at k-point k."""
    if lam[0] <= 0:
        raise ValueError(
            f"I - M is not positive definite at k-point {k}: the lowest eigenvalue of "
            f"C = F (I - M) F is {lam[0].item():.3e}. The coupled oscillators are unstable and "
            "the pseudo-MBD energy does not exist; reduce the polarizabilities or increase 1/eta."
        )


def energy(matrices: list[Tensor], weights: Tensor, alpha: Tensor, omega: Tensor) -> Tensor:
    """Pseudo-MBD energy per cell E = (1/2) sum_p sqrt(lambda_p(C)) - (3/2) sum_j omega_j.

    Equals (1/(2 pi)) integral_0^inf Tr_Omega ln(I - A(i omega) T) d omega (Eq. eq:mbd_sum),
    averaged over the k-points with their weights; eigenvalues only. alpha, omega [N]: static
    polarizabilities and frequencies. ValueError if I - M is not positive definite.
    """
    total = 0
    for k, (t, w) in enumerate(zip(matrices, weights, strict=True)):
        lam = torch.linalg.eigvalsh(_oscillator(t, alpha, omega))
        _check_definite(lam, k)
        total = total + w * lam.sqrt().sum()
    return total / 2 - 1.5 * omega.sum()


def ring_sums(
    matrices: list[Tensor], weights: Tensor, w: Tensor, n_max: int
) -> tuple[Tensor, Tensor]:
    """E_n[psi_n] = Tr_Omega[(W T)^n] for n = 2..n_max (Eq. eq:trace_is_ring_energy), [n_max - 1],
    and [min mu, max mu] [2], mu the eigenvalues of W^(1/2) T W^(1/2), w [N] > 0.

    With w = alpha the interval is the spectrum of M at omega
    = 0; the ring series converges only inside (-1, 1).
    """
    s = w.sqrt().repeat_interleave(3)
    sums, ends = 0, []
    for t, wk in zip(matrices, weights, strict=True):
        mu = torch.linalg.eigvalsh(s[:, None] * t * s[None, :])
        sums = sums + wk * mu.expand(n_max, -1).cumprod(0)[1:].sum(-1)
        ends.append(mu[[0, -1]])
    ends = torch.stack(ends)
    return sums, torch.stack([ends[:, 0].min(), ends[:, 1].max()])


def energy_forces_stress(
    positions: Tensor,
    alpha: Tensor,
    omega: Tensor,
    eta: float | Tensor,
    cell: Tensor | None = None,
    grid: tuple[int, int, int] = (1, 1, 1),
    k_cut: float = 12.0,
    periodic: Periodic = _BULK,
    stress: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Energy of energy(), forces -dE/dr_i [N, 3] and
    stress (1/Omega) dE/d strain [3, 3] (None if finite or not stress).

    For a slab the normal components are the virial of the open direction. From C = V diag(lambda)
    V^H, W = (1/4) C^(-1/2) gives dE = Tr[W dC] = -Tr[G dT], G = (F A0^(1/2)) W (F A0^(1/2)).
    Finite: autograd differentiates Tr[G T(positions)]. Periodic: _first_order, one k-point and
    one chunk of vectors at a time, so that about four matrices are held at once. ValueError as
    energy().
    """
    x = positions.detach().requires_grad_()
    strain = torch.zeros(3, 3, dtype=x.dtype, device=x.device, requires_grad=stress)
    wrt = (x, strain) if stress else (x,)
    finite = cell is None or not any(periodic)
    kappa, weights = (
        ([None], x.new_ones(1)) if finite else _kpoints(grid, periodic, x.dtype, x.device)
    )
    scale = (omega * alpha.sqrt()).repeat_interleave(3)
    n = x.shape[0]
    total, gx, gs = 0, 0, 0
    for k, (kk, w) in enumerate(zip(kappa, weights, strict=True)):
        deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
        y = x @ deform.mT
        with torch.no_grad():
            t = dipole_matrix(y, eta) if finite else bloch_matrix(y, cell, kk, eta, k_cut, periodic)
            c = _oscillator(t, alpha, omega)
            del t
            lam, v = torch.linalg.eigh(c)
            del c
            _check_definite(lam, k)
            total = total + w * lam.sqrt().sum()
            g = (v * lam.rsqrt()) @ v.mH
            del v
            g = g.mul_(scale[:, None]).mul_(scale[None, :]).mul_(-w / 4).view(n, 3, n, 3)
        if finite:
            part = (g.view(3 * n, 3 * n) * dipole_matrix(y, eta)).sum()
            dx, *ds = torch.autograd.grad(part, wrt)
        else:
            # Tr[G T] by blocks: T has the block (min(a, b), max(a, b)) at (a, b)
            pairs = [g[:, a, :, b] if a == b else g[:, a, :, b] + g[:, b, :, a] for a, b in _PAIRS]
            del g
            dx, ds = 0, [0] * stress
            for qc, tc, _ in _chunks(y, cell @ deform.mT, kk, eta, k_cut, periodic):
                part = _first_order(pairs, qc, y, tc)
                px, *ps = torch.autograd.grad(part, wrt, retain_graph=True)
                del part
                dx, ds = dx + px, [a + b for a, b in zip(ds, ps, strict=True)]
        gx, gs = gx + dx, gs + sum(ds)
    e = (total / 2 - 1.5 * omega.sum()).detach()
    return e, -gx, None if finite or not stress else gs / torch.linalg.det(cell).abs()
