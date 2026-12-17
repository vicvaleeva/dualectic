"""The atomic base A_nu(r_j) of Eq. eq:energy_coefficients.

A[j, beta, l^2 + l + mu] = sum_i w_i sum_L phi_{beta l mu}(r_i - r_j + L), atom j included, with
phi_{beta l mu}(u) = R_{beta l}(|u|) Y_l^mu(u^) of RadialBasis. cluster_base sums over a finite
system, reciprocal_base over the reciprocal lattice (direct sum, the reference). Units eta = 1;
phi^(eta) = eta^(3/2) phi^(1)(eta .). Differentiable to second order in positions, weights, cell
and eta; chunks of about _CHUNK numbers are recomputed in the backward (torch.utils.checkpoint).
"""

import math

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition.angular import spherical_harmonics
from dualectic.decomposition.basis import RadialBasis

_CHUNK = 2**22

# The cut |k| <= K_CUT eta: A converged to round-off relative to its largest entry.
K_CUT = 22.0


def _degrees(l_max: int, device: torch.device) -> Tensor:
    """Degree l of every flat harmonic index, [(l_max + 1)^2]."""
    return torch.arange(l_max + 1, device=device).repeat_interleave(
        2 * torch.arange(l_max + 1, device=device) + 1
    )


def _pair_sum(
    rows: Tensor, positions: Tensor, weights: Tensor, eta: float | Tensor, basis: RadialBasis
) -> Tensor:
    """sum_{i != j} w_i phi_nu(r_i - r_j) for pivots j in rows, [J, n_rad, (l_max + 1)^2].

    The pair i = j gets the vector (1, 1, 1) and weight 0 to keep derivatives finite.
    """
    own = rows[:, None] == torch.arange(positions.shape[0], device=positions.device)
    d = torch.where(own[..., None], 1.0, positions[None] - positions[rows, None])
    r = torch.linalg.norm(d, dim=-1)
    y = spherical_harmonics(basis.l_max, d)
    w = torch.where(own, 0.0, weights)
    return torch.cat(
        [
            torch.einsum(
                "ji,jib,jim->jbm", w, basis.radial(l, r, eta), y[..., l * l : (l + 1) ** 2]
            )
            for l in range(basis.l_max + 1)
        ],
        dim=-1,
    )


def cluster_base(
    positions: Tensor, weights: Tensor, basis: RadialBasis, eta: float | Tensor = 1.0
) -> Tensor:
    """A_nu(r_j) = sum_i w_i phi_nu(r_i - r_j), i = j included, of a finite system.

    positions [N, 3], weights [N] -> [N, n_rad, (l_max + 1)^2]. Coincident distinct atoms give NaN.
    """
    n = positions.shape[0]
    width = (basis.n_rad + basis.l_max + 1) * (basis.l_max + 1)
    rows = torch.arange(n, device=positions.device).split(max(1, _CHUNK // (n * width)))
    a = torch.cat(
        [
            checkpoint(
                _pair_sum,
                r,
                positions,
                weights,
                eta,
                basis,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for r in rows
        ]
    )
    origin = basis.radial(0, positions.new_zeros(1), eta)[0] / math.sqrt(4 * math.pi)
    self_term = weights[:, None] * origin
    return torch.cat([a[..., :1] + self_term[..., None], a[..., 1:]], dim=-1).to(positions.dtype)


def _half_lattice(cell: Tensor, k_max: float) -> Tensor:
    """Integer n != 0, first nonzero entry positive, |2
    pi n cell^-T| <= k_max, [K, 3]; float64 selection."""
    with torch.no_grad():
        recip = 2 * math.pi * torch.linalg.inv(cell.double()).mT
        reach = [math.floor(k_max * float(a) / (2 * math.pi)) for a in cell.double().norm(dim=1)]
        n23 = torch.cartesian_prod(
            *(torch.arange(-r, r + 1, device=cell.device, dtype=torch.float64) for r in reach[1:])
        )
        out = []
        for n1 in range(reach[0] + 1):
            m = torch.cat([n23.new_full((n23.shape[0], 1), n1), n23], dim=1)
            keep = ((m @ recip) ** 2).sum(-1) <= k_max * k_max
            if n1 == 0:
                keep &= (m[:, 1] > 0) | ((m[:, 1] == 0) & (m[:, 2] > 0))
            out.append(m[keep])
    return torch.cat(out)


def _k_sum(
    m: Tensor,
    recip: Tensor,
    positions: Tensor,
    weights: Tensor,
    eta: float | Tensor,
    basis: RadialBasis,
    deg: Tensor,
) -> tuple[Tensor, Tensor]:
    """Re sum_k (-i)^l R-hat_{beta l}(k) Y_l^mu(k^) S(k)
    exp(-i k.r_j) over m [K, 3]: even and odd columns."""
    k = m @ recip
    kn = torch.linalg.norm(k, dim=-1)
    rh = torch.stack([basis.radial_hat(l, kn, eta) for l in range(basis.l_max + 1)], dim=-1)
    sign = 1 - 2 * ((deg // 2) % 2)
    f = rh[..., deg] * (sign * spherical_harmonics(basis.l_max, k))[:, None, :]
    phase = k @ positions.mT
    c, s = phase.cos(), phase.sin()
    sc, ss = (c @ weights)[:, None], (s @ weights)[:, None]
    re, im = sc * c + ss * s, ss * c - sc * s
    odd = (deg % 2).bool()
    return re.mT @ f[..., ~odd].flatten(1), im.mT @ f[..., odd].flatten(1)


def reciprocal_base(
    positions: Tensor,
    weights: Tensor,
    cell: Tensor,
    basis: RadialBasis,
    eta: float | Tensor = 1.0,
    k_cut: float = K_CUT,
) -> Tensor:
    """A_nu(r_j) = (1/Omega) sum_k phi-hat_nu(k) S(k)
    exp(-i k.r_j), |k| <= k_cut eta, k = 0 included.

    Eq. eq:energy_coefficients; cell rows are lattice vectors; returns [N, n_rad, (l_max + 1)^2].
    phi-hat_nu(k) = 4 pi (-i)^l R-hat_{beta l}(k) Y_l^mu(k^), S(k) = sum_i w_i exp(i k.r_i). Over
    one of each pair +-k, twice: (-1)^(l/2) Re[...] for even l, (-1)^((l-1)/2) Im[...] for odd l. At
    k = 0 only l = 0: sqrt(4 pi) R-hat_{beta 0}(0) sum_i w_i / Omega.
    """
    n, dtype = positions.shape[0], positions.dtype
    deg = _degrees(basis.l_max, positions.device)
    recip = 2 * math.pi * torch.linalg.inv(cell).mT
    lattice = _half_lattice(cell, k_cut * float(torch.as_tensor(eta).detach())).to(dtype)
    even, odd = 0, 0
    for m in lattice.split(max(1, _CHUNK // (n + basis.n_rad * deg.numel()))):
        x, y = checkpoint(
            _k_sum,
            m,
            recip,
            positions,
            weights,
            eta,
            basis,
            deg,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        even, odd = even + x, odd + y
    a = torch.cat([even.view(n, basis.n_rad, -1), odd.view(n, basis.n_rad, -1)], -1)
    a = a[..., torch.argsort(torch.cat([torch.nonzero(deg % 2 == p)[:, 0] for p in (0, 1)]))]
    volume = torch.linalg.det(cell).abs()
    zero = math.sqrt(4 * math.pi) * basis.radial_hat(0, positions.new_zeros(1), eta)[0]
    a = 8 * math.pi * a / volume
    first = a[..., :1] + (zero * weights.sum() / volume)[:, None]
    return torch.cat([first, a[..., 1:]], dim=-1).to(dtype)
