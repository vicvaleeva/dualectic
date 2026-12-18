"""The ring energies E_n of the model and the long-range energy for equal frequencies.

E_n[psi] is the n-body sum of Eq. eq:n_body_energy_init with the ring kernel psi_n of
Eq. eq:ring_kernel, E_n[psi_n] = Tr_Omega[(W T)^n] (Lemma lem:cycles_from_stars): per cell for a
crystal, the plain sum for a finite system.

Order 2 is the exact pair term, psi_2(u) = ||T_eta(u)||_F^2 = 6 D(eta u)^2 / u^6, psi_2(0) = 0.
Orders 3 and above are decomposed: site sums of Eq. eq:energy_coefficients or eq:compressed_energy
from an atomic base, coefficients in units eta = 1, c^(eta) = eta^(3(n+1)/2) c^(1).

With alpha_j(i omega) = alpha_j omega0^2 / (omega0^2 + omega^2) and Taylor weights 1/n
(Eq. eq:mbd_sum_rings): E^(n) = -(omega0 kappa_n / (2 pi n)) E_n[psi_n] at w = alpha.
Scaling: E_LR^(eta)(r, cell, alpha) = E_LR^(1)(eta r, eta cell, eta^3 alpha).
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition.angular import Channel
from dualectic.decomposition.basis import gauss_legendre
from dualectic.decomposition.coupling import coupling
from dualectic.kernels import Fused, backend, warp
from dualectic.kernels.contraction import site_sums
from dualectic.longrange.contract import PairChannel, contract, contract_cp

_CHUNK = 2**22

# The cut |k| <= PAIR_K_CUT eta of the reciprocal pair sum; psi_2-hat(k) decays like
# k^2 exp(-k^2 / (8 eta^2)), so E_2 is converged to round-off at this cut.
PAIR_K_CUT = 18.0

# Gauss-Legendre panels in tau = tan(theta) on [0, 1] for pair_kernel_hat.
_TAU_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0)
_TAU_NODES = 16


def kappa(n: int) -> float:
    """kappa_n = sqrt(pi) Gamma(n - 1/2) / (2 Gamma(n)) = int_0^inf (1 + x^2)^-n dx."""
    return math.sqrt(math.pi) * math.exp(math.lgamma(n - 0.5) - math.lgamma(n)) / 2


def pair_kernel_hat(k: Tensor, eta: float | Tensor = 1.0) -> Tensor:
    """psi_2-hat(k) = int psi_2(u) exp(-i k.u) du at k >= 0; psi_2-hat(0) = (16/3) sqrt(pi/2) eta^3.

    From D(x) / x^5 = (8 / (3 sqrt(pi))) int_0^1 s^4 exp(-s^2 x^2) ds, in polar (s, t) with
    b = k^2 / 4, A = 1 + tau^2: psi_2-hat(k) = (128 / (3 pi)) int_0^1 tau^4 A^-5 pi^(3/2)
    [exp(-b/A) (5/2 A^(3/2) - 15 b A^(1/2)) + 16 sqrt(pi) b^(3/2) erfc(sqrt(b/A))] d tau, by
    Gauss-Legendre panels. psi_2-hat^(eta)(k) = eta^3 psi_2-hat^(1)(k / eta).
    """
    tau, w = gauss_legendre(_TAU_EDGES, _TAU_NODES, dtype=k.dtype, device=k.device)
    a = 1 + tau * tau
    x = (k / eta)[..., None] / 2
    b = x * x
    h = torch.exp(-b / a) * (2.5 * a - 15 * b) * a.sqrt() + 16 * math.sqrt(math.pi) * b * x * (
        torch.erfc(x / a.sqrt())
    )
    return eta**3 * (128 * math.sqrt(math.pi) / 3) * (h * (w * tau**4 / a**5)).sum(-1)


def _lattice(cell: Tensor, k_max: float) -> Tensor:
    """Integer m with |2 pi m cell^-T| <= k_max, m = 0 included, [K, 3] in the dtype of cell."""
    with torch.no_grad():
        recip = 2 * math.pi * torch.linalg.inv(cell.double()).mT
        reach = [math.floor(k_max * float(a) / (2 * math.pi)) for a in cell.double().norm(dim=1)]
        m = torch.cartesian_prod(
            *(torch.arange(-r, r + 1, device=cell.device, dtype=torch.float64) for r in reach)
        )
        m = m[((m @ recip) ** 2).sum(-1) <= k_max * k_max]
    return m.to(cell.dtype)


def _k_sum(
    m: Tensor, recip: Tensor, positions: Tensor, weights: Tensor, eta: float | Tensor
) -> Tensor:
    """sum_k psi_2-hat(k) |S(k)|^2 over k = m recip."""
    k = m @ recip
    phase = k @ positions.mT
    s2 = (phase.cos() @ weights) ** 2 + (phase.sin() @ weights) ** 2
    return pair_kernel_hat(torch.linalg.norm(k, dim=-1), eta) @ s2


def _pair_sum(positions: Tensor, weights: Tensor, eta: float | Tensor) -> Tensor:
    """sum_{i, j} w_i w_j psi_2(r_i - r_j) of a finite
    system (i = j terms vanish with finite derivatives)."""
    t = coupling(positions[:, None] - positions[None, :], eta)
    return weights @ (t * t).sum((-2, -1)) @ weights


def pair_energy(
    positions: Tensor,
    weights: Tensor,
    eta: float | Tensor = 1.0,
    cell: Tensor | None = None,
    k_cut: float = PAIR_K_CUT,
) -> Tensor:
    """E_2[psi_2] = sum_j w_j sum_i sum_L w_i psi_2(r_i - r_j + L), the exact pair term.

    Finite system: direct sum. Cell (rows lattice vectors): (1/Omega) sum_k psi_2-hat(k) |S(k)|^2,
    |k| <= k_cut eta, k = 0 included (Eq. eq:n_body_energy_recip, n = 2). Differentiable in
    positions, weights, cell and eta; checkpointed chunks of about _CHUNK phases.
    """
    if cell is None:
        return _pair_sum(positions, weights, eta)
    recip = 2 * math.pi * torch.linalg.inv(cell).mT
    m = _lattice(cell, k_cut * float(torch.as_tensor(eta).detach()))
    total = 0
    for chunk in m.split(max(1, _CHUNK // positions.shape[0])):
        total = total + checkpoint(
            _k_sum,
            chunk,
            recip,
            positions,
            weights,
            eta,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return total / torch.linalg.det(cell).abs()


def ring_energy(
    base: Tensor,
    weights: Tensor,
    channels: list[Channel] | list[PairChannel],
    coefficients: list[Tensor] | list[list[Tensor]],
    eta: float | Tensor = 1.0,
    fused: Fused = False,
    generated: bool = False,
) -> Tensor:
    """Decomposed E_n = eta^(3(n+1)/2) sum_j w_j site_j (Eqs. eq:energy_coefficients,
    eq:compressed_energy), n = len(channels[0].degrees) + 1.

    base [N, n_rad, (l_max + 1)^2] at eta; channels of angular.channels or contract.pair_channels;
    coefficients either tensors c^sigma (contract) or CP factors U^{sigma,m} (contract_cp). fused
    True or "warp" computes CP site sums by K2 (kernels.contraction or contraction_warp),
    generated by kernels.rings_warp where it takes the channels (rings_warp.supports), all
    differentiable once in the base; c^sigma ignore both, orders above 5 ignore fused.
    """
    order = len(channels[0].degrees) + 1
    site = ring_sites(base, channels, coefficients, fused, generated)
    return eta ** (1.5 * (order + 1)) * (weights * site).sum()


def ring_sites(
    base: Tensor,
    channels: list[Channel] | list[PairChannel],
    coefficients: list[Tensor] | list[list[Tensor]],
    fused: Fused = False,
    generated: bool = False,
) -> Tensor:
    """Site sums site_j [N] of ring_energy."""
    fused = backend(fused)
    if isinstance(coefficients[0], Tensor):
        return contract(base, channels, coefficients)
    if isinstance(channels[0], PairChannel) and len(channels[0].degrees) > 4:
        fused = False  # those kernels take halves of at most two variables
    if generated and warp("rings_warp", base.device).supports(channels):
        return warp("rings_warp", base.device).site_sums(base, channels, coefficients)
    if fused == "warp":
        return warp("contraction_warp", base.device).site_sums(base, channels, coefficients)
    if fused:
        return site_sums(base, channels, coefficients)
    return contract_cp(base, channels, coefficients)


def long_range_energy(
    positions: Tensor,
    alpha: Tensor,
    omega0: float | Tensor,
    eta: float | Tensor,
    base: Tensor,
    rings: Sequence[tuple[list[Channel] | list[PairChannel], list[Tensor] | list[list[Tensor]]]],
    cell: Tensor | None = None,
) -> Tensor:
    """E_LR = sum_n -(omega0 kappa_n / (2 pi n)) E_n[psi_n] at w = alpha (Eq. eq:mbd_sum_rings).

    Pair term n = 2 plus the decomposed orders of rings. base is the atomic base of alpha at eta.
    Differentiable in positions, alpha, omega0, eta and cell.
    """
    e = -omega0 * kappa(2) / (4 * math.pi) * pair_energy(positions, alpha, eta, cell)
    for channels, coefficients in rings:
        n = len(channels[0].degrees) + 1
        e = e - omega0 * kappa(n) / (2 * math.pi * n) * ring_energy(
            base, alpha, channels, coefficients, eta
        )
    return e
