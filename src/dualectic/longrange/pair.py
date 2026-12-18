"""The exact pair term E_2[psi_2] of a periodic cell on a mesh, O(N log N).

E_2[psi_2] = sum_j w_j sum_i sum_L w_i psi_2(r_i - r_j + L) = (1/Omega) sum_k psi_2-hat(k) |S(k)|^2
(Eq. eq:n_body_energy_recip, n = 2), S(k) = sum_j w_j exp(i k.r_j). Twin: rings.pair_energy.
Units eta = 1 inside: E_2^(eta)(r, cell, w) = eta^6 E_2^(1)(eta r, eta cell, w).

Smooth particle-mesh Ewald (U. Essmann et al., J. Chem. Phys. 103, 8577 (1995); algorithm only)
for the whole kernel, no real-space part: psi_2-hat is negligible beyond rings.PAIR_K_CUT. In the
mesh coordinates of mesh.py, with Euler factor R_P(m) (spectra._euler),

    E_2 ~ (1/Omega) sum_m psi_2-hat(k_m) |Q-hat(m)|^2 / R_P(m)^2 + c sum_j w_j^2,
    c = (1/Omega) sum_m psi_2-hat(k_m) (1 - R_2P(m) / R_P(m)^2),

where c removes the mean self-alias of each atom (M_P-hat^2 = M_2P-hat) and changes no force.
psi_2-hat^(1) comes from a quintic Hermite table (rings.pair_kernel_hat), C^2 in k, so energy,
forces and stress are twice differentiable. Everything runs in float64; the result is cast to
the dtype of positions.
"""

from functools import cache

import numpy as np
import torch
from torch import Tensor

from dualectic.kernels import warp
from dualectic.kernels.spread import spread
from dualectic.longrange import meshplan
from dualectic.longrange.meshplan import Plan, counts
from dualectic.longrange.rings import PAIR_K_CUT, pair_kernel_hat
from dualectic.longrange.spectra import _euler, _frequencies, _wavenumbers
from dualectic.memory import cached

SPACING = 0.15  # mesh spacing along every lattice vector, in units of 1/eta
ORDER = 14  # spline order P
_DK = 0.0125  # spacing of the knots of the kernel table, in units of eta
_F64 = torch.float64


@cache
def _table(device: torch.device) -> Tensor:
    """[n, 6] coefficients of t^e, 0 <= t < 1, of the quintic Hermite interpolant of psi_2-hat^(1)
    on [i, i + 1] _DK, i < PAIR_K_CUT / _DK; derivatives by autograd, also under no_grad.
    """
    with torch.inference_mode(False), torch.enable_grad():
        k = (torch.arange(round(PAIR_K_CUT / _DK) + 1, dtype=_F64) * _DK).requires_grad_()
        f = pair_kernel_hat(k)
        (d,) = torch.autograd.grad(f.sum(), k, create_graph=True)
        (s,) = torch.autograd.grad(d.sum(), k)
        f, d, s = f.detach(), d.detach() * _DK, s * _DK**2
        df = f[1:] - f[:-1]
        d0, d1, s0, s1 = d[:-1], d[1:], s[:-1], s[1:]
        c = [
            f[:-1],
            d0,
            s0 / 2,
            10 * df - 6 * d0 - 4 * d1 - 1.5 * s0 + 0.5 * s1,
            -15 * df + 8 * d0 + 7 * d1 + 1.5 * s0 - s1,
            6 * df - 3 * (d0 + d1) - 0.5 * (s0 - s1),
        ]
        return torch.stack(c, -1).to(device)


def _kernel(k2: Tensor) -> Tensor:
    """psi_2-hat^(1)(k) at k^2 = k2 from the table; 0 beyond PAIR_K_CUT."""
    table = _table(k2.device)
    pos = k2 > 0
    x = torch.where(pos, k2, 1.0).sqrt() / _DK
    i = x.detach().floor().long()
    inside = i < len(table)
    c = table[torch.where(inside, i, 0)]
    t = x - i
    v = c[..., 5]
    for e in range(4, -1, -1):
        v = torch.addcmul(c[..., e], v, t)
    return torch.where(inside, torch.where(pos, v, table[0, 0]), 0.0)


@cached(2)  # the meshes of two cells
def _tables(shape: tuple[int, int, int], order: int, device: torch.device) -> tuple[Tensor, ...]:
    """n(m) / R_P(m)^2 and n(m) (1 - R_2P(m) / R_P(m)^2) on the rfftn half spectrum, float64.

    n(m) is the number of frequencies m stands for (1 or 2).
    """
    ms = [_frequencies(k, a == 2) for a, k in enumerate(shape)]
    r = [_euler(order, k, m) ** -2 for k, m in zip(shape, ms, strict=True)]
    alias = [_euler(2 * order, k, m) for k, m in zip(shape, ms, strict=True)]
    count = np.full(len(ms[2]), 2.0)
    count[0] = 1
    if shape[2] % 2 == 0:
        count[-1] = 1
    g = r[0][:, None, None] * r[1][None, :, None] * r[2][None, None, :]
    a = alias[0][:, None, None] * alias[1][None, :, None] * alias[2][None, None, :]
    return tuple(
        torch.as_tensor(x, dtype=_F64, device=device) for x in (count * g, count * (1 - a * g))
    )


def _influence(inverse: Tensor, shape: tuple[int, int, int], order: int) -> tuple[Tensor, Tensor]:
    """n(m) psi_2-hat(k_m) / R_P(m)^2 on the half spectrum, and the self term
    c Omega = sum_m psi_2-hat(k_m) (1 - R_2P(m) / R_P(m)^2); inverse = cell^-1.
    """
    g, alias = _tables(shape, order, inverse.device)
    psi = _kernel(_wavenumbers(inverse, shape))
    return psi * g, (psi * alias).sum()


def mesh_pair_energy(
    positions: Tensor,
    weights: Tensor,
    cell: Tensor,
    eta: float | Tensor = 1.0,
    spacing: float = SPACING,
    order: int = ORDER,
    plan: Plan | None = None,
    q: Tensor | None = None,
    kernel: bool = False,
) -> Tensor:
    """E_2[psi_2] of the cell by the mesh: rings.pair_energy with a cell, O(N log N).

    positions [N, 3], weights [N], cell [3, 3] rows lattice vectors (any basis; reduced first);
    spacing in units of 1/eta and the even spline order set the mesh. Differentiable to second
    order in positions, weights, cell and eta. Runs in float64; the result has the dtype of
    positions. plan: meshplan.plan(cell, eta, [spacing]) if
    already made. q: the weights already spread on the plan's mesh (flat, float64). kernel: the
    sums over the spectrum by kernels.pair_warp (first derivatives only).
    """
    cell, (shape,) = plan or meshplan.plan(cell, eta, [spacing])
    x, w = eta * positions.double(), weights.double()
    inverse = torch.linalg.inv_ex(cell).inverse
    u = x @ (inverse * counts(shape, _F64, x.device)) + order / 2
    if q is None:
        q = spread(u, w, shape, order)
    q_hat = torch.view_as_real(torch.fft.rfftn(q.view(shape)))
    if kernel:
        s = warp("pair_warp", x.device).sums(q_hat, inverse, tuple(shape), order)
        e = s[0] + s[1] * (w @ w)
    else:
        influence, self_term = _influence(inverse, shape, order)
        e = influence.flatten() @ q_hat.square().sum(-1).flatten() + self_term * (w @ w)
    return (eta**6 * e / meshplan.volume(cell)).to(positions.dtype)
