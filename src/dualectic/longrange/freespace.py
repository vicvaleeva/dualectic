"""The pair term E_2[psi_2] with the non-periodic directions in free space, O(N log N).

E_2 = sum_j w_j sum_i sum_L w_i psi_2(r_i - r_j + L), L over the lattice of the periodic rows
only (none for a finite system): no images across the vacuum. Units eta = 1 inside, as in pair.

Doubled cell and truncated kernel (R. W. Hockney, J. W. Eastwood, Computer Simulation Using
Particles, IOP (1988), ch. 6; G. J. Martyna, M. E. Tuckerman, J. Chem. Phys. 110, 2810 (1999);
for slabs and wires C. A. Rozzi et al., Phys. Rev. B 73, 205119 (2006); algorithms only). Each
open direction a (unit vector e_a orthogonal to the periodic rows, as systems.padded) gets the
row e_a L_a, L_a = 2 (D_a + _FLAT + _RAMP), D_a the extent of the atoms along e_a. The kernel
F(x) = W(z) sum_L psi_2(x + L), z the open coordinates of x, has the window
W = prod_a erfc((|z_a| - c_a) / sigma) / 2: 1 to round-off for |z_a| <= D_a + _FLAT, 0 for
|z_a| >= L_a / 2. Every separation of atoms sees the free-space kernel and no image. The Fourier
coefficients of F replace psi_2-hat in the smooth particle-mesh Ewald sum of pair.mesh_pair_energy:

    F-hat(k_P, k_O) = int dz W(z) h(k_P, z) exp(-i k_O . z),
    h(k_P, z) = (2 pi)^(-|O|) int d kappa psi_2-hat(sqrt(k_P^2 + kappa^2)) exp(i kappa . z),

k_P on the reciprocal lattice of the periodic rows. Both integrals are sums on meshes of the pair
spacing, exact to round-off because psi_2-hat vanishes beyond rings.PAIR_K_CUT, inside the mesh's
Nyquist wavenumber. For k_P != 0, h decays like exp(-|k_P| |z|) and comes from a transform over a
period L'_a >= L_a / 2 + _REACH / k_min per open axis (images below exp(-_REACH)). For k_P = 0
it decays algebraically and is the integral of psi_2 over the periodic directions, by
Gauss-Legendre quadrature with psi_2 = 6 / u^6 beyond _FAR: 2 pi int_|z|^inf u psi_2(u) du
(slab), int psi_2(sqrt(t^2 + rho^2)) dt (wire), psi_2(|z|) itself (finite system). W is fixed by
integers and host numbers; derivatives come through psi_2-hat, the quadratures and the
spreading, to second order. Float64 inside.
"""

import math

import numpy as np
import torch
from torch import Tensor

from dualectic.decomposition.basis import gauss_legendre
from dualectic.decomposition.coupling import _g
from dualectic.kernels.spread import spread
from dualectic.longrange import meshplan
from dualectic.longrange.meshplan import _matrix, _reduction, _shape, counts
from dualectic.longrange.pair import ORDER, SPACING, _kernel, _tables
from dualectic.longrange.spectra import _frequencies

_FLAT = 0.5  # W = 1 up to this beyond the extent, 1/eta
_RAMP = 6.0  # width of the fall of W, 1/eta
_SPAN = 6.5  # half-width of the fall in units of sigma: erfc(_SPAN) / 2 < 1e-19
_REACH = 30.0  # k_min times the distance of the first image of the transforms of h
_FAR = 7.0  # D(x) = 1 to round-off for x >= _FAR
_F64 = torch.float64


def _psi(s: Tensor) -> Tensor:
    """psi_2^(1) at s = u^2: 6 s^2 g(s)^2, g = D(sqrt(s)) / s^(5/2)."""
    return 6 * (s * _g(s, 1.0)) ** 2


def _slab_zero(z: Tensor) -> Tensor:
    """2 pi int_|z|^inf u psi_2(u) du at z [...]."""
    a = z.abs().clamp(max=_FAR)
    t, w = gauss_legendre([-1.0, 0.0, 1.0], 24, device=z.device)
    u = a[..., None] + (_FAR - a[..., None]) * (t + 1) / 2
    near = (_FAR - a) / 2 * ((u * _psi(u * u)) @ w)
    return 2 * math.pi * near + 3 * math.pi / z.abs().clamp(min=_FAR) ** 4


def _wire_zero(r2: Tensor) -> Tensor:
    """int psi_2(sqrt(t^2 + rho^2)) dt over all t at rho^2 = r2 [M]."""
    near = r2 < _FAR**2
    out = 9 * math.pi / (4 * torch.where(near, _FAR**2, r2) ** 2.5)
    if near.any():
        s = r2[near][:, None]
        t, w = gauss_legendre([0.0, 1.75, 3.5, 5.25, _FAR], 16, device=r2.device)
        v, wv = gauss_legendre([0.0, 0.5, 1.0], 16, device=r2.device)
        inner = _psi(t * t + s) @ w
        outer = (6 * _FAR * v**4 / (_FAR**2 + s * v * v) ** 3) @ wv
        out = out.index_put((near,), 2 * (inner + outer))
    return out


def _complement(rows: Tensor, n: int) -> Tensor:
    """Gram-Schmidt of rows [3, 3] after the first n: unit vectors [3 - n, 3]."""
    q, r = torch.linalg.qr(rows.mT)
    return (q[:, n:] * torch.where(r.diagonal()[n:] < 0, -1.0, 1.0)).mT


def _frame(cell: Tensor, periodic: tuple[bool, bool, bool]) -> Tensor:
    """Unit vectors [3 - |P|, 3] of the open directions, as systems.padded; differentiable in the
    periodic rows only (open rows of any length, zero included)."""
    per = [a for a in range(3) if periodic[a]]
    order, n = per + [a for a in range(3) if not periodic[a]], len(per)
    fixed = _complement(cell.detach()[order], n)
    return fixed if n == 0 else _complement(torch.cat([cell[per], fixed]), n)


def _smooth(n: int) -> int:
    """Smallest integer >= n with no prime factor above 5."""
    return _shape([float(n)], 1.0)[0]


def _offsets(n: int) -> np.ndarray:
    """Minimum-image offsets s of the n points of an axis, in torch.fft order."""
    return (np.arange(n) + n // 2) % n - n // 2


def _window(n: int, h: float, extent: float, device: torch.device) -> Tensor:
    """W [n] along an open axis of n points of spacing h (1/eta), extent D_a in 1/eta."""
    c, sigma = extent + _FLAT + _RAMP / 2, _RAMP / (2 * _SPAN)
    z = torch.as_tensor(np.abs(_offsets(n)) * h, dtype=_F64, device=device)
    return torch.erfc((z - c) / sigma) / 2


# mesh shape, open mesh axes, extents D_a and spacings along them (1/eta), k_min
Layout = tuple[tuple[int, int, int], list[int], np.ndarray, np.ndarray, float]


def _plan(
    positions: Tensor,
    cell: Tensor,
    periodic: tuple[bool, bool, bool],
    eta: float | Tensor,
    spacing: float,
) -> tuple[Tensor, Layout]:
    """Reduced extended cell eta U cell [3, 3] (float64, differentiable in cell and eta) and its
    Layout (k_min inf if finite). One copy to the host.
    """
    e = _frame(cell.double(), periodic)
    x = positions.detach().double() @ e.detach().mT
    scale = torch.as_tensor(eta, dtype=_F64, device=cell.device).detach().view(1)
    span = x.max(0).values - x.min(0).values
    host = torch.cat([cell.detach().double().flatten(), e.detach().flatten(), scale, span])
    host = host.cpu().numpy()
    opened = [a for a in range(3) if not periodic[a]]
    n, eta_h = len(opened), float(host[9 + 3 * len(opened)])
    extents = eta_h * host[-n:]
    lengths = 2 * (extents + _FLAT + _RAMP) / eta_h  # length units
    rows = host[:9].reshape(3, 3).copy()
    rows[opened] = host[9 : 9 + 3 * n].reshape(n, 3) * lengths[:, None]
    u = _reduction(rows)
    b = eta_h * (u @ rows)
    shape = _shape(np.linalg.norm(b, axis=1).tolist(), spacing)
    axes = [int(np.flatnonzero(u[:, a])[0]) for a in opened]
    k_min = math.inf
    if n < 3:
        bp = b[[i for i in range(3) if i not in axes]]
        recip = 2 * math.pi * np.linalg.solve(bp @ bp.T, bp)
        m = np.stack(np.meshgrid(*[np.arange(-2, 3)] * len(bp), indexing="ij"), -1)
        k = np.linalg.norm(m.reshape(-1, len(bp)) @ recip, axis=1)
        k_min = float(k[k > 0].min())
    lengths_t = torch.as_tensor(lengths, dtype=_F64, device=cell.device)
    open_rows = e.double() * lengths_t[:, None]
    full = torch.stack(
        [cell[a].double() if periodic[a] else open_rows[opened.index(a)] for a in range(3)]
    )
    reduced = eta * (_matrix(tuple(int(v) for v in u.flatten()), cell.device) @ full)
    order = np.argsort(axes)
    axes = [axes[i] for i in order]
    h = np.linalg.norm(b[axes], axis=1) / np.take(shape, axes)
    return reduced, (shape, axes, extents[order], h, k_min)


def _zero(z: list[Tensor]) -> Tensor:
    """h(0, z) on the grid of the open offsets z (one [n_a] per axis; one or two axes)."""
    if len(z) == 1:
        return _slab_zero(z[0])
    r2 = z[0][:, None] ** 2 + z[1][None, :] ** 2
    return _wire_zero(r2.flatten()).view(r2.shape)


def free_kernel(reduced: Tensor, layout: Layout) -> Tensor:
    """F-hat(k_m) of the module docstring on the rfftn half spectrum [K1, K2, K3 // 2 + 1] of the
    mesh of the reduced extended cell, float64, units eta = 1."""
    shape, axes, extents, h_host, k_min = layout
    device = reduced.device
    h = reduced.norm(dim=1) / counts(shape, _F64, device)
    wins = [
        _window(shape[a], float(s), float(d), device)
        for a, s, d in zip(axes, h_host, extents, strict=True)
    ]
    steps = [torch.as_tensor(_offsets(shape[a]), dtype=_F64, device=device) for a in axes]
    z = [s * h[a] for s, a in zip(steps, axes, strict=True)]
    if len(axes) == 3:
        f = _psi(z[0][:, None, None] ** 2 + z[1][None, :, None] ** 2 + z[2][None, None, :] ** 2)
        f = f * wins[0][:, None, None] * wins[1][None, :, None] * wins[2]
        return torch.fft.rfftn(f).real * h.prod()
    per = [i for i in range(3) if i not in axes]
    m = [torch.as_tensor(_frequencies(shape[i], i == 2), dtype=_F64, device=device) for i in per]
    inverse = torch.linalg.inv_ex(reduced).inverse
    metric = 4 * math.pi**2 * (inverse.mT @ inverse)
    grid = torch.meshgrid(*m, indexing="ij")
    k2 = sum(metric[p, q] * grid[i] * grid[j] for i, p in enumerate(per) for j, q in enumerate(per))
    pads, x = [], k2
    for a, s in zip(axes, h_host, strict=True):  # periods L'_a >= L_a / 2 + _REACH / k_min
        n = max(shape[a], _smooth(math.ceil(shape[a] / 2 + _REACH / k_min / s)))
        kappa = 2 * math.pi * torch.arange(n // 2 + 1, dtype=_F64, device=device) / (n * h[a])
        pads.append(n)
        x = x[..., None] + kappa**2
    y = _kernel(x)
    for d, (n, s) in enumerate(zip(pads, steps, strict=True)):
        dim = len(per) + d
        y = torch.fft.irfft(y, n=n, dim=dim).index_select(dim, s.long() % n)
    zero = (_zero(z) * h[axes].prod()).unsqueeze(0)
    y = torch.cat([zero, y.flatten(0, len(per) - 1)[1:]]).view(y.shape)
    for d, w in enumerate(wins):
        y = y * w.view([-1] + [1] * (len(wins) - 1 - d))
    for d, a in enumerate(axes):
        dim = len(per) + d
        need = torch.as_tensor(np.abs(_frequencies(shape[a], a == 2)), device=device)
        y = torch.fft.rfft(y, dim=dim).real.index_select(dim, need)
    current = per + axes
    return y.permute([current.index(i) for i in range(3)])


def free_pair_energy(
    positions: Tensor,
    weights: Tensor,
    cell: Tensor,
    periodic: tuple[bool, bool, bool],
    eta: float | Tensor = 1.0,
    spacing: float = SPACING,
    order: int = ORDER,
) -> Tensor:
    """E_2[psi_2] with the rows of cell where periodic is False in free space (module docstring).

    positions [N, 3], weights [N], cell [3, 3] rows lattice vectors; only the periodic rows are
    used (the others may have any length, zero included). spacing (1/eta) and order as in
    pair.mesh_pair_energy. Differentiable to second order in positions, weights, cell and eta.
    Float64 inside; the result has the dtype of positions.
    """
    reduced, layout = _plan(positions, cell, periodic, eta, spacing)
    shape = layout[0]
    psi = free_kernel(reduced, layout)
    x, w = eta * positions.double(), weights.double()
    inverse = torch.linalg.inv_ex(reduced).inverse
    u = x @ (inverse * counts(shape, _F64, x.device)) + order / 2
    q_hat = torch.view_as_real(torch.fft.rfftn(spread(u, w, shape, order).view(shape)))
    g, alias = _tables(shape, order, x.device)
    e = (psi * g).flatten() @ q_hat.square().sum(-1).flatten() + (psi * alias).sum() * (w @ w)
    return (eta**6 * e / meshplan.volume(reduced)).to(positions.dtype)
