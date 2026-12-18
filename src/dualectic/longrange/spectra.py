"""Spectral side of the meshes of mesh.mesh_base and pair.mesh_pair_energy: cardinal B-spline
pieces and Euler factors, k^2 at mesh frequencies, and the rung filters.

Smooth particle-mesh Ewald (U. Essmann et al., J. Chem. Phys. 103, 8577 (1995); algorithm only).
With mesh coordinates u = (r cell^-1) diag(K) + P / 2, frequency m has k_m = 2 pi cell^-1 m and
k_m^2 = m^T G m, G = (2 pi)^2 cell^-T cell^-1, contracted axis by axis from per-axis tables. The
filters of all rungs are one set of operations per run of meshes with equal rung count, then one
inverse FFT per mesh.
"""

import math
from fractions import Fraction
from functools import cache

import numpy as np
import torch
from torch import Tensor

from dualectic.longrange.meshplan import counts
from dualectic.memory import cached

_SPREAD = 8  # spline order of the spreading
_F64 = torch.float64


@cache
def _spline(order: int, d_max: int) -> np.ndarray:
    """c[d, n, e]: coefficient of t^e in M_P^(d)(t + n), 0 <= t < 1, d <= d_max; [d_max + 1, P, P].

    M_P(x) = (x M_(P-1)(x) + (P - x) M_(P-1)(x - 1)) / (P - 1).
    """
    pieces = [[Fraction(1)]]
    for p in range(2, order + 1):
        new = []
        for n in range(p):
            a = pieces[n] if n < p - 1 else []
            b = pieces[n - 1] if n > 0 else []
            c = [Fraction(0)] * p
            for e, v in enumerate(a):  # (t + n) a(t)
                c[e] += n * v
                c[e + 1] += v
            for e, v in enumerate(b):  # (p - n - t) b(t)
                c[e] += (p - n) * v
                c[e + 1] -= v
            new.append([v / (p - 1) for v in c])
        pieces = new
    out = np.zeros((d_max + 1, order, order))
    for n, c in enumerate(pieces):
        for d in range(min(d_max, order - 1) + 1):
            for e in range(order - d):
                out[d, n, e] = float(c[e + d] * math.perm(e + d, d))
    return out


def _euler(order: int, k: int, m: np.ndarray) -> np.ndarray:
    """R_P(m) = sum_n M_P(n) cos(2 pi m (n - P / 2) / K) of the centred spline at the integers m."""
    n = np.arange(order)
    return np.cos(2 * np.pi * np.outer(m, n - order / 2) / k) @ _spline(order, 0)[0, :, 0]


def _frequencies(k: int, half: bool) -> np.ndarray:
    """Frequencies of an axis of k points in torch.fft order; m >= 0 only if half."""
    return np.arange(k // 2 + 1) if half else (np.arange(k) + k // 2) % k - k // 2


def _axis(k: int, k0: int, half: bool, order: int) -> tuple[np.ndarray, np.ndarray]:
    """For an axis of k points within the finest axis of
    k0: indices m mod k0 and 1 / (R_8,k0(m) R_P,k(m)).

    Zero on the Nyquist plane if k < k0.
    """
    m = _frequencies(k, half)
    keep = (2 * np.abs(m) < k) | (k == k0)
    return m % k0, keep / (_euler(_SPREAD, k0, m) * _euler(order, k, m))


@cached(4)
def _quadratic(device: torch.device) -> Tensor:
    """E [9, 27] with sum_abc (G.flatten() @ E)[(a, b, c)]
    m_1^a m_2^b m_3^c = (2 pi)^2 m^T G m (G symmetric)."""
    e = np.zeros((3, 3, 3, 3, 3))
    for p in range(3):
        for q in range(3):
            e[(p, q, *np.add(np.eye(3, dtype=int)[p], np.eye(3, dtype=int)[q]))] = 4 * math.pi**2
    return torch.as_tensor(e.reshape(9, 27), dtype=_F64, device=device)


@cached(8)
def _powers(shape: tuple[int, int, int], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """(1, m, m^2) per axis of the rfftn half spectrum, [K_a, 3], float64."""
    return tuple(
        torch.as_tensor(np.stack([m**0, m, m * m], 1), dtype=_F64, device=device)
        for m in (_frequencies(k, a == 2) for a, k in enumerate(shape))
    )


def _wavenumbers(inverse: Tensor, shape: tuple[int, int, int]) -> Tensor:
    """k_m^2 on the rfftn half spectrum [..., K1, K2, K3
    // 2 + 1], float64; inverse = cell^-1 [..., 3, 3]."""
    v1, v2, v3 = _powers(shape, inverse.device)
    t = (inverse.mT @ inverse).flatten(-2) @ _quadratic(inverse.device)  # [..., (a, b, c)]
    t = (v1 @ t.unflatten(-1, (3, 9))).unflatten(-1, (3, 3))  # [..., K1, b, c]
    return (v2 @ t) @ v3.mT  # [..., K1, K2, c] -> [..., K1, K2, K3 // 2 + 1]


Layout = tuple[tuple[tuple[int, int, int], tuple[tuple[float, int], ...]], ...]
Run = list[tuple[tuple[int, int, int], tuple[tuple[float, int], ...]]]


def _runs(layout: Layout) -> list[Run]:
    """Consecutive meshes of layout with equal rung count (the groups of mesh._groups)."""
    runs: list[Run] = []
    for mesh in layout:
        if runs and len(runs[-1][0][1]) == len(mesh[1]):
            runs[-1].append(mesh)
        else:
            runs.append([mesh])
    return runs


def _column(values: np.ndarray, sizes: list[int], device: torch.device) -> Tensor:
    """Rung values [R, meshes] at a run's points, float64:
    [R, 1] if equal on all meshes, else [R, points]."""
    if (values == values[:, :1]).all():
        values, sizes = values[:, :1], [1]
    return torch.as_tensor(np.repeat(values, sizes, 1), dtype=_F64, device=device)


@cached(2)  # the meshes of two cells
def _spectra(fine: tuple[int, int, int], layout: Layout, order: int, device: torch.device) -> tuple:
    """Tables of _filtered for the meshes of layout on their half spectra, run by run.

    Per point: flat index in the finest half spectrum (int32) and K1 K2 K3 / (R_8,fine(m)
    R_P,shape(m)) (zero at m = 0 and on Nyquist planes of coarser axes, float64). Per run: R, points
    [a, b), first entry, -s^2 / 2 and p of its rungs (_column; p None if all zero).
    """
    index, factor, runs, at, entry = [], [], [], 0, 0
    for run in _runs(layout):
        sizes = []
        for shape, _ in run:
            (i0, f0), (i1, f1), (i2, f2) = (
                _axis(shape[a], fine[a], a == 2, order) for a in (0, 1, 2)
            )
            b = math.prod(shape) * f0[:, None, None] * f1[None, :, None] * f2[None, None, :]
            b[0, 0, 0] = 0  # k = 0 is added in closed form
            i = (i0[:, None, None] * fine[1] + i1[None, :, None]) * (fine[2] // 2 + 1) + i2
            index.append(i.ravel())
            factor.append(b.ravel())
            sizes.append(b.size)
        rungs = np.array([rs for _, rs in run], dtype=float).transpose(1, 2, 0)  # [R, (s, p), M]
        power = _column(rungs[:, 1], sizes, device) if rungs[:, 1].any() else None
        r, n = len(rungs), sum(sizes)
        runs.append((r, at, at + n, entry, _column(-0.5 * rungs[:, 0] ** 2, sizes, device), power))
        at, entry = at + n, entry + r * n
    return (
        torch.as_tensor(np.concatenate(index), dtype=torch.int32, device=device),
        torch.as_tensor(np.concatenate(factor), dtype=_F64, device=device),
        tuple(runs),
    )


def _filtered(
    q_hat: Tensor,
    inverse: Tensor,
    volume: Tensor,
    fine: tuple[int, int, int],
    layout: Layout,
    order: int,
) -> Tensor:
    """Half spectra of the rung fields from q_hat of
    the finest mesh, runs end to end, [R, points] each.

    (K1 K2 K3 / Omega) exp(p log k_m^2 - s^2 k_m^2 / 2) q_hat(m) / (R_8,fine(m) R_P,shape(m)).
    inverse = cell^-1, volume = Omega; leading axes [S, ...] stack cells of one layout.
    """
    tables = _spectra(fine, layout, order, q_hat.device)
    k2 = _wavenumbers(inverse, fine).flatten(-3)  # 0 only at m = 0 (index 0): factor 0 there
    k2 = k2.index_fill(-1, counts((0,), torch.long, k2.device), 1.0)
    return _Filtered.apply(q_hat.flatten(-3), k2, volume, tables)


def _filter(k2: Tensor, run: tuple) -> Tensor:
    """exp(p log k_m^2 - s^2 k_m^2 / 2) [R, points] of one run of _spectra."""
    _, a, b, _, half, power = run
    grad, k2 = torch.is_grad_enabled(), k2[..., None, a:b]
    c = half * k2
    if power is not None:
        c = torch.addcmul(c, power, k2.log()) if grad else c.addcmul_(power, k2.log())
    return c.exp() if grad else c.exp_()


class _Filtered(torch.autograd.Function):
    """y[r, j] = q[index_j] c[r, j], c[r, j] = factor_j / volume _filter[r, j], with the adjoint
    qbar[i] = sum_(index_j = i) sum_r ybar[r, j] c[r, j], k2bar[i] = Re(conj(q[i]) sum_(index_j = i)
    sum_r ybar[r, j] c[r, j] (-s_r^2 / 2 + p_r / k2[i])), volumebar = -Re(sum_i conj(q[i]) qbar[i])
    / volume. Keeps q and k2 and recomputes the filters in the backward, twice differentiable;
    k2bar only where k2 needs a gradient.
    """

    @staticmethod
    def forward(ctx, q: Tensor, k2: Tensor, volume: Tensor, tables: tuple) -> Tensor:
        ctx.save_for_backward(q, k2, volume)
        ctx.tables = tables
        index, factor, runs = tables
        scaled = factor / volume[..., None]
        k2, q = k2.index_select(-1, index), q.index_select(-1, index).mul_(scaled)
        r, a, b, e, _, _ = runs[-1]
        out = q.new_empty(*q.shape[:-1], e + r * (b - a))
        for run in runs:
            r, a, b, e, _, _ = run
            part = out[..., e : e + r * (b - a)].unflatten(-1, (r, -1))
            torch.mul(q[..., None, a:b], _filter(k2, run), out=part)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        q, k2, volume = ctx.saved_tensors
        (index, factor, runs), graph, g_c, g_k = ctx.tables, torch.is_grad_enabled(), [], []
        need_k = ctx.needs_input_grad[1]
        k2 = k2.index_select(-1, index)
        for run in runs:
            r, a, b, e, half, power = run
            y = grad[..., e : e + r * (b - a)].unflatten(-1, (r, -1)) * _filter(k2, run)
            g_c.append(y.sum(-2) if r > 1 else y[..., 0, :])
            if not need_k:
                continue
            if power is None:  # slope = d log c / d k_m^2
                slope = half
            else:
                slope = power / k2[..., None, a:b]
                slope = slope + half if graph else slope.add_(half)
            y = y * slope if graph or r == 1 else y.mul_(slope)
            g_k.append(y.sum(-2) if r > 1 else y[..., 0, :])
        scaled = factor / volume[..., None]
        g_q = torch.zeros_like(q).index_add(-1, index, torch.cat(g_c, -1) * scaled)
        g_k2 = g_v = None
        if need_k:
            g_k2 = torch.zeros_like(q).index_add(-1, index, torch.cat(g_k, -1) * scaled)
            g_k2 = (g_k2 * q.conj()).real
        if ctx.needs_input_grad[2]:
            g_v = -(g_q * q.conj()).real.sum(-1) / volume
        return g_q, g_k2, g_v, None


def _fields(spectra: Tensor, layout: Layout) -> list[Tensor]:
    """Fields of _filtered, one inverse FFT per mesh: [..., R, K1, K2, K3] per mesh."""
    pieces = []  # (R, meshes): a mesh, or a run whose meshes interleave
    for run in _runs(layout):
        r = len(run[0][1])
        pieces += [(r, [mesh]) for mesh in run] if r == 1 or len(run) == 1 else [(r, run)]
    sizes = [[s[0] * s[1] * (s[2] // 2 + 1) for s, _ in meshes] for _, meshes in pieces]
    parts = spectra.split([r * sum(n) for (r, _), n in zip(pieces, sizes, strict=True)], -1)
    fields = []
    for x, (r, meshes), n in zip(parts, pieces, sizes, strict=True):
        ys = x.unflatten(-1, (r, -1)).split(n, -1) if len(meshes) > 1 else [x]
        fields += [
            torch.fft.irfftn(y.view(*x.shape[:-1], r, s[0], s[1], -1), s=s)
            for y, (s, _) in zip(ys, meshes, strict=True)
        ]
    return fields
