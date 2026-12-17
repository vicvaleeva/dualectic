"""The edge stage of the ACE in NVIDIA Warp: the sums of shortrange.ace.edge_sums (its twin) in one
launch, and the gradients in positions and cell in one launch.

    P[i T + z_j, n, q] = sum_(edges (i, j)) b_n(r_ij) Y_q(r_ij^),  q = l^2 + l + mu,
    b_n(r) = sin(n pi r / r_c) f(r) / r,  f the envelope of shortrange.ace,

d = r_j - r_i + shifts @ cell, r = |d|, u = d / r. One thread per (edge, q); Y_q is the
polynomial table of decomposition.solid. With g = grad Y_q(u) the adjoint adds

    gbar_d = s_Y (g - (g . u) u) / r + s_B Y_q u,
    s_Y = sum_n Pbar[i T + z_j, n, q] b_n(r),  s_B = sum_n Pbar[i T + z_j, n, q] b_n'(r),

to r_j (plus), r_i (minus) and the edge; the cell gradient is shifts^T gbar_d. Edges with
r >= r_c contribute nothing. First derivatives only; create_graph=True raises.

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library. Radial basis and
envelope of Gasteiger et al., arXiv:2003.03123.
"""

import math
import re
from functools import cache

import torch
import warp as wp
from torch import Tensor

from dualectic.decomposition.solid import _tables
from dualectic.kernels.gather_warp import _launch
from dualectic.memory import cached
from dualectic.shortrange.ace import _A, _B, _C

_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang
_PI, _C2 = math.pi, 2 * _C  # constants of the kernels (Warp 1.14 types an expression in float64)


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.edges_warp needs warp-lang >= 1.14, found {wp.__version__}")


@cache
def _kernels(l_max: int, dtype: torch.dtype) -> tuple[wp.Kernel, wp.Kernel]:
    """Forward and adjoint kernels for degrees up to l_max, in dtype."""
    _require()
    wp.init()
    real = _WP[dtype]
    powers = wp.types.vector(l_max + 1, real)
    tag = f"l{l_max}_{str(dtype)[6:]}"

    def kernel(name: str):
        """wp.kernel of a unique module named name (gather_warp._kernels)."""

        def build(f):
            f.__name__ = f.__qualname__ = name
            return wp.kernel(f, enable_backward=False, module="unique")

        return build

    @wp.func(name=f"ace_powers_{tag}")
    def power(v: real):
        """v^0..v^l_max."""
        p = powers()
        p[0] = real(1.0)
        for k in range(1, l_max + 1):
            p[k] = p[k - 1] * v
        return p

    @wp.func(name=f"ace_vector_{tag}")
    def vector(
        positions: wp.array2d(dtype=real),
        cell: wp.array2d(dtype=real),
        has_cell: int,
        i: wp.array(dtype=wp.int64),
        j: wp.array(dtype=wp.int64),
        shifts: wp.array2d(dtype=wp.int64),
        e: int,
    ):
        """d = r_j - r_i + shifts @ cell of edge e."""
        a, b = int(i[e]), int(j[e])
        d = wp.vector(
            positions[b, 0] - positions[a, 0],
            positions[b, 1] - positions[a, 1],
            positions[b, 2] - positions[a, 2],
        )
        if has_cell != 0:
            s0, s1, s2 = real(shifts[e, 0]), real(shifts[e, 1]), real(shifts[e, 2])
            for c in range(3):
                d[c] = d[c] + (s0 * cell[0, c] + s1 * cell[1, c] + s2 * cell[2, c])
        return d

    @kernel("acef_" + tag)
    def forward(
        positions: wp.array2d(dtype=real),
        cell: wp.array2d(dtype=real),
        has_cell: int,
        species: wp.array(dtype=wp.int64),
        i: wp.array(dtype=wp.int64),
        j: wp.array(dtype=wp.int64),
        shifts: wp.array2d(dtype=wp.int64),
        n_species: int,
        cutoff: real,
        start: wp.array(dtype=wp.int32),
        exponents: wp.array2d(dtype=wp.int32),
        coef: wp.array(dtype=real),
        p: wp.array3d(dtype=real),
    ):
        e, q = wp.tid()
        d = vector(positions, cell, has_cell, i, j, shifts, e)
        r = wp.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if r >= cutoff:
            return
        px, py, pz = power(d[0] / r), power(d[1] / r), power(d[2] / r)
        y = real(0.0)
        for t in range(start[q], start[q + 1]):
            y += coef[t] * (px[exponents[t, 0]] * py[exponents[t, 1]] * pz[exponents[t, 2]])
        x = r / cutoff
        x2 = x * x
        f = (real(1.0) - x2 * x2 * x2 * (real(_A) - x * (real(_B) - x * real(_C)))) / r
        theta = real(_PI) * x
        key = int(i[e]) * n_species + int(species[int(j[e])])
        for n in range(p.shape[1]):
            wp.atomic_add(p, key, n, q, wp.sin(theta * real(n + 1)) * f * y)

    @kernel("acea_" + tag)
    def adjoint(
        positions: wp.array2d(dtype=real),
        cell: wp.array2d(dtype=real),
        has_cell: int,
        species: wp.array(dtype=wp.int64),
        i: wp.array(dtype=wp.int64),
        j: wp.array(dtype=wp.int64),
        shifts: wp.array2d(dtype=wp.int64),
        n_species: int,
        cutoff: real,
        start: wp.array(dtype=wp.int32),
        exponents: wp.array2d(dtype=wp.int32),
        coef: wp.array(dtype=real),
        grad: wp.array3d(dtype=real),
        want_edge: int,
        g_pos: wp.array2d(dtype=real),
        g_edge: wp.array2d(dtype=real),
    ):
        e, q = wp.tid()
        d = vector(positions, cell, has_cell, i, j, shifts, e)
        r = wp.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if r >= cutoff:
            return
        u = d / r
        px, py, pz = power(u[0]), power(u[1]), power(u[2])
        y = real(0.0)
        g = wp.vector(real(0.0), real(0.0), real(0.0))
        for t in range(start[q], start[q + 1]):
            ea, eb, ec = exponents[t, 0], exponents[t, 1], exponents[t, 2]
            w = coef[t]
            y += w * (px[ea] * py[eb] * pz[ec])
            if ea > 0:
                g[0] += w * real(ea) * px[ea - 1] * py[eb] * pz[ec]
            if eb > 0:
                g[1] += w * real(eb) * px[ea] * py[eb - 1] * pz[ec]
            if ec > 0:
                g[2] += w * real(ec) * px[ea] * py[eb] * pz[ec - 1]
        x = r / cutoff
        x2 = x * x
        x5 = x2 * x2 * x
        poly = real(_A) - x * (real(_B) - x * real(_C))
        envelope = real(1.0) - x5 * x * poly
        slope = -(real(6.0) * x5 * poly + x5 * x * (real(_C2) * x - real(_B))) / cutoff
        f, df = envelope / r, (slope - envelope / r) / r  # f(r) / r and its derivative
        theta = real(_PI) * x
        key = int(i[e]) * n_species + int(species[int(j[e])])
        s_y, s_b = real(0.0), real(0.0)
        for n in range(grad.shape[1]):
            k = real(n + 1)
            sn, cn = wp.sin(theta * k), wp.cos(theta * k)
            v = grad[key, n, q]
            s_y += v * (sn * f)
            s_b += v * (real(_PI) * k / cutoff * cn * f + sn * df)
        gd = s_y * (g - wp.dot(g, u) * u) / r + s_b * y * u
        a, b = int(i[e]), int(j[e])
        for c in range(3):
            wp.atomic_add(g_pos, b, c, gd[c])
            wp.atomic_add(g_pos, a, c, -gd[c])
            if want_edge != 0:
                wp.atomic_add(g_edge, e, c, gd[c])

    return forward, adjoint


@cached(16)
def _table(l_max: int, dtype: torch.dtype, device: torch.device) -> tuple:
    """Nonzero entries of the table T of decomposition.solid by harmonic q.

    (start [C + 1], exponents [nnz, 3], coefficients [nnz]) on device, as tensors and Warp arrays.
    """
    alpha, table, _ = _tables(l_max)
    rows, cols = table.T.nonzero()  # by harmonic q, then monomial t
    start = torch.zeros(table.shape[1] + 1, dtype=torch.int32)
    start[1:] = torch.bincount(torch.as_tensor(rows), minlength=table.shape[1]).cumsum(0)
    exps = torch.as_tensor(alpha.T[cols], dtype=torch.int32)
    coef = torch.as_tensor(table.T[rows, cols], dtype=torch.float64).to(dtype)
    tensors = tuple(t.contiguous().to(device) for t in (start, exps, coef))
    wp.init()
    return tensors, tuple(wp.from_torch(t, requires_grad=False) for t in tensors)


def _inputs(positions: Tensor, species: Tensor, cell: Tensor | None, edges: tuple) -> list:
    """Arguments shared by both kernels, up to the table."""
    i, j, shifts = (t.contiguous() for t in edges)
    has = cell is not None
    c = cell.contiguous() if has else positions.new_zeros(3, 3)
    tensors = (positions.contiguous(), c, has, species.contiguous(), i, j, shifts)
    return [wp.from_torch(t, requires_grad=False) if isinstance(t, Tensor) else t for t in tensors]


def _forward(positions: Tensor, species: Tensor, cell: Tensor | None, edges: tuple, meta: tuple):
    """P [N T, n_radial, C] in the dtype of positions."""
    n_species, n_radial, l_max, cutoff = meta
    fwd, _ = _kernels(l_max, positions.dtype)
    c = (l_max + 1) ** 2
    p = positions.new_zeros(len(positions) * n_species, n_radial, c)
    table = _table(l_max, positions.dtype, positions.device)[1]
    args = (*_inputs(positions, species, cell, edges), n_species, cutoff, *table, p)
    _launch(fwd, positions.device, (len(edges[0]), c), *args)
    return p


class _EdgeSums(torch.autograd.Function):
    """edge_sums with the adjoint of the module docstring; saves its inputs only."""

    @staticmethod
    def forward(ctx, positions: Tensor, cell: Tensor | None, species, i, j, shifts, meta) -> Tensor:
        ctx.save_for_backward(positions, cell, species, i, j, shifts)
        ctx.meta = meta
        return _forward(positions, species, cell, (i, j, shifts), meta)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.edges_warp has first derivatives only (backward with create_graph=True)"
            )
        positions, cell, species, i, j, shifts = ctx.saved_tensors
        n_species, _, l_max, cutoff = ctx.meta
        want_edge = cell is not None and ctx.needs_input_grad[1]
        g_pos = torch.zeros_like(positions)
        g_edge = positions.new_zeros(len(i), 3) if want_edge else g_pos
        _, adj = _kernels(l_max, positions.dtype)
        table = _table(l_max, positions.dtype, positions.device)[1]
        args = (*_inputs(positions, species, cell, (i, j, shifts)), n_species, cutoff, *table)
        args = (*args, grad.contiguous(), int(want_edge), g_pos, g_edge)
        _launch(adj, positions.device, (len(i), (l_max + 1) ** 2), *args)
        g_cell = shifts.to(positions.dtype).mT @ g_edge if want_edge else None
        return g_pos, g_cell, None, None, None, None, None


def edge_sums(
    positions: Tensor,
    species: Tensor,
    cell: Tensor | None,
    edges: tuple[Tensor, Tensor, Tensor],
    n_species: int,
    n_radial: int,
    l_max: int,
    cutoff: float,
) -> Tensor:
    """shortrange.ace.edge_sums by the Warp kernels; [N T, n_radial, (l_max + 1)^2].

    positions [N, 3] float32 or float64, species [N] and edges (i, j, shifts) int64, cell [3, 3] or
    None. First derivatives in positions and cell.
    """
    _require()
    meta = (n_species, n_radial, l_max, float(cutoff))
    grads = [t is not None and t.requires_grad for t in (positions, cell)]
    if torch.is_grad_enabled() and any(grads):
        return _EdgeSums.apply(positions, cell, species, *edges, meta)
    return _forward(positions, species, cell, edges, meta)
