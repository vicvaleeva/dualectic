"""Spreading weights onto periodic meshes in NVIDIA Warp: all meshes in one launch, and one launch
for the adjoint. Twin: kernels.spread.spread.

    Q_k[g] = sum_j w_j prod_a M_P(u_kja - g_a),   P = orders[k],

meshes flat one after the other. With g = floor(u_kj), t = u_kj - g, the adjoint is

    wbar_j = sum_k sum_n Qbar_k[g - n] prod_a M_P(t_a + n_a),
    ubar_kja = w_j sum_n Qbar_k[g - n] M_P'(t_a + n_a) prod_(b != a) M_P(t_b + n_b).

One thread per (mesh, atom, plane n_1 < P), atomic adds. Spline weights in float64, rounded to
the dtype of the weights. First derivatives only; create_graph=True raises.

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library. Algorithms: smooth
particle-mesh Ewald (U. Essmann et al., J. Chem. Phys. 103, 8577 (1995)); B-spline recursion of
C. de Boor, A Practical Guide to Splines (1978).
"""

import math
import re
from functools import cache

import torch
import warp as wp
from torch import Tensor

from dualectic.kernels.gather_warp import _down, _launch, _mod
from dualectic.memory import cached

_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang
Shapes = tuple[tuple[int, int, int], ...]


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.spread_warp needs warp-lang >= 1.14, found {wp.__version__}")


@cache
def _kernels(p_max: int, dtype: torch.dtype) -> tuple[wp.Kernel, wp.Kernel]:
    """Forward and adjoint kernels for orders up to p_max, in dtype."""
    _require()
    wp.init()
    real = _WP[dtype]
    row = wp.types.vector(p_max, wp.float64)
    tag = f"p{p_max}_{str(dtype)[6:]}"

    @wp.func(name=f"spread_splines_{p_max}")
    def splines(t: wp.float64, order: int):
        """M_P(t + n) and M_P'(t + n), n < P = order, in float64."""
        b, m = row(), row()
        b[0] = wp.float64(1.0)
        fact = wp.float64(1.0)
        for k in range(2, order + 1):
            if k == order:  # M_(P-1) = N_(P-1) / (P-2)!
                for n in range(order - 1):
                    m[n] = b[n] / fact
            fact = fact * wp.float64(k - 1)
            for i in range(k):
                n = k - 1 - i
                left = wp.float64(0.0)
                if n > 0:
                    left = b[n - 1]
                x = t + wp.float64(n)
                b[n] = x * b[n] + (wp.float64(k) - x) * left
        v, d = row(), row()
        for n in range(order):
            v[n] = b[n] / fact
            d[n] = m[n]
            if n > 0:
                d[n] = m[n] - m[n - 1]
        return v, d

    def kernel(name: str):
        """wp.kernel of a unique module named name (gather_warp._kernels)."""

        def build(f):
            f.__name__ = f.__qualname__ = name
            return wp.kernel(f, enable_backward=False, module="unique")

        return build

    @kernel("spf_" + tag)
    def forward(
        u: wp.array2d(dtype=wp.float64),
        n: int,
        table: wp.array(dtype=wp.int32),
        weights: wp.array(dtype=real),
        q: wp.array(dtype=real),
    ):
        t, n1 = wp.tid()
        k = t // n
        order = table[5 * k + 4]
        if n1 >= order:
            return
        k1, k2, k3, start = table[5 * k], table[5 * k + 1], table[5 * k + 2], table[5 * k + 3]
        x1, x2, x3 = wp.floor(u[t, 0]), wp.floor(u[t, 1]), wp.floor(u[t, 2])
        w1, _ = splines(u[t, 0] - x1, order)
        w2, _ = splines(u[t, 1] - x2, order)
        w3, _ = splines(u[t, 2] - x3, order)
        c1, c2, g3 = _mod(int(x1) - n1, k1), _mod(int(x2), k2), _mod(int(x3), k3)
        f = weights[t - k * n] * real(w1[n1])
        for n2 in range(order):
            f2 = f * real(w2[n2])
            base = start + (c1 * k2 + c2) * k3
            c3 = g3
            for n3 in range(order):
                wp.atomic_add(q, base + c3, f2 * real(w3[n3]))
                c3 = _down(c3, k3)
            c2 = _down(c2, k2)

    @kernel("spa_" + tag)
    def adjoint(
        u: wp.array2d(dtype=wp.float64),
        n: int,
        table: wp.array(dtype=wp.int32),
        weights: wp.array(dtype=real),
        grad: wp.array(dtype=real),
        want_w: int,
        want_u: int,
        g_w: wp.array(dtype=real),
        g_u: wp.array2d(dtype=wp.float64),
    ):
        t, n1 = wp.tid()
        k = t // n
        order = table[5 * k + 4]
        if n1 >= order:
            return
        k1, k2, k3, start = table[5 * k], table[5 * k + 1], table[5 * k + 2], table[5 * k + 3]
        x1, x2, x3 = wp.floor(u[t, 0]), wp.floor(u[t, 1]), wp.floor(u[t, 2])
        w1, d1 = splines(u[t, 0] - x1, order)
        w2, d2 = splines(u[t, 1] - x2, order)
        w3, d3 = splines(u[t, 2] - x3, order)
        c1, c2, g3 = _mod(int(x1) - n1, k1), _mod(int(x2), k2), _mod(int(x3), k3)
        s0, s2, s3 = real(0.0), real(0.0), real(0.0)
        for n2 in range(order):
            a0, a3 = real(0.0), real(0.0)
            base = start + (c1 * k2 + c2) * k3
            c3 = g3
            for n3 in range(order):
                v = grad[base + c3]
                a0 += v * real(w3[n3])
                a3 += v * real(d3[n3])
                c3 = _down(c3, k3)
            s0 += real(w2[n2]) * a0
            s2 += real(d2[n2]) * a0
            s3 += real(w2[n2]) * a3
            c2 = _down(c2, k2)
        j = t - k * n
        if want_w != 0:
            wp.atomic_add(g_w, j, real(w1[n1]) * s0)
        if want_u != 0:
            w = weights[j]
            wp.atomic_add(g_u, t, 0, wp.float64(w * real(d1[n1]) * s0))
            wp.atomic_add(g_u, t, 1, wp.float64(w * real(w1[n1]) * s2))
            wp.atomic_add(g_u, t, 2, wp.float64(w * real(w1[n1]) * s3))

    return forward, adjoint


@cached(64)  # 20 bytes per mesh: a captured graph keeps reading its table, so none is evicted
def _layout(
    shapes: Shapes, orders: tuple[int, ...], device: torch.device
) -> tuple[Tensor, wp.array]:
    """Per mesh (K1, K2, K3, offset, order), flat int32 on device, as tensor and Warp array.

    ValueError at 2^31 points or more.
    """
    sizes = [a * b * c for a, b, c in shapes]
    if sum(sizes) >= 2**31:
        raise ValueError(f"kernels.spread_warp indexes points in int32, got {sum(sizes)} points")
    rows = [(*s, sum(sizes[:k]), p) for k, (s, p) in enumerate(zip(shapes, orders, strict=True))]
    table = torch.tensor(rows, dtype=torch.int32, device=device).flatten()
    wp.init()
    return table, wp.from_torch(table, requires_grad=False)


def _forward(u: Tensor, weights: Tensor, shapes: Shapes, orders: tuple[int, ...]) -> Tensor:
    """The meshes, flat, in the dtype of the weights."""
    m, n, _ = u.shape
    fwd, _ = _kernels(max(orders), weights.dtype)
    q = weights.new_zeros(sum(math.prod(s) for s in shapes))
    table = _layout(shapes, orders, u.device)[1]
    _launch(fwd, u.device, (m * n, max(orders)), u.reshape(-1, 3), n, table, weights, q)
    return q


class _Meshes(torch.autograd.Function):
    """meshes with the adjoint of the module docstring; saves its inputs only."""

    @staticmethod
    def forward(ctx, u: Tensor, weights: Tensor, shapes: Shapes, orders: tuple[int, ...]) -> Tensor:
        ctx.save_for_backward(u, weights)
        ctx.geometry = (shapes, orders)
        return _forward(u, weights, shapes, orders)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.spread_warp has first derivatives only (backward with create_graph=True)"
            )
        u, weights = ctx.saved_tensors
        shapes, orders = ctx.geometry
        need_u, need_w = ctx.needs_input_grad[:2]
        m, n, _ = u.shape
        flat = u.reshape(-1, 3)
        g_w = torch.zeros_like(weights) if need_w else weights
        g_u = torch.zeros(m * n, 3, dtype=u.dtype, device=u.device) if need_u else flat
        _, adj = _kernels(max(orders), weights.dtype)
        table = _layout(shapes, orders, u.device)[1]
        grad = grad.contiguous()
        inputs = (flat, n, table, weights, grad, int(need_w), int(need_u), g_w, g_u)
        _launch(adj, u.device, (m * n, max(orders)), *inputs)
        return (g_u.view(m, n, 3) if need_u else None), (g_w if need_w else None), None, None


def meshes(u: Tensor, weights: Tensor, shapes: Shapes, orders: tuple[int, ...]) -> Tensor:
    """Sum over k of spread.spread(u[k], weights, shapes[k], orders[k]), each mesh in its own place.

    u [M, N, 3] float64, weights [N] float32 or float64, orders at least 2; returns
    [sum K1 K2 K3] in the dtype of the weights. First derivatives in u and weights.
    """
    _require()
    u, weights = u.contiguous(), weights.contiguous()
    if torch.is_grad_enabled() and (u.requires_grad or weights.requires_grad):
        return _Meshes.apply(u, weights, tuple(shapes), tuple(orders))
    return _forward(u, weights, tuple(shapes), tuple(orders))
