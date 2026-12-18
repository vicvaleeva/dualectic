"""K1 in NVIDIA Warp: the gather of the fields at the atoms with its first-order adjoint, one
thread per (mesh, atom, rung). meshes has the arguments and result of kernels.gather.gather;
rungs takes the fields as [R, points] (a rung's values contiguous, the layout the kernels
read); gather is mesh._gather on one mesh. Twins: kernels.gather.gather and mesh._gather.

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library. Algorithms: smooth
PME with multipolar gathers as in longrange.mesh; B-spline recursion of C. de Boor, A Practical
Guide to Splines (1978).

Weights from t = u - floor(u) in float64: N_k = (k - 1)! M_k by
N_k(x) = x N_(k-1)(x) + (k - x) N_(k-1)(x - 1), M_P^(d)(t + n) = Delta^d M_(P-d)(t + n) by
backward differences, rounded to the field dtype.

Forward (W_a[n, d] = M_P^(d)(t_a + n), L = l_max): s[b3] = sum_n3 W_3[n3, b3] F,
t2[b2, b3] += W_2[n2, b2] s[b3] (b2 + b3 <= L), acc[alpha] += W_1[n1, a1] t2[a2, a3]
(|alpha| <= L); V[r, l^2 + l + m] = sum_q M^(l)[m, q] acc[alpha_q], diagonal blocks only.

A forward that is differentiated runs to order L + 1 and keeps D^alpha, |alpha| <= L + 1, per
(mesh, atom, rung). Its adjoint reads no field: G^alpha = sum_m Vbar[l, m] M^(l)[m, alpha],
ubar_a = sum_(|alpha| <= L) G^alpha D^(alpha + e_a); h0[a2, a3] = sum_a1 W_1[n1, a1] G^alpha,
e[a3] = sum_a2 W_2[n2, a2] h0[a2, a3], Fbar[g - n, r] += sum_a3 W_3[n3, a3] e[a3];
Mbar = sum_(j, r) Vbar^T D on the diagonal blocks, when the operators need a gradient.

One Warp module pair per (order, l_max, dtype); per-mesh table on the device (_layout), so a
call can be captured in a CUDA graph. int32 indices (below 2^31). Derivative stages are
wp.funcs unrolled by wp.static bounds; window loops stay loops. Launches run on PyTorch's
current stream. Second derivatives are refused.
"""

import math
import re
from functools import cache
from typing import Any

import torch
import warp as wp
from torch import Tensor

from dualectic.memory import cached

_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
_BLOCK = 32  # CUDA threads per block
FLOOR = (1, 14)  # oldest supported warp-lang (pyproject.toml)
Shapes = tuple[tuple[int, int, int], ...]


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.gather_warp needs warp-lang >= 1.14, found {wp.__version__}")


@wp.func
def _mod(g: int, k: int) -> int:
    c = g % k
    if c < 0:
        c += k
    return c


@wp.func
def _down(c: int, k: int) -> int:
    """The previous point of a periodic axis of k points."""
    if c == 0:
        return k - 1
    return c - 1


def _tri(b: int, c: int) -> int:
    """Index of (b, c) among pairs ordered by degree b + c, then by c."""
    return (b + c) * (b + c + 1) // 2 + c


def _pos(a: int, b: int, c: int) -> int:
    """Index of alpha = (a, b, c) in the order of mesh._monomials by degree."""
    l = a + b + c
    return l * (l + 1) * (l + 2) // 6 + _tri(b, c)


def _weights(order: int, cols: int, real: type) -> wp.Function:
    """wp.func t -> [P, cols] of M_P^(d)(t + n), d < cols, float64 rounded to real."""
    mat = wp.types.matrix((order, cols), real)
    row = wp.types.vector(order, wp.float64)

    @wp.func(name=f"k1_weights_{order}_{cols}_{real.__name__}")
    def weights(t: wp.float64) -> mat:
        b = row()
        b[0] = wp.float64(1.0)
        w = mat()
        fact = wp.float64(1.0)
        for k in range(1, order + 1):
            if k > 1:
                fact = fact * wp.float64(k - 1)
                for i in range(k):
                    n = k - 1 - i
                    left = wp.float64(0.0)
                    if n > 0:
                        left = b[n - 1]
                    x = t + wp.float64(n)
                    b[n] = x * b[n] + (wp.float64(k) - x) * left
            d = order - k
            if d < cols:
                y = row()
                for n in range(order):
                    y[n] = b[n]
                for _ in range(d):
                    for i in range(order - 1):
                        n = order - 1 - i
                        y[n] = y[n] - y[n - 1]
                scale = wp.float64(1.0) / fact
                for n in range(order):
                    w[n, d] = real(y[n] * scale)
        return w

    return weights


@cache
def _stages(n: int) -> tuple:
    """Steps of the module docstring for derivative orders d < n, as wp.funcs.

    axis s[b] += w[b] f; pairs t2[b2, b3] += w[b2] s[b3]; triples acc[alpha] += w[a1] t2[a2, a3];
    plane h0[a2, a3] += w[a1] g[alpha]; lines e[b3] += w[b2] h0[b2, b3]; dot sum_b w[b] e[b].
    Named by n, since Warp merges funcs of one name.
    """

    @wp.func(name=f"k1_axis_{n}")
    def axis(s: Any, w: Any, f: Any):
        for b in range(wp.static(n)):
            s[wp.static(b)] += w[wp.static(b)] * f
        return s

    @wp.func(name=f"k1_pairs_{n}")
    def pairs(t2: Any, w: Any, s: Any):
        for b2 in range(wp.static(n)):
            c = w[wp.static(b2)]
            for b3 in range(wp.static(n - b2)):
                t2[wp.static(_tri(b2, b3))] += c * s[wp.static(b3)]
        return t2

    @wp.func(name=f"k1_triples_{n}")
    def triples(acc: Any, w: Any, t2: Any):
        for a1 in range(wp.static(n)):
            c = w[wp.static(a1)]
            for a2 in range(wp.static(n - a1)):
                for a3 in range(wp.static(n - a1 - a2)):
                    acc[wp.static(_pos(a1, a2, a3))] += c * t2[wp.static(_tri(a2, a3))]
        return acc

    @wp.func(name=f"k1_plane_{n}")
    def plane(h0: Any, w: Any, g: Any):
        for a1 in range(wp.static(n)):
            c = w[wp.static(a1)]
            for a2 in range(wp.static(n - a1)):
                for a3 in range(wp.static(n - a1 - a2)):
                    h0[wp.static(_tri(a2, a3))] += c * g[wp.static(_pos(a1, a2, a3))]
        return h0

    @wp.func(name=f"k1_lines_{n}")
    def lines(e: Any, w: Any, h0: Any):
        for b2 in range(wp.static(n)):
            c = w[wp.static(b2)]
            for b3 in range(wp.static(n - b2)):
                e[wp.static(b3)] += c * h0[wp.static(_tri(b2, b3))]
        return e

    @wp.func(name=f"k1_dot_{n}")
    def dot(w: Any, e: Any):
        v = w[0] * e[0]
        for b in range(wp.static(n - 1)):
            v += w[wp.static(b + 1)] * e[wp.static(b + 1)]
        return v

    return axis, pairs, triples, plane, lines, dot


@cache
def _kernel(order: int, l_max: int, dtype: torch.dtype) -> wp.Kernel:
    """The forward kernel for P = order, L = l_max, dtype."""
    _require()
    wp.init()
    P, D, real = order, l_max + 1, _WP[dtype]  # D: derivative orders of the values
    n_alpha = D * (D + 1) * (D + 2) // 6
    vec_a, vec_d, vec_t = (wp.types.vector(k, real) for k in (n_alpha, D, D * (D + 1) // 2))
    w_fwd = _weights(P, D, real)
    axis, pairs, triples = _stages(D)[:3]
    opts = {"max_unroll": 1}  # the window loops stay loops (_stages)
    tag = f"p{P}_l{l_max}_{str(dtype)[6:]}"

    def kernel(name: str):
        """wp.kernel of a unique module keyed name (the
        function is renamed first; Warp 1.14 has no name=)."""

        def build(f):
            f.__name__ = f.__qualname__ = name
            return wp.kernel(f, enable_backward=False, module="unique", module_options=opts)

        return build

    @kernel("k1f_" + tag)
    def forward(
        u: wp.array2d(dtype=wp.float64),
        n: int,
        table: wp.array(dtype=wp.int32),
        field: wp.array2d(dtype=real),
        ops: wp.array3d(dtype=real),
        out: wp.array3d(dtype=real),
    ):
        j, r = wp.tid()
        k = j // n
        k1, k2, k3, start = table[4 * k], table[4 * k + 1], table[4 * k + 2], table[4 * k + 3]
        x1, x2, x3 = wp.floor(u[j, 0]), wp.floor(u[j, 1]), wp.floor(u[j, 2])
        w1, w2, w3 = w_fwd(u[j, 0] - x1), w_fwd(u[j, 1] - x2), w_fwd(u[j, 2] - x3)
        c1, g2, g3 = _mod(int(x1), k1), _mod(int(x2), k2), _mod(int(x3), k3)
        acc = vec_a()
        for n1 in range(P):
            t2 = vec_t()
            c2 = g2
            for n2 in range(P):
                s = vec_d()
                base = start + (c1 * k2 + c2) * k3
                c3 = g3
                for n3 in range(P):
                    s = axis(s, w3[n3], field[r, base + c3])
                    c3 = _down(c3, k3)
                t2 = pairs(t2, w2[n2], s)
                c2 = _down(c2, k2)
            acc = triples(acc, w1[n1], t2)
            c1 = _down(c1, k1)
        for l in range(wp.static(D)):
            for m in range(wp.static(2 * l + 1)):
                v = real(0.0)
                for q in range(wp.static((l + 1) * (l + 2) // 2)):
                    a = wp.static(_pos(l, 0, 0) + q)
                    v += ops[k, wp.static(l * l + m), a] * acc[a]
                out[j, r, wp.static(l * l + m)] = v

    return forward


@cache
def _reusing(order: int, l_max: int, dtype: torch.dtype) -> tuple[wp.Kernel, wp.Kernel]:
    """The forward kernel that also writes D^alpha, |alpha| <= L + 1, and the adjoint that
    reads them."""
    _require()
    wp.init()
    P, D, real = order, l_max + 1, _WP[dtype]
    n_alpha, n_all = D * (D + 1) * (D + 2) // 6, (D + 1) * (D + 2) * (D + 3) // 6
    vec_a, vec_d, vec_t = (wp.types.vector(k, real) for k in (n_alpha, D, D * (D + 1) // 2))
    vec_a1, vec_d1 = wp.types.vector(n_all, real), wp.types.vector(D + 1, real)
    vec_t1 = wp.types.vector((D + 1) * (D + 2) // 2, real)
    w_low, w_high = _weights(P, D, real), _weights(P, D + 1, real)
    plane, lines, dot = _stages(D)[3:]
    axis1, pairs1, triples1 = _stages(D + 1)[:3]
    opts = {"max_unroll": 1}
    tag = f"p{P}_l{l_max}_{str(dtype)[6:]}"

    def kernel(name: str):
        def build(f):
            f.__name__ = f.__qualname__ = name
            return wp.kernel(f, enable_backward=False, module="unique", module_options=opts)

        return build

    @kernel("k1m_" + tag)
    def forward(
        u: wp.array2d(dtype=wp.float64),
        n: int,
        table: wp.array(dtype=wp.int32),
        field: wp.array2d(dtype=real),
        ops: wp.array3d(dtype=real),
        out: wp.array3d(dtype=real),
        moments: wp.array3d(dtype=real),
    ):
        j, r = wp.tid()
        k = j // n
        k1, k2, k3, start = table[4 * k], table[4 * k + 1], table[4 * k + 2], table[4 * k + 3]
        x1, x2, x3 = wp.floor(u[j, 0]), wp.floor(u[j, 1]), wp.floor(u[j, 2])
        w1, w2, w3 = w_high(u[j, 0] - x1), w_high(u[j, 1] - x2), w_high(u[j, 2] - x3)
        c1, g2, g3 = _mod(int(x1), k1), _mod(int(x2), k2), _mod(int(x3), k3)
        acc = vec_a1()
        for n1 in range(P):
            t2 = vec_t1()
            c2 = g2
            for n2 in range(P):
                s = vec_d1()
                base = start + (c1 * k2 + c2) * k3
                c3 = g3
                for n3 in range(P):
                    s = axis1(s, w3[n3], field[r, base + c3])
                    c3 = _down(c3, k3)
                t2 = pairs1(t2, w2[n2], s)
                c2 = _down(c2, k2)
            acc = triples1(acc, w1[n1], t2)
            c1 = _down(c1, k1)
        for l in range(wp.static(D)):
            for m in range(wp.static(2 * l + 1)):
                v = real(0.0)
                for q in range(wp.static((l + 1) * (l + 2) // 2)):
                    a = wp.static(_pos(l, 0, 0) + q)
                    v += ops[k, wp.static(l * l + m), a] * acc[a]
                out[j, r, wp.static(l * l + m)] = v
        for q in range(wp.static(n_all)):
            moments[j, r, wp.static(q)] = acc[wp.static(q)]

    @kernel("k1s_" + tag)
    def adjoint(
        u: wp.array2d(dtype=wp.float64),
        n: int,
        table: wp.array(dtype=wp.int32),
        ops: wp.array3d(dtype=real),
        grad: wp.array3d(dtype=real),
        moments: wp.array3d(dtype=real),
        want_field: int,
        want_u: int,
        g_field: wp.array2d(dtype=real),
        g_u: wp.array2d(dtype=wp.float64),
    ):
        j, r = wp.tid()
        k = j // n
        g = vec_a()
        for l in range(wp.static(D)):
            for m in range(wp.static(2 * l + 1)):
                v = grad[j, r, wp.static(l * l + m)]
                for q in range(wp.static((l + 1) * (l + 2) // 2)):
                    a = wp.static(_pos(l, 0, 0) + q)
                    g[a] += v * ops[k, wp.static(l * l + m), a]
        if want_u != 0:
            ub = wp.vector(real(0.0), real(0.0), real(0.0))
            for a1 in range(wp.static(D)):
                for a2 in range(wp.static(D - a1)):
                    for a3 in range(wp.static(D - a1 - a2)):
                        v = g[wp.static(_pos(a1, a2, a3))]
                        ub[0] += v * moments[j, r, wp.static(_pos(a1 + 1, a2, a3))]
                        ub[1] += v * moments[j, r, wp.static(_pos(a1, a2 + 1, a3))]
                        ub[2] += v * moments[j, r, wp.static(_pos(a1, a2, a3 + 1))]
            wp.atomic_add(g_u, j, 0, wp.float64(ub[0]))
            wp.atomic_add(g_u, j, 1, wp.float64(ub[1]))
            wp.atomic_add(g_u, j, 2, wp.float64(ub[2]))
        if want_field != 0:
            k1, k2, k3, start = table[4 * k], table[4 * k + 1], table[4 * k + 2], table[4 * k + 3]
            x1, x2, x3 = wp.floor(u[j, 0]), wp.floor(u[j, 1]), wp.floor(u[j, 2])
            w1, w2, w3 = w_low(u[j, 0] - x1), w_low(u[j, 1] - x2), w_low(u[j, 2] - x3)
            c1, g2, g3 = _mod(int(x1), k1), _mod(int(x2), k2), _mod(int(x3), k3)
            for n1 in range(P):
                h0 = plane(vec_t(), w1[n1], g)
                c2 = g2
                for n2 in range(P):
                    e = lines(vec_d(), w2[n2], h0)
                    base = start + (c1 * k2 + c2) * k3
                    c3 = g3
                    for n3 in range(P):
                        wp.atomic_add(g_field, r, base + c3, dot(w3[n3], e))
                        c3 = _down(c3, k3)
                    c2 = _down(c2, k2)
                c1 = _down(c1, k1)

    return forward, adjoint


@cached(64)  # 16 bytes per mesh: a captured graph keeps reading its table, so none is evicted
def _layout(shapes: Shapes, device: torch.device) -> tuple[Tensor, wp.array]:
    """Per mesh (K1, K2, K3, offset in the concatenated
    fields), flat int32, as tensor and Warp array.

    ValueError at 2^31 points or more.
    """
    sizes = [a * b * c for a, b, c in shapes]
    if sum(sizes) >= 2**31:
        raise ValueError(f"kernels.gather_warp indexes points in int32, got {sum(sizes)} points")
    rows = [(*shape, sum(sizes[:k])) for k, shape in enumerate(shapes)]
    table = torch.tensor(rows, dtype=torch.int32, device=device).flatten()
    wp.init()
    return table, wp.from_torch(table, requires_grad=False)


@cached(8)
def _mask(l_max: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """1 on the diagonal blocks of the operators [(l_max + 1)^2, n], else 0."""
    ones = [torch.ones(2 * l + 1, math.comb(l + 2, 2), dtype=dtype) for l in range(l_max + 1)]
    return torch.block_diag(*ones).to(device)


def _launch(
    kernel: wp.Kernel, device: torch.device, dim: tuple[int, int], *inputs: Tensor | wp.array | int
) -> None:
    """wp.launch on the tensors' device (shared memory);
    on CUDA on PyTorch's current stream, _BLOCK threads."""
    args = [wp.from_torch(x, requires_grad=False) if isinstance(x, Tensor) else x for x in inputs]
    if device.type == "cuda":
        stream = wp.stream_from_torch(device)
        wp.launch(kernel, dim=dim, inputs=args, stream=stream, block_dim=_BLOCK)
    else:
        wp.launch(kernel, dim=dim, inputs=args, device="cpu")


def _forward(u: Tensor, fields: Tensor, shapes: Shapes, order: int, ops: Tensor) -> Tensor:
    """V [M, N, R, (l_max + 1)^2] in the dtype of the fields [R, points], one launch."""
    (m, n, _), r, c = u.shape, fields.shape[0], ops.shape[1]
    fwd = _kernel(order, math.isqrt(c) - 1, fields.dtype)
    out = fields.new_empty(m, n, r, c)
    inputs = (u.flatten(0, 1), n, _layout(shapes, u.device)[1], fields, ops, out.view(-1, r, c))
    _launch(fwd, u.device, (m * n, r), *inputs)
    return out


class _Meshes(torch.autograd.Function):
    """Gather of fields [R, points] with its adjoint from the moments kept by the forward;
    create_graph=True raises."""

    @staticmethod
    def forward(ctx, u: Tensor, fields: Tensor, shapes: Shapes, order: int, ops: Tensor) -> Tensor:
        ctx.geometry = (shapes, order)
        ctx.save_for_backward(u, ops)
        (m, n, _), r, c = u.shape, fields.shape[0], ops.shape[1]
        l_max = math.isqrt(c) - 1
        fwd, _ = _reusing(order, l_max, fields.dtype)
        out = fields.new_empty(m, n, r, c)
        ctx.moments = fields.new_empty(m * n, r, math.comb(l_max + 4, 3))
        table = _layout(shapes, u.device)[1]
        inputs = (u.flatten(0, 1), n, table, fields, ops, out.view(-1, r, c), ctx.moments)
        _launch(fwd, u.device, (m * n, r), *inputs)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.gather_warp has first derivatives only (backward with create_graph=True); "
                "use mesh_base(..., fused=False) for second derivatives"
            )
        need_u, need_fields, _, _, need_ops = ctx.needs_input_grad
        return _reused(ctx, grad, need_u, need_fields, need_ops)


def _reused(ctx, grad: Tensor, need_u: bool, need_fields: bool, need_ops: bool) -> tuple:
    """The gradients of _Meshes from the moments its forward kept."""
    (u, ops), moments, (shapes, order) = ctx.saved_tensors, ctx.moments, ctx.geometry
    (m, n, _), r, c = u.shape, moments.shape[1], ops.shape[1]
    l_max = math.isqrt(c) - 1
    grad = grad.contiguous().view(-1, r, c)
    points = sum(a * b * c3 for a, b, c3 in shapes)
    g_fields = grad.new_zeros(r, points) if need_fields else None
    g_u = torch.zeros(m, n, 3, dtype=u.dtype, device=u.device) if need_u else None
    if need_u or need_fields:
        x = u.flatten(0, 1)
        # in the place of an output not wanted, an input of its type that is not written
        spare = grad.view(-1, c) if g_fields is None else g_fields
        outs = (spare, x if g_u is None else g_u.view(-1, 3))
        wants = (int(need_fields), int(need_u))
        _, adj = _reusing(order, l_max, grad.dtype)
        table = _layout(shapes, u.device)[1]
        _launch(adj, u.device, (m * n, r), x, n, table, ops, grad, moments, *wants, *outs)
    g_ops = None
    if need_ops:  # Mbar, kept on the diagonal blocks
        low = moments.view(m, n * r, -1)[..., : math.comb(l_max + 3, 3)]
        g_ops = (grad.view(m, n * r, c).mT @ low) * _mask(l_max, ops.dtype, ops.device)
    return g_u, g_fields, None, None, g_ops


def rungs(u: Tensor, fields: Tensor, shapes: Shapes, order: int, ops: Tensor) -> Tensor:
    """meshes with the fields as [R, points]: no transposed copy of a field that is made
    rung by rung."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (u, fields, ops)):
        return _Meshes.apply(u, fields, shapes, order, ops)
    return _forward(u, fields, shapes, order, ops)


def meshes(u: Tensor, fields: Tensor, shapes: Shapes, order: int, ops: Tensor) -> Tensor:
    """kernels.gather.gather(u, fields, shapes, order, ops) in one launch for all meshes.

    u [M, N, 3] float64, fields [points, R], ops [M, (l_max + 1)^2, n] float32 or float64, any
    strides; returns [M, N, R, (l_max + 1)^2]. Only the diagonal blocks of ops are read. First
    derivatives in u, fields and ops.
    """
    return rungs(u, fields.mT, shapes, order, ops)


def gather(
    u: Tensor, field: Tensor, shape: tuple[int, int, int], order: int, ops: list[Tensor]
) -> Tensor:
    """mesh._gather(u, field, shape, order, ops) on one mesh: u [N, 3] float64, field [K1 K2 K3, R],
    ops the M^(l) [2l + 1, n_l]; returns [N, R, (l_max + 1)^2].
    """
    return meshes(u[None], field, (shape,), order, torch.block_diag(*ops)[None])[0]
