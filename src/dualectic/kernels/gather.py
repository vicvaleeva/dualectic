"""K1: the gather of the fields at the atoms, with a hand-written first-order adjoint. Twin:
mesh._gather under autograd.

Field f is a mesh of shape K_f; for the atom at mesh coordinates u_f, t = u_f - floor(u_f),

    D_f^alpha = sum_{n in [0, P)^3} F_f[floor(u_f) - n] prod_a W_(alpha_a)(t_a + n_a),
    W_d = M_P^(d),

and V_f[l^2 + l + m] = sum_{|alpha| = l} M_f^(l)_{m alpha} D_f^alpha (Hobson's theorem; block
diagonal operators of mesh._operators). Each mesh is padded periodically by P - 1 points in
front of each axis (_layout), so an atom's window is contiguous; the window is contracted with
the 1D weights axis by axis in batched matrix products. Atoms in chunks of memory.chunk.

Adjoint for the cotangent Vbar (d/du_a maps M_P^(d) to M_P^(d+1) on axis a):

    Gbar^alpha[r]   = sum_m Vbar[r, l^2 + l + m] M^(l)_{m alpha},          |alpha| = l <= l_max
    ubar_a          = sum_r sum_alpha Gbar^alpha[r] D^(alpha + e_a)[r]
    Mbar^(l)        = sum_atoms sum_r Vbar[r, l-block]^T D^(l)[r]
    Fbar[g - n, r] += sum_alpha Gbar^alpha[r] prod_a W_(alpha_a)(t_a + n_a),   g = floor(u).

Second derivatives are refused (the twin has them). Weights in float64 from u, rounded to the
dtype of the field; tables cached per device (memory.cached).
"""

import math

import numpy as np
import torch
from torch import Tensor

from dualectic.longrange import mesh, spectra
from dualectic.memory import cached, chunk

Shapes = tuple[tuple[int, int, int], ...]


@cached(64)
def _tables(order: int, l_max: int, extra: bool, device: torch.device) -> tuple[Tensor, ...]:
    """Constant tables for d = l_max + 1 (+ 1 if extra) derivative orders.

    Spline pieces at window points q = P - 1 - n, coef[e, (q, d)] (float64); flat indices
    a1 d^2 + a2 d + a3 of all |alpha| <= l_max (+ 1), by degree then mesh._monomials; if extra, the
    positions of alpha + e_a, flat [n(l_max) 3].
    """
    top = l_max + extra
    d = top + 1
    spline = torch.as_tensor(spectra._spline(order, top), device=device)  # [d, n, e]
    coef = spline.flip(1).permute(2, 1, 0).reshape(order, order * d)
    alphas = [tuple(map(int, a)) for l in range(top + 1) for a in mesh._monomials(l)[1]]
    cols = torch.tensor([(a * d + b) * d + c for a, b, c in alphas], device=device)
    if not extra:
        return coef, cols
    where = {a: i for i, a in enumerate(alphas)}
    low = alphas[: math.comb(l_max + 3, 3)]
    shift = [
        where[tuple(int(x) + (i == a) for i, x in enumerate(al))] for al in low for a in range(3)
    ]
    return coef, cols, torch.tensor(shift, device=device)


@cached(4)  # the two groups of mesh_base for two cells
def _layout(shapes: Shapes, order: int, device: torch.device) -> Tensor:
    """Source index in the meshes of every point of the padded meshes, laid end to end.

    Point i of a padding is point (i - P + 1) mod K of
    its mesh. int32 below 2^31 points, else int64.
    """
    source, base = [], 0
    for shape in shapes:
        i = [(np.arange(k + order - 1) - order + 1) % k for k in shape]
        source.append(base + ((i[0][:, None, None] * shape[1] + i[1][:, None]) * shape[2] + i[2]))
        base += math.prod(shape)
    source = np.concatenate([x.ravel() for x in source])
    itype = torch.int32 if len(source) < 2**31 else torch.int64
    return torch.as_tensor(source, dtype=itype, device=device)


@cached(16)
def _geometry(
    shapes: Shapes, order: int, r: int, itype: torch.dtype, device: torch.device
) -> tuple[Tensor, ...]:
    """Window tables in an array [padded points, R]: shapes [M, 1, 3], strides [M, 3, 1] and starts
    [M, 1, 1] times R (float64), offsets of the window points [M, 1, P^3 R] (itype).
    """
    q, stride, start, offsets, at = np.arange(order), [], [], [], 0
    for shape in shapes:
        k1, k2 = shape[1] + order - 1, shape[2] + order - 1
        stride.append((k1 * k2, k2, 1))
        start.append(at)
        offsets.append(((q[:, None, None] * k1 + q[:, None]) * k2 + q).ravel())
        at += (shape[0] + order - 1) * k1 * k2
    offsets = np.stack(offsets)
    offsets = (offsets[:, None, :, None] * r + np.arange(r)).reshape(len(shapes), 1, -1)
    f64 = {"dtype": torch.float64, "device": device}
    return (
        torch.tensor(shapes, **f64)[:, None],
        torch.tensor(stride, **f64)[..., None] * r,
        torch.tensor(start, **f64)[:, None, None] * r,
        torch.as_tensor(offsets, dtype=itype, device=device),
    )


def _weights(u: Tensor, g: Tensor, coef: Tensor, dtype: torch.dtype) -> Tensor:
    """M_P^(d)(t_a + P - 1 - q) at the window points, t = u - floor(u), [..., 3, P, d].

    Powers of t by doubling (not cumprod, a sequential scan), times the pieces in one product;
    float64, rounded to dtype.
    """
    n = coef.shape[0]
    p = u.new_ones(*u.shape, n)
    torch.sub(u, g, out=p[..., 1])
    k = 1
    while k < n - 1:  # t^(k+1)..t^(2k) = t^(1..k) t^k
        m = min(k, n - 1 - k)
        torch.mul(p[..., 1 : m + 1], p[..., k : k + 1], out=p[..., k + 1 : k + m + 1])
        k += m
    return (p.view(-1, n) @ coef).view(*u.shape, n, -1).to(dtype)


def _windows(g: Tensor, shapes: Shapes, order: int, r: int, size: int) -> Tensor:
    """Flat indices [M J P^3 R] of the window numbers in the padded array of size numbers.

    g = floor(u) [M, J, 3] in float64 (exact below 2^53). int32 if size < 2^31, else int64.
    """
    itype = torch.int32 if size < 2**31 else torch.int64
    shape, stride, start, offsets = _geometry(shapes, order, r, itype, g.device)
    corner = torch.baddbmm(start, torch.remainder(g, shape), stride)  # [M, J, 1]
    return (corner.to(itype) + offsets).flatten()


def _numbers(index: Tensor, r: int, size: int) -> Tensor:
    """Flat indices of the R numbers at the points index of an array [points, R].

    One-dimensional index_select and index_add are faster on the CPU than rows. int32 if
    size < 2^31, else int64.
    """
    itype = torch.int32 if size < 2**31 else torch.int64
    index = index.to(itype)
    if r == 1:
        return index
    return (index[:, None] * r + torch.arange(r, dtype=itype, device=index.device)).flatten()


def _pad(fields: Tensor, shapes: Shapes, order: int) -> Tensor:
    """Padded fields of _layout: [padded points, R]."""
    source, r = _layout(shapes, order, fields.device), fields.shape[1]
    source = _numbers(source, r, len(source) * r)
    return fields.flatten().index_select(0, source).view(-1, fields.shape[1])


def _forward(
    u: Tensor,
    pad: Tensor,
    shapes: Shapes,
    order: int,
    ops: Tensor,
    size: int,
    keep: bool,
    extra: bool,
) -> tuple[Tensor, Tensor | None]:
    """V [M, N, R, (l_max + 1)^2] and, if keep, D^alpha
    [M, N, R, n] for |alpha| <= l_max (+ 1 if extra)."""
    m, r, l_max = len(u), pad.shape[1], math.isqrt(ops.shape[1]) - 1
    coef, cols, *_ = _tables(order, l_max, extra, u.device)
    n, values, kept = ops.shape[2], [], []
    for uc in u.split(size, 1):
        j = uc.shape[1]
        g = torch.floor(uc)
        w = _weights(uc, g, coef, pad.dtype).flatten(0, 1)  # [(M J), 3, P, d]
        x = pad.flatten().index_select(0, _windows(g, shapes, order, r, pad.numel()))
        x = x.view(m * j, order, -1)
        for a in range(3):  # contract the leading axis, append its derivative index
            x = (x.mT @ w[:, a]).view(m * j, order if a < 2 else r, -1)
        x = x.index_select(-1, cols).view(m, j * r, -1)
        values.append((x[..., :n] @ ops.mT).view(m, j, r, -1))
        kept += [x.view(m, j, r, -1)] if keep else []
    if len(values) == 1:
        return values[0], kept[0] if keep else None
    return torch.cat(values, 1), torch.cat(kept, 1) if keep else None


class _Gather(torch.autograd.Function):
    """Gather keeping D^alpha for the adjoint; create_graph=True raises."""

    @staticmethod
    def forward(
        ctx,
        u: Tensor,
        fields: Tensor,
        shapes: Shapes,
        order: int,
        ops: Tensor,
        size: int,
        extra: bool,
    ) -> Tensor:
        values, kept = _forward(
            u, _pad(fields, shapes, order), shapes, order, ops, size, True, extra
        )
        ctx.save_for_backward(u, kept, ops)
        ctx.geometry = (shapes, order, size, extra, fields.shape)
        return values

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.gather has first derivatives only (backward with create_graph=True); "
                "use mesh_base(..., fused=False) for second derivatives"
            )
        u, kept, ops = ctx.saved_tensors
        shapes, order, size, extra, (points, r) = ctx.geometry
        l_max, n, m = math.isqrt(ops.shape[1]) - 1, ops.shape[2], len(u)
        coef, cols = _tables(order, l_max, False, u.device)
        grad = grad.to(ops.dtype).flatten(1, 2)  # [M, (N R), (l_max + 1)^2]
        g_alpha = (grad @ ops).view(m, -1, r, n)
        g_ops = grad.mT @ kept[..., :n].flatten(1, 2) if ctx.needs_input_grad[4] else None
        g_u = None
        if extra:
            shift = _tables(order, l_max, True, u.device)[2]
            d = kept.index_select(-1, shift).view(m * len(kept[0]), -1, 3)  # [(M N), (R n), 3]
            g_u = (g_alpha.view(len(d), 1, -1) @ d).view(m, -1, 3).to(u.dtype)
            del d  # before the products below, which set the peak of the call
        g_fields = None
        if ctx.needs_input_grad[1]:
            source = _layout(shapes, order, u.device)
            source = _numbers(source, r, len(source) * r)
            g_pad = grad.new_zeros(len(source))
            for uc, gc in zip(u.split(size, 1), g_alpha.split(size, 1), strict=True):
                j = uc.shape[1]
                g = torch.floor(uc)
                w = _weights(uc, g, coef, grad.dtype).flatten(0, 1)
                x = gc.new_zeros(m, j, r, (l_max + 1) ** 3).index_copy_(-1, cols, gc)
                for a in (2, 1, 0):  # the products of the forward, transposed, in reverse order
                    x = w[:, a] @ x.view(m * j, -1, l_max + 1).mT
                g_pad.index_add_(0, _windows(g, shapes, order, r, len(source)), x.flatten())
            g_fields = grad.new_zeros(points * r).index_add_(0, source, g_pad).view(points, r)
        return g_u, g_fields, None, None, g_ops, None, None


def gather(
    u: Tensor, fields: Tensor, shapes: Shapes, order: int, ops: Tensor, size: int | None = None
) -> Tensor:
    """mesh._gather on each mesh shapes[m] for all atoms, with the hand-written adjoint.

    u [M, N, 3] float64, fields [points, R] (meshes one after the other), ops
    [M, (l_max + 1)^2, n] of mesh._operators in the fields' dtype; returns [M, N, R, (l_max + 1)^2].
    Atoms in chunks of size (default memory.chunk). First derivatives only.
    """
    size = size or chunk(3 * len(u) * fields.shape[1] * order**3, u.device)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (u, fields, ops)):
        return _Gather.apply(u, fields, shapes, order, ops, size, u.requires_grad)
    return _forward(u, _pad(fields, shapes, order), shapes, order, ops, size, False, False)[0]
