"""Spreading weights onto a periodic mesh, with a hand-written adjoint.

Smooth particle-mesh Ewald (U. Essmann et al., J. Chem. Phys. 103, 8577 (1995); algorithm only):

    Q[g] = sum_i w_i prod_a M_P(u_ia - g_a)

With g_i = floor(u_i), t_i = u_i - g_i, the adjoint for the cotangent Qbar is

    wbar_i = sum_n Qbar[g_i - n] prod_a M_P(t_ia + n_a),
    ubar_ia = w_i sum_n Qbar[g_i - n] M_P'(t_ia + n_a) prod_(b != a) M_P(t_ib + n_b),

built from differentiable operations, so the spreading is twice differentiable.
"""

import math

import torch
from torch import Tensor

from dualectic.longrange import mesh
from dualectic.longrange.meshplan import counts
from dualectic.memory import cached, chunk


def _spread(u: Tensor, weights: Tensor, shape: tuple[int, int, int], order: int) -> Tensor:
    """sum_i w_i prod_a M_P(u_ia - g_a), P = order, flat [K1 K2 K3]."""
    g0, w = mesh._weights(u, order, 0, weights.dtype)
    w = w[:, :, 0]
    v = weights[:, None, None, None] * w[:, 0, :, None, None] * w[:, 1, None, :, None]
    v = v * w[:, 2, None, None, :]
    points = mesh._points(g0, shape, order)
    return weights.new_zeros(math.prod(shape)).index_add_(0, points.flatten(), v.flatten())


class _Spread(torch.autograd.Function):
    """_spread with the adjoint of the module docstring."""

    @staticmethod
    def forward(ctx, u: Tensor, weights: Tensor, shape: tuple[int, int, int], order: int) -> Tensor:
        ctx.save_for_backward(u, weights)
        ctx.geometry = (shape, order)
        return _spread(u, weights, shape, order)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        u, weights = ctx.saved_tensors
        shape, order = ctx.geometry
        g0, w = mesh._weights(u, order, 1, grad.dtype)  # [J, 3, 2, P]
        points = mesh._points(g0, shape, order)
        window = grad.index_select(0, points.flatten()).view(points.shape)  # 1D: fast on the CPU
        # jan,jbm,jcl,jnml->jabc, outer axis first (faster than torch.einsum's order)
        d = torch.bmm(w[:, 0], window.view(len(u), order, -1))
        d = torch.einsum("jbm,jaml->jabl", w[:, 1], d.view(len(u), 2, order, order))
        d = torch.einsum("jcl,jabl->jabc", w[:, 2], d)
        g_u = weights[:, None] * torch.stack([d[:, 1, 0, 0], d[:, 0, 1, 0], d[:, 0, 0, 1]], -1)
        return g_u, d[:, 0, 0, 0], None, None


def cells(u: Tensor, shape: tuple[int, int, int]) -> Tensor:
    """Permutation of the atoms by row-major mesh cell of u [N, 3], for cache locality.

    The flat cell index is float64 (exact below 2^53).
    """
    cell = torch.remainder(torch.floor(u.detach()), counts(shape, u.dtype, u.device))
    return (cell @ counts((shape[1] * shape[2], shape[2], 1), u.dtype, u.device)).argsort()


def spread(u: Tensor, weights: Tensor, shape: tuple[int, int, int], order: int) -> Tensor:
    """Spreading of the module docstring: u [N, 3] float64, weights [N] -> flat [K1 K2 K3].

    Atoms in chunks of memory.chunk, summed as they come; the backward keeps only the inputs.
    """
    size = chunk(4 * order**3, u.device)
    parts = (
        _Spread.apply(uc, wc, shape, order)
        for uc, wc in zip(u.split(size), weights.split(size), strict=True)
    )
    q = next(parts)
    for part in parts:
        q = q + part
    return q


@cached(16)
def offsets(orders: tuple[int, ...], device: torch.device) -> Tensor:
    """P / 2 per order, [M, 1, 1] float64: the shift of the mesh coordinates."""
    return torch.tensor(orders, dtype=torch.float64, device=device)[:, None, None] / 2
