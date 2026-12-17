"""Kernel K2: the site sums of Eq. eq:compressed_energy
with a hand-written first derivative in the atomic base,

    site_j = sum_sigma sum_r sum_mu C^sigma_{mu_1..mu_(n-1)} prod_m B^{sigma,m}_{r mu_m}(r_j),
    B^{sigma,m}_{r mu} = sum_beta U^{sigma,m}_{beta r} A_{beta l_m mu}(r_j).

Twin: longrange.contract.contract_cp. Each channel splits as in contract.invariants
(stack.halves), C^sigma = scale sum_M left_{.., M} right_{.., M}; a half has rows
H_{rM} = sum_mu t_{mu, M} prod_m B^m_{r mu_m} (t a tensor of one or two variables, or the
identity), and the terms are scale sum_{r, M} H^left_{rM} H^right_{rM}.

Adjoint per atom (site sums are local):
    dH^left = scale H^right, dH^right = scale H^left;
    identity: dB = dH; one variable: dB_{ra} = sum_M t_{aM} dH_{rM};
    two variables: dB^1_{ra} = sum_{b, M} t_{abM} B^2_{rb} dH_{rM} (unfolding t_{a, (bM)} times
        B^2 x dH), dB^2 likewise with t_{b, (aM)} and B^1 x dH;
    dA_{beta l a} = sum_r U^m_{beta r} dB^m_{ra}, summed over the variables m of degree l.

Where stack.stacked(device), all channels go at once through the tables of longrange.stack
(_stacked_chunk): H = F prod_i G_i, G_i = T[products_i], adjoint Y = F^T dH,
dT = D (Y prod_(j != i) G_j)_i, dA_l = U_l dT_l.

Layout per chunk: [mu, rank, atom], atoms last; channels one at a time. A chunk holds about
BUDGET bytes of temporaries on the CPU, BUDGET_GPU elsewhere, BUDGET_STACK on the stacked route;
the budgets are read at each call. Plans (cast factors and unfoldings) are cached per channels,
factors, dtype, device, l_max and route.
"""

import functools
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from dualectic.decomposition.angular import Channel
from dualectic.longrange.contract import PairChannel
from dualectic.longrange.stack import Stack, halves, stack, stacked, stacked_factors, table

BUDGET = 2**24  # bytes per chunk on the CPU
BUDGET_GPU = 2**30  # bytes per chunk of the dense route on any other device (MPS)
# bytes per chunk of the stacked route off the CPU
BUDGET_STACK = 2**32
_CACHE = 16  # plans kept


@dataclass(frozen=True, eq=False)
class _Half:
    """Half of a channel: degrees, factors U^T [R, n_rad] and U [n_rad, R], row width W, and for a
    tensor t its unfoldings t^T [W, prod(2l + 1)] (forward) and t [2l + 1, W] or t_{a, (bM)},
    t_{b, (aM)} (adjoint); forward is None for the identity.
    """

    degrees: tuple[int, ...]
    ut: tuple[Tensor, ...]
    u: tuple[Tensor, ...]
    width: int
    forward: Tensor | None
    adjoint: tuple[Tensor, ...]


def _half(
    degrees: tuple[int, ...],
    t: Tensor | None,
    us: list[Tensor],
    dtype: torch.dtype,
    device: torch.device,
) -> _Half:
    """_Half of stack.halves' degrees and t with the factors us, in dtype on device."""
    ut = tuple(u.mT.to(device=device, dtype=dtype).contiguous() for u in us)
    u = tuple(u.to(device=device, dtype=dtype).contiguous() for u in us)
    if t is None:
        return _Half(degrees, ut, u, 2 * degrees[0] + 1, None, ())
    d = [2 * l + 1 for l in degrees]
    t = t.to(device=device, dtype=dtype).reshape(*d, -1)
    w = t.shape[-1]
    if len(d) == 1:
        adjoint = (t.contiguous(),)
    else:
        adjoint = (t.reshape(d[0], -1), t.transpose(0, 1).reshape(d[1], -1).contiguous())
    return _Half(degrees, ut, u, w, t.reshape(-1, w).mT.contiguous(), adjoint)


def plan(
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[tuple[_Half, _Half, float]], int]:
    """Halves (left, right, scale) of every channel in dtype on device, and temporaries per atom."""
    out, per_atom = [], 0
    for s, (channel, us) in enumerate(zip(channels, factors, strict=True)):
        pair, scale = halves(channel, s)
        left, right = (_half(d, t, us[v], dtype, device) for _, d, t, v in pair)
        out.append((left, right, scale))
        size = 0
        for h in (left, right):
            d = [2 * l + 1 for l in h.degrees]
            size += 2 * sum(d) + 2 * h.width + (len(d) - 1) * (d[0] * d[-1] + sum(d) * h.width)
        per_atom = max(per_atom, us[0].shape[1] * size)
    return out, per_atom


_PLANS: dict[tuple, tuple[tuple, tuple]] = {}


def _stacked_plan(
    channels: list,
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
    l_max: int,
) -> tuple[Stack, Tensor]:
    """Stack of the channels (stack.stack) and the stacked factors, in dtype on device."""
    ranks = tuple(us[0].shape[1] for us in factors)
    s = stack(tuple(channels), ranks, factors[0][0].shape[0], l_max, dtype, device)
    return s, stacked_factors(s, [[u.to(device) for u in us] for us in factors], dtype)


def _cached(
    channels: list,
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
    l_max: int,
    stacked: bool,
) -> tuple:
    """_stacked_plan or plan, for the last _CACHE argument sets, built outside inference mode.

    Keys hold the channels and factors (so ids stay valid) and the factors' version counters.
    """
    held = (tuple(channels), tuple(u for us in factors for u in us))
    key = (*map(id, held[0]), None, *((id(u), u._version) for u in held[1]))
    key = (*key, dtype, device, l_max, stacked)
    if key not in _PLANS:
        if len(_PLANS) >= _CACHE:
            del _PLANS[next(iter(_PLANS))]
        with torch.inference_mode(False):
            if stacked:
                _PLANS[key] = held, _stacked_plan(channels, factors, dtype, device, l_max)
            else:
                _PLANS[key] = held, plan(channels, factors, dtype, device)
    return _PLANS[key][1]


def _variables(h: _Half, x: Tensor) -> list[Tensor]:
    """B [2l + 1, R, atoms] of a half's variables from x [(l_max + 1)^2, n_rad, atoms]."""
    return [torch.matmul(u, x[l * l : (l + 1) ** 2]) for l, u in zip(h.degrees, h.ut, strict=True)]


def _rows(h: _Half, b: list[Tensor]) -> Tensor:
    """H [W, R, atoms] of a half from the B [2l + 1, R, atoms] of its variables."""
    if h.forward is None:
        return b[0]
    p = b[0] if len(b) == 1 else (b[0][:, None] * b[1][None]).flatten(0, 1)
    return (h.forward @ p.flatten(1)).view(h.width, *b[0].shape[1:])


def _back(h: _Half, b: list[Tensor], dh: Tensor) -> list[Tensor]:
    """dB [2l + 1, R, atoms] of the variables of a half from dH [W, R, atoms]."""
    if h.forward is None:
        return [dh]
    if len(b) == 1:
        return [(h.adjoint[0] @ dh.flatten(1)).view_as(b[0])]
    z = [(x[:, None] * dh[None]).flatten(0, 1).flatten(1) for x in b]
    return [(h.adjoint[0] @ z[1]).view_as(b[0]), (h.adjoint[1] @ z[0]).view_as(b[1])]


def _chunk(a: Tensor, channels: list, adjoint: bool) -> tuple[Tensor, Tensor | None]:
    """Site sums [atoms] of a [atoms, n_rad, (l_max + 1)^2] and, if adjoint, d/da."""
    x = a.permute(2, 1, 0).contiguous()
    site = a.new_zeros(a.shape[0])
    dx = torch.zeros_like(x) if adjoint else None
    for left, right, scale in channels:
        b = [_variables(h, x) for h in (left, right)]
        hl, hr = _rows(left, b[0]), _rows(right, b[1])
        site = site + scale * (hl * hr).sum((0, 1))
        if adjoint:
            for h, bh, dh in ((left, b[0], scale * hr), (right, b[1], scale * hl)):
                for l, u, db in zip(h.degrees, h.u, _back(h, bh, dh), strict=True):
                    dx[l * l : (l + 1) ** 2] += torch.matmul(u, db)
    return site, None if dx is None else dx.permute(2, 1, 0)


def _stacked_chunk(a: Tensor, s: Stack, u: Tensor, adjoint: bool) -> tuple[Tensor, Tensor | None]:
    """As _chunk, through the Stack s; u = stack.stacked_factors."""
    n, r0, w = a.shape[0], s.rank, s.width
    t = table(s, a.permute(2, 1, 0).contiguous(), u)
    g = t.index_select(0, s.products.flatten()).view(*s.products.shape, r0 * n).unbind(0)
    h = s.forward @ functools.reduce(torch.mul, g[1:], g[0])
    site = (h[:w] * h[w:]).view(-1, n).sum(0)
    if not adjoint:
        return site, None
    y = s.backward @ h
    z = torch.stack([functools.reduce(torch.mul, g[:i] + g[i + 1 :], y) for i in range(len(g))])
    dt = s.adjoint @ z.flatten(0, 1)
    dx = torch.cat(
        [
            torch.matmul(
                u[:, k : k + i * r0], dt[row : row + (2 * l + 1) * i].view(2 * l + 1, i * r0, n)
            )
            for l, i, row, k in s.degrees
        ]
    )
    return site, dx.permute(2, 1, 0)


def _evaluate(base: Tensor, p: tuple, adjoint: bool) -> tuple[Tensor, Tensor | None]:
    """_chunk or _stacked_chunk over equal chunks of about the current budget."""
    dense = isinstance(p[0], list)
    per_atom = p[1] if dense else p[0].per_atom
    n = base.shape[0]
    budget = BUDGET if base.device.type == "cpu" else BUDGET_GPU if dense else BUDGET_STACK
    size = max(1, budget // ((per_atom + 2 * math.prod(base.shape[1:])) * base.element_size()))
    size = max(1, math.ceil(n / max(1, math.ceil(n / size))))
    site = base.new_empty(n)
    grad = base.new_empty(base.shape) if adjoint else None
    for start in range(0, n, size):
        rows = slice(start, start + size)
        a = base[rows]
        if dense:
            site[rows], g = _chunk(a, p[0], adjoint)
        else:
            site[rows], g = _stacked_chunk(a, *p, adjoint)
        if adjoint:
            grad[rows] = g
    return site, grad


class _SiteSums(torch.autograd.Function):
    """Site sums with their derivative from the same pass; backward scales it per atom and refuses
    create_graph=True.
    """

    @staticmethod
    def forward(ctx, base: Tensor, p: tuple) -> Tensor:
        site, grad = _evaluate(base, p, True)
        ctx.save_for_backward(grad)
        return site

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.contraction.site_sums is differentiable once (create_graph=True asks "
                "for more); use contract.contract_cp"
            )
        (grad,) = ctx.saved_tensors
        return g[:, None, None] * grad, None


def site_sums(
    base: Tensor,
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
) -> Tensor:
    """Site sums of Eq. eq:compressed_energy, [N], equal to contract.contract_cp to rounding.

    Differentiable once, in the base only; create_graph=True raises RuntimeError. Factors are
    constants (ValueError if one requires grad), cached by identity and version; channels are
    cached by identity and must not change in place. N = 0 gives [0].
    """
    if any(u.requires_grad for us in factors for u in us):
        raise ValueError("the kernel takes the factors as constants; use contract.contract_cp")
    l_max = math.isqrt(base.shape[2]) - 1
    p = _cached(channels, factors, base.dtype, base.device, l_max, stacked(base.device))
    if torch.is_grad_enabled() and base.requires_grad:
        return _SiteSums.apply(base, p)
    return _evaluate(base, p, False)[0]
