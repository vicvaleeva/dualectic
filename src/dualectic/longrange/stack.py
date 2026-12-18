"""The channels of one ring order stacked into a number of tensor operations independent of the
number of channels: the terms of Eq. eq:compressed_energy for contract.invariants (autograd) and
kernels.contraction (K2); and the split of a channel into halves shared by every route.

Route: stacked(device) is dense on the CPU and MPS, stacked elsewhere; STACKED forces either.
Under create_graph the stacked route keeps every chunk's temporaries, so its training memory
grows with the atoms of a frame faster than the dense route's.

Each channel splits as C^sigma = scale sum_M left_{.., M} right_{.., M}; its rank R_sigma is cut
into pieces of R0 = min_sigma R_sigma columns, the last padded with a zero column, so padded
columns contribute exact zeros. For a piece q and a half with tensor t (scale folded into the
left; identity for none),

    H_{q M} = sum_mu t_{mu, M} prod_m B^m_{q mu_m},
    B^m_{q mu} = sum_beta U^{sigma,m}_{beta r} A_{beta l_m mu}.

All B form one table T (rows: degree, mu, variable of a piece; plus a row of ones), one matrix
product per degree. With p the most variables of a half,

    H = F prod_i T[products_i],

F a constant CSR matrix of the nonzeros of every t. Invariants are sums over M of
H^left H^right. With dH = H with halves swapped and G_i = T[products_i]: Y = F^T dH,
d/dT = D (Y prod_(j != i) G_j)_i. Sparse products go through _Product so they stay
differentiable under a batched gradient. Tables are cached (memory.cached) per channels (by
identity), ranks, n_rad, l_max, dtype and device. Inside first_order a single chunk is not
checkpointed (no recomputation in the backward pass; same values bit for bit).
"""

import functools
import itertools
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition.angular import Channel
from dualectic.memory import cached

if TYPE_CHECKING:
    from dualectic.longrange.contract import PairChannel

_BUDGET = 2**30  # temporaries of one chunk of atoms of invariants
STACKED: bool | None = None  # True or False forces the route on every device; None: by device
_FIRST: ContextVar[bool] = ContextVar("first_order", default=False)
_INPUTS: ContextVar[bool] = ContextVar("inputs_only", default=False)


@contextmanager
def first_order(inputs_only: bool = False) -> Iterator[None]:
    """Block whose gradients are taken once (no create_graph): one chunk runs without checkpoint.

    inputs_only: no gradient in a parameter is taken in the block, only in positions and cell.
    """
    tokens = _FIRST.set(True), _INPUTS.set(inputs_only)
    try:
        yield
    finally:
        _FIRST.reset(tokens[0])
        _INPUTS.reset(tokens[1])


def inputs_only() -> bool:
    """Whether the block is a first_order(inputs_only=True)."""
    return _INPUTS.get()


def stacked(device: torch.device) -> bool:
    """Whether the stacked route is taken on device: STACKED if set, else False on CPU and MPS."""
    return device.type not in ("cpu", "mps") if STACKED is None else STACKED


@cached(2048)
def dense(channel: Channel, dtype: torch.dtype) -> Tensor:
    """channel.dense() in dtype on the channel's device, cached per channel (identity) and dtype."""
    return channel.dense().to(dtype)


def halves(channel: "Channel | PairChannel", s: int) -> tuple[list[tuple], float]:
    """Halves (key, degrees, tensor with last index M or None for identity, variables) of channel s,
    and the scale: C^sigma = scale sum_M left_{.., M} right_{.., M}.
    """
    d = channel.degrees
    if not isinstance(channel, Channel):
        a = channel.first.dim() - 1
        keys = channel.keys or ((*d[:2], *channel.intermediate), (*d[2:], *channel.intermediate))
        return [
            (keys[0], d[:a], channel.first, slice(0, a)),
            (keys[1], d[a:], channel.second, slice(a, len(d))),
        ], channel.scale
    return [
        (("C", s), d[:-1], dense(channel, channel.value.dtype), slice(0, -1)),
        (d[-1:], d[-1:], None, slice(-1, None)),
    ], 1.0


@dataclass(frozen=True, eq=False)
class Stack:
    """Constant tables of one set of channels, CSR matrices in the stack's dtype.

    rank R0; per degree (l, I_l, first row of T, first entry of columns); columns: factor column
    per stacked column (last one zero); rows of T (no row of ones); width of a half; products
    [p, n_Q]; forward F [2 width, n_Q]; backward F^T halves swapped [n_Q, 2 width]; adjoint D
    [rows, p n_Q]; segments [pieces, width]; per_rank [sum_sigma R_sigma, pieces R0]; per_channel
    [channels, pieces R0]; transposed: forward, segments, per_rank, per_channel; per_atom:
    temporaries per atom.
    """

    rank: int
    degrees: tuple[tuple[int, int, int, int], ...]
    columns: Tensor
    rows: int
    width: int
    products: Tensor
    forward: Tensor
    backward: Tensor
    adjoint: Tensor
    segments: Tensor
    per_rank: Tensor
    per_channel: Tensor
    transposed: tuple[Tensor, Tensor, Tensor, Tensor]
    per_atom: int


def _pattern(t: Tensor | None, d: int) -> tuple[Tensor, list[Tensor]]:
    """A half in local indices, restricted to nonzeros of t: products [n_P, v] and entries
    (M, product, value) of F, on the host. t None: identity on one variable of d indices.
    """
    if t is None:
        nz, value = torch.arange(d)[:, None].expand(d, 2), torch.ones(d, dtype=torch.float64)
    else:
        t = t.detach().cpu().to(torch.float64)
        nz = t.nonzero()
        value = t[tuple(nz.T)]
    products, product = nz[:, :-1].unique(dim=0, return_inverse=True)
    return products, [nz[:, -1], product, value]


def _csr(entries: list[Tensor], shape: tuple[int, int], dtype, device) -> Tensor:
    """CSR matrix of the distinct entries (rows, cols, values)."""
    rows, cols, values = entries
    coo = torch.sparse_coo_tensor(torch.stack([rows, cols]), values, shape, check_invariants=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta")
        return coo.coalesce().to(dtype=dtype, device=device).to_sparse_csr()


def _both(
    entries: list[Tensor], shape: tuple[int, int], dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    """_csr of the entries and of their transpose."""
    rows, cols, values = entries
    transposed = _csr([cols, rows, values], (shape[1], shape[0]), dtype, device)
    return _csr(entries, shape, dtype, device), transposed


def _at(where: tuple[int, int], index: Tensor) -> Tensor:
    """Rows of T of one variable's indices; where = (row at index 0, step)."""
    return where[0] + index * where[1]


def _cat(parts: list[list[Tensor]]) -> list[Tensor]:
    """Lists of tensors concatenated entry by entry."""
    return [torch.cat(p) for p in zip(*parts, strict=True)]


@cached(16)
def stack(
    channels: tuple["Channel | PairChannel", ...],
    ranks: tuple[int, ...],
    n_rad: int,
    l_max: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Stack:
    """Stack of channels of ranks R_sigma for a base of n_rad radial functions, degrees <= l_max."""
    r0, k = min(ranks), len(channels[0].degrees)
    pieces = [(s, i) for s, r in enumerate(ranks) for i in range(-(-r // r0))]
    found: dict[int, list[tuple[int, int]]] = {}
    for q, (s, _) in enumerate(pieces):
        for m, l in enumerate(channels[s].degrees):
            found.setdefault(l, []).append((q, m))
    start = list(itertools.accumulate((k * r for r in ranks), initial=0))
    offset = list(itertools.accumulate(ranks, initial=0))
    place, degrees, columns, top = {}, [], [], 0
    for l in range(l_max + 1):
        here = found.get(l, [])
        degrees.append((l, len(here), top, len(columns)))
        for j, (q, m) in enumerate(here):
            s, i = pieces[q]
            place[q, m] = top + j, len(here)
            columns += [
                start[s] + m * ranks[s] + c if c < ranks[s] else start[-1]
                for c in range(i * r0, (i + 1) * r0)
            ]
        top += (2 * l + 1) * len(here)
    split = [halves(c, s) for s, c in enumerate(channels)]
    p = max(len(range(k)[var]) for pair, _ in split for *_, var in pair)
    widths = [pair[0][2].shape[-1] for pair, _ in split]
    first = list(itertools.accumulate((widths[s] for s, _ in pieces), initial=0))
    width, patterns = first[-1], {}
    parts: dict[str, list[list[Tensor]]] = {key: [] for key in "qfbdo"}
    n_q = 0
    for q, (s, i) in enumerate(pieces):
        pair, scale = split[s]
        for h, (_, degs, t, var) in enumerate(pair):
            ms = range(k)[var]
            key = ("identity", degs[0]) if t is None else id(t)
            if key not in patterns:
                patterns[key] = _pattern(t, 2 * degs[0] + 1)
            products, (big_m, product, value) = patterns[key]
            value = value * scale if h == 0 else value
            rows = [_at(place[q, m], c) for m, c in zip(ms, products.T, strict=True)]
            mine = n_q + torch.arange(len(products))
            parts["q"].append([torch.stack(rows), torch.full((p - len(ms), len(products)), top)])
            parts["f"].append([h * width + first[q] + big_m, n_q + product, value])
            parts["b"].append([n_q + product, (1 - h) * width + first[q] + big_m, value])
            parts["d"] += [[r, torch.full_like(r, j), mine] for j, r in enumerate(rows)]
            n_q += len(products)
        c = torch.arange(i * r0, min((i + 1) * r0, ranks[s]))
        parts["o"].append([c + offset[s], torch.full_like(c, s), q * r0 + c - i * r0])
    by_rank, by_channel, col = _cat(parts["o"])
    ones = torch.ones(len(col), dtype=torch.float64)
    segment = torch.repeat_interleave(torch.tensor([widths[s] for s, _ in pieces]))
    d_rows, d_product, d_cols = _cat(parts["d"])
    n = len(pieces) * r0
    forward = _both(_cat(parts["f"]), (2 * width, n_q), dtype, device)
    segments = _both(
        [segment, torch.arange(width), torch.ones(width)], (len(pieces), width), dtype, device
    )
    per_rank = _both([by_rank, col, ones], (sum(ranks), n), dtype, device)
    per_channel = _both([by_channel, col, ones], (len(channels), n), dtype, device)
    return Stack(
        rank=r0,
        degrees=tuple(degrees),
        columns=torch.tensor(columns, device=device),
        rows=top,
        width=width,
        products=torch.cat([torch.cat(q) for q in parts["q"]], 1).to(device),
        forward=forward[0],
        backward=_csr(_cat(parts["b"]), (n_q, 2 * width), dtype, device),
        adjoint=_csr(
            [d_rows, d_product * n_q + d_cols, torch.ones(len(d_rows))],
            (top, p * n_q),
            dtype,
            device,
        ),
        segments=segments[0],
        per_rank=per_rank[0],
        per_channel=per_channel[0],
        transposed=(forward[1], segments[1], per_rank[1], per_channel[1]),
        per_atom=r0 * (top + (3 * p + 2) * n_q + 4 * width) + 3 * n_rad * (l_max + 1) ** 2,
    )


def stacked_factors(s: Stack, factors: list[list[Tensor]], dtype: torch.dtype) -> Tensor:
    """U^{sigma,m} stacked [n_rad, sum_l I_l R0] in the
    order of s.columns, in dtype; differentiable."""
    u = [v for us in factors for v in us]
    u = torch.cat([*u, u[0].new_zeros(u[0].shape[0], 1)], 1)
    return u.index_select(1, s.columns).to(dtype)


def table(s: Stack, x: Tensor, u: Tensor) -> Tensor:
    """T [rows + 1, R0, atoms] from x [(l_max + 1)^2, n_rad, atoms] and stacked factors u."""
    n, r0 = x.shape[-1], s.rank
    b = [
        torch.matmul(u[:, c : c + i * r0].mT, x[l * l : (l + 1) ** 2]).view((2 * l + 1) * i, r0, n)
        for l, i, _, c in s.degrees
        if i
    ]
    return torch.cat([*b, x.new_ones(1, r0, n)])


class _Product(torch.autograd.Function):
    """a @ x for a constant sparse a with given transpose at; backward is at @ g via _Product again,
    so differentiable to every order, also under is_grads_batched.
    """

    @staticmethod
    def forward(ctx, a: Tensor, at: Tensor, x: Tensor) -> Tensor:
        ctx.matrices = a, at
        return a @ x

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[None, None, Tensor]:
        a, at = ctx.matrices
        return None, None, _Product.apply(at, a, g)


class _Dense(torch.autograd.Function):
    """Identity whose gradient is made contiguous, as through torch.utils.checkpoint, so that
    later products round alike."""

    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: Tensor) -> Tensor:
        return g.contiguous()


def _half_rows(s: Stack, t: Tensor) -> Tensor:
    """H = F prod_i T[products_i], [2 width, R0 atoms]: left halves, then right halves."""
    g = t.index_select(0, s.products.flatten()).view(*s.products.shape, -1).unbind(0)
    return _Product.apply(s.forward, s.transposed[0], functools.reduce(torch.mul, g[1:], g[0]))


def _terms(base: Tensor, u: Tensor, s: Stack, per_rank: bool) -> Tensor:
    """Invariants of the atoms of base, [N, n_out]."""
    h = _half_rows(s, table(s, base.permute(2, 1, 0), u))
    terms = _Product.apply(s.segments, s.transposed[1], h[: s.width] * h[s.width :])
    terms = terms.view(s.per_rank.shape[1], base.shape[0])
    out = (s.per_rank, s.transposed[2]) if per_rank else (s.per_channel, s.transposed[3])
    return _Product.apply(*out, terms).mT


def invariants(
    base: Tensor,
    channels: "list[Channel] | list[PairChannel]",
    factors: list[list[Tensor]],
    per_rank: bool = False,
) -> Tensor:
    """contract.invariants through the Stack: [N,
    sum_sigma R_sigma] (per_rank) or [N, len(channels)].

    Differentiable to every order in base and factors; checkpointed chunks of about _BUDGET numbers
    (a single chunk inside first_order is not checkpointed).
    """
    ranks = tuple(us[0].shape[1] for us in factors)
    l_max = math.isqrt(base.shape[2]) - 1
    s = stack(tuple(channels), ranks, base.shape[1], l_max, base.dtype, base.device)
    u = stacked_factors(s, factors, base.dtype)
    evaluate = partial(_terms, s=s, per_rank=per_rank)
    size = max(1, _BUDGET // s.per_atom)
    if _FIRST.get() and len(base) <= size:
        return evaluate(_Dense.apply(base), u)
    return torch.cat(
        [
            checkpoint(evaluate, x, u, use_reentrant=False, preserve_rng_state=False)
            for x in base.split(size)
        ]
    )
