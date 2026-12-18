"""Contraction of an atomic base with the channel tensors of a ring order: uncompressed
(Eqs. eq:energy_coefficients and eq:channels), compressed (Eq. eq:compressed_energy), and the
invariants of the compressed form.

The base is A[j, beta, l^2 + l + mu] of longrange.fields. A channel is an angular.Channel or,
from four variables (ring orders from 5, the ACE's correlation order 4), a PairChannel.
Differentiable to every order; atoms in chunks of about _CHUNK numbers, recomputed in the
backward (torch.utils.checkpoint). The fused twin is kernels.contraction (K2).
Dense C^sigma and index vectors are cached constants (memory.cached).
"""

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition import angular
from dualectic.decomposition.angular import Channel, channel_labels, invariant, split
from dualectic.longrange import stack
from dualectic.longrange.stack import dense, halves
from dualectic.memory import cached

_CHUNK = 2**25
_ROUNDOFF = 1e-12  # entries of C^sigma below it are zeros (angular.channels)


@dataclass(frozen=True, eq=False)
class PairChannel:
    """Channel as two halves, C^sigma = scale sum_M first[mu_1, .., mu_a, M] second[mu_(a+1), ..,
    mu_(n-1), M]. Four variables: first = W^(l1 l2 L), second = W^(l3 l4 L), scale = +-sqrt(2L +
    1). More: the tensors of angular.halves, scale = sqrt(2L + 1), and keys naming each half
    (halves with one key share a tensor).
    """

    degrees: tuple[int, ...]
    intermediate: tuple[int, ...]
    first: Tensor
    second: Tensor
    scale: float
    keys: tuple[tuple, tuple] | None = None

    def dense(self) -> Tensor:
        """C^sigma, shape (2 l_1 + 1, ..., 2 l_(n-1) + 1)."""
        return self.scale * torch.tensordot(self.first, self.second, ([-1], [-1]))


def pair_channels(
    l_max: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    order: int = 5,
) -> list[PairChannel]:
    """angular.channels(order, l_max), order >= 5, as halves: same order and sign; equal
    halves share a tensor.

    Order 5: the sign entry lies in the first row (mu1, mu2) where first is nonzero, since
    second has orthogonal columns (Schur's lemma).
    """
    if order > 5:
        a = split(order)[0]
        kept: dict[tuple, Tensor] = {}
        out = []
        for d, inter in channel_labels(order, l_max):
            keys = ("first", d[:a], inter[: a - 1]), ("second", d[a:], inter[a - 2 :])
            if not all(key in kept for key in keys):
                tensors = angular.halves(d, inter)
                for key, t in zip(keys, tensors, strict=True):
                    t = np.where(np.abs(t) < _ROUNDOFF, 0.0, t)
                    kept.setdefault(key, torch.from_numpy(t).to(dtype=dtype, device=device))
            scale = math.sqrt(2 * inter[a - 2] + 1)
            out.append(PairChannel(d, inter, kept[keys[0]], kept[keys[1]], scale, keys))
        return out
    labels = channel_labels(5, l_max)
    triples = sorted({(d[i], d[i + 1], big_l) for d, (big_l,) in labels for i in (0, 2)})
    exact = {t: invariant(*t) for t in triples}
    cast = {t: w.to(dtype=dtype, device=device) for t, w in exact.items()}
    out = []
    for d, (big_l,) in labels:
        left, right = (*d[:2], big_l), (*d[2:], big_l)
        a, b = exact[left].flatten(0, 1), exact[right].flatten(0, 1)
        row = b @ a[a.ne(0).any(1)][0]
        scale = math.copysign(math.sqrt(2 * big_l + 1), float(row[row.abs() >= _ROUNDOFF][0]))
        out.append(PairChannel(d, (big_l,), cast[left], cast[right], scale))
    return out


def _slice(base: Tensor, l: int) -> Tensor:
    """Columns of degree l of the base, [N, n_rad, 2l + 1]."""
    return base[..., l * l : (l + 1) ** 2]


def _chunks(n: int, per_atom: int) -> list[slice]:
    """Equal slices of n atoms, at most max(1, _CHUNK // per_atom) each; [slice(0, 0)] if n = 0."""
    if n == 0:
        return [slice(0, 0)]
    size = math.ceil(n / math.ceil(n / max(1, _CHUNK // per_atom)))
    return [slice(i, i + size) for i in range(0, n, size)]


def _channel_sums(base: Tensor, channel: Channel, c: Tensor) -> Tensor:
    """One channel's terms of the site sums of contract, [N]."""
    n_rad = base.shape[1]
    a = [_slice(base, l) for l in channel.degrees]
    t = torch.einsum("pbq,jbm->jpmq", c.to(base.dtype).reshape(-1, n_rad, 1), a[-1])
    for m in range(len(a) - 2, -1, -1):
        t = torch.einsum("jpbq,jbm->jpmq", t.flatten(2).unflatten(1, (-1, n_rad)), a[m])
    return t.flatten(1) @ dense(channel, base.dtype).flatten()


def contract(base: Tensor, channels: list[Channel], tensors: list[Tensor]) -> Tensor:
    """Site sums sum_sigma sum_beta c^sigma_beta sum_mu
    C^sigma_mu prod_m A_{beta_m l_m mu_m}(r_j), [N].

    Eqs. eq:energy_coefficients and eq:channels. tensors[sigma] has shape (n_rad,) * (n - 1).
    Radial indices are contracted one variable at a time, last first, then with the dense C^sigma.
    """
    n_rad, out = base.shape[1], 0
    for channel, c in zip(channels, tensors, strict=True):
        d = channel.degrees
        per_atom = sum(n_rad**m * math.prod(2 * l + 1 for l in d[m:]) for m in range(len(d)))
        out = out + torch.cat(
            [
                checkpoint(
                    _channel_sums,
                    base[rows],
                    channel,
                    c,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for rows in _chunks(base.shape[0], per_atom)
            ]
        )
    return out


def _ranges(starts: tuple[int, ...], counts: tuple[int, ...], step: int) -> list[int]:
    """Concatenated ranges starts[i] + k step, k < counts[i], built on the host."""
    return [s + i * step for s, c in zip(starts, counts, strict=True) for i in range(c)]


@cached(256)
def _dots(
    left: tuple[int, ...],
    right: tuple[int, ...],
    ranks: tuple[int, ...],
    scales: tuple[float, ...],
    targets: tuple[int, ...],
    step: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Index vectors (left, right, targets; long) and scales (dtype) of one width of invariants."""
    left, right, target = (
        torch.tensor(_ranges(x, ranks, s), device=device)
        for x, s in ((left, 1), (right, 1), (targets, step))
    )
    scale = torch.tensor(_ranges(scales, ranks, 0), dtype=dtype, device=device)
    return left, right, scale, target


def _evaluate(base: Tensor, stacks: dict, groups: list, dots: list, n_out: int) -> Tensor:
    """Invariants of the atoms of base, [N, n_out]."""
    b = {l: torch.matmul(u.mT, _slice(base, l)).split(sizes, 1) for l, (u, sizes) in stacks.items()}
    rows: dict[int, list[Tensor]] = {}
    for columns, t in groups:
        x = b[columns[0][0]][columns[0][1]]
        for l, k in columns[1:]:
            x = (x[..., :, None] * b[l][k][..., None, :]).flatten(-2)
        x = x if t is None else x @ t
        rows.setdefault(x.shape[-1], []).append(x)
    out = base.new_zeros(base.shape[0], n_out)
    for width, left, right, scale, target in dots:
        h = torch.cat(rows[width], 1)
        dot = (h.index_select(1, left) * h.index_select(1, right)).sum(-1)
        out = out.index_add(1, target, dot * scale)
    return out


def invariants(
    base: Tensor,
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
    per_rank: bool = False,
) -> Tensor:
    """Terms sum_mu C^sigma_mu prod_m B^{sigma,m}_{r mu_m}(r_j) of Eq. eq:compressed_energy.

    B^{sigma,m}_{r mu} = sum_beta U^{sigma,m}_{beta r} A_{beta l_m mu}; factors[sigma][m] is
    U^{sigma,m+1} [n_rad, R_sigma]. Returns [N, sum_sigma R_sigma] ordered (sigma, r) if per_rank,
    else [N, len(channels)]. Each channel splits as C^sigma = scale sum_M left_M right_M (pair
    tensors, or C^sigma with its last index as M); a half with tensor t gives H_{rM} = sum_mu t_{mu,
    M} prod_m B_{r mu_m}, and the invariant is scale sum_M H^left H^right. Where
    stack.stacked(device), longrange.stack.invariants is used instead.
    """
    if stack.stacked(base.device):
        return stack.invariants(base, channels, factors, per_rank)
    groups: dict[tuple, tuple[tuple[int, ...], Tensor | None, list[list[Tensor]]]] = {}
    filled: dict[tuple, int] = {}
    ends = []
    for s, (channel, us) in enumerate(zip(channels, factors, strict=True)):
        pair, scale = halves(channel, s)
        end: list = []
        for key, degrees, t, variables in pair:
            groups.setdefault(key, (degrees, t, []))[2].append(us[variables])
            end += [key, filled.get(key, 0)]
            filled[key] = end[-1] + us[0].shape[1]
        ends.append((*end, scale, us[0].shape[1]))
    stacks: dict[int, tuple[list[Tensor], list[int]]] = {}
    plan, first, height, per_atom = [], {}, {}, 0
    for key, (degrees, t, members) in groups.items():
        columns = []
        for m, l in enumerate(degrees):
            us, sizes = stacks.setdefault(l, ([], []))
            columns.append((l, len(sizes)))
            us.extend(member[m] for member in members)
            sizes.append(filled[key])
        width = 2 * degrees[0] + 1 if t is None else t.shape[-1]
        first[key] = width, height.get(width, 0)
        height[width] = first[key][1] + filled[key]
        plan.append((columns, None if t is None else t.reshape(-1, width).to(base.dtype)))
        per_atom = max(per_atom, filled[key] * math.prod(2 * l + 1 for l in degrees))
    per_atom += 4 * sum(w * h for w, h in height.items())
    per_atom += sum(sum(sizes) * (2 * l + 1) for l, (_, sizes) in stacks.items())
    matrices = {l: (torch.cat(us, 1).to(base.dtype), sizes) for l, (us, sizes) in stacks.items()}
    buckets: dict[int, list[tuple]] = {}
    offset = 0
    for s, (left, a, right, b, scale, rank) in enumerate(ends):
        (width, top), (_, bottom) = first[left], first[right]
        target = offset if per_rank else s
        buckets.setdefault(width, []).append((top + a, bottom + b, rank, scale, target))
        offset += rank
    dots = []
    for width, entries in buckets.items():
        tables = _dots(*zip(*entries, strict=True), int(per_rank), base.dtype, base.device)
        dots.append((width, *tables))
    evaluate = partial(
        _evaluate,
        stacks=matrices,
        groups=plan,
        dots=dots,
        n_out=offset if per_rank else len(channels),
    )
    return torch.cat(
        [
            checkpoint(evaluate, base[rows], use_reentrant=False, preserve_rng_state=False)
            for rows in _chunks(base.shape[0], per_atom)
        ]
    )


def contract_cp(
    base: Tensor, channels: list[Channel] | list[PairChannel], factors: list[list[Tensor]]
) -> Tensor:
    """Compressed site sums of Eq. eq:compressed_energy, [N]: the sum of the invariants."""
    return invariants(base, channels, factors).sum(1)
