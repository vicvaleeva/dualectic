"""Kernel K2 by matrix products and generated code, in NVIDIA Warp: the site sums of
Eq. eq:compressed_energy with their derivative in the atomic base from the same pass,

    site_j = sum_sigma sum_r sum_mu C^sigma_mu prod_m B^{sigma,m}_{r mu_m}(r_j),
    B^{sigma,m}_{r mu} = sum_beta U^{sigma,m}_{beta r} A_{beta l_m mu}(r_j).

Drop-in for kernels.contraction_warp.site_sums; twin contract.contract_cp. The rank of a channel
is cut into pieces of R0 = min_sigma R_sigma columns, the last padded with zero columns. Per
chunk of atoms, as kernels.product_warp:

1. B = U^T A of all variables, one matrix product per degree;
2. one launch, one thread per (piece, atom, r < R0): with C^sigma = scale sum_M left_M right_M
   (stack.halves) the halves H_M, the term scale sum_M H^left_M H^right_M and Bbar = d term / d B,
   written over the thread's own entries of B (no atomic additions);
3. Abar = Bbar U^T, one matrix product per degree.

A half of one or two variables is one step H_M = sum t_(i j M) u_i v_j; a half of more (ring
orders from 6) is the chain of couplings of angular.half, P_1 = W^(l_1 l_2 A_1) x_1 x_2,
P_k = sqrt(2 A_(k-1) + 1) W^(A_(k-1) l_(k+1) A_k) P_(k-1) x_(k+1), H = the last P, so its cost
grows with the sum and not the product of the sizes; the adjoint runs the chain backwards. The
nonzero entries of the steps are constants of generated straight-line code. A chunk holds
about CHUNK numbers of B, read at each call. Terms in the dtype of the base, summed in float64.
First derivatives only. Channels of two or three variables, or PairChannels (supports).

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library.
"""

import hashlib
import math
import re
from dataclasses import dataclass
from functools import cache

import torch
import warp as wp
from torch import Tensor

from dualectic.decomposition import angular
from dualectic.decomposition.angular import Channel
from dualectic.kernels.gather_warp import _launch
from dualectic.kernels.product_warp import (
    _adjoint,
    _degrees,
    _half,
    _parts,
    _per_atom,
    _project,
    _rows,
)
from dualectic.longrange.contract import _ROUNDOFF, PairChannel
from dualectic.longrange.stack import halves

CHUNK = 2**27  # numbers of B per chunk of atoms
SMALL = 2**25  # numbers of B of an eager CUDA call below which the K2 kernels are faster
_LIMIT = 2**30  # most numbers of B per chunk: the kernel indexes them in int32
_CACHE = 16  # plans kept
_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.rings_warp needs warp-lang >= 1.14, found {wp.__version__}")


def _steps(case: tuple, tag: str, adjoint: bool) -> str:
    """C++ of the steps of a half (forwards, or backwards for the adjoint): step k takes u from
    variable 0 (k = 0) or the array p<tag><k>, v from variable k + 1, and gives the array
    p<tag><k + 1>, the last step h; the adjoint reads g<tag><k + 1> (the last step h) and writes
    g<tag><k> or d."""
    out, last = [], len(case) - 1
    for k, step in list(enumerate(case))[:: -1 if adjoint else 1]:
        step = (step[0], step[1], dict(step[2]))
        values = {"u": f"p{tag}{k}[{{i}}]" if k else "b.data[p0 + {i} * s0]"}
        values["v"] = f"b.data[p{k + 1} + {{i}} * s{k + 1}]"
        places = {"u": f"g{tag}{k}[{{i}}]" if k else "d.data[p0 + {i} * s0]"}
        places["v"] = f"d.data[p{k + 1} + {{i}} * s{k + 1}]"

        def load(name: str, n: int, values=values) -> str:
            return "".join(f"const T {name}{i} = {values[name].format(i=i)}; " for i in range(n))

        def store(name: str, i: int, places=places) -> str:
            return places[name].format(i=i)

        body = _adjoint(step, load, store) if adjoint else _half(step, load)
        own = "" if k == last else f"T (&h)[WI] = {'g' if adjoint else 'p'}{tag}{k + 1};\n"
        out.append(f"{{ {own}{body} }}\n")
    return "".join(out)


def _sides(side: int, cases: list, half: int, adjoint: bool) -> str:
    """The code of case chan[c, half side] with the places of its variables."""
    k, tag = half * side, "lr"[side]
    at = "".join(
        f"const int s{j} = q[{k + 4 * j + 2}] * rank, p{j} = rank * (n * q[{k + 4 * j + 1}] + "
        f"a * q[{k + 4 * j + 3}] + q[{k + 4 * j + 4}]) + r; "
        for j in range((half - 1) // 4)
    )
    inner = "".join(
        f"case {i}: {{\n{_steps(c, tag, adjoint)}}} break;\n" for i, c in enumerate(cases)
    )
    return f"{{ {at}\nswitch (q[{k}]) {{\n{inner}}} }}\n"


@cache
def _kernels(cases: tuple, half: int, dtype: torch.dtype) -> tuple[wp.Kernel, wp.Kernel]:
    """Kernels (terms; terms with Bbar) for the halves cases (each a tuple of steps (n, n2,
    entries)) and rows of chan of 2 half columns, one (piece, atom, r) per thread."""
    _require()
    wp.init()
    real = _WP[dtype]
    left, right = cases

    def length(steps: list) -> int:
        return 1 + max((m for *_, pairs in steps for _, t in pairs for m, _ in t), default=0)

    wm = length([case[-1] for side in cases for case in side])  # length of a half
    wi = length([step for side in cases for case in side for step in case[:-1]])
    chain = max(len(case) for side in cases for case in side) - 1  # arrays between the steps
    tag = f"{hashlib.sha1(repr((cases, half)).encode()).hexdigest()[:10]}_{str(dtype)[6:]}"
    head = f"typedef {'double' if dtype == torch.float64 else 'float'} T;\n"
    head += "const int rank = width, a = i / rank, r = i % rank;\n"
    head += f"const int* q = chan.data + {2 * half} * c;\n"
    zero = "{" + ", ".join(["T(0)"] * wm) + "}"
    both = f"T hl[{wm}] = {zero}, hr[{wm}] = {zero};\n"
    for k in range(1, chain + 1):
        both += f"T pl{k}[{wi}] = {{}}, pr{k}[{wi}] = {{}}, gl{k}[{wi}], gr{k}[{wi}];\n"
    both += f"{{ T (&h)[{wm}] = hl;\n{_sides(0, left, half, False)}}}\n"
    both += f"{{ T (&h)[{wm}] = hr;\n{_sides(1, right, half, False)}}}\n"
    dot = "scale.data[c] * (" + " + ".join(f"hl[{m}] * hr[{m}]" for m in range(wm)) + ")"
    term = f"out.data[a * (terms * rank) + c * rank + r] = {dot};\n"
    back = "const T s = scale.data[c];\n"
    back += "".join(f"hl[{m}] *= s; hr[{m}] *= s; " for m in range(wm)) + "\n"
    back += f"{{ T (&h)[{wm}] = hr;\n{_sides(0, left, half, True)}}}\n"
    back += f"{{ T (&h)[{wm}] = hl;\n{_sides(1, right, half, True)}}}\n"
    both, back = (x.replace("WI", str(wi)) for x in (both, back))

    @wp.func_native(head + both + term)
    def value_body(
        c: int,
        i: int,
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        terms: int,
        width: int,
        out: wp.array2d(dtype=real),
    ): ...

    @wp.func_native(head + both + term + back)
    def derivative_body(
        c: int,
        i: int,
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        terms: int,
        width: int,
        d: wp.array(dtype=real),
        out: wp.array2d(dtype=real),
    ): ...

    def value(
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        width: int,
        out: wp.array2d(dtype=real),
    ):
        c, i = wp.tid()
        value_body(c, i, b, chan, scale, n, chan.shape[0], width, out)

    def derivative(
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        width: int,
        d: wp.array(dtype=real),
        out: wp.array2d(dtype=real),
    ):
        c, i = wp.tid()
        derivative_body(c, i, b, chan, scale, n, chan.shape[0], width, d, out)

    value.__name__ = value.__qualname__ = "ringf_" + tag
    derivative.__name__ = derivative.__qualname__ = "ringa_" + tag
    return tuple(wp.kernel(f, enable_backward=False, module="unique") for f in (value, derivative))


@dataclass(frozen=True, eq=False)
class _Plan:
    """Tables of one set of channels and factors: the halves cases, the columns of chan per
    half, R0, the highest degree, the Warp arrays chan and scale, the factors stacked per degree
    [n_rad, variables R0], and the tensors the arrays share memory with.
    """

    cases: tuple
    half: int
    rank: int
    l_max: int
    arrays: tuple
    us: tuple[Tensor, ...]
    kept: tuple[Tensor, ...]


def _step(t: Tensor) -> tuple:
    """(n, n2 or 0, ((i, j), ((M, value), ..)) per nonzero (i, j)) of a tensor t[i, j, M] or
    t[i, M]."""
    sizes, pairs = [*t.shape[:-1], 0], {}
    for e in (t.abs() >= _ROUNDOFF).nonzero().tolist():
        i, j, m = e if len(e) == 3 else (e[0], 0, e[1])
        pairs.setdefault((i, j), []).append((m, float(t[tuple(e)])))
    return sizes[0], sizes[1], tuple((ij, tuple(terms)) for ij, terms in pairs.items())


def _chain(degrees: tuple[int, ...], totals: tuple[int, ...], t: Tensor) -> tuple:
    """Steps of angular.half(degrees, totals); ValueError unless they multiply out to t."""
    steps, dense, last = [], None, degrees[0]
    for k, (l, total) in enumerate(zip(degrees[1:], totals, strict=True)):
        w = torch.from_numpy(angular._w(last, l, total)) * (math.sqrt(2 * last + 1) if k else 1)
        w = torch.where(w.abs() < _ROUNDOFF, 0.0, w)
        dense = w if dense is None else torch.tensordot(dense, w, 1)
        steps.append(_step(w))
        last = total
    if dense.shape != t.shape or (dense - t).abs().max() > 1e-9:
        raise ValueError(f"kernels.rings_warp: the half {degrees}, {totals} is not its chain")
    return tuple(steps)


def _case(key: tuple, degrees: tuple[int, ...], t: Tensor | None) -> tuple[tuple, bool]:
    """(steps of a half, whether its variables are taken from the last to the first)."""
    if len(degrees) <= 2:
        t = torch.eye(2 * degrees[0] + 1, dtype=torch.float64) if t is None else t
        return (_step(t.to("cpu", torch.float64)),), False
    t = t.to("cpu", torch.float64)
    if key[0] == "second":  # angular.halves: coupled from the last variable
        axes = (*range(len(degrees) - 1, -1, -1), len(degrees))
        return _chain(degrees[::-1], key[2][::-1], t.permute(axes)), True
    return _chain(degrees, key[2], t), False


def plan(
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
) -> _Plan:
    """_Plan for the channels and factors, in dtype on device.

    A row of chan, per piece: for each half its case, then per variable (in the order of its
    steps) first component, variables of its degree, (2 l + 1) times that, position.
    """
    ranks = [us[0].shape[1] for us in factors]
    r0, n_rad = min(ranks), factors[0][0].shape[0]
    pieces = [(s, i) for s, r in enumerate(ranks) for i in range(-(-r // r0))]
    l_max = max(max(c.degrees) for c in channels)
    count = [0] * (l_max + 1)
    for s, _ in pieces:
        for l in channels[s].degrees:
            count[l] += 1
    first = [sum((2 * k + 1) * count[k] for k in range(l)) for l in range(l_max + 1)]
    cases: tuple[list, list] = ([], [])
    index: tuple[dict, dict] = ({}, {})
    split: dict[int, tuple] = {}
    rows, scales, seen = [], [], [0] * (l_max + 1)
    columns: list[list[Tensor]] = [[] for _ in range(l_max + 1)]
    for s, i in pieces:
        if s not in split:
            split[s] = halves(channels[s], s)
            if any(len(d) > 2 and key[0] not in ("first", "second") for key, d, *_ in split[s][0]):
                raise ValueError("kernels.rings_warp: channels of two or three variables, or pairs")
        row = []
        for side, (key, degrees, t, var) in enumerate(split[s][0]):
            if key not in index[side]:
                index[side][key] = len(cases[side]), _case(key, degrees, t)
                cases[side].append(index[side][key][1][0])
            at, (_, turned) = index[side][key]
            part = [at]
            members = list(zip(degrees, factors[s][var], strict=True))
            for l, u in members[::-1] if turned else members:
                part += [first[l], count[l], (2 * l + 1) * count[l], seen[l]]
                seen[l] += 1
                u = u.detach().to("cpu", torch.float64)[:, i * r0 : (i + 1) * r0]
                columns[l].append(torch.nn.functional.pad(u, (0, r0 - u.shape[1])))
            row.append(part)
        rows.append(row)
        scales.append(split[s][1])
    half = 1 + 4 * max(2, *((len(part) - 1) // 4 for row in rows for part in row))
    rows = [[x for part in row for x in part + [0] * (half - len(part))] for row in rows]
    empty = torch.zeros(n_rad, 0, dtype=torch.float64)
    us = tuple(torch.cat(c, 1).to(device, dtype) if c else empty.to(device, dtype) for c in columns)
    kept = (
        torch.tensor(rows, dtype=torch.int32, device=device),
        torch.tensor(scales, dtype=dtype, device=device),
    )
    wp.init()
    arrays = tuple(wp.from_torch(t, requires_grad=False) for t in kept)
    return _Plan((tuple(cases[0]), tuple(cases[1])), half, r0, l_max, arrays, us, kept)


_PLANS: dict[tuple, tuple[tuple, _Plan]] = {}


def _cached(
    channels: list, factors: list[list[Tensor]], dtype: torch.dtype, device: torch.device
) -> _Plan:
    """plan for the last _CACHE argument sets, built outside inference mode; keys hold channels
    and factors and the factors' versions."""
    held = (tuple(channels), tuple(u for us in factors for u in us))
    key = (*map(id, held[0]), None, *((id(u), u._version) for u in held[1]), dtype, device)
    if key not in _PLANS:
        if len(_PLANS) >= _CACHE:
            del _PLANS[next(iter(_PLANS))]
        with torch.inference_mode(False):
            _PLANS[key] = held, plan(channels, factors, dtype, device)
    return _PLANS[key][1]


def _chunks(n: int, per_atom: int) -> list[slice]:
    """Slices of n atoms of about CHUNK numbers of B each, equal but the last."""
    size = max(1, min(CHUNK, _LIMIT) // max(1, per_atom))
    size = math.ceil(n / math.ceil(n / size))
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _evaluate(base: Tensor, p: _Plan, adjoint: bool) -> tuple[Tensor, Tensor | None]:
    """Site sums [N] and, if adjoint, d site_j / d A_j [N, n_rad, (l_max + 1)^2]."""
    n_all, n_rad, _ = base.shape
    site = base.new_empty(n_all)
    if n_all == 0:
        return site, base.new_zeros(base.shape) if adjoint else None
    value, derivative = _kernels(p.cases, p.half, base.dtype)
    pieces, dim = p.kept[0].shape[0], p.rank
    degrees = _degrees(base.detach(), p.l_max)
    grads = [torch.empty_like(x) for x in degrees] if adjoint else []  # laid out as degrees
    for rows in _chunks(n_all, _per_atom(p.us)):
        n = rows.stop - rows.start
        b = _project(degrees, rows, p.us)
        terms = base.new_empty(n, pieces * dim)
        if adjoint:
            _launch(derivative, base.device, (pieces, n * dim), b, *p.arrays, n, dim, b, terms)
            for l, (u, part) in enumerate(zip(p.us, _parts(b, n, p.us), strict=True)):
                torch.mm(part, u.T, out=_rows(grads[l], l, rows))
        else:
            _launch(value, base.device, (pieces, n * dim), b, *p.arrays, n, dim, terms)
        site[rows] = terms.sum(1, dtype=torch.float64)
    if not adjoint:
        return site, None
    grad = base.new_zeros(base.shape)
    for l, x in enumerate(grads):
        grad[:, :, l * l : (l + 1) ** 2] = x.view(n_all, 2 * l + 1, n_rad).transpose(1, 2)
    return site, grad


class _SiteSums(torch.autograd.Function):
    """Site sums with their derivative from the same pass; backward scales it per atom and
    refuses create_graph=True.
    """

    @staticmethod
    def forward(ctx, base: Tensor, p: _Plan) -> Tensor:
        site, grad = _evaluate(base, p, True)
        ctx.save_for_backward(grad)
        return site

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.rings_warp.site_sums is differentiable once (create_graph=True asks "
                "for more); use contract.contract_cp"
            )
        (grad,) = ctx.saved_tensors
        return g[:, None, None] * grad, None


def supports(channels: list[Channel] | list[PairChannel]) -> bool:
    """Whether site_sums takes the channels: PairChannels (longer halves by their chains), or
    Channels of up to three variables."""
    return all(isinstance(c, PairChannel) or len(c.degrees) <= 3 for c in channels)


def numbers(base: Tensor, orders: list[tuple[list, list[list[Tensor]]]]) -> int:
    """Numbers of B of one call for the ring orders, each (channels, factors)."""
    plans = (_cached(chans, factors, base.dtype, base.device) for chans, factors in orders)
    return base.shape[0] * sum(_per_atom(p.us) for p in plans)


def worth(base: Tensor, orders: list[tuple[list, list[list[Tensor]]]]) -> bool:
    """Whether site_sums is the faster route for the ring orders of a call: off CUDA and in a
    recorded call always; in an eager CUDA call from SMALL numbers of B, since site_sums
    issues tens of operations per order (about 1 ms on an H100 host)."""
    if not base.is_cuda or torch.cuda.is_current_stream_capturing():
        return True
    return numbers(base, orders) >= SMALL


def site_sums(
    base: Tensor,
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
) -> Tensor:
    """Site sums of Eq. eq:compressed_energy, [N], equal to contract.contract_cp to rounding.

    Same contract as kernels.contraction.site_sums. ValueError if n_rad differs from the factors',
    l_max is below the channels' degrees, or a Channel has four variables (use PairChannels).
    """
    if any(u.requires_grad for us in factors for u in us):
        raise ValueError("the kernel takes the factors as constants; use contract.contract_cp")
    p = _cached(channels, factors, base.dtype, base.device)
    _, n_rad, nlm = base.shape
    if n_rad != p.us[0].shape[0] or math.isqrt(nlm) ** 2 != nlm or math.isqrt(nlm) - 1 < p.l_max:
        # the kernel does not check its indices: a mismatch would read out of bounds on a GPU
        raise ValueError(
            f"base [N, {n_rad}, {nlm}] does not fit factors of {p.us[0].shape[0]} radial "
            f"functions and channels of degree up to {p.l_max}"
        )
    if torch.is_grad_enabled() and base.requires_grad:
        return _SiteSums.apply(base, p)
    return _evaluate(base, p, False)[0]
