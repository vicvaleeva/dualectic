"""The product stage of the ACE in NVIDIA Warp: invariants and both readouts of
shortrange.ace.sites (its twin), and the adjoint.

    e_i^o = sum_f F_if W[z_i, f, o],   F_i = (1, A_ik0 (k < K), I_i(c, r)),
    I(c, r) = sum_mu C^c_mu prod_m B^(c,m)_(r, mu_m),
    B^(c,m)_(r, mu) = sum_k U^(c,m)_(k r) A_(k, l_m, mu),

o = 0 the site energy, o = 1 the log polarisability, c the channels of every order (variables
nu = 2..4) in the order of ace._angular. Per chunk of atoms:

1. B = U^T A of all variables, one matrix product per degree;
2. one launch, one thread per (c, i, r): with C^c = scale sum_M left_M right_M (stack.halves) the
   halves H_M, then I = scale sum_M H^left_M H^right_M;
3. F W by matrix products.

With g_f = sum_o W[z, f, o] ebar^o the adjoint recomputes B, its launch gives Bbar = g_f dI/dB, and

    Abar = U Bbar,   Ubar = A Bbar^T,   Wbar[z, f, o] = sum_i F_if ebar^o,

the last two only where the autograd engine runs that gradient. Every thread writes its own
entries (no atomic additions). The kernels are generated: the nonzero entries of the halves are
constants of straight-line code, so that a thread keeps its numbers in registers. First
derivatives only.

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library. Fused product stage:
design of symmetrix (https://github.com/wcwitt/symmetrix, MIT), no code copied.
"""

import math
import re
from functools import cache

import torch
import warp as wp
from torch import Tensor
from torch.autograd.graph import get_gradient_edge

from dualectic.kernels import engine_query
from dualectic.kernels.gather_warp import _launch
from dualectic.longrange.contract import _ROUNDOFF, _chunks
from dualectic.longrange.stack import halves
from dualectic.memory import cached
from dualectic.shortrange.ace import _angular

_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang
NU = 4  # most variables of a channel (ACE nu_max <= 4)
_HALF = 9  # columns of the table per half: its case, then 4 per variable (_plan)


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR or torch lacks the engine query."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.product_warp needs warp-lang >= 1.14, found {wp.__version__}")
    if not engine_query():
        raise RuntimeError(
            f'the extra "product" needs torch._C._will_engine_execute_node, absent in torch '
            f"{torch.__version__}"
        )


def _load(name: str, n: int) -> str:
    return "".join(f"const T {name}{i} = b.data[{name}p + {i} * {name}s]; " for i in range(n))


def _half(case: tuple) -> str:
    """C++ of H_M = sum W_(i j M) u_i v_j, constants written in."""
    n, n2, pairs = case
    out, seen = [_load("u", n) + _load("v", n2)], set()
    for (i, j), terms in pairs.items():
        out.append(f"{{ const T x = u{i}{f' * v{j}' if n2 else ''};")
        for m, w in terms:
            out.append(f" h[{m}] {'+=' if m in seen else '='} {f'T({w!r}) * ' if w != 1 else ''}x;")
            seen.add(m)
        out.append(" }\n")
    return "".join(out)


def _adjoint(case: tuple) -> str:
    """C++ of d_i = sum W_(i j M) v_j h_M and of the same for v, written to d."""
    n, n2, pairs = case
    out = [_load("u", n) + _load("v", n2)] if n2 else []
    for name, size in (("u", n), ("v", n2)):
        out.append("".join(f"T d{name}{i} = T(0); " for i in range(size)))
    for (i, j), terms in pairs.items():
        x = " + ".join(f"T({w!r}) * h[{m}]" if w != 1 else f"h[{m}]" for m, w in terms)
        if n2:
            out.append(f"{{ const T x = {x}; du{i} += x * v{j}; dv{j} += x * u{i}; }}\n")
        else:
            out.append(f"du{i} += {x};\n")
    for name, size in (("u", n), ("v", n2)):
        out += [f"d.data[{name}p + {i} * {name}s] = d{name}{i}; " for i in range(size)]
    return "".join(out)


def _switch(side: int, cases: list[tuple], body) -> str:
    """The code of case chan[c, _HALF side] with the places of its two variables."""
    k = _HALF * side
    at = "".join(
        f"const int {x}s = q[{k + o + 1}] * rank, {x}p = rank * (n * q[{k + o}] + "
        f"a * q[{k + o + 2}] + q[{k + o + 3}]) + r; "
        for x, o in (("u", 1), ("v", 5))
    )
    inner = "".join(f"case {i}: {{\n{body(c)}}} break;\n" for i, c in enumerate(cases))
    return f"{{ {at}\nswitch (q[{k}]) {{\n{inner}}} }}\n"


@cache
def _kernels(l_max: int, nu_max: int, dtype: torch.dtype) -> tuple[wp.Kernel, wp.Kernel]:
    """Forward and adjoint kernels, one (channel, atom, rank) per thread."""
    _require()
    wp.init()
    real = _WP[dtype]
    left, right = _plan(l_max, nu_max)[0]
    tag = f"l{l_max}_n{nu_max}_{str(dtype)[6:]}"
    wm = 4 * l_max + 1
    head = f"typedef {'double' if dtype == torch.float64 else 'float'} T;\n"
    head += "const int rank = width, a = i / rank, r = i % rank;\n"
    head += f"const int* q = chan.data + {2 * _HALF} * c;\n"
    zero = "{" + ", ".join(["T(0)"] * wm) + "}"
    halves_ = f"T hl[{wm}] = {zero}, hr[{wm}] = {zero};\n"
    halves_ += f"{{ T (&h)[{wm}] = hl;\n{_switch(0, left, _half)}}}\n"
    halves_ += f"{{ T (&h)[{wm}] = hr;\n{_switch(1, right, _half)}}}\n"
    dot = "scale.data[c] * (" + " + ".join(f"hl[{m}] * hr[{m}]" for m in range(wm)) + ")"
    place = "[a * (terms * rank) + c * rank + r]"
    back = f"if (want) out.data{place} = {dot};\nconst T s = scale.data[c] * g.data{place};\n"
    back += "".join(f"hl[{m}] *= s; hr[{m}] *= s; " for m in range(wm)) + "\n"
    back += f"{{ T (&h)[{wm}] = hr;\n{_switch(0, left, _adjoint)}}}\n"
    back += f"{{ T (&h)[{wm}] = hl;\n{_switch(1, right, _adjoint)}}}\n"

    @wp.func_native(head + halves_ + f"out.data{place} = {dot};")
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

    @wp.func_native(head + halves_ + back)
    def derivative_body(
        c: int,
        i: int,
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        terms: int,
        width: int,
        g: wp.array2d(dtype=real),
        d: wp.array(dtype=real),
        want: int,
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
        g: wp.array2d(dtype=real),
        d: wp.array(dtype=real),
        want: int,
        out: wp.array2d(dtype=real),
    ):
        c, i = wp.tid()
        derivative_body(c, i, b, chan, scale, n, chan.shape[0], width, g, d, want, out)

    value.__name__ = value.__qualname__ = "termf_" + tag
    derivative.__name__ = derivative.__qualname__ = "terma_" + tag
    return tuple(wp.kernel(f, enable_backward=False, module="unique") for f in (value, derivative))


@cache
def _plan(l_max: int, nu_max: int) -> tuple:
    """((left cases, right cases), rows of chan, scales, variables by degree).

    A case is (2 l + 1, 2 l' + 1 or 0, {(i, j): [(M, W)]}). A row of chan: for each half its case,
    then per variable first component, variables of its degree, (2 l + 1) times that, position.
    """
    channels = [(nu, c) for nu, cs in enumerate(_angular(nu_max, l_max, None), 2) for c in cs]
    members: list[list[int]] = [[] for _ in range(l_max + 1)]
    for row, l in enumerate(l for _, c in channels for l in c.degrees):
        members[l].append(row)
    count = [len(m) for m in members]
    first = [sum((2 * k + 1) * count[k] for k in range(l)) for l in range(l_max + 1)]
    cases: tuple[list, list] = ([], [])
    index: tuple[dict, dict] = ({}, {})
    rows, scales, seen = [], [], [0] * (l_max + 1)
    for s, (_, c) in enumerate(channels):
        pair, factor = halves(c, s)
        row = []
        for side, (key, degrees, t, _) in enumerate(pair):
            if key not in index[side]:
                sizes = [2 * l + 1 for l in degrees] + [0]
                t = torch.eye(sizes[0], dtype=torch.float64) if t is None else t.to("cpu")
                pairs: dict = {}
                for e in (t.abs() >= _ROUNDOFF).nonzero().tolist():
                    i, j, m = e if len(e) == 3 else (e[0], 0, e[1])
                    pairs.setdefault((i, j), []).append((m, float(t[tuple(e)])))
                index[side][key] = len(cases[side])
                cases[side].append((sizes[0], sizes[1], pairs))
            row.append(index[side][key])
            for l in degrees:
                row += [first[l], count[l], (2 * l + 1) * count[l], seen[l]]
                seen[l] += 1
            row += [0] * (_HALF * (side + 1) - len(row))
        rows.append(row)
        scales.append(factor)
    return cases, rows, scales, members


@cached(16)  # a captured graph keeps reading its table, so none is evicted while in use
def _table(l_max: int, nu_max: int, dtype: torch.dtype, device: torch.device) -> tuple:
    """(Warp arrays chan and scale; per degree the variables; tensors kept alive)."""
    _, rows, scales, members = _plan(l_max, nu_max)
    kept = (
        torch.tensor(rows, dtype=torch.int32, device=device),
        torch.tensor(scales, dtype=dtype, device=device),
    )
    wp.init()
    arrays = [wp.from_torch(t, requires_grad=False) for t in kept]
    return arrays, [torch.tensor(m, dtype=torch.int64, device=device) for m in members], kept


def _stacked(factors: list[Tensor], members: list[Tensor]) -> list[Tensor]:
    """Per degree the factors of its variables as one matrix [K, variables rank]."""
    k, rank = factors[0].shape[2:]
    u = torch.cat([f.reshape(-1, k, rank) for f in factors])
    return [u.index_select(0, m).transpose(0, 1).reshape(k, -1) for m in members]


def _unstacked(parts: list[Tensor], members: list[Tensor], factors: list[Tensor]) -> list[Tensor]:
    """Inverse of _stacked, in the shapes of factors."""
    k, rank = factors[0].shape[2:]
    sizes = [f.shape[0] * f.shape[1] for f in factors]
    u = factors[0].new_empty(sum(sizes), k, rank)
    for m, x in zip(members, parts, strict=True):
        u.index_copy_(0, m, x.view(k, -1, rank).transpose(0, 1))
    return [x.reshape(f.shape) for x, f in zip(u.split(sizes), factors, strict=True)]


def _per_atom(us: list[Tensor]) -> int:
    """Numbers of B per atom."""
    return sum((2 * l + 1) * u.shape[1] for l, u in enumerate(us))


def _parts(b: Tensor, n: int, us: list[Tensor]) -> list[Tensor]:
    """The flat B of n atoms as views [n (2 l + 1), variables rank] per degree."""
    shapes = [(n * (2 * l + 1), u.shape[1]) for l, u in enumerate(us)]
    parts = b.split([p * q for p, q in shapes])
    return [p.view(shape) for p, shape in zip(parts, shapes, strict=True)]


def _columns(a: Tensor, l: int) -> Tensor:
    """Degree l of the base as [n (2 l + 1), K]."""
    return a[..., l * l : (l + 1) ** 2].transpose(1, 2).reshape(-1, a.shape[1])


def _project(a: Tensor, us: list[Tensor]) -> Tensor:
    """B of the atoms of a, flat."""
    b = a.new_empty(len(a) * _per_atom(us))
    for l, (u, part) in enumerate(zip(us, _parts(b, len(a), us), strict=True)):
        torch.mm(_columns(a, l), u, out=part)
    return b


def _shape(base: Tensor, factors: list[Tensor], readout: Tensor) -> tuple[int, int, int]:
    """(l_max, rank, channels); ValueError for inconsistent shapes or dtypes."""
    l_max, rank = math.isqrt(base.shape[2]) - 1, factors[0].shape[-1] if factors else 0
    if len(factors) > NU - 1 or (l_max + 1) ** 2 != base.shape[2]:
        raise ValueError("kernels.product_warp: nu_max <= 4 and a base [N, K, (l_max + 1)^2]")
    n_ch = sum(u.shape[0] for u in factors)
    if readout.shape[1:] != (1 + base.shape[1] + rank * n_ch, 2):
        raise ValueError(f"kernels.product_warp: readout of shape {tuple(readout.shape)}")
    if any(t.dtype != base.dtype for t in (readout, *factors)):
        raise ValueError("kernels.product_warp: base, factors and readout of one dtype")
    return l_max, rank, n_ch


def _setup(base: Tensor, readout: Tensor, factors: list[Tensor]) -> tuple:
    """(kernels, table, variables by degree, stacked factors, rank, channels)."""
    l_max, rank, n_ch = _shape(base, factors, readout)
    if not factors:
        return None, (), [], [], 0, 0
    key = (l_max, len(factors) + 1, base.dtype)
    table, members, _ = _table(*key, base.device)
    return _kernels(*key), table, members, _stacked(factors, members), rank, n_ch


def _forward(base: Tensor, species: Tensor, readout: Tensor, factors: list[Tensor]) -> Tensor:
    """[N, 2]: site energies, log polarisabilities; one launch per chunk."""
    kernels, table, _, us, rank, n_ch = _setup(base, readout, factors)
    k, flat = base.shape[1], readout.transpose(0, 1).flatten(1)
    out = []
    for rows in _chunks(len(base), max(1, _per_atom(us))):
        a = base[rows]
        x = flat[0] + a[..., 0] @ flat[1 : 1 + k]
        if us:
            terms = a.new_empty(len(a), n_ch * rank)
            args = (_project(a, us), *table, len(a), rank, terms)
            _launch(kernels[0], a.device, (n_ch, len(a) * rank), *args)
            x = x + terms @ flat[1 + k :]
        out.append(x)
    out = torch.cat(out).unflatten(1, (-1, 2))
    return out.take_along_dim(species[:, None, None], 1)[:, 0]


def _runs(edge) -> bool:
    """Whether the autograd engine runs the gradient edge (of a non-leaf) in this backward."""
    return edge is not None and torch._C._will_engine_execute_node(edge.node)


class _Sites(torch.autograd.Function):
    """sites with the adjoint of the module docstring; saves its inputs only."""

    @staticmethod
    def forward(ctx, base: Tensor, species: Tensor, readout: Tensor, *factors: Tensor):
        ctx.save_for_backward(base, species, readout, *factors)
        ctx.edges = [get_gradient_edge(t) if t.requires_grad else None for t in (readout, *factors)]
        return _forward(base, species, readout, list(factors))

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.product_warp has first derivatives only (backward with create_graph=True)"
            )
        base, species, readout, *factors = ctx.saved_tensors
        want_a = ctx.needs_input_grad[0]
        want_w = ctx.needs_input_grad[2] and _runs(ctx.edges[0])
        needs = zip(ctx.needs_input_grad[3:], ctx.edges[1:], strict=True)
        want = [n and _runs(e) for n, e in needs]
        kernels, table, members, us, rank, n_ch = _setup(base, readout, factors)
        k, flat = base.shape[1], readout.transpose(0, 1).flatten(1)
        of = species[:, None] == torch.arange(readout.shape[0], device=species.device)
        e = (of[:, :, None] * grad[:, None]).flatten(1)  # [N, species 2], as the columns of flat
        g_base = torch.zeros_like(base) if want_a else None
        g_flat = torch.zeros_like(flat) if want_w else None
        g_us = [torch.zeros_like(u) for u in us] if any(want) else []
        for rows in _chunks(len(base), max(1, _per_atom(us))):
            a, n = base[rows], len(base[rows])
            g = e[rows] @ flat.T
            terms = a.new_empty(n, n_ch * rank) if want_w else g
            if us:
                b = _project(a, us)
                d = torch.empty_like(b)
                args = (b, *table, n, rank, g[:, 1 + k :].contiguous(), d, int(want_w), terms)
                _launch(kernels[1], a.device, (n_ch, n * rank), *args)
                for l, (u, part) in enumerate(zip(us, _parts(d, n, us), strict=True)):
                    if want_a:
                        x = (part @ u.T).view(n, 2 * l + 1, k).transpose(1, 2)
                        g_base[rows, :, l * l : (l + 1) ** 2] = x
                    if g_us:
                        g_us[l] += _columns(a, l).T @ part
            if want_a:
                g_base[rows, :, 0] += g[:, 1 : 1 + k]
            if want_w:
                g_flat += torch.cat([a.new_ones(n, 1), a[..., 0], terms], 1).T @ e[rows]
        g_w = g_flat.unflatten(1, (-1, 2)).transpose(0, 1) if want_w else None
        g_factors = _unstacked(g_us, members, factors) if g_us else factors
        return g_base, None, g_w, *(g if w else None for g, w in zip(g_factors, want, strict=True))


def sites(
    base: Tensor, species: Tensor, factors: list[Tensor], readout: Tensor
) -> tuple[Tensor, Tensor]:
    """shortrange.ace.sites by the Warp kernels: site energies and log polarisabilities [N].

    base [N, K, (l_max + 1)^2] float32 or float64, species [N] int64, factors[nu - 2] [channels,
    nu, K, rank] (channels of ace._angular), readout [species, 1 + K + rank channels, 2], one
    dtype. First derivatives in base, factors and readout.
    """
    _require()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (base, readout, *factors)):
        readout, *factors = (t.view_as(t) for t in (readout, *factors))  # non-leaf: see _runs
        out = _Sites.apply(base, species, readout, *factors)
    else:
        out = _forward(base, species, readout, factors)
    return out[:, 0], out[:, 1]
