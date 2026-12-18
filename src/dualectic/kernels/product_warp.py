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

the last two only where the autograd engine runs that gradient. A chunk holds about CHUNK
numbers of B. Every thread writes its own entries (no atomic additions), so Bbar takes the place
of B. The kernels are generated: the nonzero entries of the halves are constants of
straight-line code, so that a thread keeps its numbers in registers. First derivatives only.

Inside stack.first_order(inputs_only=True) sites takes one pass (one_pass): dI/dB is linear in
g, so one launch per chunk gives I and Bbar at g = 1, and with the atoms of one species z

    d e_i^o / d A_i = Bbar (U diag(W[z, :, o]))^T

for both o by one matrix product per degree; the backward combines the two per atom. The atoms
are taken species by species (_groups, cached per species tensor).

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library. Fused product stage:
design of symmetrix (https://github.com/wcwitt/symmetrix, MIT), no code copied.
"""

import math
import re
import weakref
from functools import cache

import torch
import warp as wp
from torch import Tensor
from torch.autograd.graph import get_gradient_edge

from dualectic.kernels import engine_query
from dualectic.kernels.gather_warp import _launch
from dualectic.longrange.contract import _ROUNDOFF
from dualectic.longrange.stack import halves, inputs_only
from dualectic.memory import cached
from dualectic.shortrange.ace import _angular

_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang
NU = 4  # most variables of a channel (ACE nu_max <= 4)
CHUNK = 2**27  # numbers of B per chunk of atoms, read at each call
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


def _half(case: tuple, load=_load) -> str:
    """C++ of H_M = sum W_(i j M) u_i v_j, constants written in."""
    n, n2, pairs = case
    out, seen = [load("u", n) + load("v", n2)], set()
    for (i, j), terms in pairs.items():
        out.append(f"{{ const T x = u{i}{f' * v{j}' if n2 else ''};")
        for m, w in terms:
            out.append(f" h[{m}] {'+=' if m in seen else '='} {f'T({w!r}) * ' if w != 1 else ''}x;")
            seen.add(m)
        out.append(" }\n")
    return "".join(out)


def _store(name: str, i: int) -> str:
    return f"d.data[{name}p + {i} * {name}s]"


def _adjoint(case: tuple, load=_load, store=_store) -> str:
    """C++ of d_i = sum W_(i j M) v_j h_M and of the same for v, written to d (store)."""
    n, n2, pairs = case
    out = [load("u", n) + load("v", n2)] if n2 else []
    for name, size in (("u", n), ("v", n2)):
        out.append("".join(f"T d{name}{i} = T(0); " for i in range(size)))
    for (i, j), terms in pairs.items():
        x = " + ".join(f"T({w!r}) * h[{m}]" if w != 1 else f"h[{m}]" for m, w in terms)
        if n2:
            out.append(f"{{ const T x = {x}; du{i} += x * v{j}; dv{j} += x * u{i}; }}\n")
        else:
            out.append(f"du{i} += {x};\n")
    for name, size in (("u", n), ("v", n2)):
        out += [f"{store(name, i)} = d{name}{i}; " for i in range(size)]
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


def _code(l_max: int, nu_max: int, dtype: torch.dtype) -> tuple[str, ...]:
    """C++ of a thread: (start with both halves, I, its place in out, the adjoint for hl and hr
    times s)."""
    left, right = _plan(l_max, nu_max)[0]
    wm = 4 * l_max + 1
    head = f"typedef {'double' if dtype == torch.float64 else 'float'} T;\n"
    head += "const int rank = width, a = i / rank, r = i % rank;\n"
    head += f"const int* q = chan.data + {2 * _HALF} * c;\n"
    zero = "{" + ", ".join(["T(0)"] * wm) + "}"
    head += f"T hl[{wm}] = {zero}, hr[{wm}] = {zero};\n"
    head += f"{{ T (&h)[{wm}] = hl;\n{_switch(0, left, _half)}}}\n"
    head += f"{{ T (&h)[{wm}] = hr;\n{_switch(1, right, _half)}}}\n"
    dot = "scale.data[c] * (" + " + ".join(f"hl[{m}] * hr[{m}]" for m in range(wm)) + ")"
    tail = "".join(f"hl[{m}] *= s; hr[{m}] *= s; " for m in range(wm)) + "\n"
    tail += f"{{ T (&h)[{wm}] = hr;\n{_switch(0, left, _adjoint)}}}\n"
    tail += f"{{ T (&h)[{wm}] = hl;\n{_switch(1, right, _adjoint)}}}\n"
    return head, dot, "[a * (terms * rank) + c * rank + r]", tail


@cache
def _kernels(l_max: int, nu_max: int, dtype: torch.dtype) -> tuple[wp.Kernel, ...]:
    """Forward, adjoint and unit-adjoint (g = 1, with the values) kernels, one (channel, atom,
    rank) per thread."""
    _require()
    wp.init()
    real = _WP[dtype]
    tag = f"l{l_max}_n{nu_max}_{str(dtype)[6:]}"
    head, dot, place, tail = _code(l_max, nu_max, dtype)
    back = f"if (want) out.data{place} = {dot};\nconst T s = scale.data[c] * g.data{place};\n"
    unit = f"out.data{place} = {dot};\nconst T s = scale.data[c];\n"

    @wp.func_native(head + f"out.data{place} = {dot};")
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

    @wp.func_native(head + unit + tail)
    def unit_body(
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

    @wp.func_native(head + back + tail)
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

    def unit_(
        b: wp.array(dtype=real),
        chan: wp.array2d(dtype=wp.int32),
        scale: wp.array(dtype=real),
        n: int,
        width: int,
        d: wp.array(dtype=real),
        out: wp.array2d(dtype=real),
    ):
        c, i = wp.tid()
        unit_body(c, i, b, chan, scale, n, chan.shape[0], width, d, out)

    value.__name__ = value.__qualname__ = "termf_" + tag
    derivative.__name__ = derivative.__qualname__ = "terma_" + tag
    unit_.__name__ = unit_.__qualname__ = "termu_" + tag
    fns = (value, derivative, unit_)
    return tuple(wp.kernel(f, enable_backward=False, module="unique") for f in fns)


@cache
def _plan(l_max: int, nu_max: int) -> tuple:
    """((left cases, right cases), rows of chan, scales, variables by degree, their channels).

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
    owner = [s for s, (_, c) in enumerate(channels) for _ in c.degrees]
    return cases, rows, scales, members, [[owner[row] for row in m] for m in members]


@cached(16)  # a captured graph keeps reading its table, so none is evicted while in use
def _table(l_max: int, nu_max: int, dtype: torch.dtype, device: torch.device) -> tuple:
    """(Warp arrays chan and scale; per degree the variables; tensors kept alive)."""
    _, rows, scales, members, _ = _plan(l_max, nu_max)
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


def _degrees(base: Tensor, l_max: int | None = None) -> list[Tensor]:
    """The base degree by degree (up to l_max) as [N (2 l + 1), K]: some atoms of a degree are
    then a view."""
    k, l_max = base.shape[1], math.isqrt(base.shape[2]) - 1 if l_max is None else l_max
    blocks = (base[:, :, l * l : (l + 1) ** 2] for l in range(l_max + 1))
    return [x.transpose(1, 2).reshape(-1, k) for x in blocks]


def _rows(x: Tensor, l: int, rows: slice) -> Tensor:
    """The atoms rows of degree l of a tensor laid out as in _degrees."""
    return x[(2 * l + 1) * rows.start : (2 * l + 1) * rows.stop]


def _project(degrees: list[Tensor], rows: slice, us: list[Tensor]) -> Tensor:
    """B of the atoms rows, flat."""
    n = rows.stop - rows.start
    b = us[0].new_empty(n * _per_atom(us))
    for l, (u, part) in enumerate(zip(us, _parts(b, n, us), strict=True)):
        torch.mm(_rows(degrees[l], l, rows), u, out=part)
    return b


def _chunks(n: int, per_atom: int) -> list[slice]:
    """Slices of n atoms of about CHUNK numbers of B each, equal but the last; [slice(0, 0)]
    if n = 0."""
    if n == 0:
        return [slice(0, 0)]
    size = math.ceil(n / math.ceil(n / max(1, CHUNK // per_atom)))
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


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
    out, degrees = [], _degrees(base)
    for rows in _chunks(len(base), max(1, _per_atom(us))):
        n = rows.stop - rows.start
        x = flat[0] + degrees[0][rows] @ flat[1 : 1 + k]
        if us:
            terms, b = base.new_empty(n, n_ch * rank), _project(degrees, rows, us)
            _launch(kernels[0], base.device, (n_ch, n * rank), b, *table, n, rank, terms)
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
        degrees = _degrees(base)
        for rows in _chunks(len(base), max(1, _per_atom(us))):
            n = rows.stop - rows.start
            g = e[rows] @ flat.T
            terms = base.new_empty(n, n_ch * rank) if want_w else g
            if us:
                d = _project(degrees, rows, us)  # B, then Bbar
                args = (d, *table, n, rank, g[:, 1 + k :].contiguous(), d, int(want_w), terms)
                _launch(kernels[1], base.device, (n_ch, n * rank), *args)
                for l, (u, part) in enumerate(zip(us, _parts(d, n, us), strict=True)):
                    if want_a:
                        x = (part @ u.T).view(n, 2 * l + 1, k).transpose(1, 2)
                        g_base[rows, :, l * l : (l + 1) ** 2] = x
                    if g_us:
                        g_us[l] += _rows(degrees[l], l, rows).T @ part
            if want_a:
                g_base[rows, :, 0] += g[:, 1 : 1 + k]
            if want_w:
                ones = base.new_ones(n, 1)
                g_flat += torch.cat([ones, degrees[0][rows], terms], 1).T @ e[rows]
        g_w = g_flat.unflatten(1, (-1, 2)).transpose(0, 1) if want_w else None
        g_factors = _unstacked(g_us, members, factors) if g_us else factors
        return g_base, None, g_w, *(g if w else None for g, w in zip(g_factors, want, strict=True))


@cached(16)
def _features(l_max: int, nu_max: int, rank: int, k: int, device: torch.device) -> list[Tensor]:
    """Per degree the readout row of every column of the stacked factors (_stacked)."""
    r = torch.arange(rank, device=device)
    owners = [torch.tensor(o, dtype=torch.int64, device=device) for o in _plan(l_max, nu_max)[4]]
    return [(1 + k + rank * o[:, None] + r).flatten() for o in owners]


_GROUPS: dict[int, tuple] = {}  # id of a species tensor: (weak reference, version, groups)


def _groups(species: Tensor, kinds: int) -> tuple | None:
    """(order of the atoms by species, its inverse, atoms per species) of species [N] in
    0..kinds-1; order and inverse None when the atoms are sorted already.

    One host read per species tensor and version; None where that read is not allowed (a CUDA
    graph is being recorded and the tensor was not seen before).
    """
    key, version = id(species), None if species.is_inference() else species._version
    hit = _GROUPS.get(key)
    if hit is not None and hit[0]() is species and hit[1] == version is not None:
        return hit[2]
    if species.is_cuda and torch.cuda.is_current_stream_capturing():
        return None
    counts = torch.bincount(species, minlength=kinds).tolist()
    order = inverse = None
    if len(species) > 1 and bool((species[1:] < species[:-1]).any()):
        order = species.argsort(stable=True)
        inverse = order.argsort()
    groups = (order, inverse, counts)
    _GROUPS[key] = (weakref.ref(species, lambda _: _GROUPS.pop(key, None)), version, groups)
    return groups


def _one_pass(
    base: Tensor, readout: Tensor, factors: list[Tensor], outputs: int, groups: tuple
) -> tuple[Tensor, Tensor]:
    """The first outputs columns of sites [N, outputs] and their derivatives in the base as
    [N, (l_max + 1)^2, outputs, K]; one launch per chunk of atoms of one species."""
    kernels, table, _, us, rank, n_ch = _setup(base, readout, factors)
    (k, m), (order, inverse, counts) = base.shape[1:], groups
    features = _features(math.isqrt(m) - 1, len(factors) + 1, rank, k, base.device) if us else []
    if order is not None:
        base = base.index_select(0, order)
    degrees = _degrees(base)
    out = base.new_empty(len(base), outputs)
    grads = [x.new_zeros(len(x), outputs * k) for x in degrees]  # laid out as _degrees
    start = 0
    for z, count in enumerate(counts):
        if count == 0:
            continue
        w = readout[z, :, :outputs]  # [1 + K + rank channels, outputs]
        rights = [  # per degree [variables rank, outputs K]: U diag(W) for every output
            (w.index_select(0, f).T[:, None] * u).flatten(0, 1).T.contiguous()
            for f, u in zip(features, us, strict=True)
        ]
        for chunk in _chunks(count, max(1, _per_atom(us))):
            rows = slice(start + chunk.start, start + chunk.stop)
            n = rows.stop - rows.start
            x = w[0] + degrees[0][rows] @ w[1 : 1 + k]
            grads[0][rows] = w[1 : 1 + k].T.reshape(-1)
            if us:
                terms = base.new_empty(n, n_ch * rank)
                d = _project(degrees, rows, us)  # B, then Bbar at g = 1
                _launch(kernels[2], base.device, (n_ch, n * rank), d, *table, n, rank, d, terms)
                x = x + terms @ w[1 + k :]
                for l, (right, part) in enumerate(zip(rights, _parts(d, n, us), strict=True)):
                    if l:
                        torch.mm(part, right, out=_rows(grads[l], l, rows))
                    else:
                        grads[0][rows] += part @ right
            out[rows] = x
        start += count
    shapes = [(len(base), 2 * l + 1, outputs, k) for l in range(len(grads))]
    grad = torch.cat([x.view(shape) for x, shape in zip(grads, shapes, strict=True)], 1)
    if inverse is not None:
        out, grad = out.index_select(0, inverse), grad.index_select(0, inverse)
    return out, grad


class _OnePass(torch.autograd.Function):
    """one_pass with the derivative in the base from the same pass; no gradient in readout or
    factors; create_graph=True raises."""

    @staticmethod
    def forward(ctx, base: Tensor, outputs: int, groups: tuple, readout: Tensor, *factors: Tensor):
        out, grad = _one_pass(base, readout, list(factors), outputs, groups)
        ctx.save_for_backward(grad)
        return out

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.product_warp has first derivatives only (backward with create_graph=True)"
            )
        (grad,) = ctx.saved_tensors
        g_base = grad[:, :, 0] * g[:, 0, None, None]
        for o in range(1, g.shape[1]):
            g_base = torch.addcmul(g_base, grad[:, :, o], g[:, o, None, None])
        g_base = g_base.transpose(1, 2).contiguous()
        return (g_base, *([None] * (len(ctx.needs_input_grad) - 1)))


def one_pass(
    base: Tensor, species: Tensor, factors: list[Tensor], readout: Tensor, outputs: int = 2
) -> Tensor | None:
    """The first outputs columns of sites [N, outputs], differentiable once in the base only
    (readout and factors are constants); None where _groups gives None."""
    _require()
    readout, factors = readout.detach(), [f.detach() for f in factors]
    _shape(base, factors, readout)
    if not (torch.is_grad_enabled() and base.requires_grad):
        return _forward(base, species, readout, factors)[:, :outputs]
    groups = _groups(species, readout.shape[0])
    if groups is None:
        return None
    return _OnePass.apply(base, outputs, groups, readout, *factors)


def sites(
    base: Tensor,
    species: Tensor,
    factors: list[Tensor],
    readout: Tensor,
    energy_only: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """shortrange.ace.sites by the Warp kernels: site energies and log polarisabilities [N].

    base [N, K, (l_max + 1)^2] float32 or float64, species [N] int64, factors[nu - 2] [channels,
    nu, K, rank] (channels of ace._angular), readout [species, 1 + K + rank channels, 2], one
    dtype. First derivatives in base, factors and readout. Inside
    stack.first_order(inputs_only=True) by one_pass, in the base only; energy_only: the log
    polarisabilities are not needed and are None there.
    """
    _require()
    if inputs_only():
        out = one_pass(base, species, factors, readout, 1 if energy_only else 2)
        if out is not None:
            return out[:, 0], None if energy_only else out[:, 1]
    if torch.is_grad_enabled() and any(t.requires_grad for t in (base, readout, *factors)):
        readout, *factors = (t.view_as(t) for t in (readout, *factors))  # non-leaf: see _runs
        out = _Sites.apply(base, species, readout, *factors)
    else:
        out = _forward(base, species, readout, factors)
    return out[:, 0], out[:, 1]
