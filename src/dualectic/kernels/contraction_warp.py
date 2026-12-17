"""Kernel K2 in NVIDIA Warp: the site sums of Eq. eq:compressed_energy and their derivative in the
atomic base in one launch,

    site_j = sum_sigma sum_r sum_mu C^sigma_{mu_1..mu_k} prod_m B^{sigma,m}_{r mu_m}(r_j),
    B^{sigma,m}_{r mu} = sum_beta U^{sigma,m}_{beta r} A_{beta l_m mu}(r_j).

Drop-in for kernels.contraction.site_sums; twin contract.contract_cp. NVIDIA Warp
(https://github.com/NVIDIA/warp, Apache-2.0) is an optional dependency, imported here only. The
layout follows the per-node block of the CUDA evaluator of symmetrix
(https://github.com/wcwitt/symmetrix, MIT), no code copied: a block owns its atoms, keeps their
base and gradient in shared memory and writes each once.

Block (G, S, P): G atoms, S streams of P lanes each. An item is a channel and P consecutive
ranks; a round gives every stream one item, the same for the G atoms. A lane gets its rows
B^{sigma,m}_{r .} by its own loops (gemm=False) or as a row of one matrix product
(U^{sigma,m})^T A_l (gemm=True), then sums the terms over the nonzeros of C^sigma (Channel) or
of its pair tensors (PairChannel), and for the adjoint
    Channel: dB^m_{r mu_m} += C_q prod_{m' != m} B^{m'}_{r mu_m'};
    PairChannel: dH^left = scale H^right, dH^right = scale H^left,
        dB^1_{r a} += t_{abM} B^2_{r b} dH_M, dB^2_{r b} += t_{abM} B^1_{r a} dH_M.
Then dA^g_{beta, l_m^2 + mu} += sum_r U^{sigma,m}_{beta r} dB^m_{r mu} by one tile product per
(atom, stream) and variable. No atomics.

Precision: the dtype of the base, with the sum of the terms in float64.

Every tile_matmul has an operand that is a view into a wider tile; enable_mathdx_gemm=False keeps
them on Warp's scalar GEMM, which honours the views' strides (cuBLASDx in Warp 1.14 to 1.20 is not
given the leading dimension). Without wp.config.enable_cpu_blocks every CPU block is (1, 1, 1).
"""

import functools
import math
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import warp as wp
from torch import Tensor

from dualectic.decomposition.angular import Channel
from dualectic.longrange.contract import PairChannel

BLOCK = (1, 2, 16)  # (atoms, streams per atom, lanes per stream) of a block
_CACHE = 16  # plans kept
_NONE = 2**30  # the first rank of the items that pad the last round
_WP = {torch.float32: wp.float32, torch.float64: wp.float64}
FLOOR = (1, 14)  # oldest supported warp-lang
_CPU_BLOCKS = hasattr(wp.config, "enable_cpu_blocks")  # else a CPU block is one thread


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"contraction_warp needs warp-lang >= 1.14, found {wp.__version__}")


@functools.cache
def _kernel(
    pair: bool, k: int, l_max: int, n_rad: int, dtype: type, block: tuple, gemm: bool, adjoint: bool
):
    """Warp kernel of K2 for PairChannels (pair) or Channels of k variables.

    dtype wp.float32 or wp.float64, block (G, S, P), B by matrix products (gemm) or by lanes, with
    or without adjoint.
    """
    _require()
    atoms, streams, lanes = block
    groups, per_atom = atoms * streams, streams * lanes
    threads = groups * lanes
    d, nlm, width = 2 * l_max + 1, (l_max + 1) ** 2, 4 * l_max + 1
    rows = wp.types.matrix(shape=(k, d), dtype=dtype)
    vec_w = wp.types.vector(length=width, dtype=dtype)
    vec_k = wp.types.vector(length=k + 1, dtype=dtype)
    zero = dtype(0.0)

    @wp.func
    def half(
        idx: wp.array2d(dtype=int), val: wp.array(dtype=dtype), lo: int, hi: int, b: rows, i: int
    ):
        """H_M = sum_q t_q B^i_{mu_a} B^(i+1)_{mu_b} over the nonzeros (mu_a, mu_b, M) of t."""
        h = vec_w()
        for q in range(lo, hi):
            h[idx[q, 2]] += val[q] * b[i, idx[q, 0]] * b[i + 1, idx[q, 1]]
        return h

    @wp.func
    def half_back(
        idx: wp.array2d(dtype=int),
        val: wp.array(dtype=dtype),
        lo: int,
        hi: int,
        b: rows,
        i: int,
        dh: vec_w,
        db: rows,
    ):
        """Add to db the cotangents of B^i, B^(i+1) from the cotangent dH of a half."""
        for q in range(lo, hi):
            a = idx[q, 0]
            c = idx[q, 1]
            f = val[q] * dh[idx[q, 2]]
            db[i, a] += f * b[i + 1, c]
            db[i + 1, c] += f * b[i, a]
        return db

    def body(
        base: wp.array3d(dtype=dtype),
        rounds: wp.array3d(dtype=int),
        rank: wp.array(dtype=int),
        deg: wp.array2d(dtype=int),
        span: wp.array2d(dtype=int),
        scale: wp.array(dtype=dtype),
        ufac: wp.array3d(dtype=dtype),
        idx: wp.array2d(dtype=int),
        val: wp.array(dtype=dtype),
        site: wp.array(dtype=dtype),
        grad: wp.array3d(dtype=dtype),
    ):
        blk, lane = wp.tid()
        g = lane // per_atom
        st = (lane // lanes) % streams
        rl = lane % lanes
        a = wp.tile_load(
            base, shape=(atoms, n_rad, nlm), offset=(blk * atoms, 0, 0), storage="shared"
        )
        if wp.static(gemm):
            bt = wp.tile_zeros(shape=(threads, d), dtype=dtype, storage="shared")
        if wp.static(adjoint):
            da = wp.tile_zeros(shape=(atoms, n_rad, nlm), dtype=dtype, storage="shared")
            dbt = wp.tile_zeros(shape=(d, threads), dtype=dtype, storage="shared")
        s = wp.float64(0.0)
        for t in range(rounds.shape[0]):
            sigma = rounds[t, st, 0]
            item = rounds[t, st, 2]
            live = rounds[t, st, 1] + rl < rank[sigma]
            b = rows()
            db = rows()
            for m in range(k):
                l = deg[sigma, m]
                if wp.static(gemm):
                    for h in range(groups):
                        e = h % streams
                        lh = deg[rounds[t, e, 0], m]
                        u = wp.tile_load(ufac[rounds[t, e, 2] * k + m], shape=(n_rad, lanes))
                        wp.tile_matmul(
                            wp.tile_transpose(u),
                            wp.tile_view(
                                wp.tile_view(a, offset=(h // streams,)),
                                offset=(0, lh * lh),
                                shape=(n_rad, d),
                            ),
                            wp.tile_view(bt, offset=(h * lanes, 0), shape=(lanes, d)),
                            alpha=dtype(1.0),
                            beta=zero,
                        )
                    for mu in range(2 * l + 1):
                        b[m, mu] = wp.tile_extract(bt, lane, mu)
                elif live:
                    for mu in range(2 * l + 1):
                        x = zero
                        for beta in range(n_rad):
                            x += ufac[item * k + m, beta, rl] * wp.tile_extract(
                                a, g, beta, l * l + mu
                            )
                        b[m, mu] = x
            if live:
                if wp.static(pair):
                    hl = half(idx, val, span[sigma, 0], span[sigma, 1], b, 0)
                    hr = half(idx, val, span[sigma, 2], span[sigma, 3], b, 2)
                    c = scale[sigma]
                    s += wp.float64(c * wp.dot(hl, hr))
                    if wp.static(adjoint):
                        db = half_back(idx, val, span[sigma, 0], span[sigma, 1], b, 0, c * hr, db)
                        db = half_back(idx, val, span[sigma, 2], span[sigma, 3], b, 2, c * hl, db)
                else:
                    terms = zero
                    for q in range(span[sigma, 0], span[sigma, 1]):
                        pre = vec_k()
                        pre[0] = val[q]
                        for m in range(k):
                            pre[m + 1] = pre[m] * b[m, idx[q, m]]
                        terms += pre[k]
                        if wp.static(adjoint):
                            post = dtype(1.0)
                            for i in range(k):
                                e = k - 1 - i
                                db[e, idx[q, e]] += pre[e] * post
                                post *= b[e, idx[q, e]]
                    s += wp.float64(terms)
            if wp.static(adjoint):
                for m in range(k):
                    wp.tile_assign(dbt, wp.tile(db[m]))
                    for h in range(groups):
                        e = h % streams
                        lh = deg[rounds[t, e, 0], m]
                        u = wp.tile_load(ufac[rounds[t, e, 2] * k + m], shape=(n_rad, lanes))
                        wp.tile_matmul(
                            u,
                            wp.tile_transpose(
                                wp.tile_view(dbt, offset=(0, h * lanes), shape=(d, lanes))
                            ),
                            wp.tile_view(
                                wp.tile_view(da, offset=(h // streams,)),
                                offset=(0, lh * lh),
                                shape=(n_rad, d),
                            ),
                        )
        sums = wp.tile_sum(wp.tile_reshape(wp.tile(s), shape=(atoms, per_atom)), axis=1)
        wp.tile_store(site, wp.tile_astype(sums, dtype), offset=(blk * atoms,))
        if wp.static(adjoint):
            wp.tile_store(grad, da, offset=(blk * atoms, 0, 0))

    options = {"max_unroll": k + 1, "block_dim": threads, "enable_backward": False}
    options["enable_mathdx_gemm"] = False  # Warp's tile GEMM, by strides (module docstring)
    name = f"k2_{'pair' if pair else 'channel'}{k}_l{l_max}_n{n_rad}_{dtype.__name__}"
    body.__name__ = body.__qualname__ = name
    return wp.kernel(body, module="unique", module_options=options)


@dataclass(frozen=True, eq=False)
class _Plan:
    """Kernel tables in argument order (_TABLES), as tensors and Warp arrays sharing memory; pair,
    k variables, n_rad and l_max.
    """

    pair: bool
    k: int
    n_rad: int
    l_max: int
    tensors: tuple[Tensor, ...]
    arrays: tuple


_TABLES = ("rounds", "rank", "deg", "span", "scale", "ufac", "idx", "val")


def plan(
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
    streams: int,
    lanes: int,
) -> _Plan:
    """Kernel tables for the channels and factors, in dtype on device.

    rounds [T, streams, 3] of items (sigma, first rank, item), costliest first, padded with empty
    items; ufac [items k, n_rad, lanes], U^{sigma,m}_{. r} per item and variable, zero past the
    rank; per channel rank, degrees, spans [lo, hi) of nonzeros and scale; nonzeros idx, val.
    """
    pair = isinstance(channels[0], PairChannel)
    k, n_rad = len(channels[0].degrees), factors[0][0].shape[0]
    t = {key: [] for key in _TABLES}
    count, items = 0, []
    for s, (channel, us) in enumerate(zip(channels, factors, strict=True)):
        t["rank"].append(us[0].shape[1])
        t["deg"].append(list(channel.degrees))
        span = []
        for c in (channel.first, channel.second) if pair else (None,):
            i = channel.index if c is None else c.nonzero()
            t["idx"].append(i)
            t["val"].append(channel.value if c is None else c[i.unbind(1)])
            span += [count, count + len(i)]
            count += len(i)
        t["span"].append(span + [0] * (4 - len(span)))
        t["scale"].append(channel.scale if pair else 1.0)
        cost = 2 * n_rad * sum(2 * l + 1 for l in channel.degrees) + 3 * (span[-1] - span[0])
        items += [(-cost, s, r) for r in range(0, us[0].shape[1], lanes)]
    items = [(s, r) for _, s, r in sorted(items)]
    items += [(0, _NONE)] * (-len(items) % streams)
    rounds = [[s, r, i] for i, (s, r) in enumerate(items)]
    t["rounds"] = [rounds[i : i + streams] for i in range(0, len(rounds), streams)]
    pad = [[F.pad(u.detach().to("cpu", torch.float64), (0, lanes)) for u in us] for us in factors]
    zero = torch.zeros(n_rad, lanes, dtype=torch.float64)
    t["ufac"] = [
        pad[s][m][:, r : r + lanes] if r < _NONE else zero for s, r in items for m in range(k)
    ]
    t["ufac"] = [torch.stack(t["ufac"])]
    tensors = []
    for key, v in t.items():
        if key in ("idx", "val", "ufac"):
            v = torch.cat([x.to(device="cpu", dtype=torch.float64) for x in v])
        v = torch.as_tensor(v, dtype=torch.float64)
        kind = dtype if key in ("scale", "ufac", "val") else torch.int32
        tensors.append(v.to(device=device, dtype=kind).contiguous())
    wp.init()
    arrays = tuple(wp.from_torch(x, requires_grad=False) for x in tensors)
    l_max = max(max(c.degrees) for c in channels)
    return _Plan(pair, k, n_rad, l_max, tuple(tensors), arrays)


_PLANS: dict[tuple, tuple[tuple, _Plan]] = {}


def _cached(
    channels: list,
    factors: list[list[Tensor]],
    dtype: torch.dtype,
    device: torch.device,
    block: tuple,
) -> _Plan:
    """plan for the last _CACHE argument sets; keys hold
    channels and factors and the factors' versions."""
    held = (tuple(channels), tuple(u for us in factors for u in us))
    key = (*map(id, held[0]), None, *((id(u), u._version) for u in held[1]))
    key += (dtype, device, block[1:])
    if key not in _PLANS:
        if len(_PLANS) >= _CACHE:
            del _PLANS[next(iter(_PLANS))]
        _PLANS[key] = held, plan(channels, factors, dtype, device, *block[1:])
    return _PLANS[key][1]


_STREAMS: dict[tuple[int, int], object] = {}


def _stream(device: torch.device):
    """Warp view of PyTorch's current CUDA stream, made once
    per (device, stream) so graph capture creates none.
    """
    s = torch.cuda.current_stream(device)
    key = (s.device_index, s.cuda_stream)
    if key not in _STREAMS:
        _STREAMS[key] = wp.stream_from_torch(s)
    return _STREAMS[key]


def _evaluate(base: Tensor, p: _Plan, layout: tuple, adjoint: bool) -> tuple[Tensor, Tensor | None]:
    """Site sums [N] and, if adjoint, d site_j / d A_j [N, n_rad, (l_max + 1)^2], from one launch
    on PyTorch's current stream."""
    (block, gemm), (n, n_rad, nlm) = layout, base.shape
    site = base.new_empty(n)
    grad = base.new_empty(base.shape if adjoint else (0, n_rad, nlm))
    if n == 0:
        return site, grad if adjoint else None
    l_max = math.isqrt(nlm) - 1
    a = base.detach().contiguous()
    kernel = _kernel(p.pair, p.k, l_max, n_rad, _WP[a.dtype], block, gemm, adjoint)
    device = wp.device_from_torch(base.device)
    x, y, z = (wp.from_torch(v, requires_grad=False) for v in (a, site, grad))
    launch = functools.partial(
        wp.launch_tiled,
        kernel,
        dim=[-(-n // block[0])],
        inputs=[x, *p.arrays, y, z],
        block_dim=math.prod(block),
        device=device,
    )
    if device.is_cuda or not _CPU_BLOCKS:
        launch(stream=_stream(base.device) if device.is_cuda else None)
        return site, grad if adjoint else None
    cpu_blocks = wp.config.enable_cpu_blocks
    wp.config.enable_cpu_blocks = True  # the lanes of a block run as fibers on the CPU
    try:
        launch()
    finally:
        wp.config.enable_cpu_blocks = cpu_blocks
    return site, grad if adjoint else None


class _SiteSums(torch.autograd.Function):
    """Site sums with their derivative from the same launch; backward scales it per atom and refuses
    create_graph=True.
    """

    @staticmethod
    def forward(ctx, base: Tensor, p: _Plan, layout: tuple) -> Tensor:
        site, grad = _evaluate(base, p, layout, True)
        ctx.save_for_backward(grad)
        return site

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.contraction_warp.site_sums is differentiable once (create_graph=True "
                "asks for more); use contract.contract_cp"
            )
        (grad,) = ctx.saved_tensors
        return g[:, None, None] * grad, None, None


def site_sums(
    base: Tensor,
    channels: list[Channel] | list[PairChannel],
    factors: list[list[Tensor]],
    block: tuple[int, int, int] = BLOCK,
    gemm: bool = False,
) -> Tensor:
    """Site sums of Eq. eq:compressed_energy, [N], equal
    to contract.contract_cp to rounding, in one launch.

    Same contract as kernels.contraction.site_sums. ValueError if n_rad differs from the factors' or
    l_max is below the channels' degrees. Four variables take Channel or PairChannel. block
    (G, S, P): atoms per block, streams per atom, lanes per stream; gemm: B by matrix products of
    the block.
    """
    if any(u.requires_grad for us in factors for u in us):
        raise ValueError("the kernel takes the factors as constants; use contract.contract_cp")
    layout = ((1, 1, 1) if base.device.type == "cpu" and not _CPU_BLOCKS else tuple(block), gemm)
    p = _cached(channels, factors, base.dtype, base.device, layout[0])
    _, n_rad, nlm = base.shape
    if n_rad != p.n_rad or math.isqrt(nlm) ** 2 != nlm or math.isqrt(nlm) - 1 < p.l_max:
        # the kernel does not check its indices: a mismatch would read out of bounds on a GPU
        raise ValueError(
            f"base [N, {n_rad}, {nlm}] does not fit factors of {p.n_rad} radial functions and "
            f"channels of degree up to {p.l_max}"
        )
    if torch.is_grad_enabled() and base.requires_grad:
        return _SiteSums.apply(base, p, layout)
    return _evaluate(base, p, layout, False)[0]
