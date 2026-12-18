"""The atomic base of a periodic cell on width-adapted meshes.

A[j, beta, l^2 + l + mu] = sum_i w_i sum_L phi_{beta l mu}(r_i - r_j + L), as
fields.reciprocal_base, with phi_{beta l mu} = sum_b X^(l)_{beta b} chi_{b l mu} (Eq. eq:onb).
Units eta = 1; A^(eta)(r, cell) = eta^(3/2) A^(1)(eta r, eta cell).

By Definition def:rungs, chi-hat_{s p l m}(k) = (-i)^l calY_l^m(k) k^(2p) exp(-s^2 k^2 / 2), and
calY_l^m(grad_r) exp(-i k.r) = (-i)^l calY_l^m(k) exp(-i k.r) (Hobson's theorem). With
S(k) = sum_i w_i exp(i k.r_i),

    sum_i w_i sum_L chi_{s p l m}(r_i - r_j + L) = (1/Omega) sum_k chi-hat(k) S(k) exp(-i k.r_j)
                                                = [calY_l^m(grad) rho_{s p}](r_j),
    rho_{s p}(r) = (1/Omega) sum_k k^(2p) exp(-s^2 k^2 / 2) S(k) exp(-i k.r).

Smooth particle-mesh Ewald (U. Essmann et al., J. Chem. Phys. 103, 8577 (1995)) with multipolar
gathers (C. Sagui, L. G. Pedersen, T. A. Darden, J. Chem. Phys. 120, 73 (2004)); algorithms only.
The cell is replaced by a reduced basis (meshplan._reduction). Rung s gets a mesh of spacing
h(s) = max(s_min / 3, s / c). In mesh coordinates u = (r cell^-1) diag(K) + P / 2 the even-order
spline M_P is centred, so R_P(m) = sum_n M_P(n) cos(2 pi m (n - P / 2) / K) is real. Weights are
spread once with M_8 on the finest mesh and transformed once; a coarser mesh takes the part of
the spectrum with |m_a| < K_a / 2. The field of rung (s, p) is one inverse FFT of
(1 / Omega) k_m^(2p) exp(-s^2 k_m^2 / 2) Q-hat(m) / (R_8,fine(m) R_P,mesh(m)), m != 0; then
calY_l^m(H grad_u) = sum_{|alpha| = l} M^(l)_{m alpha} d_u^alpha, H = cell^-1 diag(K), is
gathered with the derivatives of M_P, and X^(l) is applied. The term k = 0 is added in closed
form, sum_i w_i / (sqrt(4 pi) Omega) X^(0) 1_ladder.

Defaults (_defaults): P = 10, c = 5 for l_max <= 4; P = 12, c = 4 for l_max <= 6; P = l_max + 6
rounded up to even, c = 3 above. Everything is float64 except the gathers of the coarser meshes,
which run in the dtype of positions. Atoms are sorted by cell of the finest mesh and processed in
chunks of memory.chunk.
"""

import math
from functools import cache

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.solid import solid_harmonics
from dualectic.kernels import Fused, backend, warp
from dualectic.kernels import gather as kernel
from dualectic.kernels import spread as spreading
from dualectic.longrange import meshplan
from dualectic.longrange.meshplan import Plan, counts
from dualectic.longrange.spectra import _SPREAD, _fields, _filtered, _spline
from dualectic.memory import cached, chunk

_F64 = torch.float64


def _defaults(l_max: int) -> tuple[int, float]:
    """Spline order P and points per width c for l_max."""
    if l_max <= 4:
        return 10, 5.0
    if l_max <= 6:
        return 12, 4.0
    return l_max + 6 + l_max % 2, 3.0


def _groups(
    shapes: list[tuple[int, int, int]],
) -> list[list[tuple[tuple[int, int, int], tuple[int, ...]]]]:
    """Meshes (shape, rungs on it) grouped for K1: the
    finest mesh alone, then the others by rung count."""
    meshes = {shape: tuple(b for b, s in enumerate(shapes) if s == shape) for shape in shapes}
    keys = sorted({(shape != shapes[0], len(rs)) for shape, rs in meshes.items()})
    return [
        [(s, rs) for s, rs in meshes.items() if (s != shapes[0], len(rs)) == key] for key in keys
    ]


@cache
def _monomials(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples x_p = alpha_p / |alpha_p| [n_l, 3],
    exponents alpha [n_l, 3] with |alpha| = l, and V^-1.

    V[p, q] = x_p^alpha_q; V^-1 f are the monomial coefficients of the degree-l homogeneous
    polynomial with values f at the samples.
    """
    alpha = np.array([(a, b, l - a - b) for a in range(l, -1, -1) for b in range(l - a, -1, -1)])
    x = alpha / np.maximum(np.linalg.norm(alpha, axis=1, keepdims=True), 1)
    return x, alpha, np.linalg.inv(np.prod(x[:, None, :] ** alpha[None], axis=-1))


@cached(16)
def _samples(l_max: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Samples of _monomials(l), l <= l_max, stacked [n, 3], block diagonal V^-1 [n, n], and the
    mask of each sample's degree [n, (l_max + 1)^2]; float64.
    """
    parts = [_monomials(l) for l in range(l_max + 1)]
    degree = np.concatenate([np.full(len(x), l) for l, (x, _, _) in enumerate(parts)])
    harmonic = np.repeat(np.arange(l_max + 1), 2 * np.arange(l_max + 1) + 1)
    inv, at = np.zeros((len(degree), len(degree))), 0
    for _, _, v in parts:
        inv[at : at + len(v), at : at + len(v)] = v
        at += len(v)
    x = np.concatenate([x for x, _, _ in parts])
    return tuple(
        torch.as_tensor(a, dtype=_F64, device=device) for a in (x, inv, degree[:, None] == harmonic)
    )


def _operators(h: Tensor, l_max: int) -> Tensor:
    """M [..., (l_max + 1)^2, n] with calY_l^m(H x) =
    sum_alpha M_{l^2 + l + m, alpha} x^alpha, H = h.

    Block diagonal, columns |alpha| <= l_max by degree (order of _monomials); float64.
    """
    x, inv, mask = _samples(l_max, h.device)
    return (inv @ (solid_harmonics(l_max, x @ h.double().mT) * mask)).mT


@cached(16)
def _scales(shapes: tuple[tuple[int, int, int], ...], l_max: int, device: torch.device) -> Tensor:
    """K^alpha of the mesh shapes in the columns of _operators, [M, 1, n], float64.

    _operators(cell^-1 diag(K)) = _operators(cell^-1) K^alpha.
    """
    alpha = np.concatenate([_monomials(l)[1] for l in range(l_max + 1)])
    scale = np.prod(np.array(shapes, dtype=float)[:, None, :] ** alpha, axis=-1)
    return torch.as_tensor(scale[:, None, :], dtype=_F64, device=device)


def spacings(basis: RadialBasis, resolution: float | None = None) -> list[float]:
    """Mesh spacings max(s_min / 3, s / c) of the rungs
    of basis (1/eta units); c = resolution or default."""
    rungs, c = basis.rungs(), resolution or _defaults(basis.l_max)[1]
    return [max(rungs[0][0] / 3, s / c) for s, _ in rungs]


def _blocks(op: Tensor, l_max: int) -> list[Tensor]:
    """Views M^(l) [..., 2l + 1, n_l], l <= l_max, of an operator."""
    return [
        op[..., l * l : (l + 1) ** 2, math.comb(l + 2, 3) : math.comb(l + 3, 3)]
        for l in range(l_max + 1)
    ]


@cached(32)
def _coefficients(order: int, d_max: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """spectra._spline(order, d_max) as a tensor."""
    return torch.as_tensor(_spline(order, d_max), dtype=dtype, device=device)


def _powers(t: Tensor, n: int) -> Tensor:
    """t^0..t^(n-1) [..., n] by doubling, with finite derivatives of every order at t = 0."""
    p = torch.stack([torch.ones_like(t), t], -1)[..., :n]
    while p.shape[-1] < n:  # t^(k+1)..t^(2k) = t^(1..k) t^k
        k = p.shape[-1] - 1
        p = torch.cat([p, p[..., 1 : min(k, n - 1 - k) + 1] * p[..., k : k + 1]], -1)
    return p


def _weights(u: Tensor, order: int, d_max: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """g0 = floor(u) [..., 3] (long) and M_P^(d)(t + n) [..., 3, d_max + 1, P], t = u - g0.

    Evaluated in float64 and rounded to dtype; twice differentiable at t = 0.
    """
    g0 = torch.floor(u.detach())
    powers = _powers(u - g0, order)
    coef = _coefficients(order, d_max, u.dtype, u.device)
    return g0.long(), torch.einsum("...ae,dne->...adn", powers, coef).to(dtype)


@cached(64)
def _stencil(
    shape: tuple[int, int, int], order: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Offsets 0..P-1, mesh shape [3, 1] and row-major strides [3, 1], long."""
    strides = (shape[1] * shape[2], shape[2], 1)
    n, k, s = (torch.tensor(x, device=device) for x in (range(order), shape, strides))
    return n, k[:, None], s[:, None]


def _points(g0: Tensor, shape: tuple[int, int, int], order: int) -> Tensor:
    """Flat indices of the mesh points g0 - n, n in [0, P)^3: [..., P, P, P]."""
    n, k, strides = _stencil(shape, order, g0.device)
    i = torch.remainder(g0[..., None] - n, k) * strides  # [..., 3, P]
    return i[..., 0, :, None, None] + i[..., 1, None, :, None] + i[..., 2, None, None, :]


def _gather(
    u: Tensor,
    field: Tensor,
    shape: tuple[int, int, int],
    order: int,
    ops: list[Tensor],
    offset: Tensor | None = None,
) -> Tensor:
    """calY_l^m(grad) rho_b at the atoms for the R rungs of one mesh, [J, R, (l_max + 1)^2].

    u [J, 3], field [K1 K2 K3, R], ops M^(l) [2l + 1, n_l]. For a stack of meshes: field
    [S K1 K2 K3, R], offset [J] the first point of each atom's mesh, ops [J, 2l + 1, n_l].
    """
    d, r = len(ops), field.shape[1]
    g0, w = _weights(u, order, d - 1, field.dtype)  # w [J, 3, d, P]
    points = _points(g0, shape, order)
    if offset is not None:
        points = points + offset[:, None, None, None]
    v = field[points.flatten(1)].view(len(u), order, -1)  # [J, n1, (n2, n3, R)]
    t = (w[:, 0] @ v).unflatten(-1, (order, -1))  # [J, d1, n2, (n3, R)]
    t = torch.cat([w[:, 1, : d - a] @ t[:, a] for a in range(d)], 1)  # [J, pair, (n3, R)]
    t = t.unflatten(-1, (order, r)).transpose(-1, -2).flatten(1, 2)  # [J, (pair, R), n3]
    t = (t @ w[:, 2].mT).unflatten(1, (-1, r)).transpose(1, 2).flatten(2)  # [J, R, (pair, d3)]
    return torch.cat([t[..., _columns(l, d, u.device)] @ op.mT for l, op in enumerate(ops)], -1)


@cached(64)
def _columns(l: int, d: int, device: torch.device) -> Tensor:
    """Positions of d_u^alpha, |alpha| = l, in the last
    axis of _gather's contraction, order of _monomials."""
    pairs = {ab: i for i, ab in enumerate((a, b) for a in range(d) for b in range(d - a))}
    return torch.tensor([pairs[(a, b)] * d + c for a, b, c in _monomials(l)[1]], device=device)


@cached(64)
def _onb(basis: RadialBasis, rungs: tuple[int, ...], device: torch.device) -> Tensor:
    """X[beta, f, l^2 + l + m] = X^(l)_{beta, rungs[f]}, float64."""
    x = torch.stack([basis.onb(l)[:, list(rungs)] for l in range(basis.l_max + 1)], -1)
    degree = torch.arange(basis.l_max + 1).repeat_interleave(2 * torch.arange(basis.l_max + 1) + 1)
    return x[..., degree].to(device)


@cached(16)
def _mean(basis: RadialBasis, device: torch.device) -> Tensor:
    """X^(0) 1_ladder in column l = 0 of [n_rad, (l_max + 1)^2]: the k = 0 term per unit weight."""
    ladder = torch.tensor([p == 0 for _, p in basis.rungs()], dtype=_F64)
    out = torch.zeros(basis.n_rad, (basis.l_max + 1) ** 2, dtype=_F64)
    out[:, 0] = basis.onb(0) @ ladder
    return out.to(device)


def mesh_base(
    positions: Tensor,
    weights: Tensor,
    cell: Tensor,
    basis: RadialBasis,
    eta: float | Tensor = 1.0,
    resolution: float | None = None,
    order: int | None = None,
    fused: Fused = False,
    plan: Plan | None = None,
    q: Tensor | None = None,
) -> Tensor:
    """A_nu(r_j) of Eq. eq:energy_coefficients on width-adapted meshes, [N, n_rad, (l_max + 1)^2].

    positions [N, 3] (wrapped), weights [N], cell [3, 3] rows lattice vectors (reduced first).
    resolution: points c per width of a wide rung; order: even spline order P of the gathers;
    both default from l_max. Differentiable to second order in positions, weights, cell and eta;
    dtype and device of positions.

    fused True: gathers by kernels.gather (K1), "warp": kernels.gather_warp.meshes; first
    derivatives only, create_graph=True raises. ValueError for another value. plan:
    meshplan.plan(cell, eta, spacings(basis, resolution)) if already made; q: weights already
    spread on the finest mesh (flat, float64).
    """
    fused = backend(fused)
    module = warp("gather_warp", positions.device) if fused == "warp" else None
    gather = module.meshes if module else kernel.gather
    p0, _ = _defaults(basis.l_max)
    order = order or p0
    if order % 2:
        raise ValueError("the spline order must be even (its Euler factor vanishes otherwise)")
    dtype, device, l_max = positions.dtype, positions.device, basis.l_max
    rungs = basis.rungs()
    cell, shapes = plan or meshplan.plan(cell, eta, spacings(basis, resolution))
    positions, weights = eta * positions.double(), weights.double()
    fine, groups = shapes[0], _groups(shapes)
    meshes = [mesh for group in groups for mesh in group]
    bs = tuple(b for _, rs in meshes for b in rs)  # the fields, mesh by mesh
    inverse, volume = torch.linalg.inv_ex(cell).inverse, meshplan.volume(cell)
    u = positions @ (inverse * counts(fine, _F64, device)) + _SPREAD / 2
    sort = spreading.cells(u, fine)
    positions, weights = positions.index_select(0, sort), weights.index_select(0, sort)
    if q is None:
        q = spreading.spread(u.index_select(0, sort), weights, fine, _SPREAD)
    q_hat = torch.fft.rfftn(q.view(fine))
    layout = tuple((shape, tuple(rungs[b] for b in rs)) for shape, rs in meshes)
    fields = _fields(_filtered(q_hat, inverse, volume, fine, layout, order), layout)
    unique = tuple(shape for shape, _ in meshes)
    ops = _operators(inverse, l_max) * _scales(unique, l_max, device)  # [M, (l_max + 1)^2, n]
    u = positions @ (inverse * counts(unique, _F64, device)[:, None]) + order / 2  # [M, N, 3]
    values, at = [], 0
    for group in groups:  # the finest mesh in float64, the others in dtype
        prec, m = _F64 if group[0][0] == fine else dtype, slice(at, at + len(group))
        x = [f.flatten(1).mT for f in fields[m]]  # [K1 K2 K3, R] per mesh
        if fused:  # one cast per group
            shapes = tuple(shape for shape, _ in group)
            if fused == "warp":  # [R, points]: no transposed copy
                rows = [f.flatten(1) for f in fields[m]]
                rows = rows[0] if len(rows) == 1 else torch.cat(rows, 1)
                v = module.rungs(u[m], rows.to(prec), shapes, order, ops[m].to(prec))
            else:
                v = gather(u[m], torch.cat(x).to(prec), shapes, order, ops[m].to(prec))
            values.append(v.transpose(1, 2).flatten(0, 1))  # [(M R), N, (l_max + 1)^2]
        else:
            size = chunk(2 * basis.n_rad * order**3, device)
            for i, ((shape, _), field) in enumerate(zip(group, x, strict=True)):
                ops_m, field = _blocks(ops[at + i].to(prec), l_max), field.to(prec)
                v = [
                    checkpoint(
                        _gather,
                        uc,
                        field,
                        shape,
                        order,
                        ops_m,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                    for uc in u[at + i].split(size)
                ]
                values.append(torch.cat(v).transpose(0, 1))
        at += len(group)
    a = torch.einsum("bfm,fjm->jbm", _onb(basis, bs, device), torch.cat(values).double())
    a = a + _mean(basis, device) * weights.sum() / (math.sqrt(4 * math.pi) * volume)
    return torch.empty_like(a).index_copy_(0, sort, eta**1.5 * a).to(dtype)  # all rows set
