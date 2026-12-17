"""Long-range energies of a batch of structures in one call (model.Dualectic.forward_batch).

Periodic cells are stacked by bucket: a cell keeps its reduced basis eta U cell and takes mesh
shapes from the ladder lengths L'_a = ratio^k >= (1 + margin) eta |(U cell)_a|, so each mesh is at
least as fine as the cell's own plan for eta up to (1 + margin) times the planned eta, and cells of
a bucket share every shape. A bucket is one stack [S, K1, K2, K3] per mesh. ratio None stacks
only identical plans. A plan is valid for eta in [eta / (1 + margin), eta (1 + margin)].

Finite systems (zero cell, or cells None) use the direct sums, stacked [G, n, 3] by size n.
Operations scale with the number of stacks and chunks, not structures.
"""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint

from dualectic.decomposition.angular import spherical_harmonics
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coupling import coupling
from dualectic.longrange import mesh, meshplan, pair
from dualectic.longrange.meshplan import counts
from dualectic.longrange.rings import kappa, ring_sites
from dualectic.longrange.spectra import _SPREAD, _fields, _filtered, _wavenumbers
from dualectic.memory import chunk

RATIO = 1.25  # ladder of the bucket lengths
MARGIN = 0.05  # relative range of eta in which a plan stays valid
_F64 = torch.float64
Shapes = tuple[tuple[int, int, int], ...]


class Stack(NamedTuple):
    """Structures computed together: batch indices [S], atoms [J] (by structure, batch order), the
    structure of each atom in the stack [J], and the bucket's mesh shapes (None for finite systems).
    """

    structures: Tensor
    atoms: Tensor
    local: Tensor
    shapes: Shapes | None


class Plan(NamedTuple):
    """Stacks of a batch of B structures: reductions U [B, 3, 3] (float64, identity if finite), the
    stacks, permutations back to batch order for atoms [N] and structures [B], and the eta range.
    """

    size: int
    matrices: Tensor
    stacks: tuple[Stack, ...]
    atoms: Tensor
    structures: Tensor
    eta: tuple[float, float]

    def valid(self, eta: float) -> bool:
        """Whether eta lies in the range of the plan."""
        return self.eta[0] <= eta <= self.eta[1]


def _ladder(length: float, ratio: float) -> float:
    """Least ratio^k >= length, k integer."""
    k = math.ceil(math.log(length) / math.log(ratio))
    return ratio ** (k + 1) if ratio**k < length else ratio**k


def plan(
    segment: Tensor,
    cells: Tensor | None,
    eta: float | Tensor,
    spacings: list[float],
    margin: float = MARGIN,
    ratio: float | None = RATIO,
) -> Plan:
    """Stacks of the batch: segment [N] structure per
    atom, cells [B, 3, 3] (zero for finite) or None.

    One copy of segment, cells and eta to the host.
    """
    seg = segment.detach().cpu().numpy()
    size = len(cells) if cells is not None else int(seg.max()) + 1
    host = np.zeros((size, 3, 3)) if cells is None else cells.detach().double().cpu().numpy()
    eta = float(eta.detach()) if isinstance(eta, Tensor) else float(eta)
    scale = eta * (1 + margin)
    matrices, keys = np.tile(np.eye(3), (size, 1, 1)), {}
    sizes = np.bincount(seg, minlength=size)
    for b in range(size):
        if not host[b].any():
            key = ("finite", int(sizes[b]))
        else:
            matrices[b] = meshplan._reduction(host[b])
            lengths = scale * np.linalg.norm(matrices[b] @ host[b], axis=1)
            if ratio is not None:
                lengths = [_ladder(x, ratio) for x in lengths]
            key = tuple(meshplan._shape(lengths, s) for s in spacings)
        keys.setdefault(key, []).append(b)
    device, stacks = segment.device, []
    by_structure = np.split(np.argsort(seg, kind="stable"), np.cumsum(sizes)[:-1])
    for key, members in keys.items():
        atoms = np.concatenate([by_structure[b] for b in members])
        local = np.repeat(np.arange(len(members)), sizes[members])
        tensors = (torch.as_tensor(x, device=device) for x in (members, atoms, local))
        stacks.append(Stack(*tensors, None if key[0] == "finite" else key))
    order = [torch.cat([getattr(s, f) for s in stacks]) for f in ("atoms", "structures")]
    return Plan(
        size,
        torch.as_tensor(matrices, dtype=_F64, device=device),
        tuple(stacks),
        *(torch.argsort(o) for o in order),
        (eta / (1 + margin), eta * (1 + margin)),
    )


def _coordinates(x: Tensor, scale: Tensor, local: Tensor, shift: float) -> Tensor:
    """Mesh coordinates x scale[local] + shift [J, 3]; scale [S, 3, 3] = cell^-1 diag(K)."""
    return (x[:, None] @ scale.index_select(0, local))[:, 0] + shift


def _spread(u: Tensor, w: Tensor, offset: Tensor, shape: tuple, order: int, total: int) -> Tensor:
    """kernels.spread._spread on a stack of meshes, flat
    [total]; offset [J] the first point of each mesh."""
    g0, v = mesh._weights(u, order, 0, w.dtype)
    v = v[:, :, 0]
    m = w[:, None, None, None] * v[:, 0, :, None, None] * v[:, 1, None, :, None]
    m = m * v[:, 2, None, None, :]
    points = mesh._points(g0, shape, order) + offset[:, None, None, None]
    return w.new_zeros(total).index_add_(0, points.flatten(), m.flatten())


def spread(u: Tensor, w: Tensor, local: Tensor, n: int, shape: tuple, order: int) -> Tensor:
    """w [J] at u [J, 3] spread on n meshes [n, K1, K2, K3],
    local [J] the mesh per atom; checkpointed chunks."""
    size, points = chunk(4 * order**3, u.device), math.prod(shape)
    parts = zip(u.split(size), w.split(size), (local * points).split(size), strict=True)
    q = 0
    for uc, wc, oc in parts:
        args = (uc, wc, oc, shape, order, n * points)
        q = q + checkpoint(_spread, *args, use_reentrant=False, preserve_rng_state=False)
    return q.view(n, *shape)


def pair_stack(
    x: Tensor, w: Tensor, local: Tensor, reduced: Tensor, shape: tuple, eta: float | Tensor
) -> Tensor:
    """pair.mesh_pair_energy per cell of a stack, [S] float64; reduced [S, 3, 3] = eta U cell."""
    n, order = len(reduced), pair.ORDER
    inverse, x, w = torch.linalg.inv_ex(reduced).inverse, eta * x.double(), w.double()
    u = _coordinates(x, inverse * counts(shape, _F64, x.device), local, order / 2)
    q_hat = torch.view_as_real(torch.fft.rfftn(spread(u, w, local, n, shape, order), dim=(1, 2, 3)))
    g, alias = pair._tables(shape, order, x.device)
    psi = pair._kernel(_wavenumbers(inverse, shape))
    e = (psi * g * q_hat.square().sum(-1)).flatten(1).sum(1)
    e = e + (psi * alias).flatten(1).sum(1) * w.new_zeros(n).index_add(0, local, w * w)
    return eta**6 * e / meshplan.volume(reduced)


def base_stack(
    x: Tensor,
    w: Tensor,
    local: Tensor,
    reduced: Tensor,
    shapes: Shapes,
    basis: RadialBasis,
    eta: float | Tensor,
) -> Tensor:
    """mesh.mesh_base(fused=False) per cell of a stack, [J, n_rad, (l_max + 1)^2]."""
    dtype, device, l_max, n = x.dtype, x.device, basis.l_max, len(reduced)
    order, rungs = mesh._defaults(l_max)[0], basis.rungs()
    fine, groups = shapes[0], mesh._groups(list(shapes))
    meshes = [m for group in groups for m in group]
    bs = tuple(b for _, rs in meshes for b in rs)
    inverse, volume = torch.linalg.inv_ex(reduced).inverse, meshplan.volume(reduced)
    x, w = eta * x.double(), w.double()
    u = _coordinates(x, inverse * counts(fine, _F64, device), local, _SPREAD / 2)
    cell = torch.remainder(torch.floor(u.detach()), counts(fine, _F64, device))
    key = cell @ counts((fine[1] * fine[2], fine[2], 1), _F64, device) + local * math.prod(fine)
    sort = key.argsort(stable=True)
    x, w, local, u = (t.index_select(0, sort) for t in (x, w, local, u))
    q_hat = torch.fft.rfftn(spread(u, w, local, n, fine, _SPREAD), dim=(1, 2, 3))
    layout = tuple((shape, tuple(rungs[b] for b in rs)) for shape, rs in meshes)
    fields = _fields(_filtered(q_hat, inverse, volume, fine, layout, order), layout)
    unique = tuple(shape for shape, _ in meshes)
    ops = mesh._operators(inverse, l_max)[:, None] * mesh._scales(unique, l_max, device)
    size, values = chunk(2 * basis.n_rad * order**3, device), []
    for i, ((shape, _), field) in enumerate(zip(meshes, fields, strict=True)):
        prec = _F64 if shape == fine else dtype
        field = field.flatten(2).transpose(1, 2).flatten(0, 1).to(prec)  # [S K1 K2 K3, R]
        scale = inverse * counts(shape, _F64, device)
        parts = (
            _coordinates(x, scale, local, order / 2).split(size),
            ops[:, i].to(prec).index_select(0, local).split(size),
            (local * math.prod(shape)).split(size),
        )
        v = [
            checkpoint(
                mesh._gather,
                uc,
                field,
                shape,
                order,
                mesh._blocks(oc, l_max),
                offset,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for uc, oc, offset in zip(*parts, strict=True)
        ]
        values.append(torch.cat(v).transpose(0, 1))
    a = torch.einsum("bfm,fjm->jbm", mesh._onb(basis, bs, device), torch.cat(values).double())
    mean = w.new_zeros(n).index_add(0, local, w) / (math.sqrt(4 * math.pi) * volume)
    a = a + mesh._mean(basis, device) * mean.index_select(0, local)[:, None, None]
    return torch.empty_like(a).index_copy_(0, sort, eta**1.5 * a).to(dtype)


def finite_pair(x: Tensor, w: Tensor, eta: float | Tensor) -> Tensor:
    """rings.pair_energy of G finite systems: x [G, n, 3], w [G, n] -> [G]."""
    t = coupling(x[:, :, None] - x[:, None], eta)
    return ((w[:, :, None] * (t * t).sum((-2, -1))) * w[:, None]).sum((1, 2))


def _rows(rows: Tensor, x: Tensor, w: Tensor, eta: float | Tensor, basis: RadialBasis) -> Tensor:
    """fields._pair_sum for the pivots rows of G systems, [G, J, n_rad, (l_max + 1)^2]."""
    own = rows[:, None] == torch.arange(x.shape[1], device=x.device)
    d = torch.where(own[..., None], 1.0, x[:, None] - x[:, rows, None])
    r, y = torch.linalg.norm(d, dim=-1), spherical_harmonics(basis.l_max, d)
    v = torch.where(own, 0.0, w[:, None])
    return torch.cat(
        [
            torch.einsum(
                "gji,gjib,gjim->gjbm", v, basis.radial(l, r, eta), y[..., l * l : (l + 1) ** 2]
            )
            for l in range(basis.l_max + 1)
        ],
        -1,
    )


def finite_base(x: Tensor, w: Tensor, basis: RadialBasis, eta: float | Tensor) -> Tensor:
    """fields.cluster_base of G finite systems: x [G,
    n, 3], w [G, n] -> [G, n, n_rad, (l_max + 1)^2].

    Pivots in checkpointed chunks of memory.chunk.
    """
    g, n = x.shape[:2]
    width = (basis.n_rad + basis.l_max + 1) * (basis.l_max + 1)
    rows = torch.arange(n, device=x.device).split(chunk(4 * g * n * width, x.device))
    a = torch.cat(
        [
            checkpoint(_rows, r, x, w, eta, basis, use_reentrant=False, preserve_rng_state=False)
            for r in rows
        ],
        1,
    )
    origin = basis.radial(0, x.new_zeros(1), eta)[0] / math.sqrt(4 * math.pi)
    return torch.cat([a[..., :1] + (w[..., None] * origin)[..., None], a[..., 1:]], -1)


def _fits(reduced: Tensor, shapes: Shapes, spacings: list[float]) -> Tensor:
    """Per cell [S] (bool): K_a >= |row a of reduced| / spacing for every mesh."""
    need = reduced.detach().norm(dim=-1)[:, None] / reduced.new_tensor(spacings)[:, None]
    have = reduced.new_tensor(shapes)  # [meshes, 3]
    return (need <= have * (1 + 1e-12)).flatten(1).all(1)


def _owned(segment: Tensor, s: Stack) -> Tensor:
    """Per structure [S] (bool): whether segment assigns the stack's atoms as the plan does."""
    wrong = (segment.index_select(0, s.atoms) != s.structures.index_select(0, s.local)).long()
    return wrong.new_zeros(len(s.structures)).index_add(0, s.local, wrong) == 0


def energies(
    positions: Tensor,
    alpha: Tensor,
    segment: Tensor,
    cells: Tensor | None,
    batch: Plan,
    basis: RadialBasis,
    eta: Tensor,
    omega0: Tensor,
    series: Tensor,
    rings: list,
    spacings: list[float],
) -> Tensor:
    """E_LR of model.Dualectic.long_range_energy per
    structure, [B]; plain path, second-order differentiable.

    positions [N, 3], alpha [N], segment [N], cells [B, 3, 3] or None, batch the plan. NaN (also
    its derivatives) for a cell whose planned meshes are too coarse and for a structure whose atoms
    differ from the plan; no host read. A stack without atoms gives zero.
    """
    pairs, bases, fits = [], [], []
    width = (basis.n_rad, (basis.l_max + 1) ** 2)
    for s in batch.stacks:
        x, w = positions.index_select(0, s.atoms), alpha.index_select(0, s.atoms)
        owned = _owned(segment, s)
        if len(s.atoms) == 0:
            fits.append(owned)
            pairs.append(positions.new_zeros(len(s.structures)))
            bases.append(positions.new_zeros(0, *width))
            continue
        if s.shapes is None:
            fits.append(owned)
            x, w = x.view(len(s.structures), -1, 3), w.view(len(s.structures), -1)
            with record_function("dualectic.pair"):
                pairs.append(finite_pair(x, w, eta).to(positions.dtype))
            if rings:
                with record_function("dualectic.base"):
                    bases.append(finite_base(x, w, basis, eta).flatten(0, 1).to(positions.dtype))
            continue
        m = batch.matrices.index_select(0, s.structures)
        reduced = eta * (m @ cells.index_select(0, s.structures).double())
        fits.append(_fits(reduced, s.shapes, spacings) & owned)
        with record_function("dualectic.pair"):
            e = pair_stack(x, w, s.local, reduced, s.shapes[-1], eta)
            pairs.append(e.to(positions.dtype))
        if rings:
            with record_function("dualectic.base"):
                bases.append(base_stack(x, w, s.local, reduced, s.shapes[:-1], basis, eta))
    terms = kappa(2) * series[0] * torch.cat(pairs).index_select(0, batch.structures)
    if rings:
        base = torch.cat(bases).index_select(0, batch.atoms)
        for (n, chans, data), weight in zip(rings, series[1:], strict=True):
            with record_function("dualectic.contract"):
                site = alpha * ring_sites(base, chans, data)
            e_n = site.new_zeros(batch.size).index_add(0, segment, site)
            terms = terms + kappa(n) * weight * eta ** (1.5 * (n + 1)) * e_n
    fit = torch.cat(fits).index_select(0, batch.structures)
    return torch.where(fit, omega0 / (-2 * math.pi), torch.nan) * terms  # NaN gradients as well
