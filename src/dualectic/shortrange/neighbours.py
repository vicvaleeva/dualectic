"""Neighbour lists of the short-range ACE in PyTorch on the device of the positions, and their
reuse over MD steps with a skin.

Edges as ASE's primitive_neighbor_list: all (i, j, s) but (i, i, 0) with
|r_j - r_i + s @ cell| < cutoff, s an integer lattice shift, positions not wrapped, both
directions listed; s = 0 without a cell. Sorted stably by i.

Linked cells: n_a bins along each lattice direction with height h_a / n_a >= cutoff,
h_a = 1 / |column a of cell^-1|, at most about one bin per atom. Neighbouring bins lie within
m_a = ceil(cutoff n_a / h_a); half the offsets (k = 0 and lexicographically positive ones) give
every unordered pair once, then (j, i, -s) is added. Narrow cells get n_a = 1 and as many images
as the heights require. Finite systems are binned in their bounding box. Geometry in float64.

Lists are integer tensors from detached inputs; the ACE recomputes distances.

Sources (algorithms only): M. P. Allen and D. J. Tildesley, Computer Simulation of Liquids, 2nd
ed. (Oxford University Press, 2017); L. Verlet, Phys. Rev. 159, 98 (1967);
ase.neighborlist.primitive_neighbor_list (ASE 3.30, LGPL-2.1-or-later) for the conventions.
"""

import itertools
import math
from typing import NamedTuple

import torch
from torch import Tensor

Edges = tuple[Tensor, Tensor, Tensor]

CHUNK_BYTES = 2**28  # temporaries of the candidate pairs of one chunk
_BYTES = 160  # bound on the temporaries per candidate pair
_MARGIN = 1e-9  # relative widening of the bins against rounding of fractional coordinates


def _grid(inverse: Tensor, cutoff: float, periodic: bool, n_atoms: int) -> tuple[list, list]:
    """Bins n_a and reach m_a per direction from the inverse cell; one host synchronisation."""
    heights = (1 / inverse.norm(dim=0)).tolist()
    width = cutoff * (1 + _MARGIN)
    n = [max(1, int(h // width)) for h in heights]
    excess = math.prod(n) / n_atoms
    if excess > 1:
        n = [max(1, int(b / excess ** (1 / 3))) for b in n]
    m = [math.ceil(width * b / h) for b, h in zip(n, heights, strict=True)]
    if not periodic:
        m = [min(r, b - 1) for r, b in zip(m, n, strict=True)]
    return n, m


def _flat(bins: Tensor, n: list) -> Tensor:
    """Linear bin index of bin triples [..., 3]."""
    return (bins[..., 0] * n[1] + bins[..., 1]) * n[2] + bins[..., 2]


def _table(lin: Tensor, n: list, m: list, periodic: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Per bin and half-shell offset (bin-major [B * K]): first sorted atom, atom count of the
    neighbouring bin, and its wrap [B * K, 3] (int64). Wrapped ranges are empty without periodicity.
    """
    long = {"dtype": torch.int64, "device": lin.device}
    ids = torch.arange(math.prod(n), **long)
    start = torch.searchsorted(lin, ids)
    count = torch.searchsorted(lin, ids, right=True) - start
    offsets = torch.cartesian_prod(*(torch.arange(-r, r + 1, **long) for r in m)).view(-1, 3)
    bins = torch.stack([ids // (n[1] * n[2]), ids // n[2] % n[1], ids % n[2]], 1)
    near = bins[:, None] + offsets[len(offsets) // 2 :]
    sizes = torch.tensor(n, **long)
    wrap = near.div(sizes, rounding_mode="floor")
    near = _flat(near - wrap * sizes, n)
    count = count[near]
    if not periodic:
        count = count * (wrap == 0).all(-1)
    return start[near].flatten(), count.flatten(), wrap.flatten(0, 1)


def neighbour_list(
    positions: Tensor, cell: Tensor | None, cutoff: float, chunk_bytes: int = CHUNK_BYTES
) -> Edges:
    """Edges (i [E], j [E], shifts [E, 3], int64) with
    |r_j - r_i + shifts @ cell| < cutoff, sorted by i.

    positions [N, 3], N >= 1; cell [3, 3] rows lattice vectors, periodic in all three directions,
    or None. chunk_bytes bounds the candidate-pair temporaries (about 160 bytes each).
    """
    return _sorted(_half(positions, cell, cutoff, chunk_bytes))[0]


def batch_list(positions: Tensor, segment: Tensor, cells: Tensor | None, cutoff: float) -> Edges:
    """Edges of neighbour_list per structure of a batch, as batch atom indices.

    segment [N] the structure per atom; cells [B, 3, 3] (zero cell if finite) or None.
    """
    count = len(cells) if cells is not None else int(segment.max()) + 1
    parts = []
    for b in range(count):
        atoms = torch.nonzero(segment == b)[:, 0]
        if len(atoms) == 0:
            continue
        cell = None if cells is None or not bool(cells[b].any()) else cells[b]
        i, j, s = neighbour_list(positions.index_select(0, atoms), cell, cutoff)
        parts.append((atoms[i], atoms[j], s))
    return tuple(torch.cat(t) for t in zip(*parts, strict=True))


def _sorted(half: Edges) -> tuple[Edges, Tensor]:
    """Half list plus reverses (j, i, -s), sorted stably by i, and the sorting permutation."""
    i, j, s = half
    both = torch.cat([i, j]), torch.cat([j, i]), torch.cat([s, -s])
    order = torch.argsort(both[0], stable=True)
    return tuple(t.index_select(0, order) for t in both), order


def _half(positions: Tensor, cell: Tensor | None, cutoff: float, chunk_bytes: int) -> Edges:
    """neighbour_list with one of (i, j, s) and (j, i, -s) per pair."""
    f64 = torch.float64
    x = positions.detach().to(f64)
    if cell is None:
        x = x - x.min(0).values
        h = torch.diag(x.max(0).values + cutoff)
    else:
        h = cell.detach().to(f64)
    inverse = torch.linalg.inv_ex(h).inverse  # inv_ex: no synchronisation to check errors
    n, m = _grid(inverse, cutoff, cell is not None, x.shape[0])
    k = math.prod(2 * r + 1 for r in m) // 2 + 1
    frac = x @ inverse
    image = frac.floor()
    sizes = torch.tensor(n, dtype=torch.int64, device=x.device)
    lin, order = _flat(torch.minimum(((frac - image) * sizes).long(), sizes - 1), n).sort()
    xs = (x - image @ h)[order].T.contiguous()  # coordinates as rows: 1-D gathers are fastest
    image = image.long()[order]
    start, count, wrap = _table(lin, n, m, cell is not None)
    shift = (wrap.to(f64) @ h).T
    position = torch.arange(x.shape[0], device=x.device)
    own = start.view(-1, k)[:, 0].index_select(0, lin)
    after = own + count.view(-1, k)[:, 0].index_select(0, lin) - position - 1
    candidates = count.view(-1, k)[:, 1:].sum(1).index_select(0, lin) + after
    cost = (candidates + k).cumsum(0)
    budget = max(1, chunk_bytes // _BYTES)
    cuts = budget * torch.arange(1, -(-int(cost[-1]) // budget), device=x.device)
    bounds = torch.cat([cost.new_zeros(1), torch.searchsorted(cost, cuts, right=True)])
    bounds = torch.cat([bounds, bounds.new_full((1,), x.shape[0])])
    before = torch.cat([cost.new_zeros(1), candidates.cumsum(0)]).index_select(0, bounds)
    plan = torch.stack([bounds, before], 1).tolist()
    out = []
    for (a0, e0), (a1, e1) in zip(plan, plan[1:], strict=False):
        if a1 == a0:
            continue
        rows = (lin[a0:a1, None] * k + torch.arange(k, device=x.device)).flatten()
        c = count.index_select(0, rows).view(-1, k)
        first = start.index_select(0, rows).view(-1, k)
        c[:, 0], first[:, 0] = after[a0:a1], position[a0:a1] + 1
        c, first = c.flatten(), first.flatten()
        first = first - (c.cumsum(0) - c)
        here = xs[:, a0:a1].repeat_interleave(k, 1).sub_(shift.index_select(1, rows))
        r = torch.repeat_interleave(c, output_size=e1 - e0)
        j = first.index_select(0, r).add_(torch.arange(e1 - e0, device=x.device))
        r2 = sum(
            (a.index_select(0, j) - b.index_select(0, r)).square_()
            for a, b in zip(xs, here, strict=True)
        )
        keep = (r2 < cutoff * cutoff).nonzero().squeeze(1)
        r, j = r.index_select(0, keep), j.index_select(0, keep)
        i = r.div(k, rounding_mode="floor").add_(a0)
        s = wrap.index_select(0, rows.index_select(0, r))
        s = s + image.index_select(0, i) - image.index_select(0, j)
        out.append((order.index_select(0, i), order.index_select(0, j), s))
    i, j, s = (torch.cat(t) for t in zip(*out, strict=True))
    return i, j, s


def valid(
    reference_positions: Tensor,
    reference_cell: Tensor | None,
    positions: Tensor,
    cell: Tensor | None,
    cutoff: float,
    skin: float,
) -> Tensor:
    """Bool tensor (no synchronisation): whether the list built within cutoff + skin at the
    reference still holds every edge within cutoff. Conservative.

    With cell = reference_cell F and r_j = r0_j F + w_j, u_j = w_j - mean(w):
    |d| >= sigma_min(F) |d0| - |u|_1 - |u|_2 (the two largest |u_j|), so the test is

        sigma (cutoff + skin) - |u|_1 - |u|_2 >= cutoff,   sigma <= sigma_min(F),

    with sigma = sqrt(max(0, 1 - |F^T F - I|_F)) (Weyl). Float64 rounding is not covered.
    """
    f64 = torch.float64
    x0, x = reference_positions.detach().to(f64), positions.detach().to(f64)
    if cell is None:
        w, s = x - x0, 1.0
    else:
        f = torch.linalg.solve_ex(reference_cell.detach().to(f64), cell.detach().to(f64)).result
        c = f.mT @ f - torch.eye(3, dtype=f64, device=f.device)
        w, s = x - x0 @ f, (1 - c.norm()).clamp(min=0).sqrt()
    moved = (w - w.mean(0)).norm(dim=1).topk(min(2, w.shape[0])).values.sum()
    return s * (cutoff + skin) - moved >= cutoff


def within(positions: Tensor, cell: Tensor | None, edges: Edges, cutoff: float) -> Edges:
    """Edges of a list with |r_j - r_i + s @ cell| < cutoff,
    float64, list order kept; one synchronisation."""
    keep = _inside(positions, cell, edges, edges[2].T.to(torch.float64).contiguous(), cutoff)
    keep = keep.nonzero().squeeze(1)
    return tuple(t.index_select(0, keep) for t in edges)


def _inside(positions: Tensor, cell: Tensor | None, edges: Edges, rows: Tensor, cutoff: float):
    """Mask [E] of edges within cutoff; shifts also as
    float64 rows [3, E] (nine in-place multiply-adds)."""
    i, j, _ = edges
    xs = positions.detach().to(torch.float64).T.contiguous()
    d = [a.index_select(0, j).sub_(a.index_select(0, i)) for a in xs]
    if cell is not None:
        h = cell.detach().to(xs.dtype)
        for a, b in itertools.product(range(3), range(3)):
            d[a].addcmul_(rows[b], h[b, a])
    return sum(a.square_() for a in d) < cutoff * cutoff


class _Reference(NamedTuple):
    """NeighbourCache state at its last rebuild: rebuild key (shape, device, periodic flags),
    positions, cell, half list within cutoff + skin with float64 shift rows [3, H], and the sorted
    full list with its permutation.
    """

    key: tuple
    positions: Tensor
    cell: Tensor | None
    half: Edges
    rows: Tensor
    edges: Edges
    order: Tensor


class NeighbourCache:
    """Edges within cutoff (as neighbour_list), from a list within cutoff + skin rebuilt only when
    valid fails or the atom count, device or periodic flags change. builds counts rebuilds.

    With some directions not periodic, cell is the padded cell (systems.padded), whose padded rows
    must leave at least cutoff + skin of vacuum; those rows are kept at their last-rebuild values.
    Without a periodic direction the cell is ignored.
    """

    def __init__(self, cutoff: float, skin: float, chunk_bytes: int = CHUNK_BYTES):
        self.cutoff, self.skin, self.chunk_bytes = cutoff, skin, chunk_bytes
        self.builds = 0
        self._reference: _Reference | None = None

    def __call__(
        self,
        positions: Tensor,
        cell: Tensor | None,
        periodic: tuple[bool, bool, bool] = (True, True, True),
    ) -> Edges:
        x = positions.detach()
        c = cell.detach() if cell is not None and any(periodic) else None
        key = (x.shape, x.device, c is not None and tuple(periodic))
        ref, seen = self._reference, c  # seen: the cell with the padded rows of the reference
        if ref is not None and ref.key == key and c is not None and not all(periodic):
            rows = zip(c, ref.cell, periodic, strict=True)
            seen = torch.stack([a if p else b for a, b, p in rows])
        if ref is not None and ref.key == key:
            test = valid(ref.positions, ref.cell, x, seen, self.cutoff, self.skin)
            keep = self._keep(ref, x, seen)  # the compaction waits for test too
            if bool(test):
                return tuple(t.index_select(0, keep) for t in ref.edges)
        half = _half(x, c, self.cutoff + self.skin, self.chunk_bytes)
        rows = half[2].T.to(torch.float64).contiguous()
        ref = _Reference(key, x.clone(), c if c is None else c.clone(), half, rows, *_sorted(half))
        self._reference = ref
        self.builds += 1
        return tuple(t.index_select(0, self._keep(ref, x, c)) for t in ref.edges)

    def _keep(self, ref: _Reference, x: Tensor, cell: Tensor | None) -> Tensor:
        """Indices into ref.edges of the edges within cutoff (one synchronisation)."""
        inside = _inside(x, cell, ref.half, ref.rows, self.cutoff)
        return torch.cat([inside, inside]).index_select(0, ref.order).nonzero().squeeze(1)
