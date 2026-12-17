"""A mini-batch in one model call (Dualectic.forward_batch): the loss terms, their gradient, the
errors and the readout rows of core, and the buckets that keep a batch on one stack of meshes.

A batch concatenates the atoms of its frames and their neighbour lists shifted by the offsets.
Values equal those of core to rounding, or to the mesh accuracy where a bucket's meshes are finer.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from dualectic.model import Dualectic
from dualectic.shortrange.neighbours import Edges
from dualectic.train import core

BLOCK = 64  # most readout coefficients per backward pass of readout_rows (halved on OOM)


class Batch(NamedTuple):
    """Frames concatenated: positions [N, 3], species [N], segment [N], cells [B, 3, 3] or None,
    energies [B], forces [N, 3], stresses [B, 3, 3], has_stress [B], atom counts [B], weights
    [B], offsets [B + 1], edges or None. Finite frames have a zero cell."""

    positions: Tensor
    species: Tensor
    segment: Tensor
    cells: Tensor | None
    energy: Tensor
    forces: Tensor
    stress: Tensor
    has_stress: Tensor
    counts: Tensor
    weight: Tensor
    offsets: list[int]
    edges: Edges | None


def collate(frames: Sequence[core.Frame], edges: Sequence[Edges | None]) -> Batch:
    """The frames as one Batch, on their device and in their dtype; edges per frame or None."""
    x = frames[0].positions
    counts = [len(f.species) for f in frames]
    offsets = [0, *np.cumsum(counts).tolist()]
    zero = x.new_zeros(3, 3)
    cells = None
    if any(f.cell is not None for f in frames):
        cells = torch.stack([zero if f.cell is None else f.cell for f in frames])
    joined = None
    if edges[0] is not None:
        parts = [(i + o, j + o, s) for (i, j, s), o in zip(edges, offsets, strict=False)]
        joined = tuple(torch.cat(t) for t in zip(*parts, strict=True))
    seg = torch.repeat_interleave(torch.arange(len(frames)), torch.tensor(counts))
    return Batch(
        torch.cat([f.positions for f in frames]),
        torch.cat([f.species for f in frames]),
        seg.to(x.device),
        cells,
        torch.stack([f.energy for f in frames]),
        torch.cat([f.forces for f in frames]),
        torch.stack([zero if f.stress is None else f.stress for f in frames]),
        torch.tensor([f.stress is not None for f in frames], device=x.device),
        torch.tensor(counts, device=x.device),
        torch.tensor([f.weight for f in frames], dtype=x.dtype, device=x.device),
        offsets,
        joined,
    )


def _per_frame(b: Batch, values: Tensor) -> Tensor:
    """Sums of values [N] over the atoms of each frame [B]."""
    return values.new_zeros(len(b.counts)).index_add(0, b.segment, values)


def terms(
    model: Dualectic,
    b: Batch,
    e0: Tensor,
    weights: tuple[float, float, float],
    create_graph: bool = True,
) -> Tensor:
    """The frame terms c_b [...] of the loss of core [B], one forward_batch call;
    differentiable in the parameters with create_graph."""
    w_e, w_f, w_s = weights
    e, forces, stress = model.forward_batch(
        b.positions, b.segment, b.cells, b.species, create_graph=create_graph, edges=b.edges
    )
    n = b.counts.to(e)
    de = (e + _per_frame(b, e0[b.species]) - b.energy) / n
    sf = _per_frame(b, (forces - b.forces).pow(2).sum(1))
    has = b.has_stress[:, None, None]
    ss = (torch.where(has, stress, b.stress) - b.stress).pow(2).sum((1, 2))
    return b.weight * (w_e * de**2 + w_f * sf / (3 * n) + w_s * ss / 9)


def accumulate(
    model: Dualectic,
    frames: Sequence[core.Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence[Edges | None],
) -> Tensor:
    """core.accumulate by one model call: the sum of the frame terms, its gradient added to the
    .grad of the parameters (one backward pass). Returns the terms [B], detached."""
    values = terms(model, collate(frames, edges), e0, weights)
    values.sum().backward()
    return values.detach()


def errors(
    model: Dualectic, frames: Sequence[core.Frame], e0: Tensor, edges: Sequence[Edges | None]
) -> list[tuple[float, float, int, float]]:
    """core.frame_errors of every frame, by one model call."""
    b = collate(frames, edges)
    e, forces, stress = model.forward_batch(
        b.positions, b.segment, b.cells, b.species, edges=b.edges
    )
    de = (e + _per_frame(b, e0[b.species]) - b.energy) / b.counts.to(e)
    sf = _per_frame(b, (forces - b.forces).pow(2).sum(1))
    ss = (stress - b.stress).pow(2).sum((1, 2)).where(b.has_stress, torch.nan)
    rows = torch.stack([de, sf, ss], 1).tolist()
    return [(d, f, 3 * n, s) for (d, f, s), n in zip(rows, b.counts.tolist(), strict=True)]


def _jacobian(total: Tensor, inputs: tuple[Tensor, ...], eye: Tensor) -> list[Tensor]:
    """Gradients of total along the rows of eye, BLOCK rows per backward pass; the block halves
    for the rest of the call on torch.OutOfMemoryError (re-raised at one row)."""
    parts, i, block = [], 0, BLOCK
    while i < len(eye):
        failed = False
        try:
            parts.append(
                torch.autograd.grad(
                    total, inputs, eye[i : i + block], is_grads_batched=True, retain_graph=True
                )
            )
        except torch.OutOfMemoryError:
            if block == 1:
                raise
            failed = True
        if failed:  # outside the except clause, so its traceback holds no tensors of the attempt
            block = max(block // 2, 1)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            i += block
    return [torch.cat(p) for p in zip(*parts, strict=True)]


def readout_rows(
    model: Dualectic, b: Batch, e0: Tensor, derivatives: bool
) -> list[list[tuple[Tensor, Tensor]]]:
    """core._readout_rows of every frame of b, by one model call and batched backward passes
    over at most BLOCK readout coefficients at a time; the readout at zero (caller sets it)."""
    ace = model.ace
    shape, size = ace.readout.shape[:2], len(b.counts)
    n = b.counts.to(b.energy)
    target = b.energy - _per_frame(b, e0[b.species])
    key = b.segment * shape[0] + b.species

    def features(x: Tensor, cells: Tensor | None) -> Tensor:
        edge_cells = None
        if cells is not None:
            edge_cells = cells.index_select(0, b.segment.index_select(0, b.edges[0]))
        f = ace.features(ace.atomic_base(x, b.species, edge_cells, b.edges))
        g = f.new_zeros(size * shape[0], shape[1]).index_add(0, key, f)
        return g.view(size, -1)

    if not derivatives:
        with torch.no_grad():
            e_rest = model.energy_batch(b.positions, b.segment, b.cells, b.species, edges=b.edges)
            g = features(b.positions, b.cells)
        r = ((target - e_rest) / n)[:, None]
        return [[(g[k : k + 1] / n[k], r[k])] for k in range(size)]
    e_rest, f_rest, s_rest = model.forward_batch(
        b.positions, b.segment, b.cells, b.species, edges=b.edges
    )
    x = b.positions.detach().requires_grad_()
    strain = x.new_zeros(size, 3, 3, requires_grad=True)
    deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
    y = (x[:, None] @ deform.index_select(0, b.segment).mT)[:, 0]
    g = features(y, None if b.cells is None else b.cells @ deform.mT)
    eye = torch.eye(g.shape[1], dtype=g.dtype, device=g.device)
    jac, jac_strain = _jacobian(g.sum(0), (x, strain), eye)
    g, out = g.detach(), []
    for k in range(size):
        a, z = b.offsets[k], b.offsets[k + 1]
        rows = [
            (g[k : k + 1] / n[k], ((target - e_rest)[k] / n[k])[None]),
            (-jac[:, a:z].flatten(1).T, (b.forces[a:z] - f_rest[a:z]).flatten()),
        ]
        if b.has_stress[k]:
            volume = torch.linalg.det(b.cells[k]).abs()
            rows.append(
                (jac_strain[:, k].flatten(1).T / volume, (b.stress[k] - s_rest[k]).flatten())
            )
        out.append(rows)
    return out


def solve_readout(
    model: Dualectic,
    frames: Sequence[core.Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence[Edges | None],
    force_frames: int,
    chunks: Sequence[Sequence[int]],
    labels: Sequence[int] | None = None,
    ridge: float = 0.0,
) -> None:
    """core.solve_readout with the rows of each chunk from one model call, folded on the
    device of the model; FloatingPointError naming the frame if one of its rows is not finite."""
    ace = model.ace
    with torch.no_grad():
        ace.readout[..., 0] = 0
    folded = core.Folded(ace.readout.shape[0] * ace.readout.shape[1], ace.readout.device)
    k = min(force_frames, len(frames))
    for chunk in chunks:
        b = collate([frames[i] for i in chunk], [edges[i] for i in chunk])
        for i, rows in zip(chunk, readout_rows(model, b, e0, chunk[0] < k), strict=True):
            f = frames[i]
            for j, ((a, y), s) in enumerate(zip(rows, core._scales(weights, f), strict=False)):
                c = s * math.sqrt(f.weight * (1.0 if j == 0 else len(frames) / k))
                if not (torch.isfinite(a).all() and torch.isfinite(y).all()):
                    name = i if labels is None else labels[i]
                    raise FloatingPointError(
                        f"readout solve: non-finite rows of frame {name}"
                        f" ({f.group or 'no group'}, {len(f.species)} atoms)"
                    )
                folded.add(c * a, c * y)
    with torch.no_grad():
        ace.readout[..., 0] = folded.solution(ridge).view(ace.readout.shape[:2]).to(ace.readout)


def limited(
    chunks: Sequence[Sequence[int]], frames: Sequence[core.Frame], atoms: int
) -> list[list[int]]:
    """The chunks cut, in order, so that none holds more than atoms atoms (one frame alone may)."""
    out: list[list[int]] = []
    for chunk in chunks:
        part: list[int] = []
        for i in chunk:
            if part and sum(len(frames[j].species) for j in part + [i]) > atoms:
                out.append(part)
                part = []
            part.append(i)
        out.append(part)
    return out


def buckets(model: Dualectic, frames: Sequence[core.Frame]) -> list[int]:
    """The bucket of every frame: the stack of a plan of all frames (Dualectic.plan_batch at the
    present eta), finite frames by atom count; one bucket without the long-range part."""
    if not model.long_range:
        return [0] * len(frames)
    counts = torch.tensor([len(f.species) for f in frames])
    segment = torch.repeat_interleave(torch.arange(len(frames)), counts)
    cells = None
    if any(f.cell is not None for f in frames):
        zero = torch.zeros(3, 3, dtype=torch.float64)
        cells = torch.stack([zero if f.cell is None else f.cell.cpu().double() for f in frames])
    plan = model.plan_batch(segment, cells)
    out = [0] * len(frames)
    for k, stack in enumerate(plan.stacks):
        for b in stack.structures.tolist():
            out[b] = k
    return out


def draw(
    indices: Sequence[int], bucket: Sequence[int], size: int, seed: int, epoch: int
) -> list[list[int]]:
    """Mini-batches of at most size frames, each within one bucket, in an order drawn from
    (seed, epoch): the frames of every bucket permuted and cut, then the batches permuted."""
    rng = np.random.default_rng([seed, epoch])
    groups: dict[int, list[int]] = {}
    for i in indices:
        groups.setdefault(bucket[i], []).append(int(i))
    out = []
    for key in sorted(groups):
        members = rng.permutation(groups[key]).tolist()
        out += [members[a : a + size] for a in range(0, len(members), size)]
    return [out[k] for k in rng.permutation(len(out))]


def chunks(indices: Sequence[int], bucket: Sequence[int], size: int) -> list[list[int]]:
    """indices cut into chunks of at most size, each within one bucket, in bucket order then the
    order of indices."""
    groups: dict[int, list[int]] = {}
    for i in indices:
        groups.setdefault(bucket[i], []).append(int(i))
    return [g[a : a + size] for _, g in sorted(groups.items()) for a in range(0, len(g), size)]
