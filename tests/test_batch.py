"""Tests of Dualectic.forward_batch and dualectic.longrange.batch against one structure at a
time. Angstrom and eV."""

import itertools

import pytest
import torch

from dualectic.decomposition.basis import RadialBasis
from dualectic.longrange import batch
from dualectic.model import ALPHA, ETA, Dualectic
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import batch_list, neighbour_list

F64 = torch.float64
L2 = RadialBasis(l_max=2)
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64) / ETA


def _ace() -> ACE:
    return ACE(2, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(0))


def _structures(seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Three cells and three clusters at density about eta^3 / 2."""
    g = torch.Generator().manual_seed(seed)
    skew = (torch.eye(3, dtype=F64) * 2.4 + 0.3 * torch.rand(3, 3, generator=g, dtype=F64)) / ETA
    cells = [(TRICLINIC, 10), (skew, 4), (skew * 1.01, 7)]
    out = [(torch.rand(n, 3, generator=g, dtype=F64) @ c, c) for c, n in cells]
    for n in (9, 9, 6):
        while True:
            x = torch.rand(n, 3, generator=g, dtype=F64) * 1.3 * n ** (1 / 3) / ETA
            if torch.pdist(x).min() > 0.7 / ETA:
                break
        out.append((x, None))
    return out


def _batch(structures):
    """Positions, segment and cells (zero for finite systems)."""
    positions = torch.cat([x for x, _ in structures])
    segment = torch.cat([torch.full((len(x),), b) for b, (x, _) in enumerate(structures)])
    zero = torch.zeros(3, 3, dtype=F64)
    return positions, segment, torch.stack([zero if c is None else c for _, c in structures])


def _labels(structures, seed: int = 1) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 2, (len(x),), generator=g) for x, _ in structures]


def _loss(e, f, s, cell) -> torch.Tensor:
    """Loss of energy, forces and (for a cell) stress."""
    out = (e - 1) ** 2 + f.square().sum()
    return out if cell is None else out + s.square().sum()


def _compare(model, structures, plan, rtol):
    """Largest relative differences, batch against one at a time."""
    species = _labels(structures)
    positions, segment, cells = _batch(structures)
    e, f, s = model.forward_batch(
        positions, segment, cells, torch.cat(species), create_graph=True, plan=plan
    )
    batched = sum(_loss(e[b], f[segment == b], s[b], c) for b, (_, c) in enumerate(structures))
    params = list(model.parameters())
    g_batch = torch.autograd.grad(batched, params)
    single, worst = 0, [0.0] * 4
    for b, ((x, c), z) in enumerate(zip(structures, species, strict=True)):
        e1, f1, s1 = model(x, c, z, create_graph=True)
        single = single + _loss(e1, f1, s1, c)
        worst[0] = max(worst[0], float(((e[b] - e1).abs() / e1.abs()).detach()))
        worst[1] = max(
            worst[1], float((f[segment == b] - f1).detach().abs().max() / f1.abs().max())
        )
        if c is None:
            assert s[b].isnan().all()
        else:
            worst[2] = max(worst[2], float((s[b] - s1).detach().abs().max() / s1.abs().max()))
    for a, b in zip(g_batch, torch.autograd.grad(single, params), strict=True):
        worst[3] = max(worst[3], float((a - b).abs().max() / b.abs().max()))
    assert max(worst) < rtol, worst
    return worst


def test_batch_equals_one_at_a_time():
    """On own meshes a mixed batch equals one at a time to rounding, loss gradient included."""
    model = Dualectic(L2, n_max=4, rank=None, ace=_ace())
    structures = _structures()
    positions, segment, cells = _batch(structures)
    plan = model.plan_batch(segment, cells, margin=0.0, ratio=None)
    own = [tuple(model.plan(c)[1]) for _, c in structures[:3]]
    cells_stacks = sorted(own.count(k) for k in set(own))
    assert sorted(len(s.structures) for s in plan.stacks) == sorted([1, 2, *cells_stacks])
    _compare(model, structures, plan, 1e-12)


def test_bucket_within_mesh_accuracy():
    """On bucket meshes the batch is within mesh accuracy."""
    model = Dualectic(L2, n_max=4, rank=16, ace=_ace())
    structures = _structures()
    positions, segment, cells = _batch(structures)
    plan = model.plan_batch(segment, cells)
    assert sum(s.shapes is not None for s in plan.stacks) == 1
    _compare(model, structures, plan, 1e-8)


def test_order_and_one_structure():
    """Reversing structures reverses outputs; a batch of one equals forward."""
    model = Dualectic(L2, n_max=4, rank=None)
    structures = _structures()
    g = torch.Generator().manual_seed(2)
    alpha = [ALPHA * (0.5 + torch.rand(len(x), generator=g, dtype=F64)) for x, _ in structures]
    positions, segment, cells = _batch(structures)
    e, f, s = model.forward_batch(positions, segment, cells, alpha=torch.cat(alpha))
    rev = structures[::-1]
    p2, s2, c2 = _batch(rev)
    e2, f2, st2 = model.forward_batch(p2, s2, c2, alpha=torch.cat(alpha[::-1]))
    assert torch.allclose(e2.flip(0), e, rtol=1e-13, atol=0)
    assert torch.allclose(
        torch.cat([f2[s2 == b] for b in range(5, -1, -1)]), f, rtol=0, atol=1e-13 * f.abs().max()
    )
    assert torch.allclose(st2.flip(0)[:3], s[:3], rtol=0, atol=1e-13 * s[:3].abs().max())
    for (x, c), a in itertools.islice(zip(structures, alpha, strict=True), 0, 6, 3):
        seg = torch.zeros(len(x), dtype=torch.long)
        cell = None if c is None else c[None]
        plan = model.plan_batch(seg, cell, margin=0.0, ratio=None)
        eb, fb, sb = model.forward_batch(x, seg, cell, alpha=a, plan=plan)
        e1, f1, s1 = model(x, c, alpha=a)
        assert abs(eb[0] / e1 - 1) < 1e-13
        assert (fb - f1).abs().max() < 1e-13 * f1.abs().max()
        if c is not None:
            assert (sb[0] - s1).abs().max() < 1e-13 * s1.abs().max()


def test_plan_range_and_buckets():
    """A plan holds for eta within 1 + margin; bucket meshes cover each cell; foreign plans are
    refused; too-coarse meshes give NaN energy, forces and stress for those cells only."""
    model = Dualectic(L2, n_max=4, rank=None, ace=_ace())
    structures = _structures()
    positions, segment, cells = _batch(structures)
    plan = model.plan_batch(segment, cells, margin=0.1)
    eta = float(model.eta)
    assert plan.valid(eta * 1.09) and not plan.valid(eta * 1.11) and not plan.valid(eta / 1.11)
    for s in plan.stacks:
        for b in s.structures.tolist() if s.shapes is not None else []:
            with torch.no_grad():
                model.eta.mul_(1.1)
                own = model.plan(cells[b])[1]
                model.eta.div_(1.1)
            assert all(
                k >= o
                for shape, mine in zip(s.shapes, own, strict=True)
                for k, o in zip(shape, mine, strict=True)
            )
    species = torch.cat(_labels(structures))
    e = model.energy_batch(positions, segment, cells, species, plan=plan)
    with torch.no_grad():
        model.eta.mul_(1.2)  # outside the range: replanned
    assert torch.equal(
        model.energy_batch(positions, segment, cells, species, plan=plan),
        model.energy_batch(positions, segment, cells, species),
    )
    with torch.no_grad():
        model.eta.div_(1.2)
    assert torch.allclose(model.energy_batch(positions, segment, cells, species), e, rtol=1e-8)
    grown = model.energy_batch(positions * 1.5, segment, cells * 1.5, species, plan=plan)
    assert grown[:3].isnan().all() and grown[3:].isfinite().all()  # meshes too coarse: NaN
    _, f, s = model.forward_batch(positions * 1.5, segment, cells * 1.5, species, plan=plan)
    first = int((segment < 3).sum())  # the atoms of the three cells: NaN forces and stress
    assert f[:first].isnan().all() and f[first:].isfinite().all() and s[:3].isnan().all()
    with pytest.raises(ValueError):
        model.energy_batch(positions[:-1], segment[:-1], cells, species[:-1], plan=plan)
    edges = batch_list(positions, segment, cells, 4.0)
    x, c = structures[1]
    i, j, s = neighbour_list(x, c, 4.0)
    first = int((segment < 1).sum())
    mine = (edges[0] >= first) & (edges[0] < first + len(x))
    assert torch.equal(edges[0][mine] - first, i) and torch.equal(edges[1][mine] - first, j)
    assert torch.equal(edges[2][mine], s)


def test_ladder():
    """Bucket length is the least power of the ratio at or above the length."""
    for length in (0.3, 1.0, 1.25, 2.0, 7.7):
        v = batch._ladder(length, 1.25)
        assert length <= v < 1.25 * length * (1 + 1e-12)


def test_segment_of_another_batch_and_empty_structures():
    """A foreign segment gives NaN; an empty structure has zero energy."""
    model = Dualectic(L2, n_max=4, rank=16, ace=_ace())
    structures = _structures()[1:4]  # two cells of 4 and 7 atoms, a cluster of 9
    positions, segment, cells = _batch(structures)
    species = torch.cat(_labels(structures))
    plan = model.plan_batch(segment, cells)
    e = model.energy_batch(positions, segment, cells, species, plan=plan)
    moved = segment.clone()
    moved[[0, 4]] = moved[[4, 0]]  # swap an atom between the two cells
    mixed = model.energy_batch(positions, moved, cells, species, plan=plan)
    assert mixed[:2].isnan().all() and torch.equal(mixed[2], e[2])
    zero = torch.zeros(3, 3, dtype=F64)
    for empty in (zero, cells[0] * 1.001, cells[0] * 3):
        padded = torch.cat([cells[:1], empty[None], cells[1:]])
        out, f, s = model.forward_batch(
            positions, segment + (segment > 0), padded, species, plan=None
        )
        assert out[1] == 0 and (s[1].isnan().all() if empty is zero else (s[1] == 0).all())
        assert torch.allclose(out[[0, 2, 3]], e, rtol=1e-8, atol=0)
