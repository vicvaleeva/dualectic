"""Tests of dualectic.shortrange.neighbours: edges against ASE and all images, order, reuse and
cache, and ACE forces and stress with these lists."""

import inspect
import itertools

import numpy as np
import pytest
import torch
from ase.neighborlist import primitive_neighbor_list

from dualectic.shortrange import neighbours as nl
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import NeighbourCache, neighbour_list, valid, within
from dualectic.systems import padded

F64 = torch.float64
SHEAR = torch.tensor([[1.0, 0.0, 0.0], [0.3, 1.1, 0.0], [-0.2, 0.25, 0.9]], dtype=F64)
UNIMODULAR = torch.tensor([[1.0, 0.0, 0.0], [3.0, 1.0, 0.0], [-2.0, 1.0, 1.0]], dtype=F64)


def _set(edges) -> set:
    i, j, s = edges
    assert len(i) == len(j) == len(s)
    out = set(zip(i.tolist(), j.tolist(), map(tuple, s.tolist()), strict=True))
    assert len(out) == len(i), "duplicate edges"
    return out


def _ase(x: torch.Tensor, cell: torch.Tensor | None, cutoff: float) -> set:
    """ASE's edges; a cluster binned in its bounding box plus the cutoff."""
    p = x.double().numpy()
    if cell is None:
        p = p - p.min(0)
        box, pbc = np.diag(p.max(0) + cutoff), [False] * 3
    else:
        box, pbc = cell.double().numpy(), [True] * 3
    i, j, s = primitive_neighbor_list("ijS", pbc, box, p, cutoff)
    return set(zip(i.tolist(), j.tolist(), map(tuple, s.tolist()), strict=True))


def _all_images(x: torch.Tensor, cell: torch.Tensor, cutoff: float) -> set:
    """Brute-force pairs over all shifts |s_a| <= cutoff / h_a + 1 + spread."""
    frac = x @ torch.linalg.inv(cell)
    spread = (frac.max(0).values - frac.min(0).values).ceil()
    heights = 1 / torch.linalg.inv(cell).norm(dim=0)
    reach = ((cutoff / heights).ceil() + spread).long().tolist()
    shifts = torch.cartesian_prod(*(torch.arange(-r, r + 1) for r in reach)).view(-1, 3)
    d = x[None, :, None] - x[:, None, None] + (shifts.to(F64) @ cell)[None, None]
    r = d.norm(dim=-1)
    a, b, s = ((r > 0) & (r < cutoff)).nonzero().unbind(1)
    return set(zip(a.tolist(), b.tolist(), map(tuple, shifts[s].tolist()), strict=True))


def _points(seed: int, n: int, cell: torch.Tensor, low: float = 0.0, high: float = 1.0):
    g = torch.Generator().manual_seed(seed)
    return (low + (high - low) * torch.rand(n, 3, generator=g, dtype=F64)) @ cell


CELLS = {
    # name: (cell, atoms, cutoff)
    "cubic large": (20.0 * torch.eye(3, dtype=F64), 700, 4.0),
    "cubic small": (9.0 * torch.eye(3, dtype=F64), 60, 5.0),
    "triclinic": (16.0 * SHEAR, 400, 6.0),
    "skewed": (torch.tensor([[12.0, 0, 0], [11.0, 3.0, 0], [-9.0, 7.0, 5.0]], dtype=F64), 90, 4.5),
    "unreduced": (UNIMODULAR @ (14.0 * SHEAR), 150, 5.5),
    "one atom": (torch.tensor([[2.6, 0, 0], [0.7, 2.4, 0], [-0.4, 0.5, 2.8]], dtype=F64), 1, 8.0),
    "two atoms": (torch.tensor([[3.1, 0, 0], [1.2, 3.3, 0], [0.4, -0.6, 2.9]], dtype=F64), 2, 7.0),
    "narrow 1": (torch.diag(torch.tensor([2.5, 12.0, 13.0], dtype=F64)), 40, 5.0),
    "narrow 2": (torch.diag(torch.tensor([2.5, 3.0, 13.0], dtype=F64)), 12, 5.0),
    "narrow 3": (torch.diag(torch.tensor([2.5, 3.0, 3.5], dtype=F64)), 3, 6.0),
    "dilute": (40.0 * SHEAR, 5, 3.0),
    "dense": (9.0 * torch.eye(3, dtype=F64), 350, 3.5),
}


SLOW_CELLS = ("cubic large", "triclinic")


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.slow) if n in SLOW_CELLS else n for n in CELLS]
)
def test_cells_against_ase(name):
    """ASE's edge set for every cell; float32 gives that of the float64 values."""
    cell, n, cutoff = CELLS[name]
    for seed, (low, high) in enumerate([(0.0, 1.0), (-2.0, 3.0)]):
        x = _points(seed, n, cell, low, high)
        found = _set(neighbour_list(x, cell, cutoff))
        assert found == _ase(x, cell, cutoff)
        if n <= 12 or (n <= 60 and seed == 0):
            assert found == _all_images(x, cell, cutoff)
    x32 = _points(7, n, cell).float()
    c32 = cell.float()
    assert _set(neighbour_list(x32, c32, cutoff)) == _ase(x32.double(), c32.double(), cutoff)


def test_random_cells_and_cutoffs():
    """Random cells, cutoffs and chunks against ASE."""
    rng = np.random.default_rng(1)
    for trial in range(10):
        a = rng.uniform(2, 20)
        cell = torch.from_numpy(
            np.diag(rng.uniform(0.6, 1.4, 3)) * a + rng.normal(0, 0.2 * a, (3, 3))
        )
        if abs(float(torch.linalg.det(cell))) < 0.2 * a**3:
            continue
        x = _points(trial, int(rng.integers(1, 61)), cell, -0.5, 1.5)
        cutoff = float(rng.uniform(3, 8))
        chunk = int(rng.integers(nl._BYTES, 200 * nl._BYTES))
        expected = _ase(x, cell, cutoff)
        assert _set(neighbour_list(x, cell, cutoff, chunk)) == expected
        sheared = torch.tensor([[1.0, 0, 0], [-1, 1, 0], [2, 1, 1]], dtype=F64) @ cell
        found = _set(neighbour_list(x, sheared, cutoff, chunk))
        assert found == _ase(x, sheared, cutoff)
        assert len(found) == len(expected)


def test_faces_and_lattice_points():
    """Atoms on faces, corners and a grid."""
    cell = 7.0 * SHEAR
    frac = torch.tensor(list(itertools.product((-1.0, 0.0, 0.5, 1.0), repeat=3)), dtype=F64)
    x = frac[torch.randperm(len(frac), generator=torch.Generator().manual_seed(0))[:20]] @ cell
    for cutoff in (3.3, 4.7, 7.9):
        assert _set(neighbour_list(x, cell, cutoff)) == _ase(x, cell, cutoff)


def test_clusters():
    """Finite systems against all pairs; zero shifts."""
    g = torch.Generator().manual_seed(3)
    wide = -20 + 40 * torch.rand(300, 3, generator=g, dtype=F64)
    flat = torch.cat(
        [-3 + 12 * torch.rand(60, 2, generator=g, dtype=F64), torch.full((60, 1), 2.0)], 1
    )
    line = torch.zeros(9, 3, dtype=F64)
    line[:, 2] = torch.arange(9) * 1.7
    two = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]], dtype=F64)
    one = torch.ones(1, 3, dtype=F64)
    for x, cutoff in ((wide, 6.0), (flat, 3.0), (line, 5.2), (two, 3.5), (one, 4.0), (two, 2.5)):
        found = _set(neighbour_list(x, None, cutoff, chunk_bytes=50 * nl._BYTES))
        r = (x[:, None] - x[None]).norm(dim=-1)
        pairs = ((r > 0) & (r < cutoff)).nonzero().tolist()
        assert found == {(a, b, (0, 0, 0)) for a, b in pairs} == _ase(x, None, cutoff)


def test_half_list():
    """The half list holds one of each edge pair."""
    for cell, n in ((torch.diag(torch.tensor([2.5, 3.0, 13.0], dtype=F64)), 12), (None, 40)):
        x = _points(6, n, torch.eye(3, dtype=F64) * 9 if cell is None else cell)
        half = _set(nl._half(x, cell, 5.0, 77 * nl._BYTES))
        reverse = {(j, i, tuple(-a for a in s)) for i, j, s in half}
        assert not half & reverse and half | reverse == _ase(x, cell, 5.0)


def test_coincident_atoms_and_the_cutoff_itself():
    """Coincident atoms are a pair; distance = cutoff is not an edge."""
    cell = 6.0 * torch.eye(3, dtype=F64)
    x = 2.0 * torch.tensor(list(itertools.product(range(3), repeat=3)), dtype=F64)
    assert len(neighbour_list(x, cell, 2.0)[0]) == 0
    assert len(neighbour_list(x, cell, 2.0 + 1e-12)[0]) == 27 * 6
    twins = torch.cat([x[:3], x[:3]])
    for c in (cell, None):
        assert _set(neighbour_list(twins, c, 2.0)) == _ase(twins, c, 2.0)
        assert (0, 3, (0, 0, 0)) in _set(neighbour_list(twins, c, 2.0))


@pytest.mark.parametrize("chunk", [1, 333])
def test_uneven_chunks(chunk):
    """Chunk sizes do not change the edges."""
    cell = 11.0 * SHEAR
    x = _points(5, 120, cell, -0.3, 1.3)
    assert _set(neighbour_list(x, cell, 4.2, chunk * nl._BYTES)) == _ase(x, cell, 4.2)


def test_outputs_device_dtype_and_no_graph():
    """int64 outputs on the input device, no graph, no host transfer."""
    cell = (9.0 * SHEAR).requires_grad_()
    x = _points(2, 30, cell.detach()).float().requires_grad_()
    for c in (cell.float(), None):
        for t in neighbour_list(x, c, 4.0):
            assert t.dtype == torch.int64 and t.device == x.device
            assert t.grad_fn is None and not t.requires_grad
    source = inspect.getsource(nl)
    for token in (".cpu(", ".item(", ".numpy(", "import numpy"):
        assert token not in source


def _strained(seed: int, x: torch.Tensor, cell: torch.Tensor, move: float, strain: float):
    """Displaced, strained and rotated positions and cell."""
    g = torch.Generator().manual_seed(seed)
    eps = strain * (2 * torch.rand(3, 3, generator=g, dtype=F64) - 1)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=F64))
    deform = (torch.eye(3, dtype=F64) + (eps + eps.T) / 2) @ q
    dx = move * (2 * torch.rand(x.shape, generator=g, dtype=F64) - 1)
    return (x + dx) @ deform, cell @ deform


def test_reuse_against_brute_force():
    """When valid holds, the pruned reference list equals ASE's."""
    cutoff, skin = 4.0, 1.0
    cell = 10.0 * SHEAR
    x0 = _points(11, 80, cell, -0.2, 1.2)
    outcomes = {"valid": 0, "missed": 0}
    for c0 in (cell, None):
        ref = neighbour_list(x0, c0, cutoff + skin)
        for trial in range(24):
            move, strain = 0.6 * (trial % 6) / 5, (0.0, 0.02, 0.1, 0.25)[trial % 4]
            if c0 is None:
                g = torch.Generator().manual_seed(trial)
                x, c = x0 + move * (2 * torch.rand(x0.shape, generator=g, dtype=F64) - 1), None
            else:
                x, c = _strained(trial, x0, cell, move, strain)
            expected = _ase(x, c, cutoff)
            kept = _set(within(x, c, ref, cutoff))
            if bool(valid(x0, c0, x, c, cutoff, skin)):
                outcomes["valid"] += 1
                assert kept == expected
            elif kept != expected:
                outcomes["missed"] += 1
    assert outcomes["valid"] >= 12 and outcomes["missed"] >= 3


def test_reuse_must_rebuild():
    """Cases that must and must not rebuild."""
    cutoff, skin = 4.0, 1.0
    x0 = torch.tensor([[0.0, 0.0, 0.0], [5.2, 0.0, 0.0]], dtype=F64)
    ref = neighbour_list(x0, None, cutoff + skin)
    assert len(ref[0]) == 0
    x = x0 + torch.tensor([[0.65, 0, 0], [-0.65, 0, 0]], dtype=F64)
    assert not bool(valid(x0, None, x, None, cutoff, skin))
    assert len(within(x, None, ref, cutoff)[0]) == 0 and len(_ase(x, None, cutoff)) == 2
    x = x0 + torch.tensor([[0.49, 0, 0], [-0.49, 0, 0]], dtype=F64)
    assert bool(valid(x0, None, x, None, cutoff, skin))
    cell = torch.diag(torch.tensor([5.3, 20.0, 20.0], dtype=F64))
    one = torch.zeros(1, 3, dtype=F64)
    ref = neighbour_list(one, cell, cutoff + skin)
    assert len(ref[0]) == 0
    squeezed = cell * torch.tensor([0.74, 1.0, 1.0], dtype=F64)[:, None]
    assert not bool(valid(one, cell, one, squeezed, cutoff, skin))
    assert len(_ase(one, squeezed, cutoff)) == 2
    assert bool(valid(one, cell, one, cell * 0.99, cutoff, skin))
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(2), dtype=F64))
    x = _points(3, 20, cell)
    assert bool(valid(x, cell, x @ q, cell @ q, cutoff, 1e-9))


def test_cache_over_a_trajectory():
    """Along a random walk the cache matches fresh lists with few rebuilds."""
    cutoff, skin = 4.5, 0.8
    cell0 = 12.0 * SHEAR
    x = _points(4, 150, cell0)
    cache = NeighbourCache(cutoff, skin, chunk_bytes=999 * nl._BYTES)
    g = torch.Generator().manual_seed(9)
    cell = cell0
    for step in range(30):
        x = x + 0.04 * torch.randn(x.shape, generator=g, dtype=F64)
        cell = cell0 * (1 + 0.002 * step)
        assert _set(cache(x, cell)) == _set(neighbour_list(x, cell, cutoff))
    assert 1 < cache.builds < 10
    builds = cache.builds
    cache(x[:-1], cell)
    assert cache.builds == builds + 1


def _ace_energy(ace: ACE, x, species, cell, edges):
    """ACE energy, forces and strain derivative with fixed edges."""
    xg = x.detach().requires_grad_()
    strain = torch.zeros(3, 3, dtype=F64, requires_grad=True)
    deform = torch.eye(3, dtype=F64) + (strain + strain.T) / 2
    site, log_alpha = ace(xg @ deform.T, species, None if cell is None else cell @ deform.T, edges)
    e = site.sum() + log_alpha.sum()
    gx, gs = torch.autograd.grad(e, (xg, strain))
    return e.detach(), -gx, gs


def test_ace_forces_and_stress_with_these_lists():
    """ACE results agree for all three edge sources."""
    ace = ACE(3, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(0))
    cell = 6.0 * SHEAR
    x = _points(8, 30, cell, -0.5, 1.5)
    species = torch.randint(0, 3, (30,), generator=torch.Generator().manual_seed(1))
    for c in (cell, None):
        i, j, s = (torch.tensor(a) for a in zip(*sorted(_ase(x, c, ace.cutoff)), strict=True))
        reference = _ace_energy(ace, x, species, c, (i, j, s))
        cache = NeighbourCache(ace.cutoff, 1.0)
        cache(x + 0.1, c)
        for edges in (neighbour_list(x, c, ace.cutoff), cache(x, c)):
            got = _ace_energy(ace, x, species, c, edges)
            for a, b in zip(got, reference, strict=True):
                assert torch.allclose(a, b, rtol=1e-12, atol=1e-12 * float(b.abs().max()))
        assert cache.builds == 1


def _sorted_by_i(edges) -> bool:
    return bool((edges[0][1:] >= edges[0][:-1]).all())


def test_sorted_by_i():
    """Edges sorted by i; within keeps the order."""
    cell = 11.0 * SHEAR
    x = _points(12, 150, cell, -0.3, 1.3)
    for c in (cell, None):
        edges = neighbour_list(x, c, 4.0, 333 * nl._BYTES)
        assert _sorted_by_i(edges)
        wide = neighbour_list(x, c, 5.0)
        kept = within(x, c, wide, 4.0)
        assert _sorted_by_i(kept) and _set(kept) == _set(edges)
        cache = NeighbourCache(4.0, 1.0)
        cache(x, c)
        assert _sorted_by_i(cache(x + 0.05, c)) and cache.builds == 1


def test_translation_is_not_motion():
    """A common translation passes valid; one atom's does not."""
    cell = 10.0 * SHEAR
    x0 = _points(13, 60, cell, -0.2, 1.2)
    shift = torch.tensor([3.0, -2.0, 1.5], dtype=F64)
    for c in (cell, None):
        assert bool(valid(x0, c, x0 + shift, c, 4.0, 1.0))
        one = x0.clone()
        one[7] += shift
        assert not bool(valid(x0, c, one, c, 4.0, 1.0))
        cache = NeighbourCache(4.0, 1.0)
        cache(x0, c)
        assert _set(cache(x0 + shift, c)) == _set(neighbour_list(x0, c, 4.0))
        assert cache.builds == 1


def test_padded_rows_are_held():
    """Padded rows: no shifts along them, no rebuilds on their change, reuse across dtypes."""
    g = torch.Generator().manual_seed(14)
    for flags in ((True, True, False), (True, False, False)):
        cell = torch.diag(torch.tensor([9.0, 8.0, 7.0], dtype=F64))
        x = torch.rand(70, 3, generator=g, dtype=F64) @ cell
        open_rows = [a for a in range(3) if not flags[a]]
        box = padded(x, cell, flags, 20.0)
        edges = neighbour_list(x, box, 4.0)
        assert not edges[2][:, open_rows].any()
        held, strained = NeighbourCache(4.0, 1.0), NeighbourCache(4.0, 1.0)
        for cache, given in ((held, flags), (strained, (True,) * 3)):
            cache(x, box, given)
            wider = box.clone()
            wider[open_rows] *= 1.5
            assert _set(cache(x, wider, given)) == _set(edges)
        assert held.builds == 1 and strained.builds == 2
        cache = NeighbourCache(4.0, 1.0)
        for _ in range(25):
            x = x + 0.05 * torch.randn(x.shape, generator=g, dtype=F64)
            box = padded(x, cell, flags, 20.0)
            assert _set(cache(x, box, flags)) == _set(neighbour_list(x, box, 4.0))
        assert cache.builds <= 6
        builds, low = cache.builds, padded(x.float(), cell.float(), flags, 20.0)
        assert _set(cache(x.float(), low, flags)) == _set(neighbour_list(x.float(), low, 4.0))
        assert cache.builds == builds
    finite = NeighbourCache(4.0, 1.0)
    assert _set(finite(x, box, (False,) * 3)) == _set(neighbour_list(x, None, 4.0))


def test_cache_keys():
    """Flags, cell presence and atom count rebuild; dtype does not."""
    cell = 9.0 * torch.eye(3, dtype=F64)
    x = _points(15, 50, cell)
    cache = NeighbourCache(4.0, 1.0)
    cache(x, cell)
    assert _set(cache(x.float(), cell.float())) == _set(neighbour_list(x.float(), cell, 4.0))
    assert cache.builds == 1
    for args, builds in (
        ((x, padded(x, cell, (True, True, False), 20.0), (True, True, False)), 2),
        ((x, cell), 3),
        ((x, None), 4),
        ((x[:-1], None), 5),
        ((x[:-1], None), 5),
    ):
        cache(*args)
        assert cache.builds == builds
