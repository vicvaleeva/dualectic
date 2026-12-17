"""Tests of dualectic.systems (the padded cell) and of the test systems: counts, distances, flags
and the bits of seed 7."""

import hashlib

import numpy as np
import pytest
import torch

from dualectic.systems import open_extents, padded
from tests.systems import random_packing, reference_systems

F64 = torch.float64
# name: (N, cell edges or None, periodic flags)
EXPECTED = {
    "bulk4": (64, [4, 4, 4], (True, True, True)),
    "bulk5": (125, [5, 5, 5], (True, True, True)),
    "bulk6": (216, [6, 6, 6], (True, True, True)),
    "slab5x3": (75, [5, 5, 3], (True, True, False)),
    "slab6x2": (72, [6, 6, 2], (True, True, False)),
    "slab6x4": (144, [6, 6, 4], (True, True, False)),
    "cluster64": (64, None, (False, False, False)),
    "cluster216": (216, None, (False, False, False)),
    "dilute64": (64, [8, 8, 8], (True, True, True)),
    "dilute27": (27, [6, 6, 6], (True, True, True)),
    "force32": (32, [32 ** (1 / 3)] * 3, (True, True, True)),
}
# Last atom of some systems of seed 7, as float.hex; force32 is drawn last, so it checks the
# whole sequence of draws.
LAST_ATOM = {
    "bulk4": ("0x1.3f0178e8ca080p+1", "0x1.f1bf809c54e3ep+1", "0x1.ffac5eac42b7fp+1"),
    "slab6x4": ("0x1.230e26efcf8ccp+2", "0x1.74cf1ff5b532bp+2", "0x1.64002633f249cp+1"),
    "cluster216": ("0x1.fda9caa62930ep-1", "0x1.8f229566b6cb8p-1", "0x1.5e1bfa9ce191ep-1"),
    "dilute27": ("0x1.f882b4ee6b5edp+1", "0x1.f7a3956ffadcdp+1", "0x1.1720bb77edc65p+2"),
    "force32": ("0x1.e52ae553b15b3p-1", "0x1.63e130bd9f377p-1", "0x1.b3c7fc2c99a49p-4"),
}
# SHA-256 (first 32 hex digits) of all positions of seed 7, little-endian float64, row-major.
DIGEST = {
    "bulk4": "3caf170540240ea9d000e7022559d881",
    "bulk5": "22a41b4b80a9a248e8e477e61b43be07",
    "bulk6": "b398b0a64c4b52deffaf956d3d2fb349",
    "slab5x3": "d824a3efcf9ed3d4567b84295a3d01c1",
    "slab6x2": "2e4a82367badb79b2523dc8ae6f90686",
    "slab6x4": "e1a36486cfd3fab958ff252edc945f6b",
    "cluster64": "5da24b5fc8b722f746c7c5a32482ac29",
    "cluster216": "2271ed3233897351553e6df1131bd5ab",
    "dilute64": "82872476caad7150f609f206c7f710a0",
    "dilute27": "419e0888c6bafbc47345483c2c754691",
    "force32": "3f77884e2d4120d50b7c15104340ef9e",
}


@pytest.fixture(scope="module")
def systems():
    return reference_systems()


def _min_distance(positions: torch.Tensor, cell: torch.Tensor | None, periodic) -> float:
    d = positions[:, None] - positions[None]
    if cell is not None:
        edges = torch.diagonal(cell)
        image = d - edges * torch.round(d / edges)
        d = torch.where(torch.tensor(periodic), image, d)
    r = d.norm(dim=-1) + torch.eye(positions.shape[0], dtype=F64) * 1e9
    return float(r.min())


def test_counts_cells_flags(systems):
    assert list(systems) == list(EXPECTED)
    for name, (n, edges, flags) in EXPECTED.items():
        positions, cell, periodic = systems[name]
        assert positions.shape == (n, 3) and positions.dtype == F64
        assert periodic == flags
        if edges is None:
            assert cell is None
            assert 0 <= positions.min() and positions.max() <= (4 if n == 64 else 6)
        else:
            assert torch.equal(cell, torch.diag(torch.tensor(edges, dtype=F64)))


def test_minimum_distances(systems):
    for name, (positions, cell, periodic) in systems.items():
        d = _min_distance(positions, cell, periodic)
        if name.startswith("dilute"):
            assert d > 0.1
        else:
            assert d >= 0.8


def test_bits_of_seed_7(systems):
    for name, coords in LAST_ATOM.items():
        assert systems[name][0][-1].tolist() == [float.fromhex(x) for x in coords]
    for name, digest in DIGEST.items():
        data = systems[name][0].numpy().astype("<f8").tobytes()
        assert hashlib.sha256(data).hexdigest()[:32] == digest, name


def test_determinism(systems):
    a, c = reference_systems(7), reference_systems(8)
    assert all(torch.equal(a[k][0], systems[k][0]) for k in a)
    assert not torch.equal(a["bulk4"][0], c["bulk4"][0])
    p = random_packing(np.random.default_rng(1), [3.0, 3.0, 3.0], 20, dtype=torch.float32)
    q = random_packing(np.random.default_rng(1), [3.0, 3.0, 3.0], 20)
    assert p.dtype == torch.float32 and torch.equal(p, q.float())


def test_padded_cell(systems):
    positions, cell, periodic = systems["slab6x4"]
    extent = positions[:, 2].max() - positions[:, 2].min()
    expected = torch.diag(torch.stack([cell[0, 0], cell[1, 1], extent + 30.0]))
    assert torch.allclose(padded(positions, cell, periodic, 30.0), expected, rtol=1e-15, atol=0)
    positions, cell, periodic = systems["cluster64"]
    extent = positions.max(0).values - positions.min(0).values
    assert torch.allclose(padded(positions, cell, periodic, 30.0), torch.diag(extent + 30.0))
    positions, cell, periodic = systems["bulk4"]
    assert torch.equal(padded(positions, cell, periodic, 30.0), cell)


def test_padded_triclinic_slab():
    cell = torch.tensor([[3.0, 0.0, 0.0], [1.0, 2.5, 0.5], [0.3, -0.2, 2.0]], dtype=F64)
    positions = torch.rand(10, 3, generator=torch.Generator().manual_seed(0), dtype=F64) @ cell
    out = padded(positions, cell, (True, True, False), 7.0)
    assert torch.equal(out[:2], cell[:2])
    normal = torch.linalg.cross(cell[0], cell[1])
    normal = normal / normal.norm()
    x = positions @ normal
    assert torch.allclose(out[2], normal * (x.max() - x.min() + 7.0), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(
    "periodic",
    [(True, True, False), (False, True, True), (False, False, True), (False, False, False)],
)
def test_open_extents(periodic):
    """open_extents equals the padded rows of padded at zero padding, for a triclinic cell."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 3)) * 5
    cell = np.array([[3.0, 0.5, 0.2], [0.3, 4.0, 0.1], [0.2, 0.1, 5.0]])
    c = cell if any(periodic) else None
    rows = padded(torch.tensor(x), None if c is None else torch.tensor(c), periodic, 0.0)
    expected = [float(rows[a].norm()) for a in range(3) if not periodic[a]]
    assert np.allclose(open_extents(x, c, periodic), expected, rtol=1e-13, atol=0)
