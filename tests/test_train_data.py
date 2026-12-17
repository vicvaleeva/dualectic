"""Tests of dualectic.train.data and of the phosphorus data of scripts/train."""

import hashlib

import pytest
import torch

from dualectic.train import data
from scripts.train import data as datasets

F64 = torch.float64

_HEAD = 'Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T"'
XYZ = "\n".join(
    [
        "2",
        f'Lattice="4 0 0 0 5 0 0 0 6" {_HEAD} energy=-10.5 config_type=bulk '
        'virial="1.0 0.5 0.0 0.5 2.0 0.0 0.0 0.0 3.0"',
        "P 0.0 0.0 0.0 0.1 0.2 0.3",
        "P 1.0 1.0 1.0 -0.1 -0.2 -0.3",
        "1",
        f'Lattice="20 0 0 0 20 0 0 0 20" {_HEAD} energy=-1.25',
        "P 10.0 10.0 10.0 0.0 0.0 0.0",
        "",
    ]
)


def test_read_xyz(tmp_path):
    """stress = -virial / volume; groups from config_type; slabs refused."""
    path = tmp_path / "a.xyz"
    path.write_text(XYZ)
    bulk, atom = datasets.read_xyz(path, ["P"], "plain")
    assert bulk.energy.item() == -10.5 and bulk.group == "bulk" and bulk.weight == 1.0
    assert torch.equal(bulk.forces, torch.tensor([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=F64))
    virial = torch.tensor([[1.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=F64)
    assert torch.allclose(bulk.stress, -virial / 120.0, rtol=1e-15, atol=0)
    assert torch.equal(bulk.cell, torch.diag(torch.tensor([4.0, 5.0, 6.0], dtype=F64)))
    assert atom.group == "plain" and atom.stress is None and atom.species.tolist() == [0]
    path.write_text(XYZ.replace('pbc="T T T"', 'pbc="T T F"', 1))
    with pytest.raises(ValueError):
        datasets.read_xyz(path, ["P"])


def test_read_keys_stress_and_finite(tmp_path):
    """Selectable keys; stress from the virial, else Voigt stress; finite structures; species by
    atomic number; refusals."""
    head = "Properties=species:S:1:pos:R:3:dft_f:R:3"
    text = "\n".join(
        [
            "2",
            f'Lattice="4 0 0 0 5 0 0 0 6" {head} pbc="T T T" dft_e=-3.0 '
            'dft_s="1 2 3 0.1 0.2 0.3" kind=x',
            "H 0.0 0.0 0.0 0.1 0.2 0.3",
            "P 1.0 1.0 1.0 -0.1 -0.2 -0.3",
            "1",
            f'{head} pbc="F F F" dft_e=-1.0',
            "H 0.0 0.0 0.0 0.0 0.0 0.0",
            "",
        ]
    )
    path = tmp_path / "k.xyz"
    path.write_text(text)
    import ase.io

    atoms = ase.io.read(path, index=":")
    assert data.symbols(atoms) == ["H", "P"]
    keys = {"energy_key": "dft_e", "forces_key": "dft_f", "stress_key": "dft_s"}
    cell, molecule = data.read(path, ["H", "P"], group_key="kind", **keys)
    assert cell.energy.item() == -3.0 and cell.group == "x" and molecule.group == "none"
    assert cell.forces[1].tolist() == [-0.1, -0.2, -0.3]
    expected = [[1.0, 0.3, 0.2], [0.3, 2.0, 0.1], [0.2, 0.1, 3.0]]
    assert cell.stress.tolist() == expected
    assert molecule.cell is None and molecule.stress is None
    assert data.read(path, ["H", "P"], **keys | {"stress_key": None})[0].stress is None
    with pytest.raises(ValueError, match="no energy"):
        data.read(path, ["H", "P"])
    with pytest.raises(ValueError, match="not in species"):
        data.read(path, ["P"], **keys)


def test_split_and_summary(tmp_path):
    """Seeded splits are disjoint and cover range(n); summary counts per group."""
    parts = data.split(20, [3, 5], seed=1)
    assert [len(p) for p in parts] == [3, 5, 12]
    assert sorted(sum(parts, [])) == list(range(20))
    assert parts == data.split(20, [3, 5], seed=1) != data.split(20, [3, 5], seed=2)
    assert len(data.split(8, [3, 5], seed=0)) == 2
    with pytest.raises(ValueError):
        data.split(5, [3, 3], seed=0)
    path = tmp_path / "a.xyz"
    path.write_text(XYZ)
    frames = data.weighted(datasets.read_xyz(path, ["P"]), {"bulk": 2.5}, 1.5)
    assert [f.weight for f in frames] == [2.5 * 2 / 1.5, 1 / 1.5]
    assert [f.weight for f in data.weighted(frames, {}, 1.5)] == [1.0, 1.0]
    assert data.pairs(["b=2", "c=d=4"], "x") == {"b": 2.0, "c=d": 4.0}
    for bad in ("b", "=2", "b=0", "b=-1", "b=inf", "b=nan", "b=x"):
        with pytest.raises(ValueError):
            data.pairs([bad], "x")
    s = data.summary(frames)
    assert s["all"] == {"frames": 2, "atoms": 3, "with_stress": 1, "finite": 0}
    assert s["bulk"]["with_stress"] == 1 and s["none"]["atoms"] == 1


def test_fetch(tmp_path, monkeypatch):
    """Download with checksum; no download if present."""
    source = tmp_path / "src.bin"
    source.write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    sources = {"x": datasets.Source(source.as_uri(), digest, "sub/x.bin")}
    monkeypatch.setattr(datasets, "SOURCES", sources)
    cache = tmp_path / "cache"
    assert datasets.fetch("x", cache).read_bytes() == b"data"
    source.unlink()
    assert datasets.fetch("x", cache) == cache / "sub" / "x.bin"
    monkeypatch.setitem(sources, "x", datasets.Source(source.as_uri(), "0" * 64, "sub/x.bin"))
    with pytest.raises(RuntimeError):
        datasets.fetch("x", cache)
    monkeypatch.setitem(sources, "y", datasets.Source(source.as_uri(), digest, "y.bin"))
    with pytest.raises(RuntimeError, match="where there is network"):
        datasets.fetch("y", cache)
    assert not list(cache.glob("*.part"))


@pytest.mark.slow
@pytest.mark.skipif(
    not (datasets.CACHE / datasets.SOURCES["phosphorus"].name).exists(), reason="no cached file"
)
def test_phosphorus_file():
    """4 798 cells, 140 910 atoms, 4 763 virials; virial stress matches the stated one to 1e-9."""
    frames = datasets.read_xyz(datasets.fetch("phosphorus"), ["P"], "no_config_type")
    summary = data.summary(frames)
    assert summary["all"] == {"frames": 4798, "atoms": 140910, "with_stress": 4763, "finite": 0}
    assert summary["no_config_type"]["frames"] == 35
    import ase.io

    atoms = ase.io.read(datasets.fetch("phosphorus"), index=":", format="extxyz")
    worst, compared = 0.0, 0
    for a, f in zip(atoms, frames, strict=True):
        if f.stress is not None and "stress" in a.calc.results:
            stated = torch.tensor(a.get_stress(voigt=False))
            worst = max(worst, ((f.stress - stated).abs().max() / stated.abs().max()).item())
            compared += 1
    assert compared > 4000 and worst < 1e-9


def test_unseen(tmp_path):
    """evaluate.unseen drops and counts test frames seen in training."""
    from scripts.train.evaluate import unseen

    path = tmp_path / "a.xyz"
    path.write_text(XYZ)
    bulk, atom = datasets.read_xyz(path, ["P"], "plain")
    moved = atom._replace(positions=atom.positions + 0.5)
    kept, dropped = unseen([bulk, atom, moved], [atom])
    assert dropped == 1 and [id(f) for f in kept] == [id(bulk), id(moved)]


@pytest.mark.slow
@pytest.mark.skipif(
    not all(
        (datasets.CACHE / datasets.SOURCES[k].name).exists()
        for k in ("phosphorus", "phosphorus-test")
    ),
    reason="no cached files",
)
def test_full_splits():
    """Default split sizes of phosphorus."""
    from scripts.train import configs
    from scripts.train.evaluate import unseen

    p = configs.splits()
    assert [len(p[k]) for k in ("train", "val", "test")] == [4558, 240, 1601]
    assert unseen(p["test"], p["train"] + p["val"])[1] == 6
