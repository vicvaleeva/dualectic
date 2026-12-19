"""Tests of bench: the two unit cells, the reference, one tiny end-to-end run, resume and
failures."""

import json
import math
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.tip3p import angleHOH, rOH
from ase.neighborlist import neighbor_list
from ase.units import Bohr, _amu

from bench import cells, pseudo_mbd, scaling


def test_water_cell():
    """192 atoms O, H, H; rigid TIP3P geometry; 1 g/cm^3; no intermolecular contact below 1.4
    Angstrom (O-O above 2.4)."""
    atoms = cells.water()
    assert len(atoms) == 192 and atoms.get_chemical_symbols() == ["O", "H", "H"] * 64
    assert np.allclose(atoms.cell.array, np.eye(3) * cells.WATER_EDGE)
    pos = atoms.positions.reshape(64, 3, 3)
    oh = pos[:, 1:] - pos[:, :1]
    assert np.allclose(np.linalg.norm(oh, axis=-1), rOH, atol=1e-6)
    cos = (oh[:, 0] * oh[:, 1]).sum(-1) / rOH**2
    assert np.allclose(np.degrees(np.arccos(cos)), angleHOH, atol=1e-4)
    grams = atoms.get_masses().sum() * _amu * 1e3
    assert grams / (atoms.get_volume() * 1e-24) == pytest.approx(1.0, abs=0.01)
    i, j, d = neighbor_list("ijd", atoms, 2.5)
    other = i // 3 != j // 3
    assert d[other].min() > 1.4
    oxygen = other & (i % 3 == 0) & (j % 3 == 0)
    assert d[oxygen].min() > 2.4 if oxygen.any() else True


def test_water_generator_deterministic():
    """The lattice start and a few steps of the dynamics repeat exactly; molecules stay rigid."""
    a, b = cells.water_lattice(3), cells.water_lattice(3)
    assert np.array_equal(a.positions, b.positions)
    a, b = cells.water_dynamics(3, steps=3), cells.water_dynamics(3, steps=3)
    assert np.array_equal(a.positions, b.positions)
    oh = a.positions.reshape(64, 3, 3)[:, 1:] - a.positions.reshape(64, 3, 3)[:, :1]
    assert np.allclose(np.linalg.norm(oh, axis=-1), rOH, atol=1e-6)


def test_nanotube_cell():
    """96 carbons in a hexagonal cell; C-C bonds near 1.42 Angstrom, three per atom; walls of
    neighbouring tubes 3.35 Angstrom apart; deterministic."""
    atoms = cells.bundle()
    assert len(atoms) == 96 and set(atoms.get_chemical_symbols()) == {"C"}
    a, b, c, al, be, ga = atoms.cell.cellpar()
    assert a == pytest.approx(b) and (al, be, ga) == pytest.approx((90, 90, 60))
    assert np.array_equal(atoms.positions, cells.bundle().positions)
    clean = cells.bundle(noise=0.0)
    i, d = neighbor_list("id", clean, 1.6)
    nearest = np.array([d[i == k].min() for k in range(len(clean))])
    assert np.allclose(nearest, 1.42, atol=0.02)
    i, d = neighbor_list("id", atoms, 1.75)
    assert np.array_equal(np.bincount(i), np.full(96, 3))  # three bonds per atom
    assert d.mean() == pytest.approx(1.42, abs=0.01) and d.min() > 1.1
    # Gap between tubes: radial extent of one tube against the lattice constant.
    xy = clean.positions[:, :2] - (clean.cell[0, :2] + clean.cell[1, :2]) / 2
    radius = np.linalg.norm(xy, axis=1)
    assert a - 2 * radius.mean() == pytest.approx(cells.TUBE_GAP, abs=1e-9)
    assert np.ptp(radius) < 1e-9


def test_polarisabilities():
    """H and C as the fits' starting values; Angstrom^3 per atom."""
    from scripts.train.configs import POLARISABILITY

    assert all(cells.POLARISABILITY[s] == POLARISABILITY[s] for s in ("H", "C"))
    alpha = cells.polarisabilities(Atoms("OH2"))
    assert np.allclose(alpha, np.array([5.3, 4.5, 4.5]) * Bohr**3)


def _tiny() -> Atoms:
    """Five carbons in a small triclinic cell (seed 1, at least 2.2 Angstrom apart)."""
    cell = np.array([[4.6, 0.0, 0.0], [1.0, 4.4, 0.0], [-0.5, 0.7, 4.8]])
    rng = np.random.default_rng(1)
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T @ cell
    points = np.empty((0, 3))
    while len(points) < 5:
        p = rng.uniform(0, 1, 3) @ cell
        if not (np.linalg.norm(points[:, None] - p + shifts, axis=-1) < 2.2).any():
            points = np.vstack([points, p])
    return Atoms("C5", positions=points, cell=cell, pbc=True)


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every system is _tiny; grids G = 2, convergence on grids 1 and 2; rows l_max 2."""
    monkeypatch.setattr(cells, "unit_cell", lambda name: _tiny())
    monkeypatch.setattr(scaling, "G", 2)
    monkeypatch.setattr(scaling, "CONVERGENCE", (1, 2))
    monkeypatch.setattr(scaling, "COARSE", (1,))


def _in_process(calls: list[dict], fail: dict | None = None):
    """A runner without subprocess; fail maps (kind, m) to a status returned instead."""

    def run(spec: dict, budget: float) -> dict:
        calls.append(spec)
        m = spec["m"] if isinstance(spec["m"], int) else tuple(spec["m"])
        status = (fail or {}).get((spec["kind"], m))
        if status is not None:
            return {"status": status, "error": "fake"}
        point = scaling.model_point if spec["kind"] == "model" else scaling.reference_point
        return {"status": "ok", "wall": 0.01, **point(spec)}

    return run


def _hashable(record: dict) -> dict:
    """The record with the lists of a timing point as tuples."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in record.items()}


def test_tiled_reference(tiny, tmp_path):
    """The supercell m = 2 on grid 1 equals the unit cell on grid 2 repeated: energy, rings,
    forces and ring forces."""
    for m, grid in ((1, 2), (2, 1)):
        key = scaling.cache_key("x", m, grid)
        spec = {"system": "x", "m": m, "grid": grid, "device": "cpu", "key": key}
        spec |= {"kind": "reference", "warmup": 0, "repeats": 1}
        scaling.reference_point(spec | {"cache": str(tmp_path)})
    direct = scaling.load_reference(tmp_path, scaling.cache_key("x", 2, 1))
    tiled = scaling.load_reference(tmp_path, scaling.cache_key("x", 1, 2), 2)
    assert direct["forces"].shape == (40, 3)
    for k in ("energy", "rings", "forces", "ring_forces"):
        assert np.allclose(direct[k], tiled[k], rtol=1e-9, atol=1e-12)


def test_end_to_end(tiny, tmp_path):
    """Sizes 1 and 2, l_max 2: direct references, against_tiled at roundoff, errors as the
    split E - E_ref = T + D; a rerun runs nothing, again only the model points."""
    out, calls = tmp_path / "s.json", []
    run = _in_process(calls)
    scaling.collect(out, "x", sizes=(1, 2), l_maxes=(2,), runner=run, cache=tmp_path)
    doc = json.loads(out.read_text())
    refs = [r for r in doc["records"] if r["kind"] == "reference"]
    models = [r for r in doc["records"] if r["kind"] == "model"]
    grids = [(r["m"], r["grid"], r["status"]) for r in refs]
    assert grids == [(1, 1, "ok"), (1, 2, "ok"), (2, 1, "ok")]
    assert refs[1]["convergence"]["grids"] == [1, 2]
    change, error = refs[1]["convergence"], refs[1]["convergence"]["error"]
    assert error["energy"] == pytest.approx(
        [abs(refs[0]["energy"] / refs[1]["energy"] - 1)], rel=1e-9
    )
    assert error["energy_mev_per_atom"] == pytest.approx(change["energy_mev_per_atom"], rel=1e-9)
    assert error["forces"] == pytest.approx(change["forces"], rel=1e-9) and error["forces"][0] > 0
    assert [r["unit_grid"] for r in refs] == [1, 2, 2] and refs[0]["warmup"] == 1
    assert refs[2]["against_tiled"]["energy"] < 1e-10
    assert refs[2]["against_tiled"]["forces"] < 1e-8
    assert [(r["m"], r["status"], r["reference"]["kind"]) for r in models] == [
        (1, "ok", "direct"),
        (2, "ok", "direct"),
    ]
    one, two = (r["errors"] for r in models)
    for unit in ("percent", "mev_per_atom"):
        parts = one["decomposition"][unit] + one["truncation"][unit]
        assert parts == pytest.approx(one["energy"][unit], rel=1e-9)
        assert two["energy"][unit] == pytest.approx(one["energy"][unit], rel=1e-6)
    assert one["forces"] == pytest.approx(two["forces"], rel=1e-6)
    assert models[1]["model"]["energy"] == pytest.approx(8 * models[0]["model"]["energy"])
    assert models[0]["reference"]["energy"] == refs[1]["energy"]
    assert models[0]["parameters"]["alpha_bohr3"] == cells.POLARISABILITY
    assert "legend" in doc and doc["records"][0]["environment"]["torch"]
    timings = [r for r in doc["records"] if r["kind"] == "timing"]
    assert [(r["m"], r["grid"], r["n_atoms"], r["status"]) for r in timings] == [
        ([1, 1, 2], [2, 2, 1], 10, "ok"),
        ([1, 2, 2], [2, 1, 1], 20, "ok"),
    ]
    assert {r["unit_grid"] for r in timings} == {2}
    assert all(r["seconds"] > 0 and "rings" not in r for r in timings)
    # the k density of the references: the energy per atom of the unit cell on the grid 2
    per_atom = [r["energy"] / r["n_atoms"] for r in timings]
    assert per_atom == pytest.approx([refs[1]["energy"] / 5] * 2, rel=1e-9)
    calls.clear()
    scaling.collect(out, "x", sizes=(1, 2), l_maxes=(2,), runner=run, cache=tmp_path)
    assert calls == [] and json.loads(out.read_text()) == doc
    scaling.collect(out, "x", sizes=(1, 2), l_maxes=(2,), runner=run, cache=tmp_path, again=True)
    new = json.loads(out.read_text())["records"]
    assert [c["kind"] for c in calls] == ["model", "model"]  # the references stand
    assert [r for r in new if r["kind"] == "reference"] == refs
    assert [r["errors"] for r in new if r["kind"] == "model"] == [one, two]


def test_failures(tiny, tmp_path):
    """A direct reference over memory gives tiled errors; a failed model point skips the larger
    size of its series; no cache path in the records."""
    out, calls = tmp_path / "s.json", []
    memory = (3 * 5) ** 2 * scaling.BYTES_PER_ELEMENT["complex"]  # unit cell fits, m = 2 not
    run = _in_process(calls, fail={("model", 2): "killed"})
    sizes = (1, 2, 4)
    scaling.collect(out, "x", sizes=sizes, l_maxes=(2,), memory=memory, runner=run, cache=tmp_path)
    records = json.loads(out.read_text())["records"]
    status = {(r["kind"], r["m"], r.get("grid")): r["status"] for r in map(_hashable, records)}
    assert status[("reference", 2, 1)] == "over memory"
    assert status[("timing", (1, 1, 2), (2, 2, 1))] == "ok"  # the step alone needs less
    assert status[("timing", (1, 2, 2), (2, 1, 1))] == "over memory"
    assert status[("reference", 4, 1)] == "skipped"
    assert status[("model", 2, None)] == "killed" and status[("model", 4, None)] == "skipped"
    models = [r for r in records if r["kind"] == "model"]
    assert models[1]["reference"]["kind"] == "tiled" and models[1]["reference"]["tile"] == 2
    assert all("cache" not in r for r in records) and str(tmp_path) not in json.dumps(records)
    assert math.isfinite(models[0]["errors"]["forces"])
    # More memory: the predicted references are tried again, the killed model point stands.
    calls.clear()
    scaling.collect(
        out, "x", sizes=sizes, l_maxes=(2,), memory=100 * memory, runner=run, cache=tmp_path
    )
    records = json.loads(out.read_text())["records"]
    status = {(r["kind"], r["m"], r.get("grid")): r["status"] for r in map(_hashable, records)}
    assert [(c["kind"], c["m"]) for c in calls] == [
        ("reference", 2),
        ("timing", [1, 2, 2]),
    ]
    assert status[("reference", 2, 1)] == "ok" and status[("model", 2, None)] == "killed"


def test_timing_points(tiny, tmp_path, monkeypatch):
    """No timing point where the cubic reference has a time, none beyond the largest size; where
    the cubic reference failed, the step alone is timed."""
    monkeypatch.setattr(scaling, "SHAPES", ((1, 1, 1), (2, 2, 2), (1, 1, 4)))
    out, calls = tmp_path / "s.json", []
    run = _in_process(calls)
    scaling.collect(out, "x", sizes=(1, 2), l_maxes=(2,), runner=run, cache=tmp_path)
    assert all(r["kind"] != "timing" for r in json.loads(out.read_text())["records"])
    out, run = tmp_path / "t.json", _in_process(calls, fail={("reference", 2): "over budget"})
    scaling.collect(out, "x", sizes=(1, 2), l_maxes=(2,), runner=run, cache=tmp_path)
    records = json.loads(out.read_text())["records"]
    (timing,) = [r for r in records if r["kind"] == "timing"]
    assert (timing["m"], timing["grid"], timing["n_atoms"]) == ([2, 2, 2], [1, 1, 1], 40)
    direct = next(r for r in records if r["kind"] == "reference" and r["m"] == 2)
    assert direct["status"] == "over budget" and timing["status"] == "ok"


def test_coarse_timing_points(tiny, tmp_path, monkeypatch):
    """Timing points at a coarser k density: the grid of each row, and the energy per atom of
    the unit cell on that grid."""
    monkeypatch.setattr(scaling, "G", 4)
    monkeypatch.setattr(scaling, "CONVERGENCE", (2, 4))
    monkeypatch.setattr(scaling, "COARSE", (2,))
    out, calls = tmp_path / "s.json", []
    run = _in_process(calls)
    scaling.collect(out, "x", sizes=(1, 2, 4), l_maxes=(), runner=run, cache=tmp_path)
    records = json.loads(out.read_text())["records"]
    coarse = [r for r in records if r["kind"] == "timing" and r["unit_grid"] == 2]
    assert [(r["m"], r["grid"]) for r in coarse] == [
        ([1, 1, 2], [2, 2, 1]),
        ([1, 2, 2], [2, 1, 1]),
        ([2, 2, 2], [1, 1, 1]),
    ]
    unit = next(r for r in records if r["kind"] == "reference" and (r["m"], r["grid"]) == (1, 2))
    per_atom = [r["energy"] / r["n_atoms"] for r in coarse]
    assert per_atom == pytest.approx([unit["energy"] / 5] * 3, rel=1e-9)
    fine = [tuple(r["m"]) for r in records if r["kind"] == "timing" and r["unit_grid"] == 4]
    assert fine == [(1, 1, 2), (1, 2, 2), (2, 2, 4), (2, 4, 4)]  # the cubic ones have references


def test_ring_forces():
    """Forces of the exact ring terms against central differences of the terms (1e-4 Angstrom)."""
    atoms = _tiny()
    x = torch.tensor(atoms.positions, dtype=torch.float64)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
    alpha = torch.tensor(cells.polarisabilities(atoms), dtype=torch.float64)
    _, forces, _ = pseudo_mbd.ring_forces(x, cell, (2, 2, 2), 4, alpha)
    h = 1e-4
    for i, a in ((0, 0), (3, 1), (4, 2)):
        rings = []
        for step in (h, -h):
            y = x.clone()
            y[i, a] += step
            rings.append(pseudo_mbd.ring_forces(y, cell, (2, 2, 2), 4, alpha)[0])
        fd = -(rings[0] - rings[1]) / (2 * h)
        assert np.abs(forces[:, i, a] - fd).max() < 1e-7 * np.abs(forces).max()


def test_grids_nest():
    """Every size has the unit cell's k density: m grid(m) = G (no denser grid at m = 16)."""
    assert {m * scaling.grid_of(m) for m in scaling.SIZES} == {scaling.G}
    assert scaling.CONVERGENCE[-1] == scaling.G


def test_run_point_failures(monkeypatch):
    """A reference stopped in its rings keeps its cost; out of memory is "over memory"."""
    cost = json.dumps({"seconds": 2.0, "energy": -1.0})

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 5, output=f"{cost}\n".encode())

    monkeypatch.setattr(subprocess, "run", timeout)
    r = scaling.run_point({"kind": "reference"}, 5)
    assert r["status"] == "ok" and r["seconds"] == 2.0
    assert r["rings_error"]["status"] == "over budget"
    assert scaling.run_point({"kind": "model"}, 5)["status"] == "over budget"
    oom = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB."
    done = subprocess.CompletedProcess([], 1, stdout="", stderr=oom)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    assert scaling.run_point({"kind": "reference"}, 5)["status"] == "over memory"


def test_cache_key_follows_parameters(monkeypatch):
    """The key of the reference arrays changes with a polarisability, eta or omega0."""
    key = pseudo_mbd.cache_key("nanotube", 1, 8)
    with monkeypatch.context() as m:
        m.setitem(cells.POLARISABILITY, "C", 11.3)
        assert pseudo_mbd.cache_key("nanotube", 1, 8) != key
    assert pseudo_mbd.cache_key("nanotube", 1, 8) == key
    for name in ("ETA", "OMEGA0"):
        with monkeypatch.context() as m:
            m.setattr(pseudo_mbd, name, 1.01 * getattr(pseudo_mbd, name))
            assert pseudo_mbd.cache_key("nanotube", 1, 8) != key


def test_resume_refuses_other_parameters(tiny, tmp_path, monkeypatch):
    """A record file of other parameters is not resumed (nothing run, file unchanged)."""
    out, calls = tmp_path / "s.json", []
    scaling.collect(out, "x", sizes=(1,), l_maxes=(2,), runner=_in_process(calls), cache=tmp_path)
    before, calls[:] = out.read_text(), []
    monkeypatch.setitem(cells.POLARISABILITY, "C", 11.3)
    with pytest.raises(ValueError, match="other parameters"):
        scaling.collect(
            out, "x", sizes=(1,), l_maxes=(2,), runner=_in_process(calls), cache=tmp_path
        )
    assert calls == [] and out.read_text() == before


def test_last_line():
    """A failed point keeps the exception line of its stderr, no file path."""
    trace = 'Traceback:\n  File "/srv/a.py", line 3\nRuntimeError: CUDA out of memory. Tried 2'
    assert scaling.last_line(trace) == "RuntimeError: CUDA out of memory"
    assert scaling.last_line("OSError: no file /tmp/a") == "OSError"
    assert scaling.last_line("") == ""
