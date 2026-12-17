"""Tests of simulations/: the P4 liquid, the analysis on cases with known answers, restart of the
MD loop, and tiny runs of the liquid, its analysis, the outcome summary and the timing (slow)."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import Trajectory
from ase.md.bussi import Bussi
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list

from dualectic import Calculator, Dualectic, RadialBasis, train
from simulations import analysis, common, structures
from tests.systems import model_file

CPU = ["--device", "cpu", "--threads", "2"]


@pytest.mark.parametrize("fit, orders", [("sr", 0), ("n2", 2), ("n3", 3), ("n4", 4)])
def test_fits_of_the_paper(fit, orders):
    """The stored fits: hash as listed, terms as named, no directory in the recorded settings."""
    fits = Path(__file__).parents[1] / "simulations" / "fits"
    path = fits / f"phosphorus-{fit}" / "best.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    row = next(
        r for r in (fits / "README.md").read_text().splitlines() if f"`phosphorus-{fit}`" in r
    )
    assert digest in row
    model, species, _, meta = train.load(path)
    assert species == ["P"] and model.long_range == (orders > 0)
    assert meta["settings"]["n_max"] == orders and (orders == 0 or model.n_max == orders)
    assert "/" not in json.dumps(meta)


# the P4 liquid


def test_p4_liquid_density_distances_and_intact_start():
    assert structures.atoms_per_A3(1.5) == pytest.approx(0.02916, abs=2e-5)
    a = structures.p4_liquid(16, structures.atoms_per_A3(1.5), seed=1)
    assert len(a) == 64 and len(a) / a.get_volume() == pytest.approx(structures.atoms_per_A3(1.5))
    tags = a.get_tags()
    i, j, dist = neighbor_list("ijd", a, 3.5)
    same = tags[i] == tags[j]
    assert np.allclose(dist[same], structures.P4_BOND)
    assert dist[~same].min() >= a.info["min_distance"] - 1e-9
    b = structures.p4_liquid(62, structures.atoms_per_A3(1.5), seed=0)
    assert b.info["min_distance"] >= 3.0  # no contact within the 2.7 Angstrom bond cutoff
    c = structures.p4_liquid(8, structures.atoms_per_A3(1.5), seed=0, min_distance=1.8)
    assert c.info["min_distance"] >= 1.8  # below 2.0: inserted at min_distance itself


# analysis


def test_ideal_gas_and_crystal_rdf():
    rng = np.random.default_rng(0)
    gas = [Atoms("X1000", rng.uniform(0, 20.0, (1000, 3)), cell=[20.0] * 3, pbc=True)]
    r, g = analysis.rdf(gas * 3, 8.0, 25)
    assert abs(g[r > 3].mean() - 1) < 0.05
    a0 = 4.0
    crystal = bulk("Cu", "fcc", a=a0, cubic=True).repeat(4)
    r, g = analysis.rdf([crystal], 4.5, 90)
    assert r[np.argmax(g)] == pytest.approx(a0 / math.sqrt(2), abs=0.05)


def test_p4_intact_centres_and_block_average():
    liquid = structures.p4_liquid(16, structures.atoms_per_A3(1.5), seed=3)
    groups = [np.flatnonzero(liquid.get_tags() == k) for k in range(16)]
    c = analysis.centres(liquid, groups)
    for k, g in enumerate(groups):
        d = liquid.get_distances(g[0], g, mic=True, vector=True) + liquid.positions[g[0]] - c[k]
        assert np.allclose(np.linalg.norm(d, axis=1), structures.P4_BOND * math.sqrt(3 / 8))
    assert len(analysis.centre_frames([liquid], groups)[0]) == 16
    assert analysis.p4_intact(liquid, groups) == 1.0
    contact = liquid.copy()  # molecule 1 moved next to molecule 0: both stay intact
    shift = contact.positions[groups[0][0]] + [2.5, 0.0, 0.0] - contact.positions[groups[1][0]]
    contact.positions[groups[1]] += shift
    assert analysis.p4_intact(contact, groups) == 1.0
    broken = liquid.copy()
    broken.positions[groups[2][0]] += [1.5, 0.0, 0.0]
    assert analysis.p4_intact(broken, groups) == pytest.approx(15 / 16)
    assert analysis.block_average(np.ones(100)) == (1.0, 0.0)


def test_order_series_adds_up_to_the_long_range_part():
    model = Dualectic(RadialBasis(l_max=2), n_max=4).double()
    a = structures.p4_liquid(8, structures.atoms_per_A3(1.5), seed=4)
    series = analysis.order_series(Calculator(model, alpha=25.0), [a, a])
    a.calc = Calculator(model, alpha=25.0)
    e, p = a.get_potential_energy(), -a.get_stress()[:3].mean() / units.GPa
    assert sum(v[0][1] for v in series.values()) == pytest.approx(e, rel=1e-10)
    assert sum(v[1][1] for v in series.values()) == pytest.approx(p, rel=1e-8)
    assert torch.equal(model.series, 1 / torch.arange(2, 5, dtype=torch.float64))


# MD loop


def copper() -> Atoms:
    a = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    a.rattle(0.05, seed=1)
    a.calc = EMT()
    common.thermalize(a, 300.0, np.random.default_rng(0))
    return a


INTEGRATORS = {
    "bussi": lambda a, rng: Bussi(a, 2 * units.fs, 300.0, 20 * units.fs, rng=rng),
    "langevin": lambda a, rng: Langevin(
        a, 2 * units.fs, temperature_K=300.0, friction=0.01, rng=rng
    ),
}


@pytest.mark.parametrize("kind", list(INTEGRATORS))
def test_restart_reproduces_uninterrupted_run(kind, tmp_path):
    def go(out, steps):
        a = copper()
        rng = np.random.default_rng(5)
        make = lambda x: INTEGRATORS[kind](x, rng)  # noqa: E731
        common.run(a, make, steps, out, 5, lambda x, _: {"e": x.get_potential_energy()}, 10)
        return a

    whole = go(tmp_path / "whole", 40)
    go(tmp_path / "parts", 20)
    resumed = go(tmp_path / "parts", 40)
    assert np.allclose(resumed.positions, whole.positions, rtol=0, atol=1e-10)
    rows_a, rows_b = common.read_log(tmp_path / "whole"), common.read_log(tmp_path / "parts")
    assert len(rows_a) == len(rows_b) == 8
    assert rows_b[-1]["e"] == pytest.approx(rows_a[-1]["e"], abs=1e-9)


def test_fresh_start_drops_stale_trajectory(tmp_path):
    def go():
        a = copper()
        common.run(a, lambda x: VelocityVerlet(x, 2 * units.fs), 10, tmp_path, 5,
                   lambda x, _: {"e": 0.0}, frame_every=5)  # fmt: skip

    go()
    (tmp_path / "checkpoint.pkl").unlink()  # stopped before its first checkpoint
    go()
    with Trajectory(tmp_path / "traj.traj") as t:
        assert len(t) == 2
    assert len(common.read_log(tmp_path)) == 2


# end to end


@pytest.mark.slow
def test_liquid_runs_resumes_and_is_analysed(tmp_path):
    from simulations import analyse, phosphorus

    path = model_file(tmp_path / "m4.pt")
    small = ["--molecules", "8", "--every", "2", "--discard-ps", "0", "--equil-ps", "0.004", *CPU]
    small += ["--model", path, "--frame-every", "4", "--checkpoint-every", "10"]
    r = phosphorus.main(["nvt", "--out", str(tmp_path / "a"), "--ps", "0.04", *small])
    assert r["atoms"] == 32 and "pressure" in r
    phosphorus.main(["nvt", "--out", str(tmp_path / "b"), "--ps", "0.02", *small])
    phosphorus.main(["nvt", "--out", str(tmp_path / "b"), "--ps", "0.04", *small])
    run = "nvt_1.5_M4_32atoms_1000K_seed0"
    a, b = (common.read_log(tmp_path / k / run) for k in "ab")
    assert len(a) == len(b) == 20 and b[-1]["e_tot"] == pytest.approx(a[-1]["e_tot"], abs=1e-9)

    a = analyse.main(["liquid", str(tmp_path / "a" / run), "--skip-ps", "0", "--model", path])
    assert a["frames"] == 10 and set(a["orders"]) == {2, 3, 4} and 0 < a["p4_intact"] <= 1
    assert len(a["orders_above_2"]["pressure"]) == 2 and len(a["t_vib"]) == 2
    assert (tmp_path / "a" / run / "rdf_centres.csv").exists()
    log = tmp_path / "a" / run / "log.csv"  # a log without the mode temperatures
    lines = [x.split(",") for x in log.read_text().split()]
    keep = [i for i, k in enumerate(lines[0]) if not k.startswith("t_")]
    log.write_text("".join(",".join(x[i] for i in keep) + "\n" for x in lines))
    assert "t_vib" not in analyse.main(["liquid", str(tmp_path / "a" / run), "--skip-ps", "0"])

    first = tmp_path / "a" / run / "traj.traj"
    r = phosphorus.main(
        ["nvt", "--out", str(tmp_path), "--ps", "0.008", "--start", str(first), "--density", "2.0"]
        + small
    )
    assert r["atoms"] == 32
    rows = common.read_log(tmp_path / "nvt_2_M4_32atoms_1000K_seed0_start")
    assert rows[0]["density"] == pytest.approx(2.0)
    args = ["nvt", "--out", "u", "--model", path, "--start", str(first), "--repeat", "2"]
    big = phosphorus.start(phosphorus.parser().parse_args(args), np.random.default_rng(0))
    assert len(big) == 256 and (np.bincount(big.get_tags()) == 4).all()
    assert max(big.get_distances(i, i + 1, mic=True) for i in range(0, 256, 4)) < 3.0
    t = analysis.mode_temperatures(big)
    mean = (3 * t["t_trans"] + 3 * t["t_rot"] + 6 * t["t_vib"]) / 12
    assert mean == pytest.approx(big.get_temperature(), rel=1e-6)
    liquid = structures.p4_liquid(8, structures.atoms_per_A3(1.5), seed=2)
    dense = phosphorus.rescale(liquid, 1.8)
    assert len(dense) / dense.get_volume() == pytest.approx(structures.atoms_per_A3(1.8))
    d0, d1 = (x.get_all_distances(mic=True) for x in (liquid, dense))
    for k in range(8):
        m = np.flatnonzero(dense.get_tags() == k)
        assert np.allclose(d1[np.ix_(m, m)], d0[np.ix_(m, m)])


def test_outcomes_counts_runs_per_folder_and_strength(tmp_path):
    from simulations import analyse

    cases = [("n2", 1.0, 0, "sheets", 10.0), ("n2", 1.0, 1, "stacks", 20.0)]
    cases += [("n2", 1.0, 2, "sheets", 30.0), ("n2", 0.6, 0, "undecided", 80.0)]
    for fit, strength, seed, outcome, t in cases:
        run = tmp_path / fit / f"M2_x{strength:g}_seed{seed}"
        run.mkdir(parents=True)
        s = dict(variant="M2", strength=strength, seed=seed, outcome=outcome, time_ps=t)
        (run / "summary.json").write_text(json.dumps(s))
    rows = analyse.main(["outcomes", str(tmp_path)])
    sheets = [r for r in rows if r["strength"] == 1.0 and r["outcome"] == "sheets"][0]
    assert sheets["runs"] == 3 and sheets["count"] == 2 and sheets["mean_time_ps"] == 20.0
    assert sheets["share"] == pytest.approx(2 / 3) and sheets["folder"] == "n2"
    assert len(rows) == 3 and (tmp_path / "outcomes.csv").exists()


@pytest.mark.slow
@pytest.mark.parametrize("system", ["ribbon_box", "slot", "liquid"])
def test_timing_rows(system, tmp_path):
    from simulations import timing

    path = model_file(tmp_path / "m4.pt")
    out = tmp_path / system / "m4"
    args = ["md", system, "--out", str(out), "--model", path, "--label", "m4", "--small"]
    row = timing.main([*args, "--steps", "16", "--thermal-steps", "8", *CPU])
    assert row["status"] == "ok" and row["s_per_step"] > 0
    (tmp_path / "status.txt").write_text(f"{system} m4 0\n")
    assert timing.main(["summary", "--out", str(tmp_path)])[0]["atoms"] == row["atoms"]
