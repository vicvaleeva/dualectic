"""Tests of simulations/slot.py: the cell, the constraints, forces against finite differences,
energy conservation, resume and the shared relaxed start, on a small cell."""

import pickle

import numpy as np
import pytest
from ase.io import Trajectory

from simulations import common, slot

SMALL = ["--shape", "4", "2", "3", "3", "3", "6", "--padding", "2"]
FAST = [*SMALL, "--device", "cpu", "--threads", "2"]


def test_default_cell():
    x, pieces, cell = slot.slot_cell(12.0)
    assert np.bincount(pieces).tolist() == [94, 138, 400, 400]
    assert cell.diagonal()[:2] == pytest.approx([66.272, 43.7630], abs=1e-3)
    assert slot.distances(x, pieces, cell)[0] == pytest.approx(6.390, abs=1e-3)
    assert slot.heights(x, pieces) == pytest.approx((12.0, 12.0))


def test_constraints_hold_centres_and_rotation_but_not_the_slide():
    x, pieces, _ = slot.slot_cell(12.0, shape=(4, 2, 3, 3, 3, 6))
    held = slot.constraints(x, pieces, True, True, True)
    q = held.q
    assert q.shape == (3 * len(x), 19) and np.allclose(q.T @ q, np.eye(19))
    m = pieces == 0
    slide = np.zeros_like(x)
    slide[m, 0] = 1.0
    assert np.allclose(slot.project(slide, held), slide)
    p = x[m] - x[m].mean(0)
    for piece, axis in [(0, 0), (1, 1), (1, 2), (2, 1), (3, 1)]:  # roll of M, turns of L, sheets
        turn, k = np.zeros_like(x), pieces == piece
        turn[k] = np.cross(np.eye(3)[axis], x[k] - x[k].mean(0))
        assert np.abs(slot.project(turn, held)).max() < 1e-12
    f = np.random.default_rng(0).standard_normal(x.shape)
    g = slot.project(f, held)
    assert np.abs(g[m, 1:].sum(0)).max() < 1e-12 and np.abs(g[pieces == 2].sum(0)).max() < 1e-12
    assert np.abs(np.cross(p, g[m]).sum(0)).max() < 1e-12
    assert slot.constraints(x, pieces, False, False, True).q.shape[1] == 9
    g = slot.project(f, slot.constraints(x, pieces, True, True, True, fixed=True))
    assert np.abs(g[~m]).max() == 0 and np.abs(np.cross(p, g[m]).sum(0)).max() < 1e-12


def test_forces_are_the_energy_derivative_and_strength_scales_omega0(m4):
    args = slot.parser().parse_args(["--out", "unused", "--model", m4, "--strength", "0.5", *FAST])
    base, model, kw = slot.build_model(args)
    assert float(model.omega0) == pytest.approx(0.5 * float(base.omega0), rel=1e-15)
    x, _, cell = slot.slot_cell(12.0, 1.0, tuple(args.shape))
    x = x + 0.05 * np.random.default_rng(1).standard_normal(x.shape)
    terms = slot.model_terms(model, kw, cell, args.padding)
    _, f = terms(x)
    for i, a in [(0, 0), (20, 1), (100, 2)]:
        h = 1e-4
        d = np.zeros_like(x)
        d[i, a] = h
        fd = (terms(x + d)[0] - terms(x - d)[0]) / (2 * h)
        assert -f[i, a] == pytest.approx(fd, rel=1e-5, abs=1e-9)


def test_energy_conserved_constraints_kept_and_resume(tmp_path, m4):
    base = ["--model", m4, "--equil-ps", "0.08", "--temperature", "30", "--dt", "2", *FAST]
    base += ["--relax-steps", "10", "--every", "8", "--checkpoint-every", "16"]
    base += ["--frame-every", "16"]
    one = slot.main(["--out", str(tmp_path / "a"), "--ps", "0.096", *base])
    run = "M4_x1_seed0"
    slot.main(["--out", str(tmp_path / "b"), "--ps", "0.04", *base])  # 20 steps, ends at 24
    assert (tmp_path / "b" / run / "checkpoint.pkl").exists()
    slot.main(["--out", str(tmp_path / "b"), "--ps", "0.096", *base])
    a, b = common.read_log(tmp_path / "a" / run), common.read_log(tmp_path / "b" / run)
    assert len(a) == len(b) == 6 and a[:3] == b[:3]  # equal up to the checkpoint
    for x, y in zip(a, b, strict=True):  # then a fresh neighbour list changes the rounding
        assert x == pytest.approx(y, rel=1e-9, abs=1e-12)
    assert one["max_abs_e_change_meV_per_atom"] < 0.05
    assert max(abs(r["dy"]) + abs(r["dz"]) for r in a) < 1e-10
    assert max(abs(r[k]) for r in a for k in ("tilt", "roll", "yaw")) < 0.5
    assert a[-1]["dx"] != 0
    first, last = (Trajectory(tmp_path / "a" / run / "traj.traj")[i] for i in (0, -1))
    walls = first.get_tags() > 0
    assert np.array_equal(first.positions[walls], last.positions[walls])


def test_runs_share_the_relaxed_start(tmp_path, m4):
    run = ["--out", str(tmp_path), "--model", m4, "--height", "8", "--ps", "0.032"]
    run += ["--equil-ps", "0.032", "--relax-steps", "10", "--every", "8", *FAST]
    one = slot.main(run)
    half = slot.main([*run, "--strength", "0.5"])
    assert len(list(tmp_path.glob("start_*.npz"))) == 1 and "fmax_relaxed" in one["start"]
    assert half["start"]["start_file"] == one["start"]["start_file"]
    assert "fmax_relaxed" not in half["start"]  # read, not relaxed again
    runs = [tmp_path / k for k in ("M4_x1_seed0", "M4_x0.5_seed0")]
    a, b = (pickle.loads((r / "checkpoint.pkl").read_bytes())["x_ref"] for r in runs)
    assert np.array_equal(a, b)
    a, b = (common.read_log(r)[0] for r in runs)
    assert a["dx"] == pytest.approx(b["dx"], abs=1e-5) and a["drive"] != b["drive"]
