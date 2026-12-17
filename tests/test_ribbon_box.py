"""Tests of simulations/ribbon_box.py: the start geometry, derivatives against finite
differences, the tilt hold, the strength, the shared relaxed start and its model hash, energy
conservation and bit-for-bit resume."""

import copy

import numpy as np
import pytest
import torch

from simulations import common, ribbon_box
from tests.systems import model_file

CPU = ["--device", "cpu", "--threads", "2"]


def test_ribbon_start_gaps_and_counts():
    x = ribbon_box.ribbon(6, 2)
    assert x.shape == (48, 3) and x[:, 2].min() == 0
    ly, lz = ribbon_box.start_lengths(x, 2 * ribbon_box.A, 7.61, 11.0)
    g = ribbon_box.gaps(
        torch.as_tensor(x), torch.tensor([2 * ribbon_box.A, ly, lz], dtype=torch.float64)
    )
    assert g.tolist() == pytest.approx([7.61, 11.0], abs=1e-9)
    assert ly == pytest.approx(32.8584, abs=1e-3)


def test_shape_force_is_the_energy_derivative(tmp_path):
    path = model_file(tmp_path / "m3.pt", 3)
    args = ribbon_box.parser().parse_args(["--out", "unused", "--model", path, *CPU])
    _, model, inputs = ribbon_box.build_model(args)
    terms = ribbon_box.model_terms(model, inputs)
    x = torch.as_tensor(ribbon_box.ribbon(6, 2))
    lengths = torch.tensor([2 * ribbon_box.A, 30.0, 12.0], dtype=torch.float64)
    _, f, ldl = terms(x, lengths)
    h = 1e-4
    for a in (1, 2):
        up, down = lengths.clone(), lengths.clone()
        up[a], down[a] = lengths[a] * (1 + h), lengths[a] * (1 - h)
        fd = (terms(x, up)[0] - terms(x, down)[0]) / (2 * h)
        assert float(ldl[a - 1]) == pytest.approx(float(fd), rel=1e-4, abs=1e-6)
    d = torch.zeros_like(x)
    d[5, 2] = h
    fd = (terms(x + d, lengths)[0] - terms(x - d, lengths)[0]) / (2 * h)
    assert float(-f[5, 2]) == pytest.approx(float(fd), rel=1e-4, abs=1e-7)


def test_tilt_hold_removes_the_rigid_rotation_about_x():
    x0 = torch.as_tensor(ribbon_box.ribbon(6, 2))
    c, r = x0.mean(0), ribbon_box.turn(x0)

    def turned(th: float) -> torch.Tensor:
        rot = torch.tensor([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
        return (x0 - c) @ rot.T + c

    step = (turned(1e-6) - x0).flatten()
    assert float((r.flatten() @ step).abs() / step.norm()) == pytest.approx(1, abs=1e-6)
    assert float(r.sum(0).abs().max()) < 1e-12
    assert ribbon_box.tilt(turned(0.01)) - ribbon_box.tilt(x0) == pytest.approx(0.573, abs=1e-3)


def test_strength_scales_the_order_2_weight_only(m4):
    args = ribbon_box.parser().parse_args(["--out", "u", "--model", m4, "--strength", "0.5"])
    base, model, _ = ribbon_box.build_model(args)
    assert (model.series / base.series).tolist() == pytest.approx([0.5, 1, 1])
    assert float(model.omega0) == float(base.omega0)


def test_runs_share_the_relaxed_start_conserve_energy_and_resume(tmp_path, m4, monkeypatch):
    starts, thermal = [], ribbon_box.thermal_start

    def record(*a):  # copies: the run kicks v in place
        out = thermal(*a)
        starts.append(copy.deepcopy(out))
        return out

    monkeypatch.setattr(ribbon_box, "thermal_start", record)
    start = tmp_path / "start.npz"
    run = ["--model", m4, "--start", str(start), "--periods", "2", "--equil-ps", "0.08"]
    run += ["--every", "4", "--frame-every", "8", "--checkpoint-every", "8", *CPU]
    run += ["--dt", "2", "--fmax", "0.01"]
    one = ribbon_box.main(["--out", str(tmp_path / "a"), "--ps", "0.064", *run])
    assert start.exists()
    d = np.load(start)
    x = torch.as_tensor(d["x"])
    g = ribbon_box.gaps(x, torch.tensor([2 * ribbon_box.A, *d["box"][:2]], dtype=torch.float64))
    assert g.tolist() == pytest.approx([ribbon_box.DY, ribbon_box.DZ], abs=1e-9)
    other = tmp_path / "other.npz"
    np.savez(other, **{**dict(d), "model": "0" * 16})
    args = ribbon_box.parser().parse_args(["--out", "u", *run, "--start", str(other)])
    with pytest.raises(ValueError, match="model"):
        ribbon_box.relaxed_start(None, args)
    half = ribbon_box.main(
        ["--out", str(tmp_path / "a"), "--ps", "0.064", "--strength", "0.5", *run]
    )
    assert half["start"] == one["start"] and (tmp_path / "a" / "M4_x0.5_seed0").is_dir()
    assert all(np.array_equal(a, b) for a, b in zip(*starts[:2], strict=True))
    assert one["max_abs_e_change_meV_per_atom"] < 0.05
    ribbon_box.main(["--out", str(tmp_path / "b"), "--ps", "0.032", *run])
    ribbon_box.main(["--out", str(tmp_path / "b"), "--ps", "0.064", *run])
    a, b = (common.read_log(tmp_path / k / "M4_x1_seed0") for k in "ab")
    assert len(a) == len(b) == 8 and a == b
