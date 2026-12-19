"""Tests of scripts/paper/tab_scaling.py on synthetic records of bench.scaling."""

import json
import math
from pathlib import Path

import pytest

from bench.scaling import L_MAX
from scripts.paper import tab_scaling

GIB = 2**30
UNIT = {"water": 192, "nanotube": 96}


@pytest.mark.parametrize(
    ("x", "digits", "text"),
    [
        (-1.29e-7, 2, r"-1.3\times10^{-7}"),
        (-0.00028382, 2, "-0.00028"),
        (0.0069853, 2, "0.0070"),
        (-0.56995, 3, "-0.570"),
        (1.95079, 2, "2.0"),
        (0.0995, 2, "0.10"),
        (-1.9719, 3, "-1.97"),
    ],
)
def test_significant(x: float, digits: int, text: str):
    assert tab_scaling.significant(x, digits) == text


def reference(system: str, m: int, grid: int, seconds: float, energy: float) -> dict:
    r = {"kind": "reference", "system": system, "m": m, "grid": grid, "status": "ok"}
    n = UNIT[system] * m**3
    r |= {"n_atoms": n, "seconds": seconds, "energy": energy * m**3, "rms_force": 0.002}
    r |= {"k_points": grid**3 // 2}
    r |= {"rings": [1.05 * energy * m**3, -0.1 * energy * m**3, 0.04 * energy * m**3]}
    return r | {"spectral_interval": [-0.6, 0.3], "memory": 80 * GIB}


def timing(system: str, shape: tuple[int, int, int], seconds: float, grid: int = 16) -> dict:
    n = UNIT[system] * math.prod(shape)
    r = {"kind": "timing", "system": system, "m": list(shape), "status": "ok"}
    return r | {"n_atoms": n, "seconds": seconds, "unit_grid": grid}


def model(system: str, m: int, l_max: int, energy: float) -> dict:
    n = UNIT[system] * m**3
    e = energy * m**3
    ref = {"energy": e, "rings": [1.05 * e, -0.1 * e, 0.04 * e]}
    errors = {
        "energy": {"percent": -0.5},
        "truncation": {"percent": -0.51},
        "decomposition": {"percent": 0.01},
        "forces": 1.3,
        "forces_truncation": 1.2,
        "forces_decomposition": 0.5,
    }
    r = {"kind": "model", "system": system, "m": m, "n_atoms": n, "status": "ok"}
    r |= {"setting": {"l_max": l_max}, "seconds": 1e-6 * l_max * n + 0.008}
    r |= {"peak_memory": n * GIB / 1e4, "errors": errors, "reference": ref}
    return r | {"model": {"rings": [1.05 * e * (1 + 1e-6), -0.1 * e, 0.04 * e]}}


def records(system: str) -> list[dict]:
    e = -0.015 * UNIT[system]
    out = [reference(system, 1, g, s, e) for g, s in ((4, 0.5), (8, 3.0), (12, 10.0), (16, 30.0))]
    error = {"energy": [1e-4, 1e-8, 3e-9], "energy_mev_per_atom": [1e-3, 1e-7, 3e-8]}
    error |= {"forces": [1e-2, 1e-5, 1e-6]}
    out[-1]["convergence"] = {"grids": [4, 8, 12, 16], "energy": [1e-4, 1e-8, 3e-9], "error": error}
    out += [reference(system, 2, 8, 120.0, e)]
    out += [{"kind": "reference", "system": system, "m": 4, "grid": 4, "status": "over memory"}]
    out[-1] |= {"predicted": True, "predicted_bytes": 600 * GIB, "memory": 80 * GIB}
    out += [timing(system, (1, 1, 2), 60.0), timing(system, (4, 4, 4), 900.0)]
    out += [{"kind": "timing", "system": system, "m": [2, 4, 4], "status": "over budget"}]
    out[-1]["unit_grid"] = 16
    out += [timing(system, (1, 1, 2), 8.0, 8), timing(system, (2, 2, 2), 15.0, 8)]
    sizes = [(m, l) for m in (1, 2, 4, 8) for l in L_MAX if (m, l) != (8, 8)]
    return out + [model(system, m, l, e) for m, l in sizes]


def test_run(tmp_path: Path):
    paths = {}
    for system in UNIT:
        paths[system] = tmp_path / f"{system}.json"
        paths[system].write_text(json.dumps({"records": records(system)}))
    out = tmp_path / "out"
    v = tab_scaling.run(paths, out)
    assert v["water_same_at_every_size"] == 1.0
    assert v["water_l4_D2"] == pytest.approx(-1.05e-4, rel=1e-6)
    assert v["water_reference_m4_predicted_gib"] == 600
    assert v["nanotube_speedup_max"] == pytest.approx(900.0 / (4e-6 * 6144 + 0.008))
    assert v["water_timing_1x1x2_seconds"] == 60.0 and v["water_timing_1x1x2_atoms"] == 384
    assert "water_timing_2x4x4_seconds" not in v
    assert v["water_l8_atoms_largest"] == 192 * 64
    tex = (out / "tab_errors.tex").read_text()
    assert tex.count(r"\\") == 2 * (len(L_MAX) + 1)
    assert r"water, $T=-0.510$" in tex
    fig = (out / "fig_timing.tex").read_text()
    assert fig.count(r"\addplot") == 2 * (len(L_MAX) + 1)
    assert "(192,30) (384,60) (1536,120) (12288,900)" in fig
    assert v["water_grid4_energy_percent"] == 1e-2 and v["water_grid8_forces_percent"] == 1e-3
    assert v["water_grid8_k_points"] == 256 and "water_grid16_energy_percent" not in v
    assert v["water_grid8_2x2x2_seconds"] == 15.0
    coarse = (out / "fig_timing_grids.tex").read_text().splitlines()
    assert len(coarse) == 4  # grids 8 and 4 of each system; no point on the grid 2
    assert "(192,3) (384,8) (1536,15)}; % water, grid 8" in coarse[0]
    assert "(192,0.5)}; % water, grid 4" in coarse[1]
    grids = (out / "tab_grids.tex").read_text().splitlines()
    assert grids[1].startswith(r"\multicolumn{6}") and len(grids) == 2 * 6
    assert grids[2] == r"$4$ & $32$ & $0.500$ & $0.010$ & $0.0010$ & $1.0$\\"
    assert grids[5] == r"$16$ & $2048$ & $30.0$ & -- & -- & --\\"
    assert json.loads((out / "tab_scaling.json").read_text())["values"] == v
