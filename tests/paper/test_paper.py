"""Tests of scripts/paper: the manifest, run_all's checks, the fast items, Figure fig:patterns
and Section subsec:parameters."""

import importlib
import json
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FAST = ("closed_forms", "tab_angular", "degree_condition", "series_growth", "condition_numbers")
FAST += ("fig_patterns",)
# Printed values that do not reproduce: theta_6(4) is 67.468 per cent, printed 68.
KNOWN_MISMATCHES = {("tab_angular", "theta_t4_L6")}
FIELDS = {"id", "where", "source", "script", "slow", "values"}


@pytest.fixture
def run_all(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("scripts.paper.run_all")


@pytest.fixture
def generated(run_all, monkeypatch, tmp_path):
    """The scripts write into tmp_path, not the tracked paper/generated/."""
    for name in ("scripts.paper", "scripts.paper.tab_angular"):
        monkeypatch.setattr(importlib.import_module(name), "GENERATED", tmp_path)
    return tmp_path


def test_manifest(run_all):
    items = run_all.load_manifest()
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert FIELDS <= item.keys() <= FIELDS | {"output"}
        assert item["source"] in ("manuscript", "extended")
        assert isinstance(item["slow"], bool) and item["values"]
        for spec in item["values"].values():
            assert len(spec) == 1
            ((kind, bound),) = spec.items()
            assert kind in ("printed", "below", "above")
            if kind == "printed":
                Fraction(bound) if "/" in bound else Decimal(bound)
            else:
                assert isinstance(bound, float)
    # order of first item; section43 reads tab_radial's output
    scripts = list(dict.fromkeys(item["script"] for item in items))
    assert scripts.index("tab_radial") < scripts.index("section43")


def test_scripts_have_run(run_all):
    for name in {item["script"] for item in run_all.load_manifest()}:
        if (ROOT / "scripts" / "paper" / f"{name}.py").exists():
            assert callable(importlib.import_module(f"scripts.paper.{name}").run)


def test_agrees(run_all):
    agrees = run_all.agrees
    assert agrees({"printed": "2.0"}, 2.049) and not agrees({"printed": "2.0"}, 2.051)
    assert agrees({"printed": "0.089"}, 0.0885) and not agrees({"printed": "0.089"}, 0.08849)
    assert agrees({"printed": "1.4e4"}, 13682.2) and not agrees({"printed": "1.4e4"}, 13499.0)
    assert agrees({"printed": "26"}, 26.04) and not agrees({"printed": "26.0"}, 26.06)
    assert agrees({"printed": "3/2"}, 1.5) and not agrees({"printed": "3/2"}, 1.5 + 1e-15)
    assert not agrees({"printed": "1.0"}, float("nan"))
    assert agrees({"below": 1e-6}, 9.9e-7) and not agrees({"below": 1.0}, 1.0)
    assert agrees({"above": 15.0}, 15.1) and not agrees({"above": 15.0}, 15.0)


def test_fast_items(run_all, generated):
    items = [item for item in run_all.load_manifest() if item["script"] in FAST]
    assert {item["script"] for item in items} == set(FAST)
    rows = run_all.check(items)
    assert {(row[0], row[1]) for row in rows if not row[4]} == KNOWN_MISMATCHES


def test_missing_script(run_all):
    item = {"id": "x", "script": "no_such_script", "values": {"a": {"printed": "1"}}}
    ((_, key, _, computed, ok),) = run_all.check([item])
    assert (key, ok) == ("a", False) and "ModuleNotFoundError" in computed


def test_command_line(run_all, generated):
    """Exit status 0, 1 in-process; 2 for an unknown item through the -m entry point."""
    assert run_all.main(["--only", "fig_patterns", "series_growth"]) == 0
    assert run_all.main(["--only", "tab_angular"]) == 1
    command = [sys.executable, "-m", "scripts.paper.run_all", "--only", "no_such_item"]
    assert subprocess.run(command, cwd=ROOT, capture_output=True, check=False).returncode == 2


def test_fig_patterns_panels():
    """Kept patterns per class in panel order (a) to (j)."""
    from dualectic.decomposition.patterns import classes, weights

    printed = {
        3: [["<<<"], ["<><"], ["<>>", ">><"], [">>>"]],
        4: [["<<<<"], ["<><<", "<<><"], ["<>><"], ["<><>", "><><"], ["<>>>", ">>><"], [">>>>"]],
    }
    for n, panels in printed.items():
        lam = weights(n)
        kept = [
            {"".join("<" if b else ">" for b in xi) for xi in c if xi in lam} for c in classes(n)
        ]
        assert kept == [set(p) for p in panels]


def test_section43(monkeypatch, tmp_path):
    """Ratios (a) to (c) and the widths s_max."""
    monkeypatch.syspath_prepend(str(ROOT))
    sec = importlib.import_module("scripts.paper.section43")
    monkeypatch.setattr(sec, "GENERATED", tmp_path)
    with pytest.raises(SystemExit, match="tab_radial.json is missing"):
        sec.run()
    rho = {"ref": (0.0085, 0.089, 2.0), "ph2": (0.029, 0.26, 3.4), "ph1": (0.14, 0.79, 5.7)}
    rho |= {"ph0": (0.75, 2.2, 9.5), "q120": (0.0011, 0.016, 0.69), "q144": (0.33, 1.3, 11)}
    rho |= {"ns9": (0.032, 0.10, 2.1), "ns11": (0.0087, 0.091, 2.0), "ns15": (0.0085, 0.088, 2.0)}
    values = {
        f"rho_{r}_{c}": v[k] for r, v in rho.items() for k, c in enumerate(("a05", "a1", "a2"))
    }
    (tmp_path / "tab_radial.json").write_text(json.dumps({"values": values}))
    got = sec.run()
    # (a) lies outside "three to five"
    assert got["a_ratio_min"] == pytest.approx(2.2 / 0.79, rel=1e-15)
    assert got["a_ratio_max"] == pytest.approx(0.75 / 0.14, rel=1e-15)
    assert got["b_ratio"] == pytest.approx(0.089 / 0.016, rel=1e-15)
    assert got["b_q144"] == 1.3
    assert got["c_change"] == pytest.approx(0.091 / 0.088 - 1, rel=1e-12)
    assert got["c_ns9"] == pytest.approx(0.032 / 0.0085, rel=1e-15)
    for row, n_s in (("ns11", 11), ("ns15", 15), ("ns9", 9)):
        assert got[f"smax_{row}"] == pytest.approx(0.5 * 1.25 ** (n_s - 1), rel=1e-15)
