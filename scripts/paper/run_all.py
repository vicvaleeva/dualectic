"""Run every script of manifest.toml once, in the order of the manifest, and compare its values.

    python -m scripts.paper.run_all [--only ID [ID ...]] [--skip-slow]

Prints one line per value (item, key, printed value or bound, computed value, ok or MISMATCH) and
exits with status 1 if any value mismatches. A script that is missing or fails makes all of its
values mismatch, with the error in place of the computed value; the other scripts still run.
"""

import argparse
import importlib
import math
import sys
import tomllib
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

MANIFEST = Path(__file__).with_name("manifest.toml")


def load_manifest() -> list[dict]:
    """The items of manifest.toml, in order."""
    return tomllib.loads(MANIFEST.read_text())["item"]


def agrees(spec: dict, value: float) -> bool:
    """Whether a computed value meets a strict bound or its printed string: a decimal within half
    a unit of its last digit ("1.4e4": 500), a fraction ("3/2") exactly."""
    if "below" in spec:
        return value < spec["below"]
    if "above" in spec:
        return value > spec["above"]
    printed = spec["printed"]
    if "/" in printed:
        return Fraction(printed) == Fraction(value)
    p = Decimal(printed)
    half_unit = Decimal(5).scaleb(p.as_tuple().exponent - 1)
    return math.isfinite(value) and abs(Decimal(repr(value)) - p) <= half_unit


def _describe(spec: dict) -> str:
    if "below" in spec:
        return f"< {spec['below']!r}"
    if "above" in spec:
        return f"> {spec['above']!r}"
    return spec["printed"]


def check(items: list[dict]) -> list[tuple[str, str, str, str, bool]]:
    """(item id, key, printed value or bound, computed value, agrees) per value of the items."""
    results: dict[str, dict[str, float] | str] = {}
    for name in dict.fromkeys(item["script"] for item in items):
        try:
            results[name] = importlib.import_module(f"scripts.paper.{name}").run()
        except (Exception, SystemExit) as error:
            results[name] = f"failed: {type(error).__name__}: {error}"
    rows = []
    for item in items:
        result = results[item["script"]]
        for key, spec in item["values"].items():
            if isinstance(result, str):
                computed, ok = result, False
            elif key not in result:
                computed, ok = "failed: key not returned", False
            else:
                computed, ok = repr(result[key]), agrees(spec, result[key])
            rows.append((item["id"], key, _describe(spec), computed, ok))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the numbers of the manuscript.")
    parser.add_argument("--only", nargs="+", metavar="ID", help="check only these items")
    parser.add_argument("--skip-slow", action="store_true", help="skip the slow items")
    args = parser.parse_args(argv)
    items = load_manifest()
    if args.only:
        unknown = set(args.only) - {item["id"] for item in items}
        if unknown:
            parser.error(f"unknown items: {', '.join(sorted(unknown))}")
        items = [item for item in items if item["id"] in args.only]
    if args.skip_slow:
        items = [item for item in items if not item["slow"]]
    rows = check(items)
    for item_id, key, spec, computed, ok in rows:
        print(f"{item_id:<30} {key:<14} {spec:<12} {computed:<24} {'ok' if ok else 'MISMATCH'}")
    bad = sum(not row[4] for row in rows)
    print(f"{len(rows) - bad} of {len(rows)} values ok, {bad} mismatch")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
