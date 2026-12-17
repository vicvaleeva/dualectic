"""One script per table or quoted number of the manuscript, listed in manifest.toml.

Every script NAME has run() -> dict[str, float], which computes its values, writes its outputs
under paper/generated/ and returns the values by key; "python -m scripts.paper.NAME" prints them.
"python -m scripts.paper.run_all" checks them all.

The mathematics that only the manuscript needs is in truncation.py and radial_error.py; everything
else comes from the dualectic package, which never imports this one.
"""

import json
from pathlib import Path

GENERATED = Path(__file__).resolve().parents[2] / "paper" / "generated"


def write_json(name: str, values: dict[str, float]) -> None:
    """Write the values of a script at full precision to paper/generated/NAME.json."""
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / f"{name}.json").write_text(json.dumps(values, indent=1) + "\n")


def show(values: dict[str, float]) -> None:
    """Print one value per line, at full precision."""
    for key, value in values.items():
        print(f"{key} {value!r}")
