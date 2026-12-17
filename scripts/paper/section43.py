"""The statements (a) to (c) of Section subsec:parameters, from the values of Table tab:radial.

Reads paper/generated/tab_radial.json (written by scripts.paper.tab_radial) and writes
paper/generated/section43.json.
"""

import json

from scripts.paper import GENERATED
from scripts.paper.tab_radial import ROWS

# (a): one more derivative rung, P_H = 0 to 1, 1 to 2, 2 to 3, for centres within 1/eta
_STEPS = (("ph0", "ph1"), ("ph1", "ph2"), ("ph2", "ref"))


def run() -> dict[str, float]:
    path = GENERATED / "tab_radial.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m scripts.paper.tab_radial first")
    rho = {k.removeprefix("rho_"): v for k, v in json.loads(path.read_text())["values"].items()}
    ratios = [rho[f"{lo}_{c}"] / rho[f"{hi}_{c}"] for lo, hi in _STEPS for c in ("a05", "a1")]
    values = {
        "a_ratio_min": min(ratios),
        "a_ratio_max": max(ratios),
        "b_ratio": rho["ref_a1"] / rho["q120_a1"],
        "b_q144": rho["q144_a1"],
        "c_change": max(abs(rho[f"ns11_{c}"] / rho[f"ns15_{c}"] - 1) for c in ("a05", "a1", "a2")),
        "c_ns9": rho["ns9_a05"] / rho["ref_a05"],
    }
    for row in ("ns11", "ns15", "ns9"):
        values[f"smax_{row}"] = max(s for s, _ in ROWS[row][0].rungs())
    (GENERATED / "section43.json").write_text(json.dumps(values, indent=1) + "\n")
    return values


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key} {value:.6g}")
