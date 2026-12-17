"""Table tab:angular: the bound theta_L(eta |a|) of Lemma lem:angular(i), in per cent.

Writes paper/generated/tab_angular.tex, the four rows of the table body in the formatting of the
manuscript (two significant digits; "<10^{-6}" below 1e-6 per cent), and tab_angular.json.
"""

import math

from scripts.paper import GENERATED, show, write_json
from scripts.paper.truncation import theta

DISTANCES = {"05": 0.5, "1": 1.0, "2": 2.0, "4": 4.0}  # eta |a|, by the label of the key
DEGREES = (2, 4, 6, 8, 12, 16)


def _cell(percent: float) -> str:
    if percent < 1e-6:
        return "$<10^{-6}$"
    decimals = max(0, 1 - math.floor(math.log10(percent)))
    return f"${percent:.{decimals}f}$"


def run() -> dict[str, float]:
    values = {
        f"theta_t{label}_L{L}": 100 * theta(L, t) for label, t in DISTANCES.items() for L in DEGREES
    }
    rows = [
        f"$\\eta|\\ba|={t:g}$ & "
        + " & ".join(_cell(values[f"theta_t{label}_L{L}"]) for L in DEGREES)
        + "\\\\\n"
        for label, t in DISTANCES.items()
    ]
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "tab_angular.tex").write_text("".join(rows))
    write_json("tab_angular", values)
    return values


if __name__ == "__main__":
    show(run())
