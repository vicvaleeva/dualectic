"""The degree condition after Table tab:angular: the slope 8 sqrt(ln(4 / eps^2)) of Eq.
eq:degree_for_tolerance at eps = 0.01, and the statement that theta_L(t) exceeds 15 per cent
wherever L <= 3t, in the table and for L = 1, ..., 12.

theta_L is increasing in t (scripts.paper.truncation.theta), so for each L the smallest value over
t >= L/3 is theta_L(L/3).
"""

from scripts.paper import show, write_json
from scripts.paper.tab_angular import DEGREES, DISTANCES
from scripts.paper.truncation import degree_slope, theta


def run() -> dict[str, float]:
    table = [100 * theta(L, t) for t in DISTANCES.values() for L in DEGREES if L <= 3 * t]
    values = {
        "slope": degree_slope(0.01),
        "min_table_pct": min(table),
        "min_theta_pct": min(100 * theta(L, L / 3) for L in range(1, 13)),
    }
    write_json("degree_condition", values)
    return values


if __name__ == "__main__":
    show(run())
