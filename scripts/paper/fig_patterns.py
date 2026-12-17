"""Figure fig:patterns: the classes of patterns for n = 3 and 4, the number of kept patterns of
each class and their weight, with the panels (a) to (j) of the figure; and the numbers of
classes and of kept patterns for n = 3, ..., 8."""

from dualectic.decomposition.patterns import classes, weights
from scripts.paper import show, write_json

PANELS = {3: "abcd", 4: "efghij"}


def run() -> dict[str, float]:
    values: dict[str, float] = {}
    for n, panels in PANELS.items():
        lam = weights(n)
        values[f"n{n}_classes"] = len(classes(n))
        for panel, cls in zip(panels, classes(n), strict=True):
            kept = [xi for xi in cls if xi in lam]
            values[f"n{n}_kept_{panel}"] = len(kept)
            values[f"n{n}_weight_{panel}"] = float(lam[kept[0]])
    for n in range(3, 9):
        values[f"classes_n{n}"] = len(classes(n))
        values[f"kept_n{n}"] = len(weights(n))
    write_json("fig_patterns", values)
    return values


if __name__ == "__main__":
    show(run())
