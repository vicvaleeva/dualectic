"""Growth of the series of Eq. eq:shift_rungs (text before Table tab:radial): the sum of the norms
of the terms F_N relative to the norm of the coupling, for centres at 1, 2, 3 per eta."""

from scripts.paper import show, write_json
from scripts.paper.truncation import series_growth


def run() -> dict[str, float]:
    values = {f"growth_t{t}": series_growth(t) for t in (1, 2, 3)}
    write_json("series_growth", values)
    return values


if __name__ == "__main__":
    show(run())
