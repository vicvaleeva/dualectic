"""Last column of Table tab:radial: the condition number of the Gram matrix of the normalised
basis functions with l = 0 (paragraph "Condition numbers" of Appendix app:radial_test), for the
rows of scripts.paper.tab_radial.ROWS.
"""

from scripts.paper import show, write_json
from scripts.paper.radial_error import condition_number
from scripts.paper.tab_radial import ROWS


def run() -> dict[str, float]:
    values = {f"cond_{row}": condition_number(basis) for row, (basis, _) in ROWS.items()}
    write_json("condition_numbers", values)
    return values


if __name__ == "__main__":
    show(run())
