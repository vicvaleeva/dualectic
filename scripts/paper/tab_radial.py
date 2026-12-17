"""Table tab:radial, the first row at l_max = 4 (Appendix app:radial_test) and delta_rad(a_0) of
Section subsec:one_variable_error.

Writes paper/generated/tab_radial.tex (the table body) and paper/generated/tab_radial.json (all
values at full precision, with the condition numbers and the run time).
"""

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import torch

from dualectic.decomposition.basis import RadialBasis
from scripts.paper import GENERATED
from scripts.paper.radial_error import condition_number, radial_errors
from scripts.paper.truncation import c_inf, tau2

# The rows of Table tab:radial, in its order, with their labels.
ROWS = {
    "ref": (RadialBasis(), r"$q=1.25$, $\Ns=13$, $\PH=3$"),
    "ph2": (RadialBasis(p_h=2), r"$\PH=2$"),
    "ph1": (RadialBasis(p_h=1), r"$\PH=1$"),
    "ph0": (RadialBasis(p_h=0), r"$\PH=0$"),
    "q120": (RadialBasis(q=1.20, n_s=16), r"$q=1.20$, $\Ns=16$"),
    "q130": (RadialBasis(q=1.30, n_s=11), r"$q=1.30$, $\Ns=11$"),
    "q144": (RadialBasis(q=1.44, n_s=8), r"$q=1.44$, $\Ns=8$"),
    "ns9": (RadialBasis(n_s=9), r"$\Ns=9$"),
    "ns11": (RadialBasis(n_s=11), r"$\Ns=11$"),
    "ns15": (RadialBasis(n_s=15), r"$\Ns=15$"),
}
COLUMNS = {"a05": 0.5, "a1": 1.0, "a2": 2.0}
_RULES = ("ph0", "q144", "ns15")  # rows followed by \midrule
_REF4 = RadialBasis(l_max=4)


def _percent(v: float) -> str:
    """Two significant digits, as printed in the table."""
    return f"{v:#.2g}".rstrip(".")


def _power(v: float) -> str:
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\times 10^{{{int(e)}}}$"


def _tex(values: dict[str, float], cond: dict[str, float]) -> str:
    lines = []
    for row, (_, label) in ROWS.items():
        cells = [f"${_percent(values[f'rho_{row}_{c}'])}$" for c in COLUMNS]
        lines.append(" & ".join([label, *cells, _power(cond[row])]) + r"\\")
        if row in ("ref", *_RULES):
            lines.append(r"\midrule")
    for l in (8, 4):
        cells = [f"${_percent(values[f'ang{l}_{c}'])}$" for c in COLUMNS]
        lines.append(" & ".join([rf"angular error, $\lmax={l}$", *cells, ""]) + r"\\")
    return "\n".join(lines) + "\n"


def run() -> dict[str, float]:
    start = time.perf_counter()
    bases = [b for b, _ in ROWS.values()] + [_REF4]
    # one process per column, one thread each
    with ProcessPoolExecutor(3, initializer=torch.set_num_threads, initargs=(1,)) as ex:
        errors = dict(
            zip(COLUMNS, ex.map(radial_errors, COLUMNS.values(), repeat(bases)), strict=True)
        )
    scale = c_inf(1.0) * math.sqrt(tau2(1.0))
    values = {}
    for k, row in enumerate(ROWS):
        for c, e in errors.items():
            values[f"rho_{row}_{c}"] = 100 * e.rho[k]
    for c, e in errors.items():
        values[f"ang8_{c}"] = 100 * e.ang[0]
        values[f"ang4_{c}"] = 100 * e.ang[-1]
        values[f"rho4_ref_{c}"] = 100 * e.rho[-1]
        values[f"delta_ref_{c}"] = e.delta[0] / scale
    values = {k: float(v) for k, v in values.items()}
    cond = {row: condition_number(b) for row, (b, _) in ROWS.items()}
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "tab_radial.tex").write_text(_tex(values, cond))
    record = {"values": values, "condition_number": cond, "seconds": time.perf_counter() - start}
    (GENERATED / "tab_radial.json").write_text(json.dumps(record, indent=1) + "\n")
    return values


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key} {value:.6g}")
