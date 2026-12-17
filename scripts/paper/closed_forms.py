"""tau^2 and c_inf at eta = 1 (Theorem thm:near_far, Lemma lem:angular) and the share of tau^2
within 1, 2, 3, 4 per eta of the centre (caption of Figure fig:far_centres), in per cent."""

from scripts.paper import show, write_json
from scripts.paper.truncation import c_inf, tau2, tau2_share


def run() -> dict[str, float]:
    values = {"tau2": tau2(1.0), "c_inf": c_inf(1.0)}
    values |= {f"share_r{r}": 100 * tau2_share(r) for r in (1, 2, 3, 4)}
    write_json("closed_forms", values)
    return values


if __name__ == "__main__":
    show(run())
