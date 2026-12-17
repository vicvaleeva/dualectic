"""The two accuracy checks of the paragraph "Accuracy" of Appendix app:radial_test.

finer_COL: |relative change| of rho_rad(a0, a0, 0) for the parameters of the first row of Table
tab:radial under the finer rule (860 radii, 72 x 144 directions). frames: the largest relative
difference between the maximum of Eq. eq:max_frames and the largest ratio over 40 000 random
rotations and all indices, over four pairs of centres and two parameter sets. Writes
paper/generated/radial_checks.json.
"""

import json
import time

import torch

from dualectic.decomposition.basis import RadialBasis
from scripts.paper import GENERATED
from scripts.paper.radial_error import (
    FINE_RULE,
    Rule,
    centres,
    components,
    frame_max,
    radial_matrix,
    random_frames_max,
)
from scripts.paper.tab_radial import COLUMNS, ROWS

TRIPLES = ((1.0, 1.0, 0.0), (1.0, 0.75, 45.0), (2.0, 2.0, 30.0), (0.5, 0.25, 135.0))
FRAME_ROWS = ("ref", "q144")


def _rho(triple: tuple[float, float, float], basis: RadialBasis, rule: Rule) -> float:
    comp = components(*centres(*triple), basis.l_max, rule)
    return frame_max(radial_matrix(comp, basis).numpy(), comp.n.numpy())


def run() -> dict[str, float]:
    torch.set_num_threads(2)
    start = time.perf_counter()
    ref = ROWS["ref"][0]
    values, detail = {}, {}
    for c, a0 in COLUMNS.items():
        coarse, fine = (_rho((a0, a0, 0.0), ref, rule) for rule in (Rule(), FINE_RULE))
        detail[f"rho_ref_{c}"] = {"rule": coarse, "fine_rule": fine}
        values[f"finer_{c}"] = abs(fine / coarse - 1)
    frames = []
    for triple in TRIPLES:
        comp = components(*centres(*triple))
        n = comp.n.numpy()
        for row in FRAME_ROWS:
            g = radial_matrix(comp, ROWS[row][0]).numpy()
            best, sampled = frame_max(g, n), random_frames_max(g, n)
            detail[f"frames_{row}_{triple}"] = {"nelder_mead": best, "random": sampled}
            frames.append(abs(sampled / best - 1))
    values["frames"] = max(frames)
    record = {"values": values, "detail": detail, "seconds": time.perf_counter() - start}
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "radial_checks.json").write_text(json.dumps(record, indent=1) + "\n")
    return values


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key} {value:.6g}")
