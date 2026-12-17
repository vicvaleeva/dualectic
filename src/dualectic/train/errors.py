"""Errors of a trained model on labelled structures, per group, next to the trivial baseline.

    python -m dualectic.train evaluate MODEL.pt FILE.xyz [FILE.xyz ...] [--device cuda:0]

RMSE of the energy per atom (meV/atom), the force components (meV/Angstrom) and the stress
components (meV/Angstrom^3); the baseline is e0 with zero forces and stress. One JSON line and
one table per file.
"""

import argparse
import json
import math
from collections.abc import Sequence

import torch

from dualectic.model import Dualectic
from dualectic.train import cli, core, data


def errors_by_group(
    model: Dualectic | None, frames: Sequence[core.Frame], e0: torch.Tensor
) -> dict[str, dict[str, float]]:
    """RMSE per group and over all frames (core.frame_errors) in meV units, and frame counts."""
    rows: dict[str, list] = {}
    for f in frames:
        x = core.frame_errors(model, f, e0)
        for key in (f.group, "all"):
            rows.setdefault(key, []).append(x)
    out = {}
    for key, xs in sorted(rows.items()):
        stress = [x[3] for x in xs if not math.isnan(x[3])]
        out[key] = {
            "frames": len(xs),
            "e": 1000 * math.sqrt(sum(x[0] ** 2 for x in xs) / len(xs)),
            "f": 1000 * math.sqrt(sum(x[1] for x in xs) / sum(x[2] for x in xs)),
            "s": 1000 * math.sqrt(sum(stress) / (9 * len(stress))) if stress else math.nan,
        }
    return out


def table(title: str, rows: dict[str, dict[str, float]]) -> None:
    print(title)
    print(f"{'group':28s}{'frames':>8s}{'E meV/at':>10s}{'F meV/A':>10s}{'S meV/A3':>10s}")
    for key, r in rows.items():
        print(f"{key:28s}{r['frames']:8d}{r['e']:10.2f}{r['f']:10.1f}{r['s']:10.2f}")


def report(name: str, model: Dualectic, frames: Sequence[core.Frame], e0: torch.Tensor) -> dict:
    """Errors of model and baseline on frames, printed as JSON and tables."""
    result = {
        "model": errors_by_group(model, frames, e0),
        "baseline": errors_by_group(None, frames, e0),
    }
    print(json.dumps({"set": name, **result}))
    table(f"{name}: model", result["model"])
    table(f"{name}: baseline", result["baseline"])
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m dualectic.train evaluate", description=__doc__.splitlines()[0]
    )
    p.add_argument("model", help="model file of train.save (best.pt)")
    p.add_argument("files", nargs="+", help="labelled structures, any file ase.io.read reads")
    cli.add_key_options(p)
    p.add_argument("--device", default="cpu", help="device of the model, e.g. cuda:0")
    p.add_argument("--threads", type=int, default=1, help="threads of this process")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    model, species, e0, _ = core.load(a.model, a.device)
    keys = cli.keys_of(a) | {"device": a.device}
    for path in a.files:
        report(path, model, data.read(path, species, a.format, **keys), e0)


if __name__ == "__main__":
    main()
