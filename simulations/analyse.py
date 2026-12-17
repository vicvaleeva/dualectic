"""Analysis of finished runs.

liquid RUN: one run of simulations.phosphorus. Block averages of the log after --skip-ps
(pressure, energy, temperature and the temperatures of translation, rotation and vibration of the
molecules), g(r) of the atoms and of the centres of the starting molecules, the share of intact
starting P4 molecules and, with --model, the energy and pressure of each ring order on the same
frames (mean and standard error over frames, and the orders above 2 together). Writes
RUN/analysis.json, RUN/rdf.csv and RUN/rdf_centres.csv.

outcomes DIR: the summary.json of every ribbon_box or slot run below DIR, counted per folder,
model order and strength: runs, the share of each outcome and its mean and largest time. Writes
DIR/outcomes.csv.

    python -m simulations.analyse liquid RUN --skip-ps 5 --model FILE
    python -m simulations.analyse outcomes DIR
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import Trajectory

from dualectic import Calculator
from simulations import analysis, common

LOG_COLUMNS = ("pressure", "e_pot", "temperature", "t_trans", "t_rot", "t_vib")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    liq = sub.add_parser("liquid", help="one liquid run")
    liq.add_argument("run", type=Path, help="run directory of simulations.phosphorus")
    liq.add_argument("--model", type=Path, help="model file of the run: ring-order shares")
    liq.add_argument("--skip-ps", type=float, default=5.0, help="left out at the beginning")
    liq.add_argument("--r-max", type=float, default=10.0)
    liq.add_argument("--max-frames", type=int, default=50, help="frames for g(r) and P4")
    liq.add_argument("--order-frames", type=int, default=50, help="frames for the ring orders")
    liq.add_argument("--device", default="cpu")
    liq.add_argument("--dtype", choices=list(common.DTYPES), default="float64")
    liq.add_argument("--threads", type=int, default=0)
    out = sub.add_parser("outcomes", help="outcomes of ribbon_box or slot runs")
    out.add_argument("dir", type=Path, help="searched recursively for summary.json")
    return p


def save(path: Path, columns: dict) -> None:
    """Columns of equal length as CSV with a header."""
    names = list(columns)
    data = np.column_stack([columns[k] for k in names])
    np.savetxt(path, data, delimiter=",", header=",".join(names), comments="")


def liquid(args: argparse.Namespace) -> dict:
    """Analysis of one liquid run (module docstring)."""
    run = args.run
    log = common.read_log(run)
    rows = [r for r in log if r["time_fs"] > args.skip_ps * 1000]
    with Trajectory(run / "traj.traj") as t:
        frames = [t[i] for i in range(len(t))]
    frame_fs = log[-1]["time_fs"] / len(frames)  # frames at a fixed stride
    frames = frames[int(round(args.skip_ps * 1000 / frame_fs)) :]
    if not rows or not frames:
        raise SystemExit(f"{run}: no log rows or frames after --skip-ps {args.skip_ps}")
    result: dict = {"rows": len(rows)}
    for key in (k for k in LOG_COLUMNS if k in rows[0]):  # runs without the mode temperatures
        result[key] = analysis.block_average(np.array([r[key] for r in rows]))
    sample = frames[:: max(1, len(frames) // args.max_frames)]
    tags = frames[0].get_tags()
    groups = [np.flatnonzero(tags == k) for k in np.unique(tags)]
    result.update(frames=len(sample), frame_fs=frame_fs, atoms=len(frames[0]))
    r, g = analysis.rdf(sample, args.r_max, 200)
    rc, gc = analysis.rdf(analysis.centre_frames(sample, groups), args.r_max, 100)
    save(run / "rdf.csv", {"r": r, "g": g})
    save(run / "rdf_centres.csv", {"r": rc, "g": gc})
    result["p4_intact"] = float(np.mean([analysis.p4_intact(a, groups) for a in sample]))
    if args.model is not None:
        model, species = common.load_model(args)
        picks = frames[:: max(1, len(frames) // args.order_frames)][: args.order_frames]
        series = analysis.order_series(Calculator(model, species=species), picks)
        root = np.sqrt(len(picks))

        def stats(e: np.ndarray, p: np.ndarray) -> dict:
            err = (lambda x: x.std(ddof=1) / root) if len(picks) > 1 else (lambda x: np.nan)
            return {"energy": [e.mean(), err(e)], "pressure": [p.mean(), err(p)]}

        result["order_frames"] = len(picks)
        result["orders"] = {n: stats(e, p) for n, (e, p) in series.items()}
        above = [v for n, v in series.items() if n >= 3]
        if above:  # sums over the orders above 2 on the same frames
            result["orders_above_2"] = stats(*(sum(v[i] for v in above) for i in (0, 1)))
    common.write_json(run / "analysis.json", result)
    return result


def outcomes(folder: Path) -> list[dict]:
    """Rows (folder, variant, strength, outcome, runs, count, share, mean and largest time_ps)
    from the summary.json files of ribbon_box or slot runs below folder."""
    groups: dict = defaultdict(list)
    for path in sorted(folder.rglob("summary.json")):
        s = json.loads(path.read_text())
        if "outcome" in s:
            key = (str(path.parent.parent.relative_to(folder)), s["variant"], s["strength"])
            groups[key].append(s)
    rows = []
    for (where, variant, strength), runs in sorted(groups.items()):
        for name in sorted({s["outcome"] for s in runs}):
            times = [s["time_ps"] for s in runs if s["outcome"] == name]
            rows.append(
                dict(folder=where, variant=variant, strength=strength, outcome=name,
                     runs=len(runs), count=len(times), share=len(times) / len(runs),
                     mean_time_ps=float(np.mean(times)), max_time_ps=float(np.max(times)))
            )  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> dict | list[dict]:
    args = parser().parse_args(argv)
    if args.what == "outcomes":
        rows = outcomes(args.dir)
        with open(args.dir / "outcomes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["folder"])
            w.writeheader()
            w.writerows(rows)
        print((args.dir / "outcomes.csv").read_text(), end="")
        return rows
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    result = liquid(args)
    print(result)
    return result


if __name__ == "__main__":
    main()
