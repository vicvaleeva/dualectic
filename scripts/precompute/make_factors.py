"""Fit the weighted CP factors of the shipped coefficients for the ring orders 3 and 4.

Writes them with their provenance to one file in src/dualectic/data/ (read by
dualectic.decomposition.compress.load).

    python scripts/precompute/make_factors.py --rank 16 [--l-max 8] [--order-3-rank 16]
        [--seed 0] [--threads 2]

Order 4: rank 2 --rank in the channel (0, 0, 0) and --rank elsewhere; order 3: --order-3-rank in
every channel. The file is named by --rank; the radial parameters are those of the reference
basis (first row of Table tab:radial).
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
import torch

import dualectic.decomposition.compress as compress_module
from dualectic.decomposition import coefficients
from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.compress import Fit, compress, label, save, stars


def _git(*args: str) -> str | None:
    """Output of a git command; None outside a git checkout."""
    run = subprocess.run(["git", *args], capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks_of(basis: RadialBasis, rank: int, order_3_rank: int) -> dict[int, list[int]]:
    """The ranks per channel: order 4 twice rank in (0, 0, 0) and rank elsewhere, order 3
    order_3_rank everywhere."""
    return {
        3: [order_3_rank] * len(channels(3, basis.l_max)),
        4: [2 * rank if ch.degrees == (0, 0, 0) else rank for ch in channels(4, basis.l_max)],
    }


def record(
    basis: RadialBasis,
    rank: int,
    seed: int,
    threads: int,
    ranks: dict[int, list[int]],
    fits: dict[int, list[Fit]],
    seconds: dict[int, float],
) -> dict:
    """The provenance stored with a set: coefficient table (sha256), source of compress.py
    (sha256), fit parameters, ranks, and per channel the weighted error, steps and convergence."""
    chans = {order: channels(order, basis.l_max) for order in fits}

    def per_channel(order: int, values: list) -> dict:
        return {label(ch): v for ch, v in zip(chans[order], values, strict=True)}

    def summary(order: int) -> dict:
        errors = sorted(f.error for f in fits[order])
        steps = [f.steps for f in fits[order]]
        worst = max(zip(fits[order], chans[order], strict=True), key=lambda x: x[0].error)[1]
        return {
            "error_median": statistics.median(errors),
            "error_p90": errors[int(0.9 * (len(errors) - 1))],
            "error_max": errors[-1],
            "error_max_channel": label(worst),
            "steps_median": statistics.median(steps),
            "steps_max": max(steps),
            "capped": sum(not f.converged for f in fits[order]),
        }

    table = coefficients._path(basis)
    source = Path(compress_module.__file__).resolve()
    return {
        "basis": dataclasses.asdict(basis),
        "coefficients": (
            "dualectic.decomposition.coefficients.load (assigned kernel, units eta = 1)"
        ),
        "coefficients_file": table.name,
        "coefficients_sha256": _sha256(table),
        "compress_sha256": _sha256(source),
        "compress_git_status": _git("status", "--porcelain", "--", str(source)),
        "metric": "G_l of Eq. eq:metric, depths 0, 0.25, .., 10, rho = 1",
        "rank": rank,
        "ranks": {order: per_channel(order, rs) for order, rs in ranks.items()},
        "stars": {order: stars(order, basis.l_max, rs) for order, rs in ranks.items()},
        "seed": seed,
        "fit": {
            "starts": compress_module._STARTS,
            "sweeps": compress_module._SWEEPS,
            "steps": compress_module._STEPS,
            "trials": compress_module._TRIALS,
            "ridge": compress_module._RIDGE,
            "angle": compress_module._ANGLE,
        },
        "weighted_errors": {o: per_channel(o, [f.error for f in fs]) for o, fs in fits.items()},
        "steps": {o: per_channel(o, [f.steps for f in fs]) for o, fs in fits.items()},
        "converged": {o: per_channel(o, [f.converged for f in fs]) for o, fs in fits.items()},
        "summary": {order: summary(order) for order in fits},
        "git_head": _git("rev-parse", "HEAD"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "threads": threads,
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "seconds": seconds,
    }


def write(basis: RadialBasis, rank: int, fits: dict[int, list[Fit]], provenance: dict) -> None:
    """Save the set with compress.save and print its provenance but the per-channel tables."""
    path = save(
        basis, rank, {o: [f.factors for f in fs] for o, fs in fits.items()}, json.dumps(provenance)
    )
    shown = ("weighted_errors", "steps", "converged", "ranks")
    print(json.dumps({k: v for k, v in provenance.items() if k not in shown}, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--l-max", type=int, default=8)
    parser.add_argument("--order-3-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    basis = RadialBasis(l_max=args.l_max)
    ranks = ranks_of(basis, args.rank, args.order_3_rank)
    fits, seconds = {}, {}
    for order in (3, 4):
        start = time.perf_counter()
        fits[order] = compress(order, basis, ranks[order], args.seed)
        seconds[order] = round(time.perf_counter() - start, 1)
        print(f"order {order}: {len(fits[order])} channels in {seconds[order]} s", flush=True)
    write(
        basis,
        args.rank,
        fits,
        record(basis, args.rank, args.seed, args.threads, ranks, fits, seconds),
    )


if __name__ == "__main__":
    main()
