"""Compute the coefficients of the assigned kernel for the ring orders 3 and 4.

Writes them with their provenance to one file, by default the shipped one in src/dualectic/data/
(read by dualectic.decomposition.coefficients.load).

    python scripts/precompute/make_coefficients.py [--q 1.25] [--n-s 13] [--p-h 3]
        [--l-max 8] [--out FILE.npz]

The defaults are the reference parameters (first row of Table tab:radial). The self-check is the
largest change of the coefficients under reversal of the ring, relative to their largest entry.
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy
import torch

import dualectic.decomposition.coefficients as coefficients
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import Quadrature, compute, reverse, save


def _git(*args: str) -> str | None:
    """Output of a git command; None outside a git checkout."""
    run = subprocess.run(["git", *args], capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--q", type=float, default=1.25)
    parser.add_argument("--n-s", type=int, default=13)
    parser.add_argument("--p-h", type=int, default=3)
    parser.add_argument("--l-max", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None, help="default: the shipped file")
    args = parser.parse_args()
    basis = RadialBasis(args.q, args.n_s, args.p_h, args.l_max)

    start = time.perf_counter()
    tables = {n: compute(n, basis) for n in (3, 4)}
    seconds = time.perf_counter() - start
    defect = {
        n: max(
            (r - c).abs().max().item() for r, c in zip(reverse(n, cs, basis.l_max), cs, strict=True)
        )
        / max(c.abs().max().item() for c in cs)
        for n, cs in tables.items()
    }
    src = Path(coefficients.__file__).resolve().parent
    modules = ("coefficients", "angular", "basis", "coupling", "patterns")
    sources = [src / f"{m}.py" for m in modules]
    provenance = {
        "basis": dataclasses.asdict(basis),
        "orders": sorted(tables),
        "kernel": "assigned kernel psi_n^lambda (Definition def:kept), units eta = 1",
        "quadrature": dataclasses.asdict(Quadrature())
        | {"panels": "r, u: 0.25 on [0, 6], 0.5 on [6, r_max]; k: 0.125 on [0, k_max]"},
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_sources": _git("status", "--porcelain", "--", *map(str, sources)),
        "sources_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mpmath": mpmath.__version__,
        "torch": torch.__version__,
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "self_check_reversal": defect,
    }
    path = save(basis, tables, json.dumps(provenance), args.out)
    print(json.dumps(provenance, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
