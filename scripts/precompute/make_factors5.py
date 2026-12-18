"""Fit the weighted CP factors of ring order 5 and write them with their provenance.

    python scripts/precompute/make_factors5.py fit OUT --rank 12 [--l-max 4] [--seed 0]
        [--shard 0/1] [--device cpu] [--threads 2]
    python scripts/precompute/make_factors5.py assemble OUT --rank 12 [--l-max 4] [--seed 0]

fit: for every tuple of degrees (l1, l2, l3, l4), the coefficients of the assigned kernel
(coefficients.order5 with patterns.weights(5)) are fitted channel by channel by compress.fit
in the metric of Eq. eq:metric, at rank --rank and twice it in (0, 0, 0, 0; 0). A tuple and its
reversal form an orbit: where the coefficients of the reversal equal those of the tuple reversed
(times the sign of coefficients.reverse) to 1e-12 of their largest entry, the reversed channel
takes the reversed factors; otherwise it is fitted too. Every tuple gives one result file in
the directory OUT, written atomically; a rerun skips finished tuples and stops at a result made
with other parameters.

Orbits are taken in tiles by (l1, l4) with a fresh Order5 per tile, to bound memory. --shard i/n
takes the i-th of n contiguous runs of orbits (one per task of a job array); fits run on one
thread, so results depend on neither sharding nor --threads.

assemble: checks all tuples and writes factors5_*_r{rank}.npz to the directory $DUALECTIC_DATA
if set, else into the package (compress.save); compress.load(5, ..) and Dualectic(n_max=5,
rank5=rank) read it from there. A file made at l_max serves every smaller l_max.
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import torch

import dualectic
from dualectic.decomposition import coefficients, compress
from dualectic.decomposition.angular import channel_labels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import Order5, Quadrature, order5
from dualectic.decomposition.compress import fit, label, metric, save
from dualectic.decomposition.patterns import weights

Degrees = tuple[int, int, int, int]
_SOURCES = ("coefficients", "angular", "basis", "coupling", "patterns", "compress")
_FIRST = "0_0_0_0_L0"  # the channel fitted at twice the rank


def _git(*args: str) -> str | None:
    """Output of a git command in the clone; None outside a git checkout."""
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(["git", *args], capture_output=True, text=True, cwd=root)
    return run.stdout.strip() if run.returncode == 0 else None


def _sources() -> dict[str, str]:
    """sha256 of the package sources that determine the factors, and of this script."""
    files = [Path(dualectic.__file__).parent / "decomposition" / f"{m}.py" for m in _SOURCES] + [
        Path(__file__)
    ]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def meta(basis: RadialBasis, rank: int, seed: int) -> dict:
    """The parameters that a result must share with the run that uses it."""
    return {"basis": dataclasses.asdict(basis), "rank": rank, "seed": seed}


def orbits(l_max: int) -> list[Degrees]:
    """The tuples d of channel_labels(5, l_max) with d <= its reversal, in the order of the tiles
    (l1, l4), then of d."""
    tuples = sorted({d for d, _ in channel_labels(5, l_max)})
    return sorted((d for d in tuples if d <= d[::-1]), key=lambda d: (d[0], d[3], d))


def shard(l_max: int, i: int, n: int) -> list[Degrees]:
    """The i-th of n contiguous runs of orbits(l_max), cut at equal numbers of channels: an orbit
    belongs to the run in which the middle of its channels falls."""
    count: dict[Degrees, int] = {}
    for d, _ in channel_labels(5, l_max):
        count[d] = count.get(d, 0) + 1
    work = [(d, count[d] * (1 if d == d[::-1] else 2)) for d in orbits(l_max)]
    total, done, out = sum(c for _, c in work), 0, []
    for d, c in work:
        if i <= n * (done + c / 2) / total < i + 1:
            out.append(d)
        done += c
    return out


def _file(out: Path, d: Degrees) -> Path:
    return out / ("d_" + "_".join(map(str, d)) + ".pt")


def _write(path: Path, result: dict) -> None:
    """torch.save to a temporary file of this process renamed into place, so that a file is
    complete or absent, also when two processes write the same result at once."""
    handle, part = tempfile.mkstemp(suffix=".part", dir=path.parent)
    with os.fdopen(handle, "wb") as f:
        torch.save(result, f)
    os.replace(part, path)


def _read(path: Path, expected: dict) -> dict:
    result = torch.load(path)
    if result["meta"] != expected:
        raise SystemExit(f"{path} was made with other parameters: use a new directory")
    return result


def _fit_tuple(
    tables: Order5, d: Degrees, cs: list, metrics: list, rank: int, seed: int, which: range | list
) -> dict[str, dict]:
    """compress.fit of the channels which of d, coefficients cs, on one thread: factors on the CPU,
    error, steps, convergence, time."""
    out = {}
    threads = torch.get_num_threads()
    for i in which:
        ch, c = tables.channels[d][i], cs[i]
        start = time.perf_counter()
        name = label(ch)
        r = 2 * rank if name == _FIRST else rank
        torch.set_num_threads(1)
        try:
            f = fit(c, [metrics[l] for l in d], r, compress._seed(seed, 5, ch))
        finally:
            torch.set_num_threads(threads)
        out[name] = {
            "factors": [u.cpu() for u in f.factors],
            "error": f.error,
            "steps": f.steps,
            "converged": f.converged,
            "seconds": round(time.perf_counter() - start, 2),
            "reversed": False,
        }
    return out


def _reversed(tables: Order5, d: Degrees, cs: list, fits: dict, cr: list) -> dict[str, dict]:
    """The reversed channels of d with d's factors reversed, where their coefficients cr equal
    those of d reversed to 1e-12 of the largest entry; each entry records that defect."""
    out = {}
    for ch, c, rch, r in zip(tables.channels[d], cs, tables.channels[d[::-1]], cr, strict=True):
        sign = (ch.dense().permute(3, 2, 1, 0) * rch.dense()).sum()
        defect = float((sign * c.permute(3, 2, 1, 0) - r).abs().max() / r.abs().max())
        if defect <= 1e-12:
            us = fits[label(ch)]["factors"][::-1]
            sign = sign.to(us[0])
            out[label(rch)] = fits[label(ch)] | {
                "factors": [sign * us[0], *us[1:]],
                "seconds": 0.0,
                "reversed": True,
                "defect": defect,
            }
    return out


def run(
    out: Path, basis: RadialBasis, rank: int, seed: int, part: tuple[int, int], device: str
) -> None:
    """Fit the orbits of shard part = (i, n) that are not done, one result file per tuple."""
    expected, sources = meta(basis, rank, seed), _sources()
    todo = shard(basis.l_max, *part)
    lam = weights(5)
    metrics = [metric(l, basis, device=device) for l in range(basis.l_max + 1)]
    start, tile, tables = time.perf_counter(), None, None
    for k, d in enumerate(todo):
        files = [_file(out, d), _file(out, d[::-1])]
        if all(f.exists() for f in files):
            for f in files:
                _read(f, expected)
            continue
        if tile != (d[0], d[3]):
            tables, tile = None, (d[0], d[3])
            tables = Order5(basis, device=device)
        t = time.perf_counter()
        cs = order5(tables, d, lam)
        if files[0].exists():
            fits = _read(files[0], expected)["channels"]
        else:
            fits = _fit_tuple(tables, d, cs, metrics, rank, seed, range(len(cs)))
            _write(files[0], {"meta": expected, "sources": sources, "channels": fits})
        if d != d[::-1] and not files[1].exists():
            rev = d[::-1]
            cr = order5(tables, rev, lam)
            done = _reversed(tables, d, cs, fits, cr)
            missing = [i for i, ch in enumerate(tables.channels[rev]) if label(ch) not in done]
            refit = _fit_tuple(tables, rev, cr, metrics, rank, seed, missing)
            ordered = {label(ch): (done | refit)[label(ch)] for ch in tables.channels[rev]}
            _write(files[1], {"meta": expected, "sources": sources, "channels": ordered})
        errors = [x["error"] for x in fits.values()]
        # ru_maxrss is in bytes on macOS and in KiB on Linux
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss / 2**30 if sys.platform == "darwin" else rss / 2**20
        print(
            f"shard {part[0]}/{part[1]} orbit {k + 1}/{len(todo)} {d}: {len(fits)} channels, "
            f"largest error {max(errors):.2e}, {time.perf_counter() - t:.1f} s; "
            f"elapsed {time.perf_counter() - start:.0f} s, peak RSS {rss:.2f} GiB",
            flush=True,
        )


def _summary(entries: list[dict]) -> dict:
    errors = sorted(e["error"] for e in entries)
    return {
        "error_median": statistics.median(errors),
        "error_p90": errors[int(0.9 * (len(errors) - 1))],
        "error_max": errors[-1],
        "steps_median": statistics.median(e["steps"] for e in entries),
        "steps_max": max(e["steps"] for e in entries),
        "capped": sum(not e["converged"] for e in entries),
        "reversed": sum(e["reversed"] for e in entries),
        "fit_seconds": round(sum(e["seconds"] for e in entries), 1),
        "reversal_defect_max": max(e.get("defect", 0.0) for e in entries),
    }


def assemble(out: Path, basis: RadialBasis, rank: int, seed: int) -> Path:
    """Write the factors of every channel of channel_labels(5, basis.l_max) from the results in
    out, with their provenance, by compress.save; its path."""
    expected = meta(basis, rank, seed)
    tuples = sorted({d for d, _ in channel_labels(5, basis.l_max)})
    missing = [d for d in tuples if not _file(out, d).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tuples of degrees are not done, the first {missing[0]}")
    found, sources = {}, {}
    for d in tuples:
        result = _read(_file(out, d), expected)
        found |= result["channels"]
        key = json.dumps(result["sources"], sort_keys=True)
        sources[key] = sources.get(key, 0) + 1
    names = [compress._label(*lab) for lab in channel_labels(5, basis.l_max)]
    entries = [found[n] for n in names]

    def per_channel(key: str) -> dict:
        return {n: e[key] for n, e in zip(names, entries, strict=True)}

    provenance = {
        "basis": dataclasses.asdict(basis),
        "order": 5,
        "kernel": "assigned kernel psi_5^lambda (Definition def:kept), units eta = 1, "
        "coefficients.order5, computed per tuple of degrees and discarded",
        "quadrature": dataclasses.asdict(Quadrature()) | {"panel5": coefficients._PANEL5},
        "metric": "G_l of Eq. eq:metric, depths 0, 0.25, .., 10, rho = 1",
        "rank": rank,
        "ranks": f"{rank} in every channel, {2 * rank} in {_FIRST}",
        "seed": seed,
        "fit": {
            "starts": compress._STARTS,
            "sweeps": compress._SWEEPS,
            "steps": compress._STEPS,
            "trials": compress._TRIALS,
            "ridge": compress._RIDGE,
            "angle": compress._ANGLE,
        },
        "reversal": "a reversed channel gets the reversed factors where its coefficients are "
        "those of the channel reversed to 1e-12 of their largest entry",
        "sources_sha256": [json.loads(k) | {"tuples": n} for k, n in sources.items()],
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_sources": _git("status", "--porcelain", "--", "src/dualectic", "scripts"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "summary": _summary(entries),
        "weighted_errors": per_channel("error"),
        "steps": per_channel("steps"),
        "converged": per_channel("converged"),
        "reversed": per_channel("reversed"),
        "seconds": per_channel("seconds"),
    }
    path = save(basis, rank, {5: [e["factors"] for e in entries]}, json.dumps(provenance))
    print(json.dumps({k: provenance[k] for k in ("basis", "rank", "seed", "summary")}, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("fit", "assemble"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--l-max", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    basis = RadialBasis(l_max=args.l_max)
    if args.step == "fit":
        args.out.mkdir(parents=True, exist_ok=True)
        i, n = map(int, args.shard.split("/"))
        if not 0 <= i < n:
            parser.error(f"--shard i/n needs 0 <= i < n, not {args.shard}")
        run(args.out, basis, args.rank, args.seed, (i, n), args.device)
    else:
        assemble(args.out, basis, args.rank, args.seed)


if __name__ == "__main__":
    main()
