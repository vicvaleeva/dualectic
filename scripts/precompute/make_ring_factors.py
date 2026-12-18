"""Compute and compress the coefficients of a ring order n >= 5 and write the factors.

    python scripts/precompute/make_ring_factors.py fit OUT --order 6 --rank 12 [--l-max 2]
        [--seed 0] [--steps 20000] [--shard 0/1] [--device cpu] [--threads 2]
    python scripts/precompute/make_ring_factors.py assemble OUT --order 6 --rank 12 [--l-max 2]
        [--seed 0] [--steps 20000]

fit: for every tuple of degrees (l_1, .., l_(n-1)), the coefficients of the assigned kernel
(coefficients.ring with patterns.weights(n)) are fitted channel by channel by compress.fit in
the metric of Eq. eq:metric, at rank --rank and twice it in the channel of degrees zero, and
then dropped: only the factors are kept. A tuple and its reversal form an orbit: where the
coefficients of the reversal equal those of the tuple reversed (times a sign) to 1e-12 of their
largest entry, the reversed channel takes the reversed factors; otherwise it is fitted too.
--steps caps the Gauss-Newton steps of each of a fit's three starts: channels that do not
converge run to the cap, which takes most of the time from order 6; a lower cap is faster and
costs little accuracy.
Every tuple gives one result file in the directory OUT, written atomically; a rerun skips
finished tuples and stops at a result made with other parameters.

Orbits are taken in tiles by (l_1, l_(n-1)); the chain functions kept in memory are dropped
between tiles. --shard i/n takes the i-th of n contiguous runs of orbits (one per task of a job
array); fits run on one thread, so results depend on neither sharding nor --threads.

assemble: checks all tuples and writes factors{n}_*_r{rank}.npz to the directory
$DUALECTIC_DATA if set, else into the package (compress.save); compress.load(n, ..) and
Dualectic(n_max=n, rank_high=rank) read it from there. A file made at l_max serves every
smaller l_max.
"""

import argparse
import dataclasses
import datetime
import json
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from dualectic.decomposition import coefficients, compress
from dualectic.decomposition.angular import channel_labels, intermediates, tensor
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import Chains, Quadrature, ring
from dualectic.decomposition.compress import fit, metric, save
from dualectic.decomposition.patterns import weights

Degrees = tuple[int, ...]


def meta(order: int, basis: RadialBasis, rank: int, seed: int, steps: int) -> dict:
    """The parameters that a result must share with the run that uses it."""
    basis = dataclasses.asdict(basis)
    return {"order": order, "basis": basis, "rank": rank, "seed": seed, "steps": steps}


def names(d: Degrees) -> list[str]:
    """Labels of the channels with degrees d, in the order of coefficients.ring."""
    return [compress._label(d, inter) for inter in intermediates(d)]


def orbits(order: int, l_max: int) -> list[Degrees]:
    """The tuples d of channel_labels(order, l_max) with d <= its reversal, in the order of the
    tiles (l_1, l_(n-1)), then of d."""
    tuples = sorted({d for d, _ in channel_labels(order, l_max)})
    return sorted((d for d in tuples if d <= d[::-1]), key=lambda d: (d[0], d[-1], d))


def shard(order: int, l_max: int, i: int, n: int) -> list[Degrees]:
    """The i-th of n contiguous runs of orbits, cut at equal numbers of channels: an orbit
    belongs to the run in which the middle of its channels falls."""
    count: dict[Degrees, int] = {}
    for d, _ in channel_labels(order, l_max):
        count[d] = count.get(d, 0) + 1
    work = [(d, count[d] * (1 if d == d[::-1] else 2)) for d in orbits(order, l_max)]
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
    d: Degrees, cs: list, metrics: list, rank: int, seed: int, steps: int, which: range | list
) -> dict[str, dict]:
    """compress.fit of the channels which of d, coefficients cs, on one thread: factors on the
    CPU, error, steps, convergence, time."""
    out = {}
    threads = torch.get_num_threads()
    for i in which:
        inter, c = intermediates(d)[i], cs[i]
        start = time.perf_counter()
        r = 2 * rank if not any(d) else rank
        torch.set_num_threads(1)
        try:
            channel_seed = compress._seed(seed, len(d) + 1, d, inter)
            f = fit(c, [metrics[l] for l in d], r, channel_seed, steps)
        finally:
            torch.set_num_threads(threads)
        out[compress._label(d, inter)] = {
            "factors": [u.cpu() for u in f.factors],
            "error": f.error,
            "steps": f.steps,
            "converged": f.converged,
            "seconds": round(time.perf_counter() - start, 2),
            "reversed": False,
        }
    return out


def _reversed(d: Degrees, cs: list, fits: dict, cr: list) -> dict[str, dict]:
    """The reversed channels of d with d's factors reversed, where their coefficients cr equal
    those of d reversed to 1e-12 of the largest entry; each entry records that defect."""
    out, flip = {}, tuple(range(len(d) - 1, -1, -1))
    back = intermediates(d[::-1])
    for inter, c in zip(intermediates(d), cs, strict=True):
        r = cr[back.index(inter[::-1])]
        sign = float((tensor(d, inter).transpose(flip) * tensor(d[::-1], inter[::-1])).sum())
        defect = float((sign * c.permute(flip) - r).abs().max() / r.abs().max())
        if defect <= 1e-12:
            name = compress._label(d, inter)
            us = fits[name]["factors"][::-1]
            out[compress._label(d[::-1], inter[::-1])] = fits[name] | {
                "factors": [sign * us[0], *us[1:]],
                "seconds": 0.0,
                "reversed": True,
                "defect": defect,
            }
    return out


def run(
    out: Path,
    order: int,
    basis: RadialBasis,
    rank: int,
    seed: int,
    part: tuple[int, int],
    device: str,
    steps: int = compress._STEPS,
) -> None:
    """Fit the orbits of shard part = (i, n) that are not done, one result file per tuple."""
    expected = meta(order, basis, rank, seed, steps)
    todo = shard(order, basis.l_max, *part)
    lam = weights(order)
    metrics = [metric(l, basis, device=device) for l in range(basis.l_max + 1)]
    start, tile, chains = time.perf_counter(), None, Chains(basis, device=device)
    for k, d in enumerate(todo):
        files = [_file(out, d), _file(out, d[::-1])]
        if all(f.exists() for f in files):
            for f in files:
                _read(f, expected)
            continue
        if tile != (d[0], d[-1]):
            chains.clear()
            tile = (d[0], d[-1])
        t = time.perf_counter()
        cs = ring(chains, d, lam)
        if files[0].exists():
            fits = _read(files[0], expected)["channels"]
        else:
            fits = _fit_tuple(d, cs, metrics, rank, seed, steps, range(len(cs)))
            _write(files[0], {"meta": expected, "channels": fits})
        if d != d[::-1] and not files[1].exists():
            rev = d[::-1]
            cr = ring(chains, rev, lam)
            done = _reversed(d, cs, fits, cr)
            missing = [i for i, name in enumerate(names(rev)) if name not in done]
            refit = _fit_tuple(rev, cr, metrics, rank, seed, steps, missing)
            ordered = {name: (done | refit)[name] for name in names(rev)}
            _write(files[1], {"meta": expected, "channels": ordered})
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


def assemble(
    out: Path, order: int, basis: RadialBasis, rank: int, seed: int, steps: int = compress._STEPS
) -> Path:
    """Write the factors of every channel of channel_labels(order, basis.l_max) from the results
    in out, with their provenance, by compress.save; its path."""
    expected = meta(order, basis, rank, seed, steps)
    labels = channel_labels(order, basis.l_max)
    tuples = sorted({d for d, _ in labels})
    missing = [d for d in tuples if not _file(out, d).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tuples of degrees are not done, the first {missing[0]}")
    found = {}
    for d in tuples:
        found |= _read(_file(out, d), expected)["channels"]
    channel_names = [compress._label(*lab) for lab in labels]
    entries = [found[n] for n in channel_names]

    def per_channel(key: str) -> dict:
        return {n: e[key] for n, e in zip(channel_names, entries, strict=True)}

    provenance = {
        "basis": dataclasses.asdict(basis),
        "order": order,
        "kernel": f"assigned kernel psi_{order}^lambda (Definition def:kept), units eta = 1, "
        "coefficients.ring, computed per tuple of degrees and not stored",
        "quadrature": dataclasses.asdict(Quadrature()) | {"join_panel": coefficients._JOIN_PANEL},
        "metric": "G_l of Eq. eq:metric, depths 0, 0.25, .., 10, rho = 1",
        "rank": rank,
        "ranks": f"{rank} in every channel, {2 * rank} in {channel_names[0]}",
        "seed": seed,
        "fit": {
            "starts": compress._STARTS,
            "sweeps": compress._SWEEPS,
            "steps": steps,
            "trials": compress._TRIALS,
            "ridge": compress._RIDGE,
            "angle": compress._ANGLE,
        },
        "reversal": "a reversed channel gets the reversed factors where its coefficients are "
        "those of the channel reversed to 1e-12 of their largest entry",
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
    path = save(basis, rank, {order: [e["factors"] for e in entries]}, json.dumps(provenance))
    keys = ("basis", "order", "rank", "seed", "summary")
    print(json.dumps({k: provenance[k] for k in keys}, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("fit", "assemble"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--l-max", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=compress._STEPS)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.order < 5:
        parser.error("--order starts at 5 (orders 3 and 4: make_factors.py)")
    torch.set_num_threads(args.threads)
    basis = RadialBasis(l_max=args.l_max)
    if args.step == "fit":
        args.out.mkdir(parents=True, exist_ok=True)
        i, n = map(int, args.shard.split("/"))
        if not 0 <= i < n:
            parser.error(f"--shard i/n needs 0 <= i < n, not {args.shard}")
        run(args.out, args.order, basis, args.rank, args.seed, (i, n), args.device, args.steps)
    else:
        assemble(args.out, args.order, basis, args.rank, args.seed, args.steps)


if __name__ == "__main__":
    main()
