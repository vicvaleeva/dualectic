"""Timing of the three paper simulations with the trained fits (jobs/timing.sh).

`md SYSTEM` times a short run of ribbon_box, slot or the liquid (phosphorus nvt) with one model
file at the size of the paper and writes OUT/row.json: seconds per step after warm-up, start
seconds (relaxation and kernel compilation; liquid: up to the first log row, graph capture
included), thermal-start seconds per step, peak memory, energy change and drift, and the hours a
production run with the scripts' defaults would take. `summary` gathers the rows named in
OUT/status.txt into OUT/timing_summary.csv.

    python -m simulations.timing md slot --out DIR/slot/n2 --model FILE --label n2
    python -m simulations.timing summary --out DIR
"""

import argparse
import csv
import json
import resource
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from simulations import common


def peak_bytes(device: str) -> float:
    """Peak memory since the last reset: CUDA allocator, or the process high-water mark."""
    if device.startswith("cuda"):
        return float(torch.cuda.max_memory_allocated())
    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)


LIQUID = ["nvt", "--density", "1.5", "--temperature", "1000", "--discard-ps", "5"]
LIQUID_PS, LIQUID_START_PS = 30.0, 5.0  # production length of the liquid runs, Langevin start
FIELDS = (
    "system label status atoms device s_per_step start_s thermal_s_per_step peak_GB "
    "peak_reserved_GB host_peak_GB max_de_meV_per_atom drift_meV_per_atom_ps prod_steps "
    "prod_thermal_steps prod_hours wall_s error"
).split()


def md_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="time a short run of a paper simulation")
    p.add_argument("system", choices=["ribbon_box", "slot", "liquid"])
    p.add_argument("--out", type=Path, required=True, help="run directory, row.json goes here")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--label", required=True, help="row name, e.g. n2")
    p.add_argument("--steps", type=int, default=480, help="timed steps (ribbon, slot: of 48)")
    p.add_argument("--thermal-steps", type=int, default=48)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--small", action="store_true", help="tiny sizes: tests the plumbing")
    return p


def drift(t_ps: np.ndarray, e: np.ndarray, atoms: int) -> tuple[float, float]:
    """(largest |e - e[0]|, fitted slope per ps), meV per atom, of energies e (eV)."""
    de = (e - e[0]) * 1e3 / atoms
    slope = float(np.polyfit(t_ps, de, 1)[0]) if len(e) > 2 else float("nan")
    return float(np.abs(de).max()), slope


def _box(system: str, a: argparse.Namespace) -> dict:
    """ribbon_box or slot: a first run relaxes and compiles (seed 0, no thermal start), a second
    one (seed 1, same start) gives the thermal start and the steady step."""
    from simulations import ribbon_box, slot

    mod = ribbon_box if system == "ribbon_box" else slot
    every = 8 if a.small else 48
    prod = mod.parser().parse_args(["--out", str(a.out), "--model", str(a.model)])
    ps = lambda n: f"{n * prod.dt / 1000:.6g}"  # noqa: E731
    run = ["--model", str(a.model), "--out", str(a.out), "--device", a.device]
    run += ["--every", str(every), "--threads", str(a.threads), "--frame-every", str(10 * every)]
    run += ["--start", str(a.out / "start.npz")] if system == "ribbon_box" else []
    if a.small:
        run += ["--periods", "4"] if system == "ribbon_box" else ["--shape", *"4 2 3 3 3 6".split()]
        run += ["--relax-steps", "20"] if system == "slot" else ["--fmax", "1e-2"]
    first = mod.main(run + ["--seed", "0", "--equil-ps", "0", "--ps", ps(every)])
    second = mod.main(run + ["--seed", "1", "--equil-ps", ps(a.thermal_steps), "--ps", ps(a.steps)])
    if system == "ribbon_box":
        relax, thermal = first["setup_s"], second["setup_s"]
    else:
        relax, thermal = first["start"]["relax_s"], second["start"]["thermal_s"]
    log = common.read_log(a.out / f"{second['variant']}_x1_seed1")
    t = np.array([r["time_ps"] for r in log])
    de, slope = drift(t, np.array([r["e_tot"] for r in log]), second["atoms"])
    steps, thermal_steps = round(prod.ps * 1000 / prod.dt), round(prod.equil_ps * 1000 / prod.dt)
    sps, tps = second["seconds_per_step"], thermal / max(a.thermal_steps, 1)
    return dict(
        atoms=second["atoms"],
        s_per_step=sps,
        start_s=relax,
        thermal_s_per_step=tps,
        max_de_meV_per_atom=de,
        drift_meV_per_atom_ps=slope,
        prod_steps=steps,
        prod_thermal_steps=thermal_steps,
        prod_hours=(relax + tps * thermal_steps + sps * steps) / 3600,
    )


def _liquid(a: argparse.Namespace) -> dict:
    """phosphorus nvt as in the paper: 496 packed molecules repeated twice along each axis
    (15,872 atoms; --small: 62 molecules once), graph capture on CUDA. A clock and the
    Bussi-conserved energy are read at each log row through a wrapped observe."""
    from ase.io import write

    from simulations import phosphorus
    from simulations.structures import atoms_per_A3, p4_liquid

    every, marks, observe = 10, [], phosphorus.observe

    def timed(atoms, dyn) -> dict:
        row = observe(atoms, dyn)
        marks.append((time.perf_counter(), row["e_tot"] - getattr(dyn, "transferred_energy", 0)))
        return row

    run = LIQUID + ["--out", str(a.out), "--model", str(a.model), "--device", a.device]
    run += ["--threads", str(a.threads), "--every", str(every), "--frame-every", "0"]
    packed = a.out / "packed.traj"
    write(packed, p4_liquid(62 if a.small else 496, atoms_per_A3(1.5), seed=0))
    run += ["--start", str(packed), "--repeat", "1" if a.small else "2"]
    run += ["--ps", f"{a.steps / 1000:.6g}"]
    run += ["--equil-ps", "0.02"]
    run += ["--capture"] if a.device.startswith("cuda") else []
    phosphorus.observe, clock = timed, time.perf_counter()
    try:
        result = phosphorus.main(run)
    finally:
        phosphorus.observe = observe
    t, e = np.array(marks).T
    skip = min(2, len(t) - 2)  # rows of the Langevin start, graph capture included
    sps = float(t[-1] - t[skip]) / ((len(t) - 1 - skip) * every)
    de, slope = drift(np.arange(len(e) - skip) * every / 1000, e[skip:], result["atoms"])
    steps, thermal_steps = round(LIQUID_PS * 1000), round(LIQUID_START_PS * 1000)
    start = float(t[0] - clock) - every * sps
    return dict(
        atoms=result["atoms"],
        s_per_step=sps,
        start_s=start,
        thermal_s_per_step=sps,
        max_de_meV_per_atom=de,
        drift_meV_per_atom_ps=slope,
        prod_steps=steps,
        prod_thermal_steps=thermal_steps,
        prod_hours=(start + sps * (steps + thermal_steps)) / 3600,
    )


def md(argv: list[str]) -> dict:
    """One row (module docstring) to out/row.json; on an error the row carries it, and the
    error is raised again."""
    a = md_parser().parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM"))  # time limit: row still written
    if a.threads:
        torch.set_num_threads(a.threads)
    row, clock = {"system": a.system, "label": a.label, "device": a.device}, time.perf_counter()
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    try:
        row.update(_liquid(a) if a.system == "liquid" else _box(a.system, a), status="ok")
    except BaseException as err:
        row.update(status="error", error=f"{type(err).__name__}: {err}"[:200])
        raise
    finally:
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        row.update(peak_GB=peak_bytes(a.device) / 1e9, wall_s=time.perf_counter() - clock)
        row["host_peak_GB"] = peak_bytes("cpu") / 1e9  # for --mem
        if a.device.startswith("cuda"):  # the allocator's pool, graph pools included
            row["peak_reserved_GB"] = torch.cuda.max_memory_reserved() / 1e9
        common.write_json(a.out / "row.json", row)
        print(row, flush=True)
    return row


def summary(argv: list[str]) -> list[dict]:
    """out/timing_summary.csv from out/status.txt (system, label, exit status per line) and
    out/<system>/<label>/row.json; lines of out/env.txt go first as comments. Exits 1 unless
    every run is ok."""
    p = argparse.ArgumentParser(description="gather the rows of jobs/timing.sh")
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args(argv).out
    rows = []
    for line in (out / "status.txt").read_text().split("\n"):
        if not line.strip():
            continue
        system, label, status = line.split()[:3]
        path = out / system / label / "row.json"
        row = json.loads(path.read_text()) if path.exists() else {}
        row.update(system=system, label=label)
        if status == "skipped":
            row["status"] = "skipped, out of time"
        elif status != "0":
            row["status"] = row.get("status", "failed") + f" (exit {status})"
        rows.append(row)
    env = out / "env.txt"
    with open(out / "timing_summary.csv", "w", newline="") as f:
        f.writelines(f"# {x}\n" for x in (env.read_text().splitlines() if env.exists() else []))
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print((out / "timing_summary.csv").read_text(), end="")
    if not rows or any(r.get("status") != "ok" for r in rows):
        sys.exit(1)
    return rows


def main(argv: list[str] | None = None) -> dict | list[dict]:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["md"]:
        return md(argv[1:])
    if argv[:1] == ["summary"]:
        return summary(argv[1:])
    sys.exit("usage: python -m simulations.timing md|summary ...")


if __name__ == "__main__":
    main()
