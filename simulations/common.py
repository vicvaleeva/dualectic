"""Shared parts of the simulation scripts: options, the trained model, and an MD loop that writes
a log, a trajectory and a checkpoint, and resumes from the checkpoint."""

import argparse
import csv
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.io import Trajectory
from ase.md.md import MolecularDynamics

from dualectic import Dualectic

DTYPES = {"float64": torch.float64, "float32": torch.float32}


def add_args(p: argparse.ArgumentParser) -> None:
    """Options shared by every script."""
    p.add_argument("--out", type=Path, required=True, help="results directory (outside the repo)")
    p.add_argument("--model", type=Path, required=True, help="model file (dualectic.train.save)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=list(DTYPES), default="float64")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads, 0 = leave")
    p.add_argument("--seed", type=int, default=0)


def setup(args: argparse.Namespace) -> None:
    """Threads and the output directory."""
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)


def load_model(args: argparse.Namespace) -> tuple[Dualectic, list[str]]:
    """(model of --model on --device in --dtype, its species)."""
    from dualectic.train import load

    model, species, _, _ = load(args.model, torch.device(args.device), DTYPES[args.dtype])
    return model, list(species)


def thermalize(atoms: Atoms, temperature: float, rng: np.random.Generator) -> None:
    """Maxwell-Boltzmann momenta at temperature (K) without centre-of-mass motion."""
    from ase.md import velocitydistribution as vd

    if hasattr(vd, "thermalize_momenta"):  # ASE >= 3.29
        vd.thermalize_momenta(atoms, temperature, rng=rng)
    else:
        vd.MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
    vd.Stationary(atoms)


def save(path: Path, write: Callable) -> None:
    """write(file) to path, atomically."""
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def save_checkpoint(path: Path, atoms: Atoms, dyn: MolecularDynamics, info: dict) -> None:
    """Positions, momenta, cell, the step count and random state of the integrator (Bussi,
    Langevin) and info, written atomically."""
    state: dict = {"nsteps": dyn.nsteps}
    if hasattr(getattr(dyn, "rng", None), "bit_generator"):
        state["rng"] = dyn.rng.bit_generator.state
    data = {
        "positions": atoms.positions.copy(),
        "momenta": atoms.get_momenta(),
        "cell": atoms.cell.array.copy(),
        "dynamics": state,
        "info": info,
    }
    save(path, lambda f: pickle.dump(data, f))


def load_checkpoint(path: Path, atoms: Atoms) -> dict | None:
    """Restore positions, momenta and cell of atoms from path; the checkpoint, or None."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    atoms.set_cell(data["cell"])
    atoms.positions = data["positions"]
    atoms.set_momenta(data["momenta"])
    return data


def truncate(log: Path, traj: Path, rows: int, frames: int) -> None:
    """Keep the first rows data lines of log and frames frames of traj (a run stopped between a
    write and its checkpoint)."""
    if log.exists():
        lines = log.read_text().splitlines(keepends=True)
        log.write_text("".join(lines[: rows + 1]))
    if traj.exists():
        with Trajectory(traj) as t:
            kept = [t[i] for i in range(min(frames, len(t)))]
        with Trajectory(traj, "w") as t:
            for a in kept:
                t.write(a)


def run(
    atoms: Atoms,
    make: Callable[[Atoms], MolecularDynamics],
    steps: int,
    out: Path,
    every: int,
    observe: Callable[[Atoms, MolecularDynamics], dict],
    frame_every: int = 0,
    checkpoint_every: int = 0,
) -> list[dict]:
    """Resumable MD for `steps` steps in blocks of `every`: after each block a row of observe goes
    to out/log.csv, a frame to out/traj.traj every frame_every steps, a checkpoint to
    out/checkpoint.pkl every checkpoint_every steps (0: every block). make builds the integrator.
    Returns the rows of this call."""
    out.mkdir(parents=True, exist_ok=True)
    log, traj, ckpt = out / "log.csv", out / "traj.traj", out / "checkpoint.pkl"
    data = load_checkpoint(ckpt, atoms)
    step = rows = frames = 0
    if data is not None:
        step, rows, frames = (data["info"][k] for k in ("step", "rows", "frames"))
        truncate(log, traj, rows, frames)
    else:  # a fresh start drops files of a run stopped before its first checkpoint
        traj.unlink(missing_ok=True)
    dyn = make(atoms)
    if data is not None:
        dyn.nsteps = data["dynamics"]["nsteps"]
        if "rng" in data["dynamics"]:
            dyn.rng.bit_generator.state = data["dynamics"]["rng"]
    done: list[dict] = []
    while step < steps:
        n = min(every, steps - step)
        dyn.run(n)
        step += n
        row = {"step": step, "time_fs": step * dyn.dt / units.fs, **observe(atoms, dyn)}
        new = not log.exists() or rows == 0
        with open(log, "w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        rows += 1
        if frame_every and step % frame_every == 0:
            with Trajectory(traj, "a") as t:
                t.write(atoms)
            frames += 1
        info = {"step": step, "rows": rows, "frames": frames}
        if step >= steps or step % (checkpoint_every or step) == 0:
            save_checkpoint(ckpt, atoms, dyn, info)
        done.append(row)
    return done


def read_log(out: Path) -> list[dict]:
    """The rows of out/log.csv as dicts of floats."""
    with open(out / "log.csv") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_json(path: Path, data: dict) -> None:
    """data as indented JSON."""
    path.write_text(json.dumps(data, indent=1, default=float))
