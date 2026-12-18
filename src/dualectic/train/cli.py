"""Command line of the training: python -m dualectic.train TRAIN.xyz --out DIR [options].

Writes to DIR: best.pt (the model of the lowest validation loss, for train.load and Calculator),
checkpoint.pt (for --resume), log.jsonl (one JSON record per epoch). Energies in eV, forces in
eV/Angstrom, stress in eV/Angstrom^3.
"""

import argparse
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import ase.io
import torch

from dualectic.model import Dualectic
from dualectic.train import core, data, models
from dualectic.train.loop import Settings, train_model

SETTINGS_HELP = {
    "epochs": "epochs to train",
    "batch_size": "frames per Adam step",
    "batch_atoms": "most atoms per batch (0: no limit)",
    "lr": "learning rate of the ACE except its energy readout",
    "lr_readout": "learning rate of the ACE energy readout",
    "lr_long_range": "relative learning rate of eta and omega0",
    "lr_series": "learning rate of the order weights",
    "delta": "order weights n s_n stay within 1 +- delta of their start (0: frozen)",
    "plateau_factor": "learning rates times this after plateau-patience epochs without progress",
    "plateau_patience": "epochs without progress before the learning rates drop",
    "patience": "epochs without progress before a stage ends",
    "solve_frames": "frames whose force rows enter the readout solve (0: no solve)",
    "solve_atoms": "most atoms per model call of the readout solve",
    "ridge": "ridge of the readout solve, relative to the largest singular value squared",
    "resolve_every": "solve the readout every this many epochs (0: only before the first)",
    "batched": "one model call per batch (else one per frame)",
    "bucketed": "batches within one bucket of meshes",
    "worker_timeout": "seconds before a silent worker is restarted",
    "warmup": "Adam steps of the linear rise of the learning rates per stage (0: none)",
    "stage2": "first epoch of stage 2, below 1 a fraction of --epochs, 0 one stage",
    "stage1_factors": "loss weights E F S of stage 1, times the base weights",
    "stage2_factors": "loss weights E F S of stage 2, times the base weights",
    "stage2_lr": "learning rates of stage 2, times those of stage 1",
}


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Defaults shown unless None, False or already named in the help."""

    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        if action.default is None or action.default is False or "default" in text:
            return text
        return super()._get_help_string(action)


SETTINGS = [f.name for f in dataclasses.fields(Settings) if f.name in SETTINGS_HELP]


def ace_option(text: str) -> tuple[int, int, int, int, int, float]:
    """(channels, radial, l_max, order, rank, cutoff) from "16,8,3,3,8,5.0"."""
    *ints, cutoff = text.split(",")
    if len(ints) != 5:
        raise argparse.ArgumentTypeError("expected channels,radial,l_max,order,rank,cutoff")
    return (*map(int, ints), float(cutoff))


def order_option(text: str) -> int:
    """Last ring order: 0 (ACE only) or 2 and more."""
    n = int(text)
    if n == 1 or n < 0:
        raise argparse.ArgumentTypeError("the last ring order is 0 (ACE only) or at least 2")
    return n


def rank_option(text: str) -> int | None:
    return None if text == "none" else int(text)


def add_key_options(p: argparse.ArgumentParser) -> None:
    """Options of the labels in the structure files (keys of results, info or arrays)."""
    p.add_argument(
        "--format", metavar="FMT", help="ase.io format of the files (default: from the extension)"
    )
    p.add_argument("--energy-key", default="energy", metavar="KEY", help="key of the energy in eV")
    p.add_argument(
        "--forces-key", default="forces", metavar="KEY", help="key of the forces in eV/A"
    )
    p.add_argument(
        "--stress-key",
        default="stress",
        metavar="KEY",
        help="key of the stress in eV/A^3 (none: off)",
    )
    p.add_argument(
        "--virial-key", default="virial", metavar="KEY", help="key of the virial in eV (none: off)"
    )
    p.add_argument(
        "--group-key", default="config_type", metavar="KEY", help="key of the group of a structure"
    )


def keys_of(a: argparse.Namespace) -> dict:
    """Keyword arguments of data.labelled from the options of add_key_options."""
    return {
        "energy_key": a.energy_key,
        "forces_key": a.forces_key,
        "stress_key": None if a.stress_key == "none" else a.stress_key,
        "virial_key": None if a.virial_key == "none" else a.virial_key,
        "group_key": a.group_key,
    }


def add_run_options(p: argparse.ArgumentParser) -> None:
    """Options of the model, the run and the loop shared with the phosphorus fits."""
    p.add_argument(
        "--out", type=Path, metavar="DIR", help="run directory (best.pt, checkpoint.pt, log.jsonl)"
    )
    p.add_argument("--resume", action="store_true", help="continue from checkpoint.pt in --out")
    p.add_argument(
        "--init",
        type=Path,
        metavar="FILE",
        help="model file whose ACE starts the fit (needs --solve-frames 0)",
    )
    p.add_argument("--n-max", type=order_option, help="last ring order; 0: ACE only")
    p.add_argument("--l-max", type=int, metavar="L", help="angular cutoff of the rings")
    p.add_argument(
        "--rank", type=rank_option, metavar="R", help="CP rank of the ring coefficients, or none"
    )
    p.add_argument(
        "--rank-high", type=int, default=12, metavar="R", help="CP rank of ring orders 5 and up"
    )
    p.add_argument(
        "--ace",
        type=ace_option,
        metavar="C,R,L,NU,RANK,CUT",
        help="channels,radial,l_max,order,rank,cutoff (Angstrom) of the ACE (default "
        + ",".join(map(str, models.ACE_DEFAULT))
        + ")",
    )
    p.add_argument(
        "--omega0", type=float, metavar="HA", help="starting frequency omega0 in Hartree"
    )
    p.add_argument(
        "--workers", type=int, default=0, metavar="N", help="worker processes per batch (0: none)"
    )
    p.add_argument(
        "--devices", default="cpu", metavar="LIST", help="comma-separated, e.g. cuda:0,cuda:1"
    )
    p.add_argument("--threads", type=int, default=1, metavar="N", help="threads per process")
    p.add_argument(
        "--dtype", choices=("float64", "float32"), default="float64", help="floating-point type"
    )
    p.add_argument(
        "--seed", type=int, default=0, metavar="N", help="seed of the split, model and batches"
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs=3,
        metavar=("E", "F", "S"),
        help="base loss weights in eV^-2, (eV/A)^-2, (eV/A^3)^-2 (default: 1 / baseline RMSE^2)",
    )
    p.add_argument(
        "--group-weights",
        nargs="*",
        metavar="GROUP=WEIGHT",
        help="loss weight per group, times atom count / mean atom count",
    )
    for field in SETTINGS:
        default, name = getattr(Settings, field), "--" + field.replace("_", "-")
        text = SETTINGS_HELP[field]
        if isinstance(default, bool):
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=default, help=text)
        elif isinstance(default, tuple):
            metavar = ("E", "F", "S")
            p.add_argument(name, type=float, nargs=3, default=default, metavar=metavar, help=text)
        else:
            metavar = "N" if isinstance(default, int) else "X"
            p.add_argument(name, type=type(default), default=default, metavar=metavar, help=text)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dualectic.train",
        description="Train ACE plus long-range dispersion on labelled structures. "
        "python -m dualectic.train evaluate --help: errors of a trained model.",
        formatter_class=HelpFormatter,
    )
    p.add_argument(
        "train", type=Path, metavar="TRAIN", help="training structures, any file ase.io.read reads"
    )
    p.add_argument(
        "--valid", type=Path, metavar="FILE", help="validation structures (default: part of TRAIN)"
    )
    p.add_argument(
        "--valid-fraction",
        type=float,
        default=0.05,
        metavar="X",
        help="part of TRAIN held out without --valid",
    )
    p.add_argument(
        "--species",
        nargs="+",
        metavar="EL",
        help="element order of the model (default: from TRAIN)",
    )
    p.add_argument(
        "--alpha",
        nargs="+",
        metavar="ELEMENT=BOHR3",
        help="starting polarisability per element in bohr^3 (needed unless --n-max 0)",
    )
    p.add_argument(
        "--order-weights",
        type=float,
        nargs="+",
        metavar="W",
        help="starting n s_n for n = 2..n_max (default 1)",
    )
    add_key_options(p)
    add_run_options(p)
    p.set_defaults(n_max=4, l_max=5, rank=16, omega0=0.43)
    return p


def settings_of(a: argparse.Namespace, centre: Sequence[float] | None) -> Settings:
    values = {k: getattr(a, k) for k in (*SETTINGS, "seed", "weights")}
    values["centre"] = centre
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def launch(
    a: argparse.Namespace,
    species: Sequence[str],
    training: list[core.Frame],
    validation: list[core.Frame],
    model_of: Callable[[tuple | None], Dualectic],
    centre: Callable[[Dualectic], Sequence[float] | None],
    group_weights: dict[str, float],
    meta: dict,
    header: dict,
) -> tuple[list[dict], Dualectic]:
    """The shared part of a run: --init and --resume, the model of model_of(ace), weighted frames,
    reference energies, settings, then train_model. Returns the log records and the model."""
    if not a.out:
        raise SystemExit("--out is required")
    out = Path(a.out)
    resuming = a.resume and (out / "checkpoint.pt").exists()
    own = out / "best.pt"  # of the run being resumed: --init is not read then
    if a.init and a.solve_frames > 0:
        raise SystemExit("--init: pass --solve-frames 0, or a solve replaces the readout")
    ace = a.ace
    if a.init and ace is None:
        ace = models.ace_architecture(own if resuming else a.init)
    mean_atoms = sum(len(f.species) for f in training) / len(training)
    training = data.weighted(training, group_weights, mean_atoms)
    validation = data.weighted(validation, group_weights, mean_atoms)
    model = model_of(ace)
    e0 = core.reference_energies(training, len(species))
    if a.init and not resuming:
        models.initialise(model, species, a.init, e0)
    if resuming and own.exists():
        recorded = json.loads(torch.load(own, map_location="cpu", weights_only=True)["meta"])
        if recorded.get("group_weights", {}) != group_weights:
            raise SystemExit(
                f"{out} was started with the group weights {recorded.get('group_weights', {})}"
            )
    devices = a.devices.split(",")
    model = model.to(device=devices[0], dtype=getattr(torch, a.dtype))
    settings = settings_of(a, centre(model) if model.long_range else None)
    meta = _meta(a, meta, group_weights, training, validation)
    if a.init and not resuming:
        meta["init"] = {"file": Path(a.init).name, "sha256": _sha256(a.init)}
    elif a.init:
        recorded = torch.load(own, map_location="cpu", weights_only=True)["meta"]
        meta |= {k: v for k, v in json.loads(recorded).items() if k == "init"}
    print(json.dumps({**header, "spec": core.spec(model), "e0": e0.tolist(), **meta["summary"]}))
    history = train_model(
        model,
        species,
        training,
        validation,
        out,
        settings,
        e0,
        a.resume,
        a.workers,
        devices,
        a.threads,
        meta,
    )
    return history, model


def check_groups(group_weights: dict[str, float], frames: Sequence[core.Frame]) -> None:
    """SystemExit for a group of group_weights that no frame has."""
    unknown = set(group_weights) - {f.group for f in frames}
    if unknown:
        raise SystemExit(f"--group-weights: no frame of the groups {sorted(unknown)}")


def _meta(a, meta, group_weights, training, validation) -> dict:
    # names only: a model file must not carry the directories of the machine that made it
    settings = {k: v.name if isinstance(v, Path) else v for k, v in vars(a).items()}
    settings["init"] = a.init and Path(a.init).name
    return {
        **meta,
        "seed": a.seed,
        "group_weights": group_weights,
        "settings": json.loads(json.dumps(settings)),
        "summary": {"train": data.summary(training), "val": data.summary(validation)},
    }


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    torch.set_num_threads(a.threads)
    start = time.perf_counter()
    atoms = ase.io.read(a.train, index=":", format=a.format)
    valid_atoms = None if a.valid is None else ase.io.read(a.valid, index=":", format=a.format)
    species = a.species or data.symbols(atoms + (valid_atoms or []))
    keys = keys_of(a)

    def frames_of(path: str | Path, structures: list) -> list[core.Frame]:
        try:
            return data.labelled(structures, species, **keys)
        except ValueError as error:
            raise SystemExit(f"{path}: {error}") from None

    frames = frames_of(a.train, atoms)
    if valid_atoms is None:
        n_val = round(a.valid_fraction * len(frames))
        if not 0 < n_val < len(frames):
            raise SystemExit(f"--valid-fraction {a.valid_fraction}: {n_val} of {len(frames)}")
        val, rest = data.split(len(frames), [n_val], a.seed)
        training, validation = [frames[i] for i in rest], [frames[i] for i in val]
    else:
        training, validation = frames, frames_of(a.valid, valid_atoms)
    try:
        alpha = data.pairs(a.alpha, "--alpha") if a.alpha else None
        group_weights = data.pairs(a.group_weights, "--group-weights")
    except ValueError as error:
        raise SystemExit(str(error)) from None
    check_groups(group_weights, training + validation)
    missing = [s for s in species if a.n_max > 0 and (alpha is None or s not in alpha)]
    if missing:
        raise SystemExit(f"--alpha: no starting polarisability (bohr^3) for {missing}")
    if a.order_weights is not None and len(a.order_weights) != max(a.n_max - 1, 0):
        raise SystemExit(f"--order-weights: n_max {a.n_max} needs {a.n_max - 1} values")

    def model_of(ace: tuple | None) -> Dualectic:
        ace = ace or models.ACE_DEFAULT
        return models.new_model(
            species,
            alpha,
            ace,
            a.l_max,
            a.n_max,
            a.rank,
            a.seed,
            a.omega0,
            a.order_weights,
            a.rank_high,
        )

    header = {
        "train": str(a.train),
        "species": species,
        "read_seconds": time.perf_counter() - start,
    }
    launch(
        a,
        species,
        training,
        validation,
        model_of,
        lambda model: a.order_weights,
        group_weights,
        {"files": {"train": a.train.name, "valid": a.valid and a.valid.name}},
        header,
    )
