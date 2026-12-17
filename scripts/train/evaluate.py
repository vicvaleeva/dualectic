"""Errors of a phosphorus fit per group on the validation and test frames, and on the P4 dimer
scans and exfoliation curves of the test data.

    python -m scripts.train.evaluate runs/p-n4/best.pt [--device cuda:0] [--limit 200]

Seed and subset come from the meta of the model file. Test frames that also occur in training or
validation are left out and counted. Units as python -m dualectic.train evaluate; a scan also as
a curve relative to its last frame.
"""

import argparse
import json
import math
from collections.abc import Sequence

import torch

from dualectic.model import Dualectic
from dualectic.train import core, errors
from dualectic.train.data import moved
from scripts.train import configs, data


def scan(model: Dualectic, frames: Sequence[core.Frame], e0: torch.Tensor) -> dict:
    """Energies per atom of a scan (model and label, eV), the RMSE of the energy per atom and of
    the curve relative to its last frame (meV/atom)."""
    model_e, label_e = [], []
    for f in frames:
        e, _, _ = model(f.positions, f.cell, f.species)
        n = len(f.species)
        model_e.append(((e + e0[f.species].sum()) / n).item())
        label_e.append(f.energy.item() / n)
    d = [m - y for m, y in zip(model_e, label_e, strict=True)]
    rel = [x - d[-1] for x in d]
    return {
        "e_rmse": 1000 * math.sqrt(sum(x * x for x in d) / len(d)),
        "curve_rmse": 1000 * math.sqrt(sum(x * x for x in rel) / len(rel)),
        "model": model_e,
        "label": label_e,
    }


def _key(f: core.Frame) -> tuple:
    return len(f.species), float(f.energy), f.positions.detach().cpu().numpy().tobytes()


def unseen(test: Sequence[core.Frame], seen: Sequence[core.Frame]) -> tuple[list[core.Frame], int]:
    """The frames of test not in seen (same atom count, energy and positions), and the number
    left out."""
    keys = {_key(f) for f in seen}
    kept = [f for f in test if _key(f) not in keys]
    return kept, len(test) - len(kept)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model", help="model file of a phosphorus fit (best.pt)")
    p.add_argument("--device", default="cpu", help="device of the model, e.g. cuda:0")
    p.add_argument("--threads", type=int, default=1, help="threads of this process")
    p.add_argument("--limit", type=int, help="at most this many test frames")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    model, species, e0, meta = core.load(a.model, a.device)
    split = configs.splits(meta["seed"])
    seed, max_atoms = meta["seed"], meta.get("max_atoms")
    test, dropped = unseen(split["test"], split["train"] + split["val"])
    print(json.dumps({"test_frames": len(split["test"]), "left_out_as_seen": dropped}))
    sets = {
        "val": configs.subset(split["val"], None, max_atoms, seed),
        "test": configs.subset(test, a.limit, max_atoms, seed),
    }
    dtype = e0.dtype
    for name, frames in sets.items():
        if frames:
            errors.report(name, model, [moved(f, a.device, dtype) for f in frames], e0)
    for key in data.SCANS:
        frames = data.read_xyz(data.fetch(key), species, key)
        result = scan(model, [moved(f, a.device, dtype) for f in frames], e0)
        print(json.dumps({"scan": key, **result}))
        print(f"{key:32s} E {result['e_rmse']:8.2f}  curve {result['curve_rmse']:8.2f} meV/atom")


if __name__ == "__main__":
    main()
