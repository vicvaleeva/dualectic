"""Training data: frames from any file ASE reads, splits, group weights and summaries.

eV and Angstrom. Stress in eV/Angstrom^3 as ASE defines it, (1/V) dE/d epsilon; a virial W gives
the stress -W / V.
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import ase.data
import ase.io
import numpy as np
import torch
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress

from dualectic.train.core import Frame


def symbols(atoms: Sequence[Atoms]) -> list[str]:
    """The chemical symbols occurring in atoms, by atomic number."""
    found = {s for a in atoms for s in a.get_chemical_symbols()}
    return sorted(found, key=ase.data.atomic_numbers.__getitem__)


def labelled(
    atoms: Sequence[Atoms],
    species: Sequence[str],
    energy_key: str = "energy",
    forces_key: str = "forces",
    stress_key: str | None = "stress",
    virial_key: str | None = "virial",
    group_key: str = "config_type",
    default_group: str = "none",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> list[Frame]:
    """Frames of atoms; species label = index in species.

    Each key is looked up in the calculator results, then in atoms.info (energy, stress, virial,
    group) or atoms.arrays (forces). Stress only for cells periodic in all directions: from the
    virial if present, else from the stress (Voigt 6 or 3 x 3). ValueError for a missing energy or
    forces, an element not in species, or a cell periodic in some directions only.
    """
    out = []
    for k, a in enumerate(atoms):
        if a.pbc.any() and not a.pbc.all():
            raise ValueError(f"frame {k}: periodicity {a.pbc}; pad slabs to full periodicity")
        results = a.calc.results if a.calc is not None else {}
        energy = results.get(energy_key, a.info.get(energy_key))
        forces = results.get(forces_key, a.arrays.get(forces_key))
        for name, value, key in (("energy", energy, energy_key), ("forces", forces, forces_key)):
            if value is None:
                found = sorted({*results, *a.info, *a.arrays} - {"numbers", "positions"})
                raise ValueError(
                    f"frame {k}: no {name} under the key {key!r}; keys present: {found} "
                    f"(--{name}-key on the command line)"
                )
        missing = set(a.get_chemical_symbols()) - set(species)
        if missing:
            raise ValueError(f"frame {k}: elements {sorted(missing)} not in species {species}")
        periodic = bool(a.pbc.all())
        stress = None
        if periodic and virial_key and virial_key in a.info:
            stress = -np.reshape(a.info[virial_key], (3, 3)) / a.get_volume()
        elif periodic and stress_key:
            given = results.get(stress_key, a.info.get(stress_key))
            if given is not None:
                given = np.asarray(given, dtype=np.float64)
                stress = (
                    voigt_6_to_full_3x3_stress(given) if given.size == 6 else given.reshape(3, 3)
                )
        out.append(
            _frame(
                a.positions,
                a.get_chemical_symbols(),
                a.cell.array if periodic else None,
                energy,
                forces,
                stress,
                a.info.get(group_key, default_group),
                species,
                dtype,
                device,
            )
        )
    return out


def read(
    path: str | Path, species: Sequence[str], format: str | None = None, **keys
) -> list[Frame]:
    """Frames of every structure in path (ase.io.read; format guessed if None); keys as in
    labelled."""
    return labelled(ase.io.read(path, index=":", format=format), species, **keys)


def _frame(positions, chemical, cell, energy, forces, stress, group, species, dtype, device):
    def t(x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype, device=device)

    labels = torch.tensor([list(species).index(s) for s in chemical], device=device)
    return Frame(
        t(positions),
        labels,
        None if cell is None else t(cell),
        t(energy),
        t(forces),
        None if stress is None else t(stress),
        str(group),
    )


def split(n: int, counts: Sequence[int], seed: int) -> list[list[int]]:
    """Seeded permutation of range(n) cut into sorted parts of the given sizes, plus a part with
    the rest if the sizes sum to less than n; ValueError if they sum to more."""
    order = np.random.default_rng(seed).permutation(n)
    bounds = np.cumsum([0, *counts])
    if bounds[-1] > n:
        raise ValueError(f"the parts {list(counts)} hold more than {n} frames")
    parts = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    if bounds[-1] < n:
        parts.append(order[bounds[-1] :])
    return [sorted(int(i) for i in p) for p in parts]


def pairs(items: Sequence[str] | None, name: str) -> dict[str, float]:
    """{KEY: VALUE} from items "KEY=VALUE"; ValueError unless every VALUE is positive and finite."""
    out = {}
    for item in items or []:
        key, _, value = item.rpartition("=")
        try:
            number = float(value)
        except ValueError:
            number = float("nan")
        if not key or not 0 < number < float("inf"):
            raise ValueError(f"{name} {item}: expected KEY=VALUE, VALUE positive and finite")
        out[key] = number
    return out


def weighted(
    frames: Sequence[Frame], group_weights: dict[str, float], mean_atoms: float
) -> list[Frame]:
    """Frames of loss weight group_weights[group] (1 if not listed) times atom count / mean_atoms;
    all 1 without group weights."""
    frames = [f._replace(weight=float(group_weights.get(f.group, 1.0))) for f in frames]
    if not group_weights:
        return frames
    return [f._replace(weight=f.weight * len(f.species) / mean_atoms) for f in frames]


def summary(frames: Sequence[Frame]) -> dict[str, dict[str, int]]:
    """Per group and "all": numbers of frames, atoms, frames with a stress, finite frames."""
    out: dict[str, Counter] = {}
    for f in frames:
        for key in (f.group, "all"):
            c = out.setdefault(key, Counter())
            c["frames"] += 1
            c["atoms"] += len(f.species)
            c["with_stress"] += f.stress is not None
            c["finite"] += f.cell is None
    return {
        k: {n: c[n] for n in ("frames", "atoms", "with_stress", "finite")}
        for k, c in sorted(out.items())
    }


def moved(f: Frame, device: torch.device | str, dtype: torch.dtype) -> Frame:
    """f on device, its floating-point tensors in dtype."""

    def t(x):
        if x is None:
            return None
        return x.to(device) if x.dtype == torch.int64 else x.to(device, dtype)

    return f._replace(**{k: t(getattr(f, k)) for k in Frame._fields[:6]})
