"""The phosphorus fits: data, split, starting values and group weights.

Training and validation: the GAP-20 fitting data (4 798 cells), a seeded 5 % held out for
validation; test: the 1 601 cells of the GAP-20 test set. Frames without a config_type are in the
group "no_config_type".
"""

import numpy as np

from dualectic.model import Dualectic
from dualectic.train import data as frames_data
from dualectic.train import models
from dualectic.train.core import Frame
from scripts.train import data

SYMBOLS = ("P",)
VALIDATION_FRACTION = 0.05
L_MAX, N_MAX, RANK, OMEGA0 = 5, 4, 16, 0.43  # OMEGA0 in Hartree

# Static dipole polarisabilities in bohr^3, the starting values of a fit. H 9/2: free atom.
# C 8.6 and P 21: after the short-range screening of MBD@rsSCS (A. Ambrosetti, A. M. Reilly,
# R. A. DiStasio Jr., A. Tkatchenko, J. Chem. Phys. 140, 18A508 (2014)), Hirshfeld ratio 0.863
# for sp2 carbon (B. Gobre, A. Tkatchenko, Nat. Commun. 4, 2341 (2013)), 8.64 to 8.88 bohr^3
# rounded down; black phosphorus at Hirshfeld ratio 1, 20.8 bohr^3.
POLARISABILITY = {"H": 4.5, "C": 8.6, "P": 21.0}

# Starting order weights n s_n per n_max: least squares of the series up to n_max to pseudo-MBD
# energies, forces and strain derivatives of 179 phosphorus structures of 17 classes (crystals,
# cracks, ribbons, molecules, liquids) at 21 bohr^3.
ORDER_WEIGHTS = {2: (0.844,), 3: (1.031, 0.605), 4: (1.023, 1.107, 0.700)}

# Force regularisation sigma (eV/Angstrom) per group of the GAP-20 fit: config_type_sigma of the
# command line in P_GAP_20.xml (Zenodo record 4003703); liq_P4, liq_network and ribbons taken as
# the two liquids and the ribbons. Group weight (0.2 / sigma)^2, 0.2 the default_sigma; other
# groups 1. The frame weight is the group weight times atom count over the mean atom count.
FORCE_SIGMA = {
    "cryst_dist": 0.03,
    "2D": 0.03,
    "rss_3c": 0.1,
    "rss_200": 0.2,
    "rss_005": 0.3,
    "rss_rnd": 0.4,
    "liq_12_03_01_liqP4": 0.3,
    "liq_12_03_02_network": 0.3,
    "phosphorus_ribbons": 0.5,
}
GROUP_WEIGHTS = {group: (0.2 / sigma) ** 2 for group, sigma in FORCE_SIGMA.items()}


def order_weights(n_max: int) -> tuple[float, ...]:
    """Starting order weights n s_n, n = 2..n_max."""
    return ORDER_WEIGHTS.get(n_max, (1.0,) * (n_max - 1))


def model(
    ace: tuple[int, int, int, int, int, float] | None = None,
    l_max: int | None = None,
    n_max: int | None = None,
    rank: int | None = -1,
    seed: int = 0,
    omega0: float | None = None,
) -> Dualectic:
    """models.new_model with the defaults above (None, or rank -1: the default; rank None:
    uncompressed); n_max 0: the ACE alone."""
    n_max = N_MAX if n_max is None else n_max
    return models.new_model(
        SYMBOLS,
        {s: POLARISABILITY[s] for s in SYMBOLS},
        ace or models.ACE_DEFAULT,
        L_MAX if l_max is None else l_max,
        n_max,
        RANK if rank == -1 else rank,
        seed,
        OMEGA0 if omega0 is None else omega0,
        order_weights(n_max) if n_max > 0 else None,
    )


def splits(seed: int = 0) -> dict[str, list[Frame]]:
    """Frames of "train", "val" and "test", float64 on the CPU."""
    frames = data.read_xyz(data.fetch("phosphorus"), SYMBOLS, "no_config_type")
    test = data.read_xyz(data.fetch("phosphorus-test"), SYMBOLS, "no_config_type")
    n_val = round(VALIDATION_FRACTION * len(frames))
    val, rest = frames_data.split(len(frames), [n_val], seed)
    return {"train": [frames[i] for i in rest], "val": [frames[i] for i in val], "test": test}


def subset(frames: list[Frame], size: int | None, max_atoms: int | None, seed: int) -> list[Frame]:
    """At most size frames of at most max_atoms atoms (None: no limit), drawn by seed, in order."""
    kept = [i for i, f in enumerate(frames) if max_atoms is None or len(f.species) <= max_atoms]
    if size is not None and size < len(kept):
        kept = sorted(np.random.default_rng([seed, 7]).choice(kept, size, replace=False))
    return [frames[i] for i in kept]
