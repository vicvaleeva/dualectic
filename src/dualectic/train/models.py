"""Models to train: a new ACE plus long-range model, or one started from a trained ACE."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from ase.units import Bohr, Hartree
from torch import Tensor

from dualectic.decomposition.basis import RadialBasis
from dualectic.model import Dualectic
from dualectic.shortrange.ace import ACE
from dualectic.train import core

# channels, radial functions, l_max, correlation order, CP rank, cutoff (Angstrom)
ACE_DEFAULT = (16, 8, 3, 3, 8, 5.0)


def new_model(
    species: Sequence[str],
    alpha: Mapping[str, float] | None,
    ace: tuple[int, int, int, int, int, float] = ACE_DEFAULT,
    l_max: int = 5,
    n_max: int = 4,
    rank: int | None = 16,
    seed: int = 0,
    omega0: float = 0.43,
    order_weights: Sequence[float] | None = None,
    rank_high: int = 12,
) -> Dualectic:
    """ACE plus ring series, float64 on the CPU, ACE parameters drawn from seed.

    alpha: polarisability per element in bohr^3, the start of the polarisability readout
    (independent of the environment); omega0 in Hartree; order_weights: starting n s_n,
    n = 2..n_max (None: 1); rank None: uncompressed ring coefficients (orders 3 and 4);
    rank_high: CP rank of orders 5 and above. n_max 0: the ACE alone
    (no long-range part; alpha may be None). ValueError for a missing alpha.
    """
    a = ACE(len(species), *ace, torch.Generator().manual_seed(seed))
    if alpha is not None or n_max > 0:
        missing = [s for s in species if alpha is None or s not in alpha]
        if missing:
            raise ValueError(f"no starting polarisability (bohr^3) for {missing}")
        a.set_polarisability([alpha[s] * Bohr**3 for s in species])
    basis, start = RadialBasis(l_max=l_max), omega0 * Hartree
    if n_max == 0:
        return Dualectic(basis, 2, rank, a, omega0=start, long_range=False)
    out = Dualectic(basis, n_max, rank, a, omega0=start, rank_high=rank_high)
    if order_weights is not None:
        if len(order_weights) != n_max - 1:
            raise ValueError(
                f"order weights {tuple(order_weights)}: n_max {n_max} needs {n_max - 1}"
            )
        with torch.no_grad():
            out.series *= torch.tensor(order_weights, dtype=torch.float64)
    return out


def ace_architecture(path: str | Path) -> tuple[int, int, int, int, int, float]:
    """(channels, radial, l_max, order, rank, cutoff) of the ACE of a model file; ValueError if it
    has none."""
    a = core.spec(core.load(path)[0])["ace"]
    if a is None:
        raise ValueError(f"{path}: no short-range ACE")
    return a["n_channels"], a["n_radial"], a["l_max"], a["nu_max"], a["rank"], a["cutoff"]


def initialise(model: Dualectic, species: Sequence[str], path: str | Path, e0: Tensor) -> None:
    """Every ACE parameter of model from a model file; the rest unchanged. From a file without the
    long-range part the polarisability readout is not taken (it was never trained).

    ValueError if the file has no ACE, its ACE or species differ, or its reference energies differ
    from e0 (fitted on other training frames).
    """
    saved, saved_species, saved_e0, _ = core.load(path)
    if saved.ace is None:
        raise ValueError(f"{path}: no short-range ACE")
    if model.ace is None:
        raise ValueError("the model has no short-range ACE to initialise")
    theirs, ours = core.spec(saved)["ace"], core.spec(model)["ace"]
    if theirs != ours or list(saved_species) != list(species):
        raise ValueError(
            f"ACE of {path}: {theirs}, species {saved_species}; "
            f"ACE of the model: {ours}, species {list(species)}"
        )
    if not torch.allclose(saved_e0, e0.to(saved_e0), rtol=0, atol=1e-9):
        raise ValueError(
            f"{path} was fitted on other training frames: its reference energies "
            f"{saved_e0.tolist()}, this run's {e0.tolist()}"
        )
    own = model.ace.readout[..., 1].clone()
    model.ace.load_state_dict(saved.ace.state_dict())
    if not saved.long_range:
        with torch.no_grad():
            model.ace.readout[..., 1] = own
