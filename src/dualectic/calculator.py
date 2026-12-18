"""ASE calculators of the model and of the pseudo-MBD reference.

ASE units at the boundary: Angstrom, eV, eV/Angstrom, eV/Angstrom^3. Polarisabilities are taken in
bohr^3 and the omega0 of PseudoMBD in Hartree, converted with ase.units. free_energy equals energy.

Stress: (1/V) dE/d epsilon for the symmetric strain r -> (I + epsilon) r of positions and cell,
in ASE's Voigt order xx, yy, zz, yz, xz, xy; V is the volume of atoms.cell completed by
orthogonal unit vectors (ase.cell.Cell.complete). No stress for a finite system.

Periodicity from atoms.pbc:
- three directions: the cell of the atoms;
- two (a slab): the reference natively (plane-lattice Bloch matrices); the model in a padded
  cell (systems.padded) with PADDING s_max of vacuum, s_max = q^(n_s - 1) / (2 eta). The padded
  cell follows the extent of the atoms and is differentiated through, so the forces are those of
  the reported energy and the normal stress is the virial of the open direction;
- one (a wire): the reference raises NotImplementedError; the model pads two directions;
- none: the reference natively; the model in a padded cell, or with direct=True by its direct
  sums (O(N^2)).
Padded systems are centred on their mean position first. By default (free_space=True) the pair
term treats the padded directions in free space (longrange.freespace, exact, no images; plain
PyTorch path); orders 3 and 4 keep the padded cell and its images. With free_space=False the pair
term takes the padded cell too, whose images bias the pair term of distant parts; a warning is
given once when the extent exceeds LIMITS of the vacuum.

Cell-dependent tables are rebuilt each call on the device; mesh-shape tables are cached. The
ACE's neighbour list is kept between calls (Calculator, "Neighbours").
"""

import warnings
from collections.abc import Collection, Mapping, Sequence

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator as ASECalculator
from ase.calculators.calculator import all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from ase.units import Bohr, Hartree
from torch import Tensor

from dualectic import reference
from dualectic.capture import Replay
from dualectic.longrange.rings import kappa
from dualectic.longrange.stack import first_order
from dualectic.model import ETA
from dualectic.model import Dualectic as Model
from dualectic.shortrange.neighbours import NeighbourCache
from dualectic.systems import open_extents, padded

PADDING = 5.0  # vacuum per non-periodic direction of the model, in units of s_max
# largest extent / vacuum, per number of padded directions, keeping the image error of the pair
# term within 1 %
LIMITS = {1: 0.35, 2: 0.55, 3: 0.4}

Alpha = float | Mapping[str, float] | Sequence[float] | np.ndarray


def _check_symbols(atoms: Atoms, known: Collection[str], name: str) -> None:
    """ValueError for elements of atoms that are not in known."""
    missing = sorted(set(atoms.get_chemical_symbols()) - set(known))
    if missing:
        raise ValueError(f"{name}: no entry for the elements {missing}")


def _alpha_values(atoms: Atoms, alpha: Alpha) -> np.ndarray:
    """Polarisabilities [N] in Angstrom^3 (float64) from alpha in bohr^3: a scalar, a mapping
    by chemical symbol, or one per atom.
    """
    if isinstance(alpha, Mapping):
        _check_symbols(atoms, alpha, "alpha")
        alpha = [alpha[s] for s in atoms.get_chemical_symbols()]
    return np.broadcast_to(np.asarray(alpha, dtype=np.float64), (len(atoms),)) * Bohr**3


def _polarisabilities(atoms: Atoms, alpha: Alpha, device: torch.device | str) -> Tensor:
    """_alpha_values as a float64 tensor on device."""
    return torch.tensor(_alpha_values(atoms, alpha), dtype=torch.float64, device=device)


def _system(
    atoms: Atoms, dtype: torch.dtype, device: torch.device | str, centre: bool = False
) -> tuple[Tensor, Tensor | None, tuple[bool, bool, bool], float]:
    """Positions [N, 3] (less their mean if centre),
    completed cell [3, 3] or None, periodic flags, volume.

    ValueError if a periodic direction has no cell vector.
    """
    periodic = tuple(bool(p) for p in atoms.pbc)
    positions = atoms.positions - atoms.positions.mean(0) if centre else atoms.positions
    if not any(periodic):
        return torch.tensor(positions, dtype=dtype, device=device), None, periodic, 0.0
    if not atoms.cell.array.any(1)[list(periodic)].all():
        raise ValueError(f"a periodic direction of pbc {periodic} has a zero cell vector")
    cell = atoms.cell.complete()
    both = torch.tensor(np.concatenate([positions, cell.array]), dtype=dtype, device=device)
    return both[:-3], both[-3:], periodic, cell.volume  # one transfer for both


def _store(results: dict, e: Tensor, f: Tensor, stress: Tensor | None) -> None:
    """Energy, forces and stress (Voigt) into results as float64 numpy, in one transfer."""
    parts = [e.reshape(1), f.flatten()] + ([] if stress is None else [stress.flatten()])
    host = torch.cat([t.detach().double() for t in parts]).cpu().numpy()
    results["energy"] = results["free_energy"] = float(host[0])
    results["forces"] = host[1 : 1 + f.numel()].reshape(f.shape)
    if stress is not None:
        results["stress"] = full_3x3_to_voigt_6_stress(host[-9:].reshape(3, 3))


def _model_cell(
    positions: Tensor,
    cell: Tensor | None,
    periodic: tuple[bool, bool, bool],
    padding: Tensor | None,
) -> Tensor | None:
    """Cell seen by the model: the cell, or the padded cell with padding Angstrom of vacuum
    (differentiable in positions and cell); None for a finite system by direct sums.
    """
    if padding is None:
        return cell
    return padded(positions, cell, periodic, padding)


class Calculator(ASECalculator):
    """The model (model.Dualectic) as an ASE calculator: energy (eV), forces (eV/Angstrom) and
    stress (eV/Angstrom^3).

    Args:
        model: a Dualectic; its dtype and device are used.
        alpha: polarisabilities in bohr^3 (scalar, by symbol, or per atom), for a model without
            an ACE; species: chemical symbols in the order of the ACE's labels, with an ACE.
        direct: finite systems by the model's direct sums instead of a padded cell.
        skin: neighbour-list skin in Angstrom (ACE only).
        capture: record each step in a CUDA graph and replay it (dualectic.capture); off CUDA,
            or with fewer than three periodic directions, calls run eagerly.
        padding: vacuum of non-periodic directions in units of s_max (None: PADDING).
        free_space: the pair term of a padded system in free space (module docstring).

    The neighbour list (attribute neighbours) is kept between calls and rebuilt when atoms move
    beyond the skin. Example::

        atoms.calc = Calculator(Dualectic(RadialBasis(l_max=4)), alpha={"H": 4.5, "O": 5.3})
        atoms.get_forces()
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]
    name = "dualectic"  # ASE would take it from the class name

    def __init__(
        self,
        model: Model,
        alpha: Alpha | None = None,
        species: Sequence[str] | None = None,
        direct: bool = False,
        skin: float = 1.0,
        capture: bool = False,
        padding: float | None = None,
        free_space: bool = True,
    ):
        has_ace = model.ace is not None
        if (species is not None, alpha is not None) != (has_ace, not has_ace):
            raise ValueError("give species if the model has an ACE, else alpha")
        if padding is not None and not padding > 0:
            raise ValueError(f"padding must be positive, got {padding}")
        super().__init__()
        self.model, self.alpha, self.species, self.direct = model, alpha, species, direct
        self.padding, self._warned, self._eta = padding, False, ((), 0.0)
        self.free_space = free_space
        self.neighbours = NeighbourCache(model.ace.cutoff, skin) if has_ace else None
        self._kept: tuple[tuple, Tensor] | None = None
        self.replay = Replay() if capture else None

    def _inputs(self, dtype: torch.dtype, device: torch.device) -> tuple:
        """(species labels or None, alpha or None, host identity) on device, cached."""
        if self.species is None:
            values = _alpha_values(self.atoms, self.alpha)
            identity = values.tobytes()
            key = ("alpha", identity, dtype, device)
        else:
            identity = self.atoms.numbers.tobytes()  # the symbols, without a list of strings
            key = ("species", identity, device)
        if self._kept is None or self._kept[0] != key:
            if self.species is None:
                t = torch.tensor(values, dtype=torch.float64, device=device).to(dtype)
            else:
                _check_symbols(self.atoms, self.species, "species")
                labels = [self.species.index(s) for s in self.atoms.get_chemical_symbols()]
                t = torch.tensor(labels, device=device)
            self._kept = key, t
        t = self._kept[1]
        return (None, t, identity) if self.species is None else (t, None, identity)

    def _check_extent(self, periodic: tuple[bool, bool, bool], vacuum: float) -> None:
        """Warn once if the atoms extend along a padded
        direction beyond LIMITS of the vacuum (1/eta units)."""
        if self._warned:
            return
        eta = self.model.eta
        key = (id(eta), eta._version, eta.device)
        if self._eta[0] != key:
            self._eta = key, float(eta.detach().cpu())
        cell = self.atoms.cell.complete().array if any(periodic) else None
        extent = float(open_extents(self.atoms.positions, cell, periodic).max())
        limit, width = LIMITS[3 - sum(periodic)], vacuum / self._eta[1]
        if extent > limit * width:
            self._warned = True
            need = extent / limit / width * (PADDING if self.padding is None else self.padding)
            warnings.warn(
                f"the atoms extend {extent:.1f} Angstrom along a non-periodic direction, more "
                f"than {limit} of the {width:.1f} Angstrom of vacuum of the padded cell: the pair "
                f"energy of parts of the system that far apart can be off by more than 1 % (images "
                f"across the vacuum); padding >= {need:.1f} (units of s_max) keeps it within 1 %",
                stacklevel=2,
            )

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        p = self.model.eta.detach()
        pbc = self.atoms.pbc
        pad = not pbc.all() and (pbc.any() or not self.direct)
        x, cell, periodic, volume = _system(self.atoms, p.dtype, p.device, centre=pad)
        padding = None  # vacuum in Angstrom on the device
        if pad:
            vacuum = (PADDING if self.padding is None else self.padding) * max(
                s for s, _ in self.model.basis.rungs()
            )
            padding = torch.full_like(p, vacuum) / p
            if not self.free_space:
                self._check_extent(periodic, vacuum)
        free = {"periodic": periodic} if pad and self.free_space else {}
        fused = self.model.fused
        species, alpha, inputs = self._inputs(p.dtype, p.device)
        model_cell, edges = _model_cell(x, cell, periodic, padding), None
        if self.neighbours is not None:
            with torch.no_grad():
                edges = self.neighbours(x, model_cell, periodic)
        if self.replay is not None:
            self.replay.replayed = False
        if self.replay is not None and all(periodic):
            rows = self.atoms.cell.array
            out = self.replay(self.model, x, cell, rows, species, alpha, edges, inputs)
            if out is not None:
                _store(self.results, *out)
                return
        if set(properties) <= {"energy", "free_energy"}:
            with torch.no_grad():
                e = self.model.energy(x, model_cell, species, alpha, fused, edges, **free)
            self.results["energy"] = self.results["free_energy"] = e.item()
            return
        x.requires_grad_()
        strain = x.new_zeros(3, 3, requires_grad=True)
        deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
        y = x @ deform.mT
        strained = None if cell is None else cell @ deform.mT
        model_cell = _model_cell(y, strained, periodic, padding)
        with first_order(inputs_only=True):
            e = self.model.energy(y, model_cell, species, alpha, fused, edges, **free)
            gx, gs = torch.autograd.grad(e, (x, strain))
        _store(self.results, e, -gx, None if cell is None else gs / volume)


class PseudoMBD(ASECalculator):
    """The pseudo-MBD reference (dualectic.reference) as an ASE calculator: the energy of
    Eq. eq:pseudo_mbd by diagonalisation, in float64, with forces and stress.

    alpha in bohr^3 (as for Calculator), omega0 in Hartree, eta in 1/Angstrom; kgrid the shifted
    Monkhorst-Pack grid (1 along non-periodic directions); n_max the highest ring order of
    "ring_energies". Periodic, slab and finite systems; a wire raises NotImplementedError.
    Example: ``atoms.calc = PseudoMBD(alpha={"Na": 10.0, "Cl": 15.0}, kgrid=(4, 4, 4))``.
    Extra properties, with w = alpha:
    - "spectral_interval": [min mu, max mu] of A^(1/2) T A^(1/2) at zero frequency; the ring series
      converges only inside (-1, 1);
    - "ring_energies": E^(n) = -(omega0 kappa_n / (2 pi n)) E_n[psi_n] in eV, n = 2..n_max
      (Eq. eq:mbd_sum_rings).
    """

    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "stress",
        "spectral_interval",
        "ring_energies",
    ]

    def __init__(
        self,
        alpha: Alpha,
        kgrid: tuple[int, int, int],
        omega0: float = 0.43,
        eta: float = ETA,
        n_max: int = 4,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.alpha, self.kgrid, self.omega0 = alpha, kgrid, omega0 * Hartree
        self.eta, self.n_max, self.device = eta, n_max, device

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        x, cell, periodic, volume = _system(self.atoms, torch.float64, self.device)
        if sum(periodic) == 1:
            raise NotImplementedError(
                "pseudo-MBD treats three, two (slab) or no periodic directions; "
                "one periodic direction (a wire) is not implemented"
            )
        alpha = _polarisabilities(self.atoms, self.alpha, self.device)
        omega = torch.full_like(alpha, self.omega0)
        grid = tuple(k if p else 1 for k, p in zip(self.kgrid, periodic, strict=True))
        want = {"energy" if p == "free_energy" else p for p in properties}
        if want & {"forces", "stress"}:
            e, f, s = reference.energy_forces_stress(
                x, alpha, omega, self.eta, cell, grid, periodic=periodic
            )
            _store(self.results, e, f, s)
            want.discard("energy")
        if not want - {"forces", "stress"}:
            return
        matrices, weights = reference.coupling_matrices(x, self.eta, cell, grid, periodic=periodic)
        if "energy" in want:
            e = reference.energy(matrices, weights, alpha, omega).item()
            self.results["energy"] = self.results["free_energy"] = e
        if want & {"spectral_interval", "ring_energies"}:
            sums, interval = reference.ring_sums(matrices, weights, alpha, self.n_max)
            terms = [-self.omega0 * kappa(n) / (2 * np.pi * n) for n in range(2, self.n_max + 1)]
            self.results["ring_energies"] = np.array(terms) * sums.cpu().numpy()
            self.results["spectral_interval"] = interval.cpu().numpy()
