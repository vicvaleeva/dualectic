"""Unit cells of Section sec:results: liquid water and a bundle of carbon nanotubes, in Angstrom.

water: 64 rigid TIP3P molecules (O, H, H) in a periodic cube of edge 12.42 Angstrom (1 g/cm^3),
read from WATER_FILE, made by `python -m bench.cells`: a 4 x 4 x 4 lattice of randomly oriented
molecules, then 1 ps of Langevin dynamics with the TIP3P model of ASE (W. L. Jorgensen et al.,
J. Chem. Phys. 79, 926 (1983)), rigid molecules, 1 fs steps, 300 K, friction 0.02/fs, seed 0; the
last frame.

nanotube: a hexagonal bundle of armchair (6,6) tubes (ase.build.nanotube, bond 1.42 Angstrom), one
tube and 4 periods per cell (96 atoms); lattice constant = tube diameter + 3.35 Angstrom; every
coordinate displaced by a normal draw of 0.05 Angstrom (seed 0).

Polarisabilities in bohr^3: H 9/2 (exact) and O 5.3 free atoms (P. Schwerdtfeger and
J. K. Nagle, Mol. Phys. 117, 1200 (2019)); C 8.6, sp2 carbon screened as in MBD@rsSCS
(A. Ambrosetti et al., J. Chem. Phys. 140, 18A508 (2014)) with the Hirshfeld ratio 0.863
(B. Gobre and A. Tkatchenko, Nat. Commun. 4, 2341 (2013)).
"""

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.build import nanotube
from ase.calculators.tip3p import TIP3P, angleHOH, rOH
from ase.constraints import FixBondLengths
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

POLARISABILITY = {"H": 4.5, "C": 8.6, "O": 5.3}  # bohr^3
WATER_FILE = Path(__file__).resolve().parent / "data" / "water64.txt"
WATER_EDGE = 12.42  # Angstrom: 64 molecules at 1 g/cm^3
WATER_STEPS = 1000  # 1 ps of 1 fs
TUBE_GAP = 3.35  # Angstrom between the walls of neighbouring tubes
TUBE_NOISE = 0.05  # Angstrom
NAMES = ("water", "nanotube")


def polarisabilities(atoms: Atoms) -> np.ndarray:
    """Static polarisabilities [N] in Angstrom^3 from POLARISABILITY (bohr^3), float64."""
    return np.array([POLARISABILITY[s] for s in atoms.get_chemical_symbols()]) * units.Bohr**3


def molecule() -> np.ndarray:
    """O, H, H [3, 3] of the rigid TIP3P molecule, O at the origin."""
    half = math.radians(angleHOH) / 2
    s, c = math.sin(half), math.cos(half)
    return np.vstack([np.zeros(3), rOH * np.array([[s, 0.0, c], [-s, 0.0, c]])])


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniform random rotation [3, 3]."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def water_lattice(seed: int = 0, per_edge: int = 4, edge: float = WATER_EDGE) -> Atoms:
    """per_edge^3 randomly oriented molecules on a cubic lattice in a periodic cube."""
    rng = np.random.default_rng(seed)
    step = edge / per_edge
    sites = np.stack(np.meshgrid(*[np.arange(per_edge)] * 3, indexing="ij"), -1).reshape(-1, 3)
    mol = molecule()
    pos = [(s + 0.5) * step + mol @ _rotation(rng).T for s in sites]
    return Atoms("OH2" * len(sites), positions=np.vstack(pos), cell=[edge] * 3, pbc=True)


def whole(atoms: Atoms) -> Atoms:
    """Molecules O, H, H with each oxygen wrapped into the cell and its hydrogens beside it."""
    n = len(atoms) // 3
    pos = atoms.positions.reshape(n, 3, 3)
    frac = np.linalg.solve(atoms.cell.array.T, pos[:, 0].T).T
    o = (frac - np.floor(frac)) @ atoms.cell.array
    pos = pos - pos[:, :1] + o[:, None]
    symbols = atoms.get_chemical_symbols()
    return Atoms(symbols, positions=pos.reshape(-1, 3), cell=atoms.cell.array, pbc=True)


class _Bonds(FixBondLengths):
    """FixBondLengths without the minimum image: molecules stay whole during a run."""

    def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
        super().adjust_positions(_open(atoms), new)

    def adjust_momenta(self, atoms: Atoms, p: np.ndarray) -> None:
        super().adjust_momenta(_open(atoms), p)


def _open(atoms: Atoms) -> Atoms:
    return Atoms(atoms.numbers, atoms.positions, masses=atoms.get_masses())


def water_dynamics(seed: int = 0, steps: int = WATER_STEPS) -> Atoms:
    """water_lattice(seed) after steps of TIP3P Langevin dynamics (module docstring)."""
    atoms = water_lattice(seed)
    n = len(atoms) // 3
    pairs = [(3 * i + j, 3 * i + (j + 1) % 3) for i in range(n) for j in range(3)]
    atoms.constraints = _Bonds(pairs, tolerance=1e-10)
    atoms.calc = TIP3P(rc=6.0)
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=rng)
    md = Langevin(
        atoms, units.fs, temperature_K=300, friction=0.02 / units.fs, rng=rng, fixcm=False
    )
    md.run(steps)
    return whole(atoms)


def write_water(path: Path = WATER_FILE, seed: int = 0, steps: int = WATER_STEPS) -> None:
    """Run water_dynamics and store the frame as text: comment lines, cell rows, symbol x y z."""
    atoms = water_dynamics(seed, steps)
    head = [
        f"# 64 rigid TIP3P water molecules, periodic cube of edge {WATER_EDGE} A (1 g/cm^3).",
        "# Made by python -m bench.cells: a 4x4x4 lattice of randomly oriented molecules, then",
        "# Langevin dynamics with ASE's TIP3P (rc 6.0), FixBondLengths, 1 fs, 300 K,",
        f"# friction 0.02/fs, seed {seed}, {steps} steps; last frame, molecules whole. Angstrom.",
        "# Three cell rows, then symbol x y z.",
    ]
    rows = [" ".join(f"{v:.10f}" for v in r) for r in atoms.cell.array]
    symbols = atoms.get_chemical_symbols()
    lines = [
        f"{s} {x:.10f} {y:.10f} {z:.10f}"
        for s, (x, y, z) in zip(symbols, atoms.positions, strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head + rows + lines) + "\n")


def read_cell(path: Path) -> Atoms:
    """The periodic Atoms of a file of write_water."""
    rows = [r.split() for r in path.read_text().splitlines() if r and not r.startswith("#")]
    cell = np.array(rows[:3], dtype=np.float64)
    symbols = [r[0] for r in rows[3:]]
    pos = np.array([r[1:] for r in rows[3:]], dtype=np.float64)
    return Atoms(symbols, positions=pos, cell=cell, pbc=True)


def water() -> Atoms:
    """The stored water cell (192 atoms)."""
    return read_cell(WATER_FILE)


def bundle(seed: int = 0, length: int = 4, noise: float = TUBE_NOISE) -> Atoms:
    """The nanotube cell (module docstring), positions displaced by noise (normal, seed)."""
    tube = nanotube(6, 6, length=length, bond=1.42)
    xy = tube.positions[:, :2]
    diameter = 2 * np.linalg.norm(xy - xy.mean(0), axis=1).mean()
    a = diameter + TUBE_GAP
    cell = np.array(
        [[a, 0.0, 0.0], [a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, tube.cell[2, 2]]]
    )
    centre = (cell[0] + cell[1]) / 2
    pos = tube.positions - np.append(xy.mean(0), 0.0) + centre
    pos = pos + np.random.default_rng(seed).normal(0.0, noise, pos.shape)
    atoms = Atoms(tube.get_chemical_symbols(), positions=pos, cell=cell, pbc=True)
    atoms.wrap()
    return atoms


def unit_cell(name: str) -> Atoms:
    """The unit cell of NAMES."""
    return {"water": water, "nanotube": bundle}[name]()


def supercell(name: str, m: int | Sequence[int]) -> Atoms:
    """The unit cell repeated m times along each cell row (m_i times along row i)."""
    return unit_cell(name).repeat(m if isinstance(m, int) else tuple(m))


if __name__ == "__main__":
    write_water(Path(sys.argv[1]) if len(sys.argv) > 1 else WATER_FILE)
