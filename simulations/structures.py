"""Builder of the molecular P4 liquid: ase.Atoms periodic in three directions, lengths in
Angstrom, tags marking the molecule of each atom."""

import math

import numpy as np
from ase import Atoms
from ase.units import _amu

P_MASS = 30.973762  # amu
P4_BOND = 2.2  # Angstrom


def atoms_per_A3(grams_per_cm3: float, mass_amu: float = P_MASS) -> float:
    """Number density in atoms per Angstrom^3 of a mass density in g/cm^3."""
    return grams_per_cm3 / (mass_amu * _amu * 1e3) * 1e-24


def p4_molecule(bond: float = P4_BOND) -> Atoms:
    """One P4 tetrahedron of edge `bond`, centred at the origin, no cell."""
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    return Atoms("P4", positions=v * bond / (2 * math.sqrt(2)))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random rotation matrix (QR of a Gaussian matrix with fixed signs)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _insert(
    n_molecules: int,
    edge: float,
    rng: np.random.Generator,
    min_distance: float,
    bond: float,
    attempts: int,
) -> np.ndarray | None:
    """Positions [4 n, 3] by random sequential insertion, or None after `attempts` failures in a
    row."""
    shape = p4_molecule(bond).positions
    placed = np.zeros((0, 3))
    failures = 0
    while failures < attempts:
        new = rng.uniform(0, edge, 3) + shape @ _rotation(rng).T
        if len(placed):
            d = new[:, None, :] - placed[None, :, :]
            d -= edge * np.round(d / edge)
            if (np.einsum("ijk,ijk->ij", d, d) < min_distance**2).any():
                failures += 1
                continue
        failures = 0
        placed = np.vstack([placed, new])
        if len(placed) == 4 * n_molecules:
            return placed
    return None


def _rotate(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectors v [n, k, 3] of molecule i rotated by the rotation vector w[i] (Rodrigues)."""
    angle = np.linalg.norm(w, axis=1, keepdims=True)
    axis = w / np.where(angle > 0, angle, 1.0)
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    a = axis[:, None, :]
    dot = (v * a).sum(-1, keepdims=True)
    return v * cos + np.cross(a, v) * sin + a * dot * (1 - cos)


def separate(
    positions: np.ndarray, edge: float, target: float, steps: int = 3000
) -> tuple[np.ndarray, float]:
    """Molecules of four atoms moved as rigid bodies by gradient descent until no two molecules
    are closer than target, or after steps. Returns (positions [4 n, 3], smallest distance)."""
    x = positions.reshape(-1, 4, 3).copy()
    n = len(x)
    other = np.repeat(np.arange(n), 4)
    other = other[:, None] != other[None, :]
    closest = 0.0
    for _ in range(steps + 1):
        d = x.reshape(-1, 1, 3) - x.reshape(1, -1, 3)
        d -= edge * np.round(d / edge)
        r = np.sqrt((d * d).sum(-1))
        closest = float(r[other].min())
        if closest >= target:
            break
        aim = target + 0.05  # past the target, so that it is reached in finitely many steps
        push = np.where(other & (r < aim), (aim - r) / np.maximum(r, 1e-12), 0.0)
        f = (push[..., None] * d).sum(1).reshape(n, 4, 3)  # on each atom, away from overlaps
        centre = x.mean(1, keepdims=True)
        torque = np.cross(x - centre, f).sum(1)
        x = _rotate(x - centre, 0.05 * torque) + centre + 0.2 * f.mean(1, keepdims=True)
    return x.reshape(-1, 3), closest


def p4_liquid(
    n_molecules: int,
    density: float,
    seed: int,
    min_distance: float = 3.0,
    bond: float = P4_BOND,
    attempts: int = 5_000,
) -> Atoms:
    """n_molecules random P4 tetrahedra in a cube at `density` atoms per Angstrom^3: random
    sequential insertion at the largest feasible distance from min_distance down to 2.0, then
    separate to min_distance. atoms.info["min_distance"]: the distance reached."""
    edge = (4 * n_molecules / density) ** (1 / 3)
    trials = np.arange(min_distance, min(min_distance, 2.0) - 1e-9, -0.2)
    for d_min in trials:
        placed = _insert(n_molecules, edge, np.random.default_rng(seed), d_min, bond, attempts)
        if placed is not None:
            break
    else:
        raise RuntimeError(f"no insertion of {n_molecules} P4 at {density} atoms/A^3")
    placed, closest = separate(placed, edge, min_distance)
    atoms = Atoms(f"P{4 * n_molecules}", positions=placed, cell=[edge] * 3, pbc=True)
    atoms.set_tags(np.repeat(np.arange(n_molecules), 4))
    atoms.info["min_distance"] = closest
    atoms.wrap()
    return atoms
