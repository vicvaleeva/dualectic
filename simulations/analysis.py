"""Analysis of stored frames of the liquid: pair distribution of atoms and of molecular centres,
the share of intact starting P4 molecules, the temperatures of translation, rotation and
vibration of the molecules, block averages, and the energy and pressure of each ring order on the
same frames. Lengths in Angstrom, energies in eV."""

import math
from collections.abc import Sequence

import numpy as np
import torch
from ase import Atoms
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from ase.units import kB

BOND = 2.7  # P-P bond cutoff


def rdf(frames: Sequence[Atoms], r_max: float, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """(r [bins] bin centres, g(r) [bins]) averaged over frames, all pairs of atoms with periodic
    images: g = n(r) / (N rho 4 pi r^2 dr) per frame, rho = N / V."""
    edges = np.linspace(0.0, r_max, bins + 1)
    g = np.zeros(bins)
    for a in frames:
        d = neighbor_list("d", a, r_max)
        hist = np.histogram(d, edges)[0]
        shell = 4 / 3 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        g += hist / (len(a) * len(a) / a.get_volume() * shell)
    return (edges[1:] + edges[:-1]) / 2, g / len(frames)


def p4_intact(a: Atoms, groups: Sequence[np.ndarray], cutoff: float = BOND) -> float:
    """Share of the groups of four atoms (the starting P4 molecules) whose six distances
    (minimum image) are all below cutoff; contacts with other molecules do not count."""
    d = a.get_all_distances(mic=True)
    pairs = np.triu_indices(4, 1)
    return float(np.mean([(d[np.ix_(m, m)][pairs] < cutoff).all() for m in groups]))


def centres(a: Atoms, groups: Sequence[np.ndarray]) -> np.ndarray:
    """Geometric centres [G, 3] of groups of atoms, each made whole by the minimum image relative
    to its first atom."""
    out = np.zeros((len(groups), 3))
    for k, m in enumerate(groups):
        d = a.positions[m] - a.positions[m[0]]
        frac = np.linalg.solve(a.cell.array.T, d.T).T
        d = (frac - np.round(frac)) @ a.cell.array
        out[k] = a.positions[m[0]] + d.mean(0)
    return out


def mode_temperatures(a: Atoms) -> dict[str, float]:
    """Temperatures (K) of the translation, rotation and internal vibration of the molecules
    (tags; equal sizes of at least 3 atoms, not linear)."""
    order = np.argsort(a.get_tags(), kind="stable")
    n = len(np.unique(a.get_tags()))
    m = a.get_masses()[order].reshape(n, -1, 1)
    x, p = (q[order].reshape(n, -1, 3) for q in (a.positions, a.get_momenta()))
    d = x - x[:, :1]
    d = find_mic(d.reshape(-1, 3), a.cell, a.pbc)[0].reshape(d.shape)
    total = m.sum(1)
    d -= (m * d).sum(1, keepdims=True) / total[:, None]
    p0 = p.sum(1)
    spin = np.cross(d, p).sum(1)
    square = (m * d**2).sum((1, 2))[:, None, None] * np.eye(3)
    inertia = square - np.einsum("nij,nik->njk", m * d, d)
    translation = (p0**2 / total).sum()
    rotation = (spin * np.linalg.solve(inertia, spin[..., None])[..., 0]).sum()
    internal = (p**2 / m).sum() - translation - rotation
    free = n * (3 * x.shape[1] - 6)
    parts = {"t_trans": (translation, 3 * n), "t_rot": (rotation, 3 * n), "t_vib": (internal, free)}
    return {k: float(e / (f * kB)) for k, (e, f) in parts.items()}


def centre_frames(frames: Sequence[Atoms], groups: Sequence[np.ndarray]) -> list[Atoms]:
    """Each frame as Atoms of its group centres (symbol X), same cell, for rdf."""
    return [
        Atoms(f"X{len(groups)}", positions=centres(a, groups), cell=a.cell, pbc=a.pbc)
        for a in frames
    ]


def block_average(x: np.ndarray, blocks: int = 10) -> tuple[float, float]:
    """(mean, standard error from `blocks` equal blocks) of a time series."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x) // blocks * blocks
    means = x[:n].reshape(blocks, -1).mean(1)
    return float(x.mean()), float(means.std(ddof=1) / math.sqrt(blocks))


def order_series(calc, frames: Sequence[Atoms]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{n: (energy [F] eV, pressure [F] GPa)} of ring order n alone on each frame, by setting the
    series weights of calc's model to one order at a time (short-range energy off)."""
    from ase.units import GPa

    model = calc.model
    saved, short = model.series.detach().clone(), model.short_range
    out = {}
    try:
        model.short_range = False
        for k in range(len(saved)):
            with torch.no_grad():
                model.series.zero_()
                model.series[k] = saved[k]
            e, p = [], []
            for a in frames:
                a = a.copy()
                calc.reset()
                a.calc = calc
                e.append(a.get_potential_energy())
                p.append(-a.get_stress()[:3].mean() / GPa)
            out[k + 2] = (np.array(e), np.array(p))
    finally:
        with torch.no_grad():
            model.series.copy_(saved)
        model.short_range = short
        calc.reset()
    return out
