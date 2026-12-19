"""Pseudo-MBD reference of a periodic supercell (Eq. eq:pseudo_mbd).

E_ref from the eigenvalues of A^(1/2) T(q) A^(1/2) on a shifted k-grid, and its exact ring terms
E^(n)_ref = -(omega0 kappa_n / (2 pi n)) <Tr (A T)^n>_q with their forces. Arrays are cached in
a directory, keyed by the atoms, the polarisabilities, the grid, ETA, OMEGA0 and the sources of
the reference (cache_key). A supercell is m^3 copies of the unit cell on the grid^3 k-grid, or,
for a point that is only timed, m_1 m_2 m_3 copies on a grid of g_1 g_2 g_3 points.
"""

import hashlib
import json
import math
import os
import resource
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from bench import cells
from bench.timing import environment, timed
from dualectic import reference
from dualectic.longrange.rings import kappa
from dualectic.model import ETA, OMEGA0

F64 = torch.float64
N_MAX = 4  # exact rings of orders 2 to 4
_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = _ROOT / "src" / "dualectic"
_SOURCES = (
    _PACKAGE / "reference.py",
    _PACKAGE / "decomposition" / "coupling.py",
    _PACKAGE / "decomposition" / "basis.py",
    _PACKAGE / "longrange" / "rings.py",
    _ROOT / "bench" / "pseudo_mbd.py",
)


def _three(grid: int | Sequence[int]) -> tuple[int, int, int]:
    return (grid,) * 3 if isinstance(grid, int) else tuple(grid)


def k_points(grid: int | Sequence[int]) -> int:
    """Number of k-points of the shifted grid after time reversal."""
    return len(reference.kgrid(_three(grid))[1])


def cache_key(system: str, m: int, grid: int) -> str:
    """Name of the cached arrays of the reference (system, m, grid)."""
    atoms = cells.supercell(system, m)
    data = [atoms.positions, atoms.cell.array, cells.polarisabilities(atoms)]
    digest = hashlib.sha256(
        b"".join(a.tobytes() for a in data)
        + repr((grid, N_MAX, ETA, OMEGA0)).encode()
        + b"".join(p.read_bytes() for p in _SOURCES)
    ).hexdigest()[:16]
    return f"{system}_m{m}_g{grid}_{digest}"


def tensors(
    system: str, m: int | Sequence[int], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Positions [N, 3], cell [3, 3] (Angstrom) and polarisabilities [N] (Angstrom^3) of the
    supercell, float64 on device."""
    atoms = cells.supercell(system, m)
    x = torch.tensor(atoms.positions, dtype=F64, device=device)
    cell = torch.tensor(atoms.cell.array, dtype=F64, device=device)
    return x, cell, torch.tensor(cells.polarisabilities(atoms), dtype=F64, device=device)


def ring_forces(
    x: Tensor, cell: Tensor, grid: tuple[int, int, int], n_max: int, alpha: Tensor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E^(n)_ref [n_max - 1] (eV), their forces [n_max - 1, N, 3] (eV/Angstrom) and the spectral
    interval [2] on the shifted grid; x [N, 3], cell [3, 3] in Angstrom, alpha [N] in Angstrom^3."""
    y = x.detach().requires_grad_()
    points, weights = reference.kgrid(grid, device=x.device)
    sums, grads, ends = 0, 0, []
    for k, w in zip(points, weights, strict=True):
        t = reference.bloch_matrix(y, cell, k, ETA)
        s, interval = reference.ring_sums([t], w[None], alpha, n_max)
        g = [torch.autograd.grad(s[i], y, retain_graph=True)[0] for i in range(n_max - 1)]
        sums, grads = sums + s.detach(), grads + torch.stack(g)
        ends.append(interval.detach())
    terms = [-OMEGA0 * kappa(n) / (2 * math.pi * n) for n in range(2, n_max + 1)]
    terms = torch.tensor(terms, dtype=F64, device=x.device)
    ends = torch.stack(ends)
    interval = torch.stack([ends[:, 0].min(), ends[:, 1].max()])
    rings, forces = terms * sums, -(terms[:, None, None] * grads)
    return rings.cpu().numpy(), forces.cpu().numpy(), interval.cpu().numpy()


def max_rss() -> int:
    """Peak resident set of this process in bytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024, 1)[sys.platform == "darwin"]


def reference_point(spec: dict) -> dict:
    """Pseudo-MBD of the supercell of spec on spec["grid"]: the timed energy-and-forces step,
    printed at once as a JSON line, then the rings and their forces; arrays saved in
    spec["cache"], a summary returned. Kind "timing" (m and grid per cell row): the step only."""
    device = torch.device(spec["device"])
    x, cell, alpha = tensors(spec["system"], spec["m"], device)
    omega = torch.full_like(alpha, OMEGA0)
    grid = _three(spec["grid"])
    out = {}

    def step() -> None:
        # no stress, as the model step
        out["ef"] = reference.energy_forces_stress(x, alpha, omega, ETA, cell, grid, stress=False)

    t = timed(step, spec["repeats"], spec["warmup"], device)
    energy, forces = out["ef"][0].item(), out["ef"][1].cpu().numpy()
    del out["ef"]
    cost = {
        "seconds": t["min"],
        "peak_memory": t["peak_memory"],
        "max_rss": max_rss(),
        "k_points": k_points(spec["grid"]),
        "energy": energy,
        "energy_mev_per_atom": 1e3 * energy / len(x),
        "rms_force": float(np.sqrt((forces * forces).mean())),
        "environment": environment(device),
    }
    if spec["kind"] == "timing":
        return cost
    print(json.dumps(cost), flush=True)  # kept if the rings below do not finish
    rings, ring_f, interval = ring_forces(x, cell, grid, N_MAX, alpha)
    path = Path(spec["cache"]) / f"{spec['key']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".part"), "wb") as fh:
        np.savez(fh, energy=energy, forces=forces, rings=rings, ring_forces=ring_f)
    os.replace(path.with_suffix(".part"), path)
    lo, hi = interval.tolist()
    return cost | {
        "rings": rings.tolist(),
        "spectral_interval": [lo, hi],
        "series_converges": -1 < lo and hi < 1,
    }


def load_reference(cache: Path, key: str, tile: int = 1) -> dict[str, np.ndarray]:
    """The cached arrays of a reference, its cell repeated tile^3 times (Atoms.repeat order)."""
    with np.load(cache / f"{key}.npz") as f:
        ref = {k: f[k] for k in f.files}
    c = tile**3
    return {
        "energy": ref["energy"] * c,
        "rings": ref["rings"] * c,
        "forces": np.tile(ref["forces"], (c, 1)),
        "ring_forces": np.tile(ref["ring_forces"], (1, c, 1)),
    }
