"""Random packings and the reference systems of the tests, in units of 1/eta, and a small model
file for the simulation tests.

A system is (positions [N, 3], cell [3, 3] with lattice vectors as rows or None, periodic flags).
A seed gives the same positions bit for bit.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

System = tuple[Tensor, Tensor | None, tuple[bool, bool, bool]]


def random_packing(
    rng: np.random.Generator,
    box: Sequence[float],
    n: int,
    d_min: float = 0.8,
    periodic: tuple[bool, bool, bool] = (True, True, True),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """n points uniform in [0, box_1] x [0, box_2] x [0, box_3], redrawn while closer than d_min to
    an earlier point (minimum image in periodic directions). Returns [n, 3].
    """
    box = np.asarray(box, dtype=np.float64)
    points = np.empty((0, 3))
    while len(points) < n:
        p = rng.uniform(0, 1, 3) * box
        d = points - p
        d = np.where(periodic, d - box * np.round(d / box), d)
        if not (np.einsum("ij,ij->i", d, d) < d_min * d_min).any():
            points = np.vstack([points, p])
    return torch.from_numpy(points).to(dtype=dtype, device=device)


def _grid(n: int, spacing: float) -> np.ndarray:
    """Simple cubic grid of n^3 points, [n^3, 3]."""
    return np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * spacing


def reference_systems(
    seed: int = 7, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> dict[str, System]:
    """Systems drawn from seed, at density eta^3 unless stated.

    bulk4/5/6: periodic cubes of edge 4, 5, 6. slab5x3, slab6x2, slab6x4: cell diag(L, L, h),
    periodic in x and y only. cluster64, cluster216: cubes of edge 4 and 6, no cell. dilute64,
    dilute27: grids of spacing 2 in periodic cubes of edge 8 and 6 plus normal noise of standard
    deviation 0.25. force32: 32 atoms in a periodic cube of volume 32. Packings use d_min 0.8.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, System] = {}

    def add(name: str, pos: Tensor, edges: list[float] | None, periodic: tuple[bool, ...]) -> None:
        cell = (
            None if edges is None else torch.diag(torch.tensor(edges, dtype=dtype, device=device))
        )
        out[name] = (pos.to(dtype=dtype, device=device), cell, periodic)

    for edge in (4, 5, 6):
        add(f"bulk{edge}", random_packing(rng, [edge] * 3, edge**3), [edge] * 3, (True,) * 3)
    for edge, h in ((5, 3), (6, 2), (6, 4)):
        flags = (True, True, False)
        pos = random_packing(rng, [edge, edge, h], edge * edge * h, periodic=flags)
        add(f"slab{edge}x{h}", pos, [edge, edge, h], flags)
    for edge in (4, 6):
        pos = random_packing(rng, [edge] * 3, edge**3, periodic=(False,) * 3)
        add(f"cluster{edge**3}", pos, None, (False,) * 3)
    g = _grid(4, 2.0)
    add(
        "dilute64", torch.from_numpy(g + rng.normal(scale=0.25, size=g.shape)), [8] * 3, (True,) * 3
    )
    g = _grid(3, 2.0)
    add(
        "dilute27", torch.from_numpy(g + rng.normal(scale=0.25, size=(27, 3))), [6] * 3, (True,) * 3
    )
    edge = 32 ** (1 / 3)
    add("force32", random_packing(rng, [edge] * 3, 32), [edge] * 3, (True,) * 3)
    return out


def bulk(n: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Positions, cell (Angstrom), alpha and species {0, 1} of n atoms uniform in a cube at the
    density eta^3 (seed n), float64 rounded to float32."""
    from dualectic.model import ALPHA, ETA

    f64 = torch.float64
    g, edge = torch.Generator().manual_seed(n), n ** (1 / 3) / ETA
    x = edge * torch.rand(n, 3, generator=g, dtype=f64)
    alpha = ALPHA * (0.5 + torch.rand(n, generator=g, dtype=f64))
    species = torch.randint(0, 2, (n,), generator=g)
    cell = edge * torch.eye(3, dtype=f64)
    return x.float().double(), cell.float().double(), alpha.float().double(), species


def model_file(path, n_max: int = 4) -> str:
    """A small phosphorus model with a random ACE, saved as a model file (simulation tests)."""
    from dualectic import ACE, Dualectic, RadialBasis
    from dualectic.train import save

    torch.manual_seed(0)
    ace = ACE(1, 8, 8, 3, 3, 8, 5.0, torch.Generator().manual_seed(0))
    model = Dualectic(RadialBasis(l_max=2), n_max=n_max, rank=16, ace=ace).double()
    save(path, model, ["P"], torch.zeros(1, dtype=torch.float64), {})
    return str(path)
