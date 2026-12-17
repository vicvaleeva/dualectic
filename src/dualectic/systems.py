"""Vacuum padding of the non-periodic directions of a system."""

import numpy as np
import torch
from torch import Tensor


def padded(
    positions: Tensor,
    cell: Tensor | None,
    periodic: tuple[bool, bool, bool],
    padding: float | Tensor,
) -> Tensor:
    """Periodic cell [3, 3] with each non-periodic row replaced by a padded vacuum row.

    The replaced row is a unit vector orthogonal to the periodic rows
    and earlier replaced rows (Gram-Schmidt on cell, or the identity
    for None), times the extent of the positions along it plus padding.
    """
    frame = torch.eye(3, dtype=positions.dtype, device=positions.device) if cell is None else cell
    order = [a for a in range(3) if periodic[a]] + [a for a in range(3) if not periodic[a]]
    q, r = torch.linalg.qr(frame[order].mT)
    rows = list(frame.unbind(0))
    for i, a in enumerate(order):
        if not periodic[a]:
            e = q[:, i] * torch.sign(r[i, i])
            x = positions @ e
            rows[a] = e * (x.max() - x.min() + padding)
    return torch.stack(rows)


def open_extents(
    positions: np.ndarray, cell: np.ndarray | None, periodic: tuple[bool, bool, bool]
) -> np.ndarray:
    """Float64 extents of positions along the padded
    directions of padded, one per non-periodic axis."""
    frame = np.eye(3) if cell is None else np.asarray(cell, dtype=np.float64)
    order = [a for a in range(3) if periodic[a]] + [a for a in range(3) if not periodic[a]]
    q, _ = np.linalg.qr(frame[order].T)
    return np.ptp(np.asarray(positions, dtype=np.float64) @ q[:, sum(periodic) :], axis=0)
