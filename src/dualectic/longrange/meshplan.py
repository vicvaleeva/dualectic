"""The plan of the meshes of a cell, and cached constant tables of the meshes.

plan copies the cell (and eta) to the host in one transfer, reduces the lattice basis there and
picks the mesh shapes; the reduction is applied to the cell on the device, so the reduced cell
stays differentiable. Tables that depend only on host integers come from memory.cached.
"""

import itertools
import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from dualectic.memory import cached

_F64 = torch.float64
Plan = tuple[Tensor, list[tuple[int, int, int]]]  # the reduced cell and the mesh shapes of plan


@cached(64)
def counts(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
    """The mesh shape as a tensor of dtype on device."""
    return torch.tensor(shape, dtype=dtype, device=device)


@cached(16)
def _matrix(u: tuple[int, ...], device: torch.device) -> Tensor:
    """Row-major integers u as a float64 [3, 3] tensor on device."""
    return torch.tensor(u, dtype=_F64, device=device).view(3, 3)


def _reduction(cell: np.ndarray) -> np.ndarray:
    """Integer unimodular U [3, 3] such that U cell is a Minkowski-reduced basis (float64, host).

    Greedy algorithm of P. Q. Nguyen, D. Stehle, ACM Trans. Algorithms
    5, 46 (2009) (algorithm only): sorted by length, each vector is
    reduced by the closest point of the lattice of the shorter ones.
    """
    b, u = cell.copy(), np.eye(3)
    i = 1
    while i < 3:
        order = np.argsort(np.linalg.norm(b, axis=1), kind="stable")
        b, u = b[order], u[order]
        x = np.linalg.lstsq(b[:i].T, b[i], rcond=None)[0]
        corners = map(np.array, itertools.product(*[(math.floor(v), math.ceil(v)) for v in x]))
        c = min(corners, key=lambda c: np.linalg.norm(b[i] - c @ b[:i]))
        v = b[i] - c @ b[:i]
        if v @ v < (1 - 1e-12) * (b[i] @ b[i]):
            b[i], u[i], i = v, u[i] - c @ u[:i], 1
        else:
            i += 1
    return u


def _shape(lengths: Sequence[float], spacing: float) -> tuple[int, int, int]:
    """K_a: the smallest integer >= |a_a| / spacing with no prime factor above 5."""

    def smooth(n: int) -> int:
        while True:
            m = n
            for p in (2, 3, 5):
                while m % p == 0:
                    m //= p
            if m == 1:
                return n
            n += 1

    return tuple(smooth(math.ceil(a / spacing)) for a in lengths)


def volume(cell: Tensor) -> Tensor:
    """|a_1 . (a_2 x a_3)| for the rows of cell [..., 3, 3],
    differentiable to every order without a host read."""
    rows = cell.unbind(-2)
    return (rows[0] * torch.linalg.cross(rows[1], rows[2], dim=-1)).sum(-1).abs()


def plan(cell: Tensor, eta: float | Tensor, spacings: Sequence[float], margin: float = 0.0) -> Plan:
    """Reduced cell eta U cell [3, 3] (float64, differentiable) and the mesh shapes per spacing
    (1/eta units) of the lengths times 1 + margin (fine enough for cells up to that much longer)."""
    if isinstance(eta, Tensor):
        host = torch.cat([cell.detach().double().flatten(), eta.detach().double().view(1)]).cpu()
        b, scale = host[:9].view(3, 3), host[9]
    else:
        b, scale = cell.detach().double().cpu(), eta
    u = _reduction(b.numpy())
    lengths = np.linalg.norm(float(scale) * (u @ b.numpy()), axis=1)
    lengths = (lengths * (1 + margin) if margin else lengths).tolist()
    matrix = _matrix(tuple(int(v) for v in u.flatten()), cell.device)
    return eta * (matrix @ cell.double()), [_shape(lengths, s) for s in spacings]
