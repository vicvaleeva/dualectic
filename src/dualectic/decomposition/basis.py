"""Rungs, the finite basis, its orthonormal radial functions, and the radial quadrature rule.

Fourier convention: f-hat(k) = int f(r) exp(-i k.r) dr. R(|u|) Y_l^m(u^) (real spherical
harmonics) has the transform 4 pi (-i)^l R-hat(|k|) Y_l^m(k^), with
R-hat(k) = int_0^inf R(u) j_l(k u) u^2 du (Eq. eq:rule_forward).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import torch
from torch import Tensor

from dualectic.memory import cached

_DPS = 60  # decimal digits of the linear algebra on the Gram matrices


def gauss_legendre(
    edges: Sequence[float],
    n: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre nodes and weights, n per interval [edges[i], edges[i+1]] (Appendix
    app:radial_test)."""
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.asarray(edges, dtype=np.float64)
    mid, half = (e[1:] + e[:-1])[:, None] / 2, (e[1:] - e[:-1])[:, None] / 2
    nodes, weights = (mid + half * x).ravel(), (half * w).ravel()
    return (
        torch.as_tensor(nodes, dtype=dtype, device=device),
        torch.as_tensor(weights, dtype=dtype, device=device),
    )


def _laguerre(p: int, alpha: float, x: Tensor) -> Tensor:
    """Generalised Laguerre polynomial L_p^(alpha)(x) by its three-term recurrence."""
    prev, cur = torch.zeros_like(x), torch.ones_like(x)
    for j in range(p):
        prev, cur = cur, ((2 * j + 1 + alpha - x) * cur - (j + alpha) * prev) / (j + 1)
    return cur


def rung(s: float, p: int, l: int, u: Tensor) -> Tensor:
    """Radial part of chi_{s p l m}(u) = rung(|u|) Y_l^m(u^) (Definition def:rungs).

    2^p p! s^(-2p) L_p^(l+1/2)(u^2 / 2 s^2) (u / s^2)^l gamma_s(u).
    """
    x = u * u / (2 * s * s)
    c = 2**p * math.factorial(p) / (s ** (2 * (p + l)) * (2 * math.pi * s * s) ** 1.5)
    return c * _laguerre(p, l + 0.5, x) * u**l * torch.exp(-x)


def rung_hat(s: float, p: int, l: int, k: Tensor) -> Tensor:
    """Radial transform: chi-hat_{s p l m}(k) = 4 pi (-i)^l rung_hat(|k|) Y_l^m(k^).

    rung_hat(k) = k^(l + 2p) exp(-s^2 k^2 / 2) / (4 pi) (Definition def:rungs).
    """
    return k ** (l + 2 * p) * torch.exp(-0.5 * s * s * k * k) / (4 * math.pi)


def _gram(rungs: Sequence[tuple[float, int]], l: int) -> mp.matrix:
    """Gram matrix of the rungs of degree l, Eq. eq:rung_gram, in mpmath."""

    def entry(s: float, p: int, t: float, r: int) -> mp.mpf:
        e = l + p + r + mp.mpf(3) / 2
        return mp.gamma(e) / (16 * mp.pi**3) * (2 / (mp.mpf(s) ** 2 + mp.mpf(t) ** 2)) ** e

    return mp.matrix([[entry(s, p, t, r) for t, r in rungs] for s, p in rungs])


def _normalised(g: mp.matrix) -> tuple[mp.matrix, mp.matrix]:
    """D = diag(G_bb^(-1/2)) and D G D, the Gram matrix of the normalised rungs."""
    d = mp.diag([1 / mp.sqrt(g[b, b]) for b in range(g.rows)])
    return d, d * g * d


@cached(64)
def _onb(rungs: tuple[tuple[float, int], ...], l: int, device: torch.device) -> Tensor:
    """X = L^-1 with G = L L^T, rounded to float64, cached per device.

    The rungs are normalised first (D G D = (D L) (D L)^T): mpmath pivots with an absolute
    tolerance and the entries of G span tens of orders of magnitude.
    """
    with mp.workdps(_DPS):
        d, g = _normalised(_gram(rungs, l))
        x = mp.inverse(mp.cholesky(g)) * d
    return torch.tensor(x.tolist(), dtype=torch.float64, device=device)


@dataclass(frozen=True)
class RadialBasis:
    """Finite basis of Definition def:finite_basis, in units eta = 1.

    A ladder of n_s Gaussian widths s_min q^i (s_min = 1/2) plus p_h derivative rungs, made
    orthonormal per degree l <= l_max; n_rad = n_s + p_h radial functions. The defaults are the
    first row of Table tab:radial, for which coefficients and rank-16 factors are shipped up to
    l_max 8. Example: ``RadialBasis(l_max=4)``.
    """

    q: float = 1.25
    n_s: int = 13
    p_h: int = 3
    l_max: int = 8

    @property
    def n_rad(self) -> int:
        """Number N_rad = N_s + P_H of radial functions for every (l, mu)."""
        return self.n_s + self.p_h

    def rungs(self) -> list[tuple[float, int]]:
        """(s, p) of the ladder rungs (s_min q^i, 0), then the derivative rungs (s_min, p)."""
        ladder = [(0.5 * self.q**i, 0) for i in range(self.n_s)]
        return ladder + [(0.5, p) for p in range(1, self.p_h + 1)]

    def gram(self, l: int) -> Tensor:
        """Gram matrix of the rungs of degree l, Eq. eq:rung_gram, [n_rad, n_rad]."""
        with mp.workdps(_DPS):
            return torch.tensor(_gram(self.rungs(), l).tolist(), dtype=torch.float64)

    def onb(self, l: int) -> Tensor:
        """X^(l) of Eq. eq:onb, [n_rad, n_rad]: Gram-Schmidt in rung order, in 60 digits."""
        return _onb(tuple(self.rungs()), l, torch.device("cpu")).clone()

    def radial(self, l: int, u: Tensor, eta: float | Tensor = 1.0) -> Tensor:
        """R_{beta l}(u) of Eq. eq:onb, [..., n_rad]; R^(eta)(u) = eta^(3/2) R^(1)(eta u)."""
        return eta**1.5 * self._combine(rung, l, eta * u)

    def radial_hat(self, l: int, k: Tensor, eta: float | Tensor = 1.0) -> Tensor:
        """R-hat_{beta l}(k) = int_0^inf R_{beta l}(u) j_l(k u) u^2 du, [..., n_rad].

        R-hat^(eta)(k) = eta^(-3/2) R-hat^(1)(k / eta).
        """
        return eta**-1.5 * self._combine(rung_hat, l, k / eta)

    def _combine(
        self, part: Callable[[float, int, int, Tensor], Tensor], l: int, x: Tensor
    ) -> Tensor:
        """sum_b X_{beta b} part(s_b, p_b, l, x) over the
        rungs (Eq. eq:onb), in float64 for every dtype.

        The sum cancels about four digits.
        """
        rungs = self.rungs()
        chi = torch.stack([part(s, p, l, x.double()) for s, p in rungs], dim=-1)
        return (chi @ _onb(tuple(rungs), l, x.device).T).to(x.dtype)
