"""Real spherical harmonics, a quadrature rule on the sphere, the product coefficients of
Eq. eq:rule_product and the invariant tensors C^sigma of Eq. eq:channels.

Convention of sphericart: Y_l^mu, mu = -l..l, orthonormal on the sphere, at flat index
l^2 + l + mu; a positive multiple of sin(theta)^|mu| (d/dt)^|mu| P_l(cos theta) times cos(mu phi)
(mu > 0), sin(|mu| phi) (mu < 0) or 1, without Condon-Shortley sign. So Y_0^0 = 1/sqrt(4 pi),
(Y_1^-1, Y_1^0, Y_1^1) = sqrt(3/(4 pi)) (y, z, x), and Y_2^-2..Y_2^2 are positive multiples of
xy, yz, 3z^2 - 1, xz, x^2 - y^2.

Invariant tensors come from Wigner 3j symbols by Racah's formula (G. Racah, Phys. Rev. 62, 438
(1942); A. R. Edmonds, Angular Momentum in Quantum Mechanics, Section 3.7), in exact arithmetic.
"""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from torch import Tensor

from dualectic.decomposition.solid import solid_harmonics, solid_harmonics_recurrence

# Separates round-off from nonzero entries of the integrals and channels.
_ROUNDOFF = 1e-12


def spherical_harmonics(
    l_max: int, xyz: Tensor, solid: Callable[[int, Tensor], Tensor] = solid_harmonics
) -> Tensor:
    """Real Y_l^mu(x^), l <= l_max, for nonzero xyz [..., 3], from the solid harmonics solid."""
    return solid(l_max, xyz / torch.linalg.norm(xyz, dim=-1, keepdim=True))


def sphere_rule(
    degree: int, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None
) -> tuple[Tensor, Tensor]:
    """Points [n, 3] and weights [n] of the product rule of Section subsec:free_space.

    Gauss-Legendre in cos(theta) times equally spaced azimuths, n = (degree // 2 + 1) (degree + 1),
    exact for polynomials of total degree <= degree; weights sum to 4 pi.
    """
    z, w = (torch.from_numpy(a) for a in np.polynomial.legendre.leggauss(degree // 2 + 1))
    phi = 2 * math.pi / (degree + 1) * torch.arange(degree + 1, dtype=torch.float64)
    z, phi = torch.cartesian_prod(z, phi).unbind(1)
    rho = torch.sqrt(1 - z * z)
    points = torch.stack([rho * torch.cos(phi), rho * torch.sin(phi), z], dim=1)
    weights = (2 * math.pi / (degree + 1) * w).repeat_interleave(degree + 1)
    return points.to(dtype=dtype, device=device), weights.to(dtype=dtype, device=device)


def product_coefficients(
    l_max: int, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None
) -> Tensor:
    """a[(l mu), i, j, (J M)] of Eq. eq:rule_product: int Y_l^mu S_ij Y_J^M, S = 3 x x^T - I.

    Shape [(l_max + 1)^2, 3, 3, (l_max + 3)^2]; nonzero only for J in {l - 2, l, l + 2}; entries
    below 1e-12 set to zero.
    """
    x, w = sphere_rule(2 * l_max + 4)
    y = spherical_harmonics(l_max + 2, x, solid_harmonics_recurrence)
    s = 3 * x[:, :, None] * x[:, None, :] - torch.eye(3, dtype=torch.float64)
    a = torch.einsum("n,na,nij,nb->aijb", w, y[:, : (l_max + 1) ** 2], s, y)
    return torch.where(a.abs() < _ROUNDOFF, 0.0, a).to(dtype=dtype, device=device)


def _three_j(l1: int, l2: int, l3: int, m1: int, m2: int) -> float:
    """Wigner 3j symbol (l1 l2 l3; m1 m2 -m1-m2) by Racah's formula, exact up to the square root."""
    f, m3 = math.factorial, -m1 - m2
    s = Fraction(0)
    for k in range(max(0, l2 - l3 - m1, l1 - l3 + m2), min(l1 + l2 - l3, l1 - m1, l2 + m2) + 1):
        d = f(k) * f(l3 - l2 + k + m1) * f(l3 - l1 + k - m2) * f(l1 + l2 - l3 - k)
        s += Fraction((-1) ** k, d * f(l1 - k - m1) * f(l2 - k + m2))
    a = f(l1 + l2 - l3) * f(l1 - l2 + l3) * f(l2 + l3 - l1) * f(l1 + m1) * f(l1 - m1)
    a *= f(l2 + m2) * f(l2 - m2) * f(l3 + m3) * f(l3 - m3)
    sign = (-1) ** (l1 - l2 - m3) * (1 if s > 0 else -1)
    return sign * math.sqrt(Fraction(a, f(l1 + l2 + l3 + 1)) * s * s)


def _to_complex(l: int) -> np.ndarray:
    """V[m, mu] with complex Y_l^m (Condon-Shortley, as scipy) = sum_mu V[m, mu] real Y_l^mu."""
    v = np.zeros((2 * l + 1, 2 * l + 1), dtype=complex)
    v[l, l] = 1
    r = 1 / math.sqrt(2)
    for m in range(1, l + 1):
        v[l + m, l + m], v[l + m, l - m] = (-1) ** m * r, (-1) ** m * 1j * r
        v[l - m, l + m], v[l - m, l - m] = r, -1j * r
    return v


def _invariant(l1: int, l2: int, l3: int) -> np.ndarray:
    """3j tensor in real harmonics: real for even l1 + l2 + l3, i times real for odd.

    Every mode product has at most two terms, so the bits do not depend on summation order.
    """
    t = np.zeros((2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1), dtype=complex)
    for m1, m2 in itertools.product(range(-l1, l1 + 1), range(-l2, l2 + 1)):
        if abs(m1 + m2) <= l3:
            t[m1 + l1, m2 + l2, l3 - m1 - m2] = _three_j(l1, l2, l3, m1, m2)
    t = np.einsum("abc,ai->ibc", t, _to_complex(l1))
    t = np.einsum("ibc,bj->ijc", t, _to_complex(l2))
    t = np.einsum("ijc,ck->ijk", t, _to_complex(l3))
    return t.imag if (l1 + l2 + l3) % 2 else t.real


def _signed(c: np.ndarray) -> np.ndarray:
    """c with entries below 1e-12 zeroed, unit Frobenius norm, first nonzero entry positive."""
    c = np.where(np.abs(c) < _ROUNDOFF, 0.0, c)
    return c / (np.sign(c[np.nonzero(c)][0]) * np.sqrt(np.sum(c * c)))


def invariant(
    l1: int,
    l2: int,
    l3: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Invariant tensor W^(l1 l2 l3), shape (2 l1 + 1, 2 l2 + 1, 2 l3 + 1) (Eq. eq:channels).

    Unit Frobenius norm, first nonzero entry positive. Even sum: normalised real Gaunt tensor; odd
    sum: real 3j form, odd under inversion, Levi-Civita at (1, 1, 1).
    """
    if not abs(l1 - l2) <= l3 <= l1 + l2:
        raise ValueError(f"no invariant: ({l1}, {l2}, {l3}) violates the triangle inequality")
    return torch.from_numpy(_signed(_invariant(l1, l2, l3))).to(dtype=dtype, device=device)


def channel_labels(order: int, l_max: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Labels (degrees, intermediate) of the channels of ring order n, lexicographic.

    Degrees <= l_max. n = 3: ((l, l), ()). n = 4: ((l1, l2, l3), ()), even sum, triangle. n = 5:
    ((l1, l2, l3, l4), (L,)), even sum, triangles (l1, l2, L) and (l3, l4, L).
    """
    degrees = range(l_max + 1)
    if order == 3:
        return [((l, l), ()) for l in degrees]
    if order == 4:
        return [
            (d, ())
            for d in itertools.product(degrees, repeat=3)
            if sum(d) % 2 == 0 and abs(d[0] - d[1]) <= d[2] <= d[0] + d[1]
        ]
    if order == 5:
        return [
            (d, (big_l,))
            for d in itertools.product(degrees, repeat=4)
            if sum(d) % 2 == 0
            for big_l in range(
                max(abs(d[0] - d[1]), abs(d[2] - d[3])), min(d[0] + d[1], d[2] + d[3]) + 1
            )
        ]
    raise NotImplementedError("n = 3, 4, 5 only")


@dataclass(frozen=True, eq=False)
class Channel:
    """Invariant channel sigma of Eq. eq:channels: the nonzero entries of C^sigma.

    index [N_sigma, n - 1] holds mu_m + l_m (lexicographic), value [N_sigma] the entries;
    intermediate is (L,) at n = 5, () otherwise.
    """

    degrees: tuple[int, ...]
    index: Tensor
    value: Tensor
    intermediate: tuple[int, ...]

    def dense(self) -> Tensor:
        """C^sigma as a tensor of shape (2 l_1 + 1, ..., 2 l_(n-1) + 1)."""
        c = self.value.new_zeros([2 * l + 1 for l in self.degrees])
        c[self.index.unbind(1)] = self.value
        return c


def channels(
    order: int,
    l_max: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> list[Channel]:
    """Invariant channels of order n in {3, 4, 5}, in the order of channel_labels.

    n = 3: delta / sqrt(2l + 1). n = 4: W^(l1 l2 l3). n = 5:
    C_(mu1 mu2 mu3 mu4) = sqrt(2L + 1) sum_M W^(l1 l2 L)_(mu1 mu2 M) W^(l3 l4 L)_(mu3 mu4 M).
    Entries below 1e-12 are zeros; unit Frobenius norm, first nonzero entry positive. Built in numpy
    without BLAS, so the bits do not depend on the thread count.
    """
    labels = channel_labels(order, l_max)
    if order == 5:
        triples = {(d[i], d[i + 1], *big_l) for d, big_l in labels for i in (0, 2)}
        pairs = {t: _signed(_invariant(*t)) for t in sorted(triples)}
    out = []
    for degrees, intermediate in labels:
        if order == 3:
            c = np.eye(2 * degrees[0] + 1)
        elif order == 4:
            c = _invariant(*degrees)
        else:
            l1, l2, l3, l4 = degrees
            c = np.einsum(
                "abm,cdm->abcd", pairs[l1, l2, *intermediate], pairs[l3, l4, *intermediate]
            )
        c = _signed(c)
        index = np.argwhere(c)
        value = torch.from_numpy(c[tuple(index.T)]).to(dtype=dtype, device=device)
        out.append(Channel(degrees, torch.from_numpy(index).to(device), value, intermediate))
    return out
