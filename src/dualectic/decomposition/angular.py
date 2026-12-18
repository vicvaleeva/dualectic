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

import functools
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


@functools.cache
def _w(l1: int, l2: int, l3: int) -> np.ndarray:
    """W^(l1 l2 l3) of invariant, kept; not to be changed in place."""
    return _signed(_invariant(l1, l2, l3))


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


def split(order: int) -> tuple[int, int]:
    """Numbers (a, b) of variables in the left and right halves of a ring of order n >= 5."""
    return order // 2, (order - 1) // 2


def paths(degrees: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Totals (A_1, .., A_(m-1)) of coupling the degrees one after the other:
    triangles (A_(k-1), l_(k+1), A_k), A_0 = l_1."""
    out = [(degrees[0],)]
    for l in degrees[1:]:
        out = [p + (a,) for p in out for a in range(abs(p[-1] - l), p[-1] + l + 1)]
    return [p[1:] for p in out]


def half(degrees: tuple[int, ...], totals: tuple[int, ...]) -> np.ndarray:
    """Tensor f [2 l_1 + 1, .., 2 l_m + 1, 2A + 1] coupling the degrees to A = totals[-1] (l_1 if
    m = 1) along paths: f_1 = delta / sqrt(2 l_1 + 1), f_(k+1) = sqrt(2 A_k + 1) sum_M f_k[.., M]
    W^(A_k l_(k+1) A_(k+1))[M, ., .]. sum_mu f[mu, M] f[mu, M'] = delta_MM' / (2A + 1).
    """
    f, last = np.eye(2 * degrees[0] + 1) / np.sqrt(2 * degrees[0] + 1), degrees[0]
    for l, a in zip(degrees[1:], totals, strict=True):
        f = np.sqrt(2 * last + 1) * np.tensordot(f, _w(last, l, a), 1)
        last = a
    return f


def intermediates(degrees: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Intermediates of the channels of order n >= 5 with these degrees, lexicographic: the
    paths of the first a degrees and of the last b, taken from the end, that end at the same L,
    as (A_1, .., A_(a-2), L, B_(b-2), .., B_1), (a, b) = split(n).
    """
    a, b = split(len(degrees) + 1)
    right = paths(degrees[::-1][:b])
    pairs = sorted((p, q) for p in paths(degrees[:a]) for q in right if p[-1] == q[-1])
    return [p + q[-2::-1] for p, q in pairs]


def channel_labels(order: int, l_max: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Labels (degrees, intermediate) of the channels of ring order n, lexicographic.

    Degrees <= l_max. n = 3: ((l, l), ()). n = 4: ((l1, l2, l3), ()), even sum, triangle. n = 5:
    ((l1, l2, l3, l4), (L,)), even sum, triangles (l1, l2, L) and (l3, l4, L). n >= 6: even sum,
    intermediate from intermediates.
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
    if order < 6:
        raise ValueError(f"order {order}: the ring orders start at 3")
    return [
        (d, inter)
        for d in itertools.product(degrees, repeat=order - 1)
        if sum(d) % 2 == 0
        for inter in intermediates(d)
    ]


def halves(degrees: tuple[int, ...], intermediate: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """(first, second) of a channel of order n >= 6: C^sigma = sqrt(2L + 1) sum_M first[mu_1, ..,
    mu_a, M] second[mu_(a+1), .., mu_(n-1), M], unit Frobenius norm. first = half of the first a
    degrees; second = half of the last b degrees taken from the end, its axes put back in order.
    """
    a, b = split(len(degrees) + 1)
    first = half(degrees[:a], intermediate[: a - 1])
    second = half(degrees[::-1][:b], intermediate[::-1][: b - 1])
    return first, second.transpose(*range(b - 1, -1, -1), b)


@dataclass(frozen=True, eq=False)
class Channel:
    """Invariant channel sigma of Eq. eq:channels: the nonzero entries of C^sigma.

    index [N_sigma, n - 1] holds mu_m + l_m (lexicographic), value [N_sigma] the entries;
    intermediate as in channel_labels.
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


def tensor(degrees: tuple[int, ...], intermediate: tuple[int, ...] = ()) -> np.ndarray:
    """C^sigma of one channel of channel_labels, shape (2 l_1 + 1, .., 2 l_(n-1) + 1)."""
    if len(degrees) == 2:
        return _signed(np.eye(2 * degrees[0] + 1))
    if len(degrees) == 3:
        return _signed(_invariant(*degrees))
    if len(degrees) == 4:
        l1, l2, l3, l4 = degrees
        pair = _w(l1, l2, *intermediate), _w(l3, l4, *intermediate)
        return _signed(np.einsum("abm,cdm->abcd", *pair))
    first, second = halves(degrees, intermediate)
    c = np.sqrt(first.shape[-1]) * np.tensordot(first, second, ([-1], [-1]))
    return np.where(np.abs(c) < _ROUNDOFF, 0.0, c)


def channels(
    order: int,
    l_max: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> list[Channel]:
    """Invariant channels of order n >= 3, in the order of channel_labels.

    n = 3: delta / sqrt(2l + 1). n = 4: W^(l1 l2 l3). n = 5:
    C_(mu1 mu2 mu3 mu4) = sqrt(2L + 1) sum_M W^(l1 l2 L)_(mu1 mu2 M) W^(l3 l4 L)_(mu3 mu4 M).
    Entries below 1e-12 are zeros; unit Frobenius norm; up to n = 5 the first nonzero entry is
    positive, from n = 6 the tensor is that of halves (use contract.pair_channels in models: the
    full tensors grow as (2 l_max + 1)^(n - 1)). Built in numpy without BLAS up to n = 5, so the
    bits do not depend on the thread count.
    """
    out = []
    for degrees, intermediate in channel_labels(order, l_max):
        c = tensor(degrees, intermediate)
        index = np.argwhere(c)
        value = torch.from_numpy(c[tuple(index.T)]).to(dtype=dtype, device=device)
        out.append(Channel(degrees, torch.from_numpy(index).to(device), value, intermediate))
    return out
