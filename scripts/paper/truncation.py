"""Truncation estimates of Section approximation: the constants tau^2 and c_infty, the angular
fraction theta_L of Lemma lem:angular, the degree for a tolerance, the growth of the series of Eq.
eq:shift_rungs, and the share of tau^2 within a radius.

All arguments but those of the two constants are in units of 1/eta. theta_L uses mpmath.
"""

import math

import mpmath as mp

from dualectic.decomposition.basis import gauss_legendre
from dualectic.decomposition.coupling import damping

_DPS = 30  # decimal digits of theta_L


def tau2(eta: float) -> float:
    """tau^2 = integral of ||T_eta(r)||_2^2 dr = 8 sqrt(pi) / (9 s0^3) of Theorem thm:near_far."""
    s0 = 1 / (math.sqrt(2) * eta)
    return 8 * math.sqrt(math.pi) / (9 * s0**3)


def c_inf(eta: float) -> float:
    """c_infty = 4 / (3 sqrt(2 pi) s0^3) of Lemma lem:angular, with s0 = 1 / (sqrt(2) eta)."""
    s0 = 1 / (math.sqrt(2) * eta)
    return 4 / (3 * math.sqrt(2 * math.pi) * s0**3)


def theta(L: int, t: float) -> float:
    """theta_L(t) of Eq. eq:theta, for L >= 1 (theta_1 = 1) and t >= 0:

        theta_L(t)^2 = e^{-x} sum_{l >= L-1} (2l + 1) i_l(x),   x = t^2,

    from Weber's second exponential integral (DLMF 10.22.67), i_l the modified spherical Bessel
    functions. Summed with 30 digits until l > x and a term is below 1e-25 of the sum; increasing
    in t.
    """
    with mp.workdps(_DPS):
        x = mp.mpf(t) ** 2
        total, l = mp.mpf(0), L - 1
        while True:
            b = l + mp.mpf(3) / 2
            double_factorial = 2 ** (l + 1) * mp.gamma(b) / mp.sqrt(mp.pi)
            term = (2 * l + 1) * x**l / double_factorial * mp.hyp0f1(b, x * x / 4)
            total += term
            if l > x and term <= mp.mpf(10) ** -25 * total:
                return float(mp.sqrt(mp.exp(-x) * total))
            l += 1


def degree_slope(eps: float) -> float:
    """8 sqrt(ln(4 / eps^2)) of Eq. eq:degree_for_tolerance: theta_L(t) <= eps once L is at
    least this multiple of t (and 4^L >= 12 / eps^2)."""
    return 8 * math.sqrt(math.log(4 / eps**2))


def series_growth(t: float) -> float:
    """sum_{N >= 2} ||F_N||_{L^2} / ||T_eta||_{L^2} for a centre at distance t (Lemma
    lem:entries_in_rungs), with ||F_N|| / ||T|| = sqrt(Gamma(M + 1/2) / sqrt(pi)) x^M / M!,
    M = N - 2, x = sqrt(2) t; summed until M > x^2 and a term is below 1e-17 of the sum.
    """
    x = math.sqrt(2) * t
    total, m = 0.0, 0
    while True:
        term = math.exp(
            0.5 * (math.lgamma(m + 0.5) - 0.5 * math.log(math.pi))
            + m * math.log(x)
            - math.lgamma(m + 1)
        )
        total += term
        if m > x * x and term < 1e-17 * total:
            return total
        m += 1


def tau2_share(radius: float) -> float:
    """Share of tau^2 (Theorem thm:near_far) within the ball of the radius: int_0^radius 16 pi
    D(x)^2 / x^4 dx / tau^2, eta = 1, Gauss-Legendre with 20 nodes on panels of at most 1/4."""
    panels = max(1, math.ceil(4 * radius))
    x, w = gauss_legendre([radius * i / panels for i in range(panels + 1)], 20)
    integrand = 16 * math.pi * damping(x) ** 2 / x**4
    return (w * integrand).sum().item() / tau2(1.0)
