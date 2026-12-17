"""Tests of scripts.paper.truncation."""

import math

import mpmath as mp
import pytest
from scipy.integrate import quad

from dualectic.decomposition.basis import gauss_legendre
from dualectic.decomposition.coupling import radial, radial_hat
from scripts.paper.truncation import c_inf, degree_slope, series_growth, tau2, tau2_share, theta

# smallest, middle and largest L and t in the default run, the others slow
CASES = [(2, 0.5), (6, 2.0), (16, 4.0)]
CASES += [pytest.param(*c, marks=pytest.mark.slow) for c in ((2, 4.0), (4, 1.0), (6, 4.0))]
CASES += [pytest.param(*c, marks=pytest.mark.slow) for c in ((8, 1.0), (12, 2.0))]
TINY = [(12, 0.5), (20, 0.3)]
TINY += [pytest.param(*c, marks=pytest.mark.slow) for c in ((16, 0.5), (16, 1.0))]


def _theta_quadrature(L: int, t: float, tail: bool) -> mp.mpf:
    """theta_L(t) by mpmath quadrature of Eq. eq:theta."""
    degrees = range(L - 1, L + 60) if tail else range(L - 1)

    a = mp.sqrt(2) * t

    def integrand(y: mp.mpf) -> mp.mpf:
        z = a * y
        s = mp.fsum((2 * l + 1) * mp.pi / (2 * z) * mp.besselj(l + 0.5, z) ** 2 for l in degrees)
        return (s if tail else 1 - s) * y**2 * mp.exp(-(y**2))

    return mp.sqrt(4 / mp.sqrt(mp.pi) * mp.quad(integrand, [0, 0.5, 1, 2, 4, 8, mp.inf]))


@pytest.mark.parametrize(("L", "t"), CASES)
def test_theta_quadrature(L: int, t: float):
    with mp.workdps(25):
        assert theta(L, t) == pytest.approx(float(_theta_quadrature(L, t, tail=False)), rel=1e-13)


@pytest.mark.parametrize(("L", "t"), TINY)
def test_theta_small_values(L: int, t: float):
    with mp.workdps(30):
        exact = float(_theta_quadrature(L, t, tail=True))
    assert exact < 1e-8
    assert theta(L, t) == pytest.approx(exact, rel=1e-12)


def test_theta_limits():
    assert theta(1, 0.7) == pytest.approx(1.0, rel=1e-15)
    assert [theta(L, 0.0) for L in (2, 5, 9)] == [0.0, 0.0, 0.0]
    # large t: head of theta_L^2 tends to sum_{l < L-1} (2l + 1) / 2t^2
    assert 2 * 40.0**2 * (1 - theta(4, 40.0) ** 2) == pytest.approx(9, rel=1e-2)


@pytest.mark.parametrize("L", [2, 3, 6, 12])
def test_theta_increasing(L: int):
    values = [theta(L, 0.1 * i) for i in range(1, 80)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("L", [2, 4, 8, 12, 16])
def test_theta_bounds(L: int):
    """Bounds of Lemma lem:angular."""
    double_factorial = math.prod(range(2 * L - 3, 0, -2))
    for t in [0.15 * i for i in range(1, 41)]:
        value = theta(L, t) ** 2
        if t * t <= L:
            assert value <= 3 * t ** (2 * L - 2) / double_factorial
        assert value <= 6 * 4.0**-L + 2 * math.exp(-((L / (8 * t)) ** 2))


@pytest.mark.parametrize("eps", [0.3, 0.1, 0.01])
@pytest.mark.parametrize("t", [0.25, 0.5, 1.0])
def test_degree_for_tolerance(eps: float, t: float):
    """theta_L(t) <= eps at the prescribed degree."""
    assert degree_slope(eps) == pytest.approx(8 * math.sqrt(2 * math.log(2 / eps)), rel=1e-15)
    L = max(math.ceil(degree_slope(eps) * t), math.ceil(math.log(12 / eps**2, 4)))
    assert theta(L, t) <= eps


@pytest.mark.parametrize("t", [0.5, 1.0, 2.0, 3.0])
def test_series_growth(t: float):
    """Norms of F_N relative to T."""
    s0 = 1 / math.sqrt(2)

    def radial(k: float, m: int) -> float:
        return k ** (2 * m + 2) * math.exp(-((s0 * k) ** 2))

    def norm2(m: int) -> float:
        """int |k.a|^{2m} exp(-s0^2 k^2) dk / (m!)^2, |a| = t."""
        k_peak = math.sqrt(m + 1) / s0
        r = quad(radial, 0, k_peak + 12, args=(m,), points=[k_peak], limit=200)[0]
        c = quad(lambda x: x ** (2 * m), -1, 1)[0]
        return 2 * math.pi * c * r * t ** (2 * m) / math.factorial(m) ** 2

    total = sum(math.sqrt(norm2(m) / norm2(0)) for m in range(80))
    assert series_growth(t) == pytest.approx(total, rel=1e-10)


def _share_mp(radius: float) -> mp.mpf:
    """mpmath, D(x) as an incomplete gamma function."""

    def integrand(x: mp.mpf) -> mp.mpf:
        d = 4 / (3 * mp.sqrt(mp.pi)) * mp.gammainc(2.5, 0, x * x)
        return 16 * mp.pi * d**2 / x**4

    return mp.quad(integrand, [0, radius]) / mp.quad(integrand, [0, 1, 2, 4, 8, mp.inf])


@pytest.mark.parametrize("radius", [0.3, 2.0, 7.5])  # 1 to 4: test_fast_items (closed_forms)
def test_tau2_share(radius: float):
    with mp.workdps(25):
        assert tau2_share(radius) == pytest.approx(float(_share_mp(radius)), rel=1e-13)


def test_tau2_share_tail():
    """Beyond 6/eta the share misses 16 pi / (3 R^3) of tau^2."""
    tau2 = 8 * math.sqrt(math.pi) / 9 * 2**1.5
    for radius in (8.0, 30.0):
        assert 1 - tau2_share(radius) == pytest.approx(16 * math.pi / (3 * radius**3 * tau2), 1e-9)


def test_tau2_and_c_inf_by_quadrature():
    """tau^2 = 4.456228 and c_infty = 1.504506 at eta = 1, in real and reciprocal space; both
    scale like eta^3."""
    for eta in (0.6, 1.0, 1.9):
        far = 12 / eta  # D(eta r) = 1 beyond
        r, w = gauss_legendre([far * i / 96 for i in range(97)], 16)
        tail = 16 * math.pi / (3 * far**3)
        real = (w * 4 * math.pi * r**2 * (2 * radial(r, eta)) ** 2).sum().item() + tail
        k, v = gauss_legendre([eta * i / 4 for i in range(81)], 16)
        shell = v * 4 * math.pi * k**2 / (2 * math.pi) ** 3
        recip = (shell * (2 * radial_hat(k, eta)) ** 2).sum().item()
        bound = (shell * 2 * radial_hat(k, eta).abs()).sum().item()
        assert real == pytest.approx(tau2(eta), rel=1e-13, abs=0)
        assert recip == pytest.approx(tau2(eta), rel=1e-13, abs=0)
        assert bound == pytest.approx(c_inf(eta), rel=1e-13, abs=0)
    assert tau2(1.0) == pytest.approx(4.456228, abs=5e-7)
    assert c_inf(1.0) == pytest.approx(1.504506, abs=5e-7)
