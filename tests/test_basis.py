"""Tests of dualectic.decomposition.basis."""

import math
from functools import cache, partial

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy.special import spherical_jn

from dualectic.decomposition.basis import RadialBasis, gauss_legendre, rung, rung_hat

F64 = torch.float64
BASIS = RadialBasis()
# Panels of width 0.25 on [0, 6], wider beyond, to u = 60.
U_EDGES = [i / 4 for i in range(25)] + [6 * 1.25**i for i in range(1, 11)] + [60.0]


@pytest.fixture(autouse=True)
def _fifty_digits():
    with mp.workdps(50):
        yield


# mpmath reference (Definition def:rungs, Eq. eq:rung_gram).


@cache
def mp_rung_polynomial(s: float, p: int, l: int) -> tuple[mp.mpf, dict[int, mp.mpf]]:
    """a = 1 / 2 s^2 and c_n of the rung's radial part sum_n c_n u^n exp(-a u^2), from Delta [u^n
    exp(-a u^2) Y_l^m] = [(n(n+1) - l(l+1)) u^(n-2) - a (4n + 6) u^n + 4 a^2 u^(n+2)] exp(-a u^2)
    Y_l^m."""
    s = mp.mpf(s)
    a = 1 / (2 * s * s)
    poly = {l: s ** (-2 * l) * (2 * mp.pi * s * s) ** mp.mpf(-1.5)}
    for _ in range(p):
        new = {}
        for n, c in poly.items():
            steps = ((n - 2, l * (l + 1) - n * (n + 1)), (n, a * (4 * n + 6)), (n + 2, -4 * a * a))
            for m, factor in steps:
                new[m] = new.get(m, 0) + factor * c
        poly = new
    return a, {n: c for n, c in poly.items() if c}


def mp_rung(s: float, p: int, l: int, u: float) -> mp.mpf:
    a, poly = mp_rung_polynomial(s, p, l)
    u = mp.mpf(u)
    return sum(c * u**n for n, c in poly.items()) * mp.exp(-a * u * u)


def mp_rung_hat(s: float, p: int, l: int, k: float) -> mp.mpf:
    s, k = mp.mpf(s), mp.mpf(k)
    return k ** (l + 2 * p) * mp.exp(-s * s * k * k / 2) / (4 * mp.pi)


def mp_gram(rungs: list[tuple[float, int]], l: int) -> list[list[mp.mpf]]:
    def entry(s, p, t, r):
        e = l + p + r + mp.mpf(3) / 2
        return mp.gamma(e) / (16 * mp.pi**3) * (2 / (mp.mpf(s) ** 2 + mp.mpf(t) ** 2)) ** e

    return [[entry(s, p, t, r) for t, r in rungs] for s, p in rungs]


def mp_onb(rungs: list[tuple[float, int]], l: int) -> list[list[mp.mpf]]:
    """Rows of X: Gram-Schmidt of the rungs in eq:rung_gram."""
    gram, rows = mp_gram(rungs, l), []
    for b in range(len(rungs)):
        c = [mp.mpf(i == b) for i in range(len(rungs))]
        for row in rows:
            overlap = mp.fdot(row, gram[b])
            c = [ci - overlap * ri for ci, ri in zip(c, row, strict=True)]
        norm = mp.sqrt(mp.fdot(c, [mp.fdot(g, c) for g in gram]))
        rows.append([ci / norm for ci in c])
    return rows


def mp_error(basis: RadialBasis, l: int, u: list[float], k: list[float]) -> float:
    """Largest relative error of radial and radial_hat."""
    rungs, rows = basis.rungs(), mp_onb(basis.rungs(), l)
    worst = 0.0
    for points, part, evaluate in ((u, mp_rung, basis.radial), (k, mp_rung_hat, basis.radial_hat)):
        chi = [[part(s, p, l, x) for s, p in rungs] for x in points]
        exact = torch.tensor([[mp.fdot(row, c) for row in rows] for c in chi], dtype=F64)
        dense = torch.linspace(0, max(points), 2001, dtype=F64)
        scale = evaluate(l, dense).abs().max(0).values
        error = (evaluate(l, torch.tensor(points, dtype=F64)) - exact).abs() / scale
        worst = max(worst, error.max().item())
    return worst


# Counts and the ladder.


def test_counts_of_the_reference_parameters():
    assert (BASIS.q, BASIS.n_s, BASIS.p_h, BASIS.l_max) == (1.25, 13, 3, 8)
    assert BASIS.n_rad == 16
    assert BASIS.n_rad * (BASIS.l_max + 1) ** 2 == 1296
    assert BASIS.rungs()[BASIS.n_s - 1][0] == pytest.approx(7.28, abs=5e-3)


def test_rungs_are_the_ladder_then_the_derivative_rungs():
    s_min = 1 / math.sqrt(2) / math.sqrt(2)  # s_0 / sqrt(2) with s_0 = 1 / sqrt(2) at eta = 1
    basis = RadialBasis(q=1.3, n_s=4, p_h=2, l_max=5)
    assert basis.n_rad == 6
    assert [p for _, p in basis.rungs()] == [0, 0, 0, 0, 1, 2]
    widths = [s_min, 1.3 * s_min, 1.69 * s_min, 2.197 * s_min, s_min, s_min]
    assert [s for s, _ in basis.rungs()] == pytest.approx(widths, rel=1e-15)
    # Section subsec:parameters item (c)
    for n_s, s_max in ((9, 3.0), (11, 4.7), (15, 11.0)):
        assert float(f"{RadialBasis(n_s=n_s).rungs()[n_s - 1][0]:.2g}") == s_max


# The quadrature rule.


def test_gauss_legendre_on_polynomials():
    edges, n = [-1.0, 0.3, 1.0, 2.5], 5
    x, w = gauss_legendre(edges, n)
    assert x.shape == w.shape == (15,) and x.dtype == w.dtype == F64
    assert (x[1:] > x[:-1]).all() and (w > 0).all()

    def exact(m):
        return (2.5 ** (m + 1) - (-1.0) ** (m + 1)) / (m + 1)

    for m in range(2 * n):
        assert (w * x**m).sum().item() == pytest.approx(exact(m), rel=1e-14)
    # n-point rule error for x^(2n) on a panel d: d^(2n+1) n!^4 / ((2n+1) (2n)!^2)
    error = sum((b - a) ** (2 * n + 1) for a, b in zip(edges, edges[1:], strict=False))
    error *= math.factorial(n) ** 4 / ((2 * n + 1) * math.factorial(2 * n) ** 2)
    assert exact(2 * n) - (w * x ** (2 * n)).sum().item() == pytest.approx(error, rel=1e-6)


def test_gauss_legendre_on_a_gaussian():
    x, w = gauss_legendre([i / 2 for i in range(17)], 12)
    exact = math.sqrt(math.pi / 2) * math.erf(8 / math.sqrt(2))
    assert (w * torch.exp(-x * x / 2)).sum().item() == pytest.approx(exact, rel=1e-14)
    u, w = gauss_legendre(U_EDGES, 14)
    for s in (0.5, 0.5 * 1.25**12):  # gamma_s has unit mass
        gamma = torch.exp(-u * u / (2 * s * s)) / (2 * math.pi * s * s) ** 1.5
        assert (4 * math.pi * w * u * u * gamma).sum().item() == pytest.approx(1.0, abs=1e-13)


def test_radial_rule_of_the_appendix():
    """Appendix app:radial_test: 518 radii up to about 109."""
    edges = [i / 4 for i in range(25)] + [6 * 1.25**i for i in range(1, 14)]
    u, w = gauss_legendre(edges, 14)
    assert len(edges) - 1 == 37 and len(u) == 518 and edges[-1] == pytest.approx(109, abs=0.5)
    r = BASIS.radial(8, u)
    overlap = torch.einsum("ua,ub,u->ab", r, r, w * u * u)
    assert (overlap - torch.eye(16, dtype=F64)).abs().max() < 1e-10


def test_gauss_legendre_dtype():
    x, w = gauss_legendre([0.0, 1.0], 3, dtype=torch.float32, device="cpu")
    assert x.dtype == w.dtype == torch.float32
    nodes = [0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)]
    assert x.tolist() == pytest.approx(nodes, rel=1e-6)
    assert w.tolist() == pytest.approx([5 / 18, 8 / 18, 5 / 18], rel=1e-6)


# Rungs.


@pytest.mark.parametrize("p", range(4))
def test_rung_in_real_space_is_its_definition(p):
    u = torch.tensor([0.0, 0.2, 0.9, 2.3, 5.0, 11.0], dtype=F64)
    for s in (0.5, 1.7):
        for l in (0, 1, 2, 5, 8):
            got = rung(s, p, l, u)
            want = torch.tensor([mp_rung(s, p, l, x) for x in u.tolist()], dtype=F64)
            assert (got - want).abs().max() <= 1e-13 * want.abs().max()
            if p == 0:
                gamma = torch.exp(-u * u / (2 * s * s)) / (2 * math.pi * s * s) ** 1.5
                torch.testing.assert_close(got, u**l / s ** (2 * l) * gamma, rtol=1e-14, atol=0)


@pytest.mark.parametrize("p", range(4))
def test_rung_in_real_space_is_the_transform_of_its_reciprocal_form(p):
    """Eq. eq:rule_backward: rung(u) = (2 / pi) int_0^inf rung_hat(k) j_l(k u) k^2 dk."""
    kappa, w = gauss_legendre([i / 4 for i in range(65)], 16)  # s k up to 16
    for s in (0.5, 0.5 * 1.25**4, 0.5 * 1.25**12):
        k = kappa / s
        u = s * torch.tensor([0.0, 0.3, 1.0, 1.7, 2.5, 4.0, 6.0, 8.0], dtype=F64)
        for l in (0, 1, 2, 5, 8):
            bessel = torch.as_tensor(spherical_jn(l, (u[:, None] * k).numpy()))
            numerical = 2 / math.pi * bessel @ (rung_hat(s, p, l, k) * k * k * w / s)
            scale = rung(s, p, l, s * torch.linspace(0, 10, 2001, dtype=F64)).abs().max()
            assert (numerical - rung(s, p, l, u)).abs().max() < 1e-13 * scale


@pytest.mark.parametrize("l", [0, 1, 4, 8])
def test_gram_closed_form_against_quadrature(l):
    """Eq. eq:rung_gram in reciprocal and real space."""
    gram = BASIS.gram(l)
    assert gram.shape == (16, 16) and gram.dtype == F64
    k, wk = gauss_legendre([i / 8 for i in range(177)], 14)  # to k = 22
    chi_hat = torch.stack([rung_hat(s, p, l, k) for s, p in BASIS.rungs()], -1)
    reciprocal = 2 / math.pi * torch.einsum("ka,kb,k->ab", chi_hat, chi_hat, wk * k * k)
    torch.testing.assert_close(reciprocal, gram, rtol=1e-13, atol=0)
    u, wu = gauss_legendre(U_EDGES, 14)
    chi = torch.stack([rung(s, p, l, u) for s, p in BASIS.rungs()], -1)
    real = torch.einsum("ua,ub,u->ab", chi, chi, wu * u * u)
    norm = gram.diagonal().sqrt()
    assert ((real - gram).abs() / (norm[:, None] * norm)).max() < 1e-13


# The orthonormal basis.


# With q = 2, N_s = 16 the degree-8 Gram matrix has entries down to 7e-97.
@pytest.mark.parametrize(
    "changed", [{}, {"q": 1.2, "n_s": 16}, {"q": 2.0, "n_s": 16}, {"n_s": 5, "p_h": 0, "l_max": 2}]
)
def test_onb_is_gram_schmidt_in_the_order_of_the_rungs(changed):
    basis = RadialBasis(**changed)
    for l in (0, basis.l_max):
        rows, gram = mp_onb(basis.rungs(), l), mp_gram(basis.rungs(), l)
        images = [[mp.fdot(g, row) for g in gram] for row in rows]
        for a, row in enumerate(rows):  # the reference is orthonormal
            for b, image in enumerate(images):
                assert abs(mp.fdot(row, image) - (a == b)) < 1e-25
        x = basis.onb(l)
        assert x.shape == (basis.n_rad, basis.n_rad) and x.dtype == F64
        assert (x.diagonal() > 0).all()
        assert torch.equal(x, torch.tensor(rows, dtype=F64))  # lower triangular, rounded


def test_onb_returns_a_fresh_tensor():
    BASIS.onb(0).zero_()
    assert (BASIS.onb(0).diagonal() > 0).all()


@pytest.mark.parametrize("l", [0, 1, 4, 8])
def test_radial_functions_are_orthonormal(l):
    u, w = gauss_legendre(U_EDGES, 14)
    r = BASIS.radial(l, u)
    assert r.shape == (len(u), 16)
    overlap = torch.einsum("ua,ub,u->ab", r, r, w * u * u)
    assert (overlap - torch.eye(16, dtype=F64)).abs().max() < 5e-12
    k, w = gauss_legendre([i / 8 for i in range(193)], 14)  # to k = 24
    r = BASIS.radial_hat(l, k)
    overlap = 2 / math.pi * torch.einsum("ka,kb,k->ab", r, r, w * k * k)
    assert (overlap - torch.eye(16, dtype=F64)).abs().max() < 5e-12


def test_transform_in_three_dimensions():
    """phi-hat = 4 pi (-i)^l R-hat(|k|) Y_l^mu(k^) for phi = R(|u|) Y_l^mu(u^), f-hat(k) = int
    f(u) exp(-i k.u) du, by a 3D Gauss rule."""
    basis = RadialBasis(n_s=2, p_h=2, l_max=2)
    t, w = gauss_legendre([i - 5.5 for i in range(12)], 10)
    u, weight = torch.cartesian_prod(t, t, t), torch.cartesian_prod(w, w, w).prod(-1)
    harmonics = {
        1: lambda v: math.sqrt(3 / (4 * math.pi)) * v[..., 2] / v.norm(dim=-1),
        2: lambda v: math.sqrt(15 / (4 * math.pi)) * v[..., 0] * v[..., 1] / (v * v).sum(-1),
    }
    k = torch.tensor([[0.0, 0.0, 0.7], [0.9, -1.3, 0.4], [2.0, 1.0, -1.5]], dtype=F64)
    for l, y in harmonics.items():
        phi = (basis.radial(l, u.norm(dim=-1)) * y(u)[:, None]).to(torch.complex128)
        numerical = (torch.exp(-1j * (k @ u.T)) * weight) @ phi
        exact = 4 * math.pi * (-1j) ** l * basis.radial_hat(l, k.norm(dim=-1)) * y(k)[:, None]
        scale = (
            4 * math.pi * basis.radial_hat(l, torch.linspace(0, 14, 1401, dtype=F64)).abs().max()
        )
        assert ((numerical - exact).abs() / scale).max() < 1e-11


@pytest.mark.parametrize("eta", [0.4, 2.5])
def test_radial_at_eta_orthonormalises_the_rungs_of_widths_s_over_eta(eta):
    """<chi_b, phi_beta> is the lower triangular factor L."""
    basis = RadialBasis(q=1.44, n_s=8, p_h=2)
    u, w = gauss_legendre([e / eta for e in U_EDGES], 14)
    for l in (0, 3, 8):
        r = basis.radial(l, u, eta)
        chi = torch.stack([rung(s / eta, p, l, u) for s, p in basis.rungs()], -1)
        chi = chi / torch.einsum("ub,ub,u->b", chi, chi, w * u * u).sqrt()
        factor = torch.einsum("ub,ua,u->ba", chi, r, w * u * u)
        assert factor.triu(1).abs().max() < 1e-12 and (factor.diagonal() > 0).all()
        assert ((factor**2).sum(1) - 1).abs().max() < 1e-12
        overlap = torch.einsum("ua,ub,u->ab", r, r, w * u * u)
        assert (overlap - torch.eye(basis.n_rad, dtype=F64)).abs().max() < 1e-12


@pytest.mark.parametrize("l", [0, 1, 8])
def test_radial_hat_is_the_transform_of_radial(l):
    """Eq. eq:rule_forward at eta 0.4."""
    eta = 0.4
    u, w = gauss_legendre([i / (4 * eta) for i in range(361)], 16)
    k = eta * torch.tensor([0.0, 0.05, 0.3, 1.0, 2.0, 3.7, 5.5, 8.0, 11.0, 14.0], dtype=F64)
    bessel = torch.as_tensor(spherical_jn(l, (k[:, None] * u).numpy()))
    numerical = (bessel * w * u * u) @ BASIS.radial(l, u, eta)
    dense = eta * torch.linspace(0, 14, 1401, dtype=F64)
    scale = BASIS.radial_hat(l, dense, eta).abs().max(0).values
    assert ((numerical - BASIS.radial_hat(l, k, eta)).abs() / scale).max() < 2e-11


def test_scaling_law_in_eta():
    x = torch.tensor([0.0, 0.3, 1.1, 2.9, 7.0, 16.0], dtype=F64)
    for eta in (0.4, torch.tensor(2.5, dtype=F64)):
        for l in (0, 3, 8):
            scaled = eta**1.5 * BASIS.radial(l, eta * x)
            torch.testing.assert_close(BASIS.radial(l, x, eta), scaled, rtol=1e-14, atol=0)
            scaled = eta**-1.5 * BASIS.radial_hat(l, x / eta)
            torch.testing.assert_close(BASIS.radial_hat(l, x, eta), scaled, rtol=1e-14, atol=0)


def derivative(f, x: torch.Tensor) -> torch.Tensor:
    """d f(x)[i, b] / d x[i] by autograd."""
    y = f(x)
    columns = [torch.autograd.grad(c.sum(), x, create_graph=True)[0] for c in y.unbind(-1)]
    return torch.stack(columns, -1)


def stencil(f, x, h: float) -> torch.Tensor:
    """Central difference of fourth order."""
    return (8 * (f(x + h) - f(x - h)) - f(x + 2 * h) + f(x - 2 * h)) / (12 * h)


def test_gradients_with_respect_to_eta():
    x = torch.tensor([0.0, 0.4, 1.1, 2.6, 5.3, 9.7], dtype=F64)
    for l in (0, 2, 8):
        for f in (partial(BASIS.radial, l, x), partial(BASIS.radial_hat, l, x)):
            difference = stencil(f, 0.7, 5e-4)
            gradient = torch.autograd.functional.jacobian(f, torch.tensor(0.7, dtype=F64))
            assert (gradient - difference).abs().max() < 1e-7 * difference.abs().max()


def test_first_and_second_derivatives_in_u_and_k():
    """Against finite differences, also at the origin."""
    x = torch.tensor([0.0, 0.8, 3.1], dtype=F64, requires_grad=True)
    for l in (0, 1, 2, 8):
        for f in (partial(BASIS.radial, l), partial(BASIS.radial_hat, l)):
            scale = f(torch.linspace(0, 60, 6001, dtype=F64)).abs().max(0).values
            first = partial(derivative, f)
            assert ((first(x) - stencil(f, x, 2.5e-4)).abs() / scale).max() < 1e-6
            assert ((derivative(first, x) - stencil(first, x, 2.5e-4)).abs() / scale).max() < 1e-6


def test_radial_at_the_origin():
    """R_{beta l}(u) = u^l sum_b X_{beta b} a_b / (4 pi^2 (2l+1)!!) + O(u^(l+2)), a_b = Gamma(l +
    p + 3/2) (2 / s^2)^(l + p + 3/2)."""
    zero = torch.zeros(1, dtype=F64, requires_grad=True)
    for l in range(4):
        rungs = BASIS.rungs()
        a = [mp.gamma(l + p + 1.5) * (2 / mp.mpf(s) ** 2) ** (l + p + 1.5) for s, p in rungs]
        lead = torch.tensor([mp.fdot(row, a) for row in mp_onb(rungs, l)], dtype=F64)
        lead = lead / (4 * math.pi**2)
        value, slope = BASIS.radial(l, zero), derivative(partial(BASIS.radial, l), zero)
        scale = BASIS.radial(l, torch.linspace(0, 60, 2001, dtype=F64)).abs().max(0).values
        assert ((value - lead * (l == 0)).abs() / scale).max() < 2e-11
        assert ((slope - lead / 3 * (l == 1)).abs() / scale).max() < 2e-10


def test_shapes_and_dtypes():
    x = torch.rand(2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    for f in (BASIS.radial, BASIS.radial_hat):
        single, double = f(2, x, 1.3), f(2, x.double(), 1.3)
        assert single.shape == double.shape == (2, 3, 16)
        assert single.dtype == torch.float32 and double.dtype == F64
        assert f(2, x[0, 0]).shape == (16,)
        assert (single - double).abs().max() < 1e-6 * double.abs().max()


# Accuracy in double precision.


@pytest.mark.parametrize("l", [0, 4, 8])
def test_accuracy_against_mpmath(l):
    rng = np.random.default_rng(l)
    u = [0.0, *rng.uniform(0, 12, 120), *rng.uniform(12, 60, 60), 60.0]
    k = [0.0, *rng.uniform(0, 14, 120), 14.0]
    assert mp_error(BASIS, l, u, k) < 2e-11


def test_accuracy_against_mpmath_for_the_smallest_ratio():
    rng = np.random.default_rng(0)
    u = [0.0, *rng.uniform(0, 12, 60), *rng.uniform(12, 60, 30), 60.0]
    k = [0.0, *rng.uniform(0, 14, 60), 14.0]
    assert mp_error(RadialBasis(q=1.2, n_s=16), 0, u, k) < 2e-10
