"""Tests of dualectic.decomposition.coupling."""

import math
from collections.abc import Callable

import mpmath as mp
import pytest
import torch
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn
from torch import Tensor
from torch.autograd import grad, gradcheck, gradgradcheck
from torch.autograd.functional import hessian, jacobian

from dualectic.decomposition.coupling import (
    _Y,
    coupling,
    coupling_hat,
    damping,
    radial,
    radial_hat,
    switch,
)

F64 = torch.float64
ETAS = (0.6, 1.0, 1.9)
PARTS = ("full", "near", "far")
EYE = torch.eye(3, dtype=F64)
CROSS = math.sqrt(_Y)  # D by its series below this argument, closed form above
FD = {"eps": 1e-6, "atol": 1e-8, "rtol": 1e-6}


def _damping_mp(x: mp.mpf) -> mp.mpf:
    """D(x) of Eq. eq:dipole_tensor_radial_angular_form in mpmath."""
    return mp.erf(x) - 2 * x / mp.sqrt(mp.pi) * (1 + 2 * x * x / 3) * mp.exp(-x * x)


def _radial_mp(r: mp.mpf, eta: mp.mpf, part: str = "full") -> mp.mpf:
    """t(r) = D(eta r) / r^3 and its parts (Eq. eq:switch) in mpmath."""
    x = eta * r
    cut = mp.erfc(x - 2) * mp.erfc(-x - 2) / mp.erfc(-2) ** 2
    return {"full": 1, "near": cut, "far": 1 - cut}[part] * _damping_mp(x) / r**3


def _max_error(values: Tensor, exact: list, scale: list) -> float:
    """Largest |value - exact| / scale; nan if any value is."""
    triples = zip(values.tolist(), exact, scale, strict=True)
    errors = [float(abs(mp.mpf(v) - e) / s) for v, e, s in triples]
    return torch.tensor(errors, dtype=F64).max().item()


def _arguments() -> Tensor:
    """1e-8 to 1e3, dense around the crossover."""
    gen = torch.Generator().manual_seed(0)
    steps = torch.tensor([1e-12, 1e-9, 1e-6, 1e-3], dtype=F64)
    return torch.cat(
        [
            torch.logspace(-8, 3, 500, dtype=F64),
            torch.tensor([math.nextafter(CROSS, 0), CROSS, math.nextafter(CROSS, 2)], dtype=F64),
            CROSS * (1 - steps),
            CROSS * (1 + steps),
            CROSS + 0.2 * (2 * torch.rand(1000, generator=gen, dtype=F64) - 1),
        ]
    )


def _vectors(seed: int) -> Tensor:
    """Random vectors of lengths 0, 1e-9, 1e-3 and 0.1 to 6."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(40, 3, generator=gen, dtype=F64)
    short = torch.tensor([0, 1e-9, 1e-3], dtype=F64)
    lengths = torch.cat([short, torch.linspace(0.1, 6, 37, dtype=F64)])
    return lengths[:, None] * v / v.norm(dim=-1, keepdim=True)


def _close(a: Tensor, b: Tensor, tol: float, ref: Tensor | None = None) -> bool:
    """|a - b| <= tol |ref|."""
    ref = b if ref is None else ref
    return bool(torch.all((a - b).norm(dim=(-2, -1)) <= tol * ref.norm(dim=(-2, -1))))


def _matches_finite_differences(fn: Callable[..., Tensor], inputs: tuple[Tensor, ...]) -> bool:
    """First and second derivatives of fn match finite differences."""
    gen = torch.Generator().manual_seed(6)
    inputs = tuple(x.clone().requires_grad_() for x in inputs)
    cotangent = torch.randn(fn(*inputs).shape, generator=gen, dtype=F64, requires_grad=True)
    return gradcheck(fn, inputs, **FD) and gradgradcheck(fn, inputs, cotangent, **FD)


def _gauss_legendre(a: float, b: float, panels: int) -> tuple[Tensor, Tensor]:
    """16-point Gauss-Legendre on equal panels of [a, b]."""
    x, w = (torch.from_numpy(v) for v in leggauss(16))
    edges = torch.linspace(a, b, panels + 1, dtype=F64)
    half = (edges[1:] - edges[:-1])[:, None] / 2
    return (edges[:-1, None] + half * (1 + x)).flatten(), (half * w).flatten()


def test_damping_against_mpmath():
    x = _arguments()
    with mp.workdps(60):
        exact = [_damping_mp(mp.mpf(v)) for v in x.tolist()]
        assert _max_error(damping(x), exact, exact) < 2e-15
    assert torch.equal(damping(-x), -damping(x))
    assert damping(torch.zeros(1, dtype=F64)).item() == 0


def test_damping_for_small_arguments():
    """D(x) = (8 / (15 sqrt(pi))) x^5 (1 - 5 x^2 / 7 + ...)."""
    x = torch.tensor([1e-60, 1e-8, 1e-5, 1e-3, 1e-2], dtype=F64)
    ratio = damping(x) / (8 / (15 * math.sqrt(math.pi)) * x**5)
    assert torch.all((ratio - (1 - 5 * x**2 / 7)).abs() <= x**4 + 1e-15)


def test_damping_derivatives():
    """D'(x) = (8 / (3 sqrt(pi))) x^4 exp(-x^2); D'' vanishes at the crossover."""
    points = [0.0, 1e-8, 1e-3, 0.5, 1.0, CROSS * (1 - 1e-9), CROSS * (1 + 1e-9), 2.0, 5.0, 1e10]
    x = torch.tensor(points, dtype=F64, requires_grad=True)
    (first,) = grad(damping(x).sum(), x, create_graph=True)
    (second,) = grad(first.sum(), x)
    with torch.no_grad():
        gauss = 8 / (3 * math.sqrt(math.pi)) * torch.exp(-x * x)
        assert torch.allclose(first, gauss * x**4, rtol=1e-13, atol=0)
        assert torch.allclose(second, gauss * (4 * x**3 - 2 * x**5), rtol=1e-12, atol=1e-13)


def test_radial_against_mpmath():
    """Errors in units of t, eta 1."""
    eta = 1.0
    r = _arguments() / eta
    with mp.workdps(60):
        full = [_radial_mp(mp.mpf(v), mp.mpf(eta)) for v in r.tolist()]
        for part in PARTS:
            exact = [_radial_mp(mp.mpf(v), mp.mpf(eta), part) for v in r.tolist()]
            assert _max_error(radial(r, eta, part), exact, full) < 2e-15
            assert torch.equal(radial(-r, eta, part), radial(r, eta, part))
            assert radial(torch.zeros(1, dtype=F64), eta, part).item() == 0


@pytest.mark.parametrize(("eta", "part"), [(0.6, "full"), (1.0, "near"), (1.9, "far")])
def test_radial_derivatives_against_mpmath(eta, part):
    """d^(i+j) t / dr^i d eta^j, i + j <= 2, in units of t / (r^i eta^j)."""
    x = [1e-6, 1e-2, 0.5, 1.0, 1.2552, CROSS * (1 - 1e-9), CROSS * (1 + 1e-9), 1.6, 2.5, 4.0, 1e10]
    r = (torch.tensor(x, dtype=F64) / eta).requires_grad_()
    e = torch.tensor(eta, dtype=F64)

    def in_r(v: Tensor) -> Tensor:
        return grad(radial(r, v, part).sum(), r, create_graph=True)[0]

    def in_eta(v: Tensor) -> Tensor:
        return jacobian(lambda u: radial(r, u, part), v, create_graph=True)

    values = {
        (1, 0): in_r(e),
        (2, 0): grad(in_r(e).sum(), r)[0],
        (0, 1): in_eta(e),
        (1, 1): jacobian(in_r, e),
        (0, 2): jacobian(in_eta, e),
    }
    with mp.workdps(60):
        at = [(mp.mpf(v), mp.mpf(eta)) for v in r.tolist()]
        full = [_radial_mp(*p) for p in at]
        for (i, j), value in values.items():
            exact = [mp.diff(lambda a, b: _radial_mp(a, b, part), p, (i, j)) for p in at]
            scale = [f / (p[0] ** i * p[1] ** j) for f, p in zip(full, at, strict=True)]
            assert _max_error(value, exact, scale) < 1e-12


def test_coupling_is_the_traceless_hessian_of_the_damped_coulomb_potential():
    """T_eta = (Hess - (1/3) I Laplace) erf(eta r) / r, eta 1."""
    eta = 1.0
    for r in _vectors(seed=1)[4::3] / eta:
        hess = hessian(lambda v: torch.erf(eta * v.norm()) / v.norm(), r)
        assert _close(coupling(r, eta), hess - EYE * hess.trace() / 3, 1e-11)


@pytest.mark.parametrize("part", PARTS)
def test_coupling_is_radial_times_angular(part):
    """Parts symmetric and even with spectral norm at most 2 t(r); T_eta(0) = 0."""
    eta = 1.3
    r = _vectors(seed=2)
    length = r.norm(dim=-1)
    unit = r[1:] / length[1:, None]
    angular = 3 * unit[:, :, None] * unit[:, None, :] - EYE
    t, full = coupling(r, eta, part), coupling(r, eta)
    assert _close(t[1:], radial(length[1:], eta, part)[:, None, None] * angular, 1e-14, full[1:])
    assert torch.equal(t[0], torch.zeros(3, 3, dtype=F64))
    assert torch.equal(t, t.mT)
    assert torch.equal(t, coupling(-r, eta, part))
    assert torch.all(t.diagonal(dim1=-2, dim2=-1).sum(-1).abs() <= 2e-15 * t.norm(dim=(-2, -1)))
    norm, norm_full = (torch.linalg.matrix_norm(m, ord=2) for m in (t, full))
    assert torch.all(norm <= norm_full * (1 + 1e-14))
    assert torch.allclose(norm_full, 2 * radial(length, eta), rtol=1e-13, atol=0)
    with pytest.raises(KeyError):
        coupling(r, eta, "short")


def test_switch_values_and_lemma_switch():
    """Lemma lem:switch: even, cut(0) = 1, 0 < cut <= 1, Eq. eq:switch_tail."""
    printed = torch.tensor([1.0, 0.9257, 0.5023, 0.0790], dtype=F64)
    x = torch.linspace(0, 12, 1201, dtype=F64)
    with mp.workdps(40):
        points = [mp.mpf(v) for v in x.tolist()]
        exact = [mp.erfc(p - 2) * mp.erfc(-p - 2) / mp.erfc(-2) ** 2 for p in points]
        assert _max_error(switch(x, 1.0), exact, exact) < 1e-14
    for eta in ETAS:
        cut = switch(x / eta, eta)
        assert torch.allclose(cut[[0, 100, 200, 300]], printed, rtol=0, atol=5e-5)
        assert torch.equal(switch(-x / eta, eta), cut)
        assert abs(cut[0].item() - 1) < 1e-15
        assert torch.all(cut > 0) and torch.all(cut <= 1 + 1e-15)
        assert torch.all(cut[200:] <= torch.exp(-((x[200:] - 2) ** 2)))


@pytest.mark.parametrize("eta", ETAS)
def test_near_plus_far_is_full(eta):
    """Definition def:near_far: T^< = cut T_eta and T^> = (1 - cut) T_eta."""
    r = _vectors(seed=3) / eta
    length = r.norm(dim=-1)
    full, near, far = (coupling(r, eta, part) for part in PARTS)
    assert _close(near + far, full, 1e-15)
    # rounding of the length amplified by up to 2 (eta r)^2
    assert _close(near, switch(length, eta)[:, None, None] * full, 1e-13, full)
    parts = radial(length, eta, "near") + radial(length, eta, "far")
    assert torch.allclose(parts, radial(length, eta), rtol=1e-15, atol=0)


def test_supremum_of_the_spectral_norm():
    """sup ||T_eta(r)||_2 = sup 2 D(eta r) / r^3 = 0.3270 eta^3, attained at eta r = 1.255."""

    def slope(x: mp.mpf) -> mp.mpf:
        return 8 / (3 * mp.sqrt(mp.pi)) * x**5 * mp.exp(-x * x) - 3 * _damping_mp(x)

    with mp.workdps(30):
        argmax = mp.findroot(slope, 1.25)
        supremum = float(2 * _damping_mp(argmax) / argmax**3)
    assert float(argmax) == pytest.approx(1.255, abs=5e-4)
    assert supremum == pytest.approx(0.3270, abs=5e-5)
    x = torch.linspace(0, 8, 80001, dtype=F64)
    for eta in ETAS:
        norm = 2 * radial(x / eta, eta) / eta**3
        assert norm.max().item() == pytest.approx(supremum, abs=1e-8)
        assert x[norm.argmax()].item() == pytest.approx(float(argmax), abs=1e-4)


@pytest.mark.parametrize("eta", ETAS)
def test_radial_hat_is_the_transform_of_radial(eta):
    """t-hat(k) = -4 pi int_0^inf t(r) j_2(k r) r^2 dr."""
    far = 12 / eta
    r, w = _gauss_legendre(0.0, far, 240)
    for k in (0.05 * eta, 0.4 * eta, eta, 2.5 * eta, 5 * eta):
        j2 = torch.from_numpy(spherical_jn(2, (k * r).numpy()))
        tail = spherical_jn(1, k * far) / (k * far)
        numeric = -4 * math.pi * ((w * radial(r, eta) * j2 * r**2).sum().item() + tail)
        value = radial_hat(torch.tensor(k, dtype=F64), eta).item()
        assert value == pytest.approx(numeric, rel=0, abs=1e-13)


def test_coupling_hat_entries():
    """T-hat(k) = -4 pi (k^ k^T - I/3) exp(-k^2 / (4 eta^2)) (Eq. eq:shifted_coupling); 0 at k =
    0."""
    eta = 1.3
    k = torch.tensor([[0, 0, 2.0], [-1.5, 0, 0], [0.3, -1.1, 0.7], [0, 0, 0]], dtype=F64)
    that = coupling_hat(k, eta)
    gauss = torch.tensor([math.exp(-q / (4 * eta**2)) for q in (4.0, 2.25, 1.79)], dtype=F64)
    along = 4 * math.pi / 3 * torch.tensor([[1, 1, -2.0], [-2.0, 1, 1]], dtype=F64)
    assert torch.allclose(that[:2], torch.diag_embed(gauss[:2, None] * along), rtol=1e-14, atol=0)
    for i in range(3):
        for j in range(3):
            exact = -4 * math.pi * (k[2, i] * k[2, j] / 1.79 - (i == j) / 3) * gauss[2]
            assert that[2, i, j].item() == pytest.approx(exact.item(), rel=1e-14, abs=0)
    assert torch.equal(that[3], torch.zeros(3, 3, dtype=F64))
    norm = torch.linalg.matrix_norm(that[:3], ord=2)
    assert torch.allclose(norm, 8 * math.pi / 3 * gauss, rtol=1e-14, atol=0)
    assert torch.allclose(norm, 2 * radial_hat(k[:3].norm(dim=-1), eta).abs(), rtol=1e-14, atol=0)


def test_coupling_hat_by_poisson_summation():
    """Poisson summation for f = T_1.5 - T_1, with derivatives in r and the cell."""
    rows = [[3.1, 0.0, 0.0], [0.4, 2.9, 0.0], [-0.3, 0.5, 3.3]]
    cell = torch.tensor(rows, dtype=F64, requires_grad=True)
    r = torch.tensor([0.7, -0.4, 1.1], dtype=F64, requires_grad=True)
    weight = torch.tensor([[0.3, -1.0, 0.5], [0.2, 0.7, -0.4], [1.1, 0.1, -0.6]], dtype=F64)

    def lattice(basis: Tensor, n: int) -> Tensor:
        index = torch.arange(-n, n + 1, dtype=F64)
        return torch.cartesian_prod(index, index, index) @ basis

    shifts = r + lattice(cell, 4)
    waves = lattice(2 * math.pi * torch.linalg.inv(cell).T, 11)
    real = (coupling(shifts, 1.5) - coupling(shifts, 1.0)).sum(0)
    phases = torch.cos(waves @ r)[:, None, None]
    recip = ((coupling_hat(waves, 1.5) - coupling_hat(waves, 1.0)) * phases).sum(0) / cell.det()
    assert real.abs().max() > 0.1
    assert torch.allclose(real, recip, rtol=0, atol=1e-14)
    slopes_real = grad((weight * real).sum(), (r, cell), retain_graph=True)
    slopes_recip = grad((weight * recip).sum(), (r, cell))
    for a, b in zip(slopes_real, slopes_recip, strict=True):
        assert a.abs().max() > 0.01
        assert torch.allclose(a, b, rtol=0, atol=1e-13)


def test_scaling_law():
    """T_eta(r) = eta^3 T_1(eta r), also for parts and transforms."""
    eta = 1.7
    r = _vectors(seed=4)
    length = r.norm(dim=-1)
    full = coupling(r, eta)
    assert torch.equal(switch(length, eta), switch(eta * length, 1.0))
    scaled = radial_hat(length / eta, 1.0)
    assert torch.allclose(radial_hat(length, eta), scaled, rtol=1e-14, atol=0)
    assert _close(coupling_hat(r[1:], eta), coupling_hat(r[1:] / eta, 1.0), 1e-14)
    for part in PARTS:
        assert _close(coupling(r, eta, part), eta**3 * coupling(eta * r, 1.0, part), 1e-13, full)
        scaled = eta**3 * radial(eta * length, 1.0, part)
        assert torch.allclose(radial(length, eta, part), scaled, rtol=1e-14, atol=0)


@pytest.mark.parametrize("part", PARTS)
def test_derivative_in_eta_by_the_scaling_law(part):
    """eta dT/d eta = 3 T + (r . grad) T."""
    gen = torch.Generator().manual_seed(5)
    r = _vectors(seed=5).requires_grad_()
    eta = torch.tensor(1.3, dtype=F64, requires_grad=True)
    value = (coupling(r, eta, part) * torch.randn(40, 3, 3, generator=gen, dtype=F64)).sum()
    in_eta, in_r = grad(value, (eta, r))
    euler = (3 * value + (r * in_r).sum()).item()
    assert (eta * in_eta).item() == pytest.approx(euler, rel=1e-13, abs=0)


@pytest.mark.parametrize("part", PARTS)
def test_derivatives_at_the_origin(part):
    """T_eta(r) = g(0) (3 r r^T - |r|^2 I) + O(r^4), g(0) = 8 eta^5 / (15 sqrt(pi)): the near
    part carries the Hessian at 0."""
    eta = 1.3
    g0 = {"full": 1, "near": 1, "far": 0}[part] * 8 * eta**5 / (15 * math.sqrt(math.pi))
    exact = g0 * (
        3 * torch.einsum("ia,jb->ijab", EYE, EYE)
        + 3 * torch.einsum("ib,ja->ijab", EYE, EYE)
        - 2 * torch.einsum("ij,ab->ijab", EYE, EYE)
    )

    def first(r: Tensor) -> Tensor:
        return jacobian(lambda v: coupling(v, eta, part), r, create_graph=True)

    origin = torch.zeros(3, dtype=F64)
    assert torch.equal(first(origin), torch.zeros(3, 3, 3, dtype=F64))
    assert torch.allclose(jacobian(first, origin), exact, rtol=1e-14, atol=1e-14)
    in_eta = jacobian(lambda e: coupling(origin, e, part), torch.tensor(eta, dtype=F64))
    assert torch.equal(in_eta, torch.zeros(3, 3, dtype=F64))
    # t(r) = g(0) r^2 + O(r^4)
    zero = torch.zeros(1, dtype=F64, requires_grad=True)
    (slope,) = grad(radial(zero, eta, part), zero, create_graph=True)
    assert slope.item() == 0
    assert grad(slope, zero)[0].item() == pytest.approx(2 * g0, rel=1e-14, abs=1e-14)


@pytest.mark.parametrize("part", PARTS)
def test_derivatives_against_finite_differences(part):
    """Derivatives in r and eta, zero and nonzero vectors mixed."""
    rows = [[0, 0, 0], [0.3, -0.2, 0.5], [1e-3, 2e-3, -1e-3], [0, 0, 0], [1.1, 0.7, -0.4]]
    r = torch.tensor(rows, dtype=F64)
    eta = torch.tensor(1.3, dtype=F64)
    assert _matches_finite_differences(lambda v, e: coupling(v, e, part), (r, eta))
    assert _matches_finite_differences(lambda v, e: radial(v, e, part), (r[:, 0], eta))


def test_derivatives_of_the_transforms_against_finite_differences():
    k = torch.tensor([[0.3, -0.2, 0.5], [1.1, 0.7, -0.4], [-2.0, 1.5, 0.1]], dtype=F64)
    eta = torch.tensor(1.3, dtype=F64)
    assert _matches_finite_differences(coupling_hat, (k, eta))
    assert _matches_finite_differences(radial_hat, (k[:, 0], eta))


def test_forces_and_their_derivatives_through_all_pairs():
    """Forces of an all-pairs ring energy and their derivatives in positions and eta."""
    part = "full"
    gen = torch.Generator().manual_seed(7)
    positions = torch.randn(5, 3, generator=gen, dtype=F64, requires_grad=True)
    eta = torch.tensor(0.9, dtype=F64, requires_grad=True)

    def energy(x: Tensor, e: Tensor) -> Tensor:
        t = coupling(x[:, None] - x[None, :], e, part)
        return torch.einsum("abij,bcjk,caki->", t, t, t)

    def forces(x: Tensor, e: Tensor) -> Tensor:
        return -grad(energy(x, e), x, create_graph=True)[0]

    assert forces(positions, eta).abs().max() > 1e-3
    assert gradcheck(energy, (positions, eta), **FD)
    assert gradcheck(forces, (positions, eta), **FD)


def test_float32_in_float32_out():
    r = _vectors(seed=8).float()
    for eta in (1.3, torch.tensor(1.3, dtype=F64)):
        full = coupling(r.double(), 1.3)
        for part in PARTS:
            t = coupling(r, eta, part)
            assert t.dtype == torch.float32
            assert _close(t.double(), coupling(r.double(), 1.3, part), 1e-5, full)
            assert radial(r[:, 0], eta, part).dtype == torch.float32
        that = coupling_hat(r, eta)
        assert that.dtype == torch.float32
        assert _close(that.double(), coupling_hat(r.double(), 1.3), 1e-5)
        assert switch(r, eta).dtype == radial_hat(r, eta).dtype == damping(r).dtype == torch.float32
