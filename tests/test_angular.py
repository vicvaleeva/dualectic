"""Tests of dualectic.decomposition.angular."""

import functools
import itertools
import math

import mpmath
import numpy as np
import pytest
import scipy.integrate
import scipy.special
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dualectic import memory
from dualectic.decomposition import solid
from dualectic.decomposition.angular import (
    channel_labels,
    channels,
    intermediates,
    invariant,
    product_coefficients,
    solid_harmonics,
    solid_harmonics_recurrence,
    sphere_rule,
    spherical_harmonics,
)

F64 = torch.float64


def _points(n: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(n, 3, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _degrees(l_max: int) -> torch.Tensor:
    """Degree l of each flat index l^2 + l + mu."""
    return torch.tensor([l for l in range(l_max + 1) for _ in range(2 * l + 1)], dtype=F64)


def _low_degrees(xyz: torch.Tensor) -> torch.Tensor:
    """Solid harmonics of degree <= 3 written out."""
    x, y, z = xyz.T
    r2 = (xyz * xyz).sum(1)
    n = 1 / math.sqrt(4 * math.pi)
    explicit = [
        n * torch.ones_like(x),
        math.sqrt(3) * n * y,
        math.sqrt(3) * n * z,
        math.sqrt(3) * n * x,
        math.sqrt(15) * n * x * y,
        math.sqrt(15) * n * y * z,
        math.sqrt(5) / 2 * n * (3 * z * z - r2),
        math.sqrt(15) * n * x * z,
        math.sqrt(15) / 2 * n * (x * x - y * y),
        math.sqrt(35 / 8) * n * y * (3 * x * x - y * y),
        math.sqrt(105) * n * x * y * z,
        math.sqrt(21 / 8) * n * y * (5 * z * z - r2),
        math.sqrt(7) / 2 * n * z * (5 * z * z - 3 * r2),
        math.sqrt(21 / 8) * n * x * (5 * z * z - r2),
        math.sqrt(105) / 2 * n * z * (x * x - y * y),
        math.sqrt(35 / 8) * n * x * (x * x - 3 * y * y),
    ]
    return torch.stack(explicit, dim=1)


def _scipy_harmonics(l_max: int, xyz: torch.Tensor) -> torch.Tensor:
    """Real harmonics from scipy's complex ones (Condon-Shortley sign)."""
    theta = torch.atan2(torch.linalg.norm(xyz[:, :2], dim=1), xyz[:, 2]).numpy()
    phi = torch.atan2(xyz[:, 1], xyz[:, 0]).numpy()
    out = torch.empty(len(xyz), (l_max + 1) ** 2, dtype=F64)
    for l in range(l_max + 1):
        out[:, l * l + l] = torch.from_numpy(scipy.special.sph_harm_y(l, 0, theta, phi).real)
        for m in range(1, l + 1):
            c = torch.from_numpy(scipy.special.sph_harm_y(l, m, theta, phi))
            out[:, l * l + l + m] = math.sqrt(2) * (-1) ** m * c.real
            out[:, l * l + l - m] = math.sqrt(2) * (-1) ** m * c.imag
    return out


def _monomial_integral(a: int, b: int, c: int) -> float:
    """Integral of x^a y^b z^c over the unit sphere."""
    if a % 2 or b % 2 or c % 2:
        return 0.0
    g = math.gamma
    return 2 * g((a + 1) / 2) * g((b + 1) / 2) * g((c + 1) / 2) / g((a + b + c + 3) / 2)


def _wigner(l_max: int, q: torch.Tensor) -> list[torch.Tensor]:
    """Real Wigner matrices D^l(Q)[mu, mu'] = int Y_l^mu(Q x) Y_l^mu'(x), l <= l_max."""
    x, w = sphere_rule(2 * l_max)
    yq, y = spherical_harmonics(l_max, x @ q.T), spherical_harmonics(l_max, x)
    d = torch.einsum("n,na,nb->ab", w, yq, y)
    return [d[l * l : (l + 1) ** 2, l * l : (l + 1) ** 2] for l in range(l_max + 1)]


def _signed_unit(g: torch.Tensor) -> torch.Tensor:
    """g at unit norm, first nonzero entry positive."""
    flat = g.reshape(-1)
    return g / torch.linalg.norm(g) * torch.sign(flat[flat.abs() > 1e-10][0])


def test_orthonormal_on_sphere_rule():
    x, w = sphere_rule(24)
    y = spherical_harmonics(12, x)
    gram = torch.einsum("n,na,nb->ab", w, y, y)
    assert torch.allclose(gram, torch.eye(169, dtype=F64), rtol=0, atol=1e-13)


def test_addition_theorem():
    y2 = spherical_harmonics(12, _points(50)) ** 2
    for l in range(13):
        total = y2[:, l * l : (l + 1) ** 2].sum(1)
        assert ((total - (2 * l + 1) / (4 * math.pi)).abs() < 1e-13).all()


def test_low_degrees_with_their_signs():
    xyz = _points(20)
    unit = torch.nn.functional.normalize(xyz, dim=1)
    assert torch.allclose(solid_harmonics(3, xyz), _low_degrees(xyz), rtol=0, atol=1e-13)
    assert torch.equal(
        solid_harmonics(3, xyz.reshape(4, 5, 3)), solid_harmonics(3, xyz).reshape(4, 5, 16)
    )
    assert torch.allclose(spherical_harmonics(3, xyz), _low_degrees(unit), rtol=0, atol=1e-14)


def test_against_scipy():
    xyz = _points(200)
    reference = _scipy_harmonics(10, xyz)
    assert torch.allclose(spherical_harmonics(10, xyz), reference, rtol=0, atol=1e-13)


def test_solid_harmonics_are_homogeneous_and_harmonic():
    l_max, xyz = 6, _points(8)
    solid = solid_harmonics(l_max, xyz)
    size = torch.linalg.norm(xyz, dim=1, keepdim=True) ** _degrees(l_max)
    scaled = solid_harmonics(l_max, 1.7 * xyz) / 1.7 ** _degrees(l_max)
    assert ((scaled - solid).abs() <= 1e-13 * size).all()
    assert ((size * spherical_harmonics(l_max, xyz) - solid).abs() <= 1e-13 * size).all()
    second = torch.func.jacrev(torch.func.jacrev(lambda p: solid_harmonics(l_max, p)))
    hessian = torch.func.vmap(second)(xyz)
    laplacian = hessian.diagonal(dim1=-2, dim2=-1).sum(-1)
    largest = hessian.abs().amax(dim=(-2, -1))
    assert (largest[:, 4:] > 0).all()
    assert (laplacian.abs() <= 1e-13 * largest).all()


def test_derivatives_at_the_origin():
    def harmonics(p):
        return solid_harmonics(5, p)

    origin = torch.zeros(3, dtype=F64)
    jacobian = torch.func.jacrev(harmonics)(origin)
    expected = torch.zeros(36, 3, dtype=F64)
    expected[1, 1] = expected[2, 2] = expected[3, 0] = math.sqrt(3 / (4 * math.pi))
    assert torch.allclose(jacobian, expected, rtol=0, atol=1e-15)
    hessian = torch.func.jacrev(torch.func.jacrev(harmonics))(origin)
    c = math.sqrt(15 / (4 * math.pi))
    expected = torch.zeros(36, 3, 3, dtype=F64)
    expected[4, 0, 1] = expected[4, 1, 0] = expected[5, 1, 2] = expected[5, 2, 1] = c
    expected[6] = math.sqrt(5 / (4 * math.pi)) * torch.diag(
        torch.tensor([-1.0, -1.0, 2.0], dtype=F64)
    )
    expected[7, 0, 2] = expected[7, 2, 0] = c
    expected[8] = c * torch.diag(torch.tensor([1.0, -1.0, 0.0], dtype=F64))
    assert torch.allclose(hessian, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("scale", [1e-8, 1e8])
def test_solid_harmonics_at_small_and_large_scales(scale):
    xyz = torch.nn.functional.normalize(_points(20), dim=1)
    solid = solid_harmonics(8, scale * xyz) / scale ** _degrees(8)
    assert torch.allclose(solid, _scipy_harmonics(8, xyz), rtol=0, atol=1e-13)


def test_float32_in_float32_out():
    xyz = _points(100)
    size = torch.linalg.norm(xyz, dim=1, keepdim=True) ** _degrees(8)
    for harmonics, scale in ((solid_harmonics, size), (spherical_harmonics, 1.0)):
        single = harmonics(8, xyz.float())
        assert single.dtype == torch.float32
        assert ((single.double() - harmonics(8, xyz)).abs() <= 2e-5 * scale).all()
    x, w = sphere_rule(5, dtype=torch.float32)
    assert x.dtype == w.dtype == torch.float32
    assert product_coefficients(2, dtype=torch.float32).dtype == torch.float32
    channel = channels(4, 2, dtype=torch.float32)[-1]
    assert channel.value.dtype == channel.dense().dtype == torch.float32
    assert channel.index.dtype == torch.int64


@pytest.mark.parametrize("degree", [0, 3, 8, 12])
def test_sphere_rule_is_exact_up_to_its_degree(degree):
    xyz, w = sphere_rule(degree)
    x, y, z = xyz.T
    assert len(w) == (degree // 2 + 1) * (degree + 1)
    assert abs(w.sum().item() - 4 * math.pi) < 1e-13
    assert ((x * x + y * y + z * z - 1).abs() < 1e-14).all()
    for a, b, c in itertools.product(range(degree + 1), repeat=3):
        if a + b + c <= degree:
            assert abs((w * x**a * y**b * z**c).sum().item() - _monomial_integral(a, b, c)) < 1e-12
    beyond = (w * x ** (degree + 1)).sum().item()
    assert abs(beyond - _monomial_integral(degree + 1, 0, 0)) > 1e-4


def test_product_coefficients_reconstruct_the_product():
    l_max = 10
    a = product_coefficients(l_max)
    assert a.shape == ((l_max + 1) ** 2, 3, 3, (l_max + 3) ** 2)
    x = torch.nn.functional.normalize(_points(300), dim=1)
    y = spherical_harmonics(l_max + 2, x)
    s = 3 * x[:, :, None] * x[:, None, :] - torch.eye(3, dtype=F64)
    product = y[:, : (l_max + 1) ** 2, None, None] * s[:, None]
    assert torch.allclose(torch.einsum("aijb,nb->naij", a, y), product, rtol=0, atol=1e-13)
    assert torch.allclose(a, a.transpose(1, 2), rtol=0, atol=1e-15)
    assert (a.diagonal(dim1=1, dim2=2).sum(-1).abs() < 1e-14).all()
    # S_zz = sqrt(16 pi / 5) Y_2^0, S_xy = sqrt(12 pi / 5) Y_2^-2
    assert abs(a[0, 2, 2, 6].item() - 2 / math.sqrt(5)) < 1e-13
    assert abs(a[0, 0, 1, 4].item() - math.sqrt(3 / 5)) < 1e-13


def test_product_coefficients_selection_rule():
    l_max = 8
    a = product_coefficients(l_max)
    for l, big_j in itertools.product(range(l_max + 1), range(l_max + 3)):
        block = a[l * l : (l + 1) ** 2, :, :, big_j * big_j : (big_j + 1) ** 2]
        coupled = big_j in (l - 2, l, l + 2) and (l, big_j) != (0, 0)
        assert bool((block != 0).any()) == coupled


@pytest.mark.parametrize(("l_max", "count"), [(2, 11), (4, 42), (6, 106), (8, 215)])
def test_number_of_channels(l_max, count):
    degrees = [d for d, _ in channel_labels(4, l_max)]
    assert len(degrees) == count
    assert degrees == sorted(set(degrees))
    for l1, l2, l3 in degrees:
        assert max(l1, l2, l3) <= l_max and (l1 + l2 + l3) % 2 == 0
        assert abs(l1 - l2) <= l3 <= l1 + l2
    assert [d for d, _ in channel_labels(3, l_max)] == [(l, l) for l in range(l_max + 1)]


def test_channels_of_order_three():
    for l, channel in enumerate(channels(3, 6)):
        delta = torch.eye(2 * l + 1, dtype=F64) / math.sqrt(2 * l + 1)
        assert torch.allclose(channel.dense(), delta, rtol=0, atol=1e-15)
        assert channel.index.tolist() == [[mu, mu] for mu in range(2 * l + 1)]


def _invariants(degrees: tuple[int, ...]) -> int:
    """Number of rotation invariants of the product of the degrees: the mean of the product of
    the characters over SO(3)."""
    theta, w = np.polynomial.legendre.leggauss(8 * (sum(degrees) + 2))
    theta, w = math.pi / 2 * (theta + 1), math.pi / 2 * w
    chi = [sum(np.cos(m * theta) for m in range(-l, l + 1)) for l in degrees]
    return round(float((w * (1 - np.cos(theta)) * np.prod(chi, axis=0)).sum() / math.pi))


@pytest.mark.parametrize(
    ("order", "l_max", "count"),
    [(5, 1, 10), (5, 4, 585), (6, 1, 26), (6, 2, 327), (6, 3, 2212), (7, 1, 76), (8, 1, 232)],
)
def test_number_of_channels_of_higher_orders(order, l_max, count):
    """Every invariant of every tuple of degrees of even sum, once."""
    labels = channel_labels(order, l_max)
    assert len(labels) == count == len(set(labels))
    per_tuple: dict[tuple[int, ...], int] = {}
    for degrees, intermediate in labels:
        assert len(degrees) == order - 1 and len(intermediate) == order - 4
        per_tuple[degrees] = per_tuple.get(degrees, 0) + 1
    even = [d for d in itertools.product(range(l_max + 1), repeat=order - 1) if sum(d) % 2 == 0]
    assert {d: _invariants(d) for d in even if _invariants(d)} == per_tuple
    assert list(per_tuple) == sorted(per_tuple)
    for degrees in per_tuple:
        assert [i for d, i in labels if d == degrees] == intermediates(degrees)


@pytest.mark.parametrize(("order", "l_max"), [(5, 2), (6, 2), (7, 1)])
def test_channels_of_higher_orders(order, l_max):
    """Invariant under rotations and the inversion, orthonormal within a tuple of degrees; the
    reversed channel is the channel of the reversed label up to its sign."""
    maps = [-torch.eye(3, dtype=F64), *_rotations(order, 2)]
    wigner = [_wigner(l_max, q) for q in maps]
    chans = channels(order, l_max)
    by_label = {(ch.degrees, ch.intermediate): ch.dense() for ch in chans}
    groups: dict[tuple[int, ...], list[torch.Tensor]] = {}
    for ch in chans:
        c = ch.dense()
        assert c.shape == tuple(2 * l + 1 for l in ch.degrees)
        assert all((_moved(c, ch.degrees, d) - c).abs().max() < 1e-13 for d in wigner)
        groups.setdefault(ch.degrees, []).append(c.flatten())
        back = by_label[ch.degrees[::-1], ch.intermediate[::-1]]
        overlap = (c.permute(*range(order - 2, -1, -1)) * back).sum()
        assert abs(abs(overlap) - 1) < 1e-13
    for cs in groups.values():
        gram = torch.stack(cs) @ torch.stack(cs).T
        assert (gram - torch.eye(len(cs), dtype=F64)).abs().max() < 1e-13


def test_orders_below_three_have_no_channels():
    with pytest.raises(ValueError):
        channel_labels(2, 2)


@pytest.mark.parametrize("order", [3, 4])
def test_channels_are_invariant_normalised_and_signed(order):
    l_max = 6
    generator = torch.Generator().manual_seed(order)
    maps = [-torch.eye(3, dtype=F64)]
    for _ in range(3):
        q = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=generator))[0]
        maps.append(q * torch.linalg.det(q))
    wigner = [_wigner(l_max, q) for q in maps]
    for channel in channels(order, l_max):
        c = channel.dense()
        assert c.shape == tuple(2 * l + 1 for l in channel.degrees)
        for d in wigner:
            moved = c
            for m, l in enumerate(channel.degrees):
                moved = torch.tensordot(d[l], moved, dims=([1], [m])).movedim(0, m)
            assert torch.allclose(moved, c, rtol=0, atol=1e-13)
        assert abs(torch.linalg.norm(c).item() - 1) < 1e-14
        rows = [tuple(row) for row in channel.index.tolist()]
        assert rows == sorted(set(rows)) and len(rows) == int((c != 0).sum())
        assert channel.value[0] > 0 and channel.value.abs().min() > 1e-6


def test_gaunt_tensors_against_sympy():
    wigner = pytest.importorskip("sympy.physics.wigner")
    found = {channel.degrees: channel.dense() for channel in channels(4, 3)}
    for degrees in [(1, 1, 2), (2, 1, 3), (2, 2, 2)]:
        mus = itertools.product(*(range(-l, l + 1) for l in degrees))
        gaunt = torch.tensor([float(wigner.real_gaunt(*degrees, *mu)) for mu in mus], dtype=F64)
        exact = _signed_unit(gaunt).reshape(found[degrees].shape)
        assert torch.equal(found[degrees] != 0, exact != 0)
        assert torch.allclose(found[degrees], exact, rtol=0, atol=1e-13)


def _rotations(seed: int, count: int = 3) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        q = torch.linalg.qr(torch.randn(3, 3, dtype=F64, generator=generator))[0]
        out.append(q * torch.linalg.det(q))
    return out


def _moved(c: torch.Tensor, degrees: tuple[int, ...], d: list[torch.Tensor]) -> torch.Tensor:
    """c rotated by d[l] on every index of degree l."""
    for m, l in enumerate(degrees):
        c = torch.tensordot(d[l], c, dims=([1], [m])).movedim(0, m)
    return c


@functools.cache
def _legendre_rule() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """64-point Gauss-Legendre rule on [0, pi], with sin(t / 2)."""
    t, w = np.polynomial.legendre.leggauss(64)
    t, w = math.pi / 2 * (t + 1), math.pi / 2 * w
    return t, w, np.sin(t / 2)


def _character_dimension(degrees: tuple[int, ...]) -> float:
    """Number of invariants: (2 / pi) int_0^pi sin^2(t / 2) prod chi_l(t) dt."""
    t, w, half = _legendre_rule()
    integrand = 2 / math.pi * half**2
    for l in degrees:
        integrand = integrand * np.sin((l + 0.5) * t) / half
    return float(np.sum(w * integrand))


def _to_complex_by_quadrature(l: int) -> torch.Tensor:
    """V[m, mu] = int Y_l^m (complex) Y_l^mu (real), Lebedev rule."""
    x, w = (torch.from_numpy(a) for a in scipy.integrate.lebedev_rule(19))
    theta = torch.atan2(torch.linalg.norm(x[:2], dim=0), x[2]).numpy()
    phi = torch.atan2(x[1], x[0]).numpy()
    real = _scipy_harmonics(l, x.T)[:, l * l :]
    m = np.arange(-l, l + 1)[:, None]
    complex_ = torch.from_numpy(scipy.special.sph_harm_y(l, m, theta, phi))
    return torch.einsum("n,mn,na->ma", w.to(torch.complex128), complex_, real.to(torch.complex128))


def _triangles(l_max: int, parity: int | None = None) -> list[tuple[int, int, int]]:
    return [
        (l1, l2, l3)
        for l1, l2, l3 in itertools.product(range(l_max + 1), repeat=3)
        if abs(l1 - l2) <= l3 <= l1 + l2 and parity in (None, (l1 + l2 + l3) % 2)
    ]


def test_invariant_is_invariant_normalised_and_signed():
    l_max = 4
    wigner = [_wigner(2 * l_max, q) for q in _rotations(5)]
    inversion = _wigner(2 * l_max, -torch.eye(3, dtype=F64))
    triangles = _triangles(l_max) + [(4, 4, 8), (3, 4, 7), (2, 4, 5)]
    for degrees in triangles:
        w = invariant(*degrees)
        assert w.shape == tuple(2 * l + 1 for l in degrees)
        for d in wigner:
            assert torch.allclose(_moved(w, degrees, d), w, rtol=0, atol=1e-13)
        assert torch.allclose(
            _moved(w, degrees, inversion), (-1) ** sum(degrees) * w, rtol=0, atol=1e-14
        )
        assert abs(torch.linalg.norm(w).item() - 1) < 1e-14
        assert w[w != 0][0] > 0 and w[w != 0].abs().min() > 1e-6
    with pytest.raises(ValueError):
        invariant(1, 1, 3)


def test_invariant_at_one_one_one_is_levi_civita():
    # (Y_1^-1, Y_1^0, Y_1^1) is (y, z, x), an even permutation of (x, y, z)
    epsilon = torch.zeros(3, 3, 3, dtype=F64)
    for a, b, c in itertools.permutations(range(3)):
        epsilon[a, b, c] = torch.linalg.det(torch.eye(3, dtype=F64)[[a, b, c]])
    assert torch.allclose(invariant(1, 1, 1), epsilon / math.sqrt(6), rtol=0, atol=1e-16)


def test_invariant_for_even_sums_is_the_gaunt_tensor():
    l_max = 6
    x, w = (torch.from_numpy(a) for a in scipy.integrate.lebedev_rule(19))
    y = _scipy_harmonics(l_max, x.T)
    order_four = {channel.degrees: channel.dense() for channel in channels(4, l_max)}
    assert sorted(order_four) == _triangles(l_max, parity=0)
    for degrees in _triangles(l_max, parity=0):
        y1, y2, y3 = (y[:, l * l : (l + 1) ** 2] for l in degrees)
        gaunt = _signed_unit(torch.einsum("n,na,nb,nc->abc", w, y1, y2, y3))
        assert torch.allclose(invariant(*degrees), gaunt, rtol=0, atol=1e-13)
        assert torch.equal(invariant(*degrees), order_four[degrees])


def _sympy_invariant(degrees: tuple[int, int, int]) -> torch.Tensor:
    """Unnormalised sympy 3j symbols in the real harmonics."""
    wigner = pytest.importorskip("sympy.physics.wigner")
    three_j = torch.zeros([2 * l + 1 for l in degrees], dtype=torch.complex128)
    l1, l2, l3 = degrees
    for m1, m2 in itertools.product(range(-l1, l1 + 1), range(-l2, l2 + 1)):
        if abs(m1 + m2) <= l3:
            value = float(wigner.wigner_3j(l1, l2, l3, m1, m2, -m1 - m2))
            three_j[m1 + l1, m2 + l2, l3 - m1 - m2] = value
    real = _moved(
        three_j, degrees, [_to_complex_by_quadrature(l).T for l in range(max(degrees) + 1)]
    )
    kept, other = (real.imag, real.real) if sum(degrees) % 2 else (real.real, real.imag)
    assert torch.linalg.norm(other) < 1e-13
    return torch.where(kept.abs() < 1e-12, 0.0, kept)


def test_invariant_for_odd_sums_against_sympy():
    for degrees in [(1, 1, 1), (1, 2, 2), (2, 2, 1), (3, 3, 3), (2, 3, 4), (4, 4, 1), (5, 3, 3)]:
        exact = _signed_unit(_sympy_invariant(degrees))
        assert torch.equal(invariant(*degrees) != 0, exact != 0)
        assert torch.allclose(invariant(*degrees), exact, rtol=0, atol=1e-13)


def test_order_five_channels_against_sympy():
    """C against sympy 3j symbols, both parities of l1 + l2 + L."""
    found = {(c.degrees, c.intermediate): c.dense() for c in channels(5, 4)}
    for degrees in [(2, 3, 3, 2), (1, 2, 4, 3), (4, 4, 3, 3)]:
        l1, l2, l3, l4 = degrees
        for big_l in range(max(abs(l1 - l2), abs(l3 - l4)), min(l1 + l2, l3 + l4) + 1):
            first, second = _sympy_invariant((l1, l2, big_l)), _sympy_invariant((l3, l4, big_l))
            exact = torch.einsum("abm,cdm->abcd", first, second)
            exact = _signed_unit(torch.where(exact.abs() < 1e-12, 0.0, exact))
            c = found[degrees, (big_l,)]
            assert torch.equal(c != 0, exact != 0)
            assert torch.allclose(c, exact, rtol=0, atol=1e-14)


def test_order_five_closed_forms_at_degree_one():
    """(1, 1, 1, 1): intermediates L = 0, 1, 2 as trace, antisymmetric and symmetric traceless."""
    e = torch.eye(3, dtype=F64)
    trace = torch.einsum("ab,cd->abcd", e, e)
    swap = torch.einsum("ac,bd->abcd", e, e)
    cross = torch.einsum("ad,bc->abcd", e, e)
    expected = [trace, swap - cross, swap + cross - 2 * trace / 3]
    found = [channel for channel in channels(5, 1) if channel.degrees == (1, 1, 1, 1)]
    assert [channel.intermediate for channel in found] == [(0,), (1,), (2,)]
    for channel, c in zip(found, expected, strict=True):
        assert torch.allclose(channel.dense(), _signed_unit(c), rtol=0, atol=1e-15)


def test_order_five_channels_are_invariant_orthonormal_and_signed():
    l_max = 3
    wigner = [_wigner(l_max, q) for q in _rotations(7)]
    inversion = _wigner(l_max, -torch.eye(3, dtype=F64))
    tensors = {}
    for channel in channels(5, l_max):
        c = channel.dense()
        assert c.shape == tuple(2 * l + 1 for l in channel.degrees)
        for d in wigner + [inversion]:
            assert torch.allclose(_moved(c, channel.degrees, d), c, rtol=0, atol=1e-13)
        rows = [tuple(row) for row in channel.index.tolist()]
        assert rows == sorted(set(rows)) and len(rows) == int((c != 0).sum())
        assert channel.value[0] > 0 and channel.value.abs().min() > 1e-6
        tensors.setdefault(channel.degrees, []).append(c.reshape(-1))
    for stack in tensors.values():
        stack = torch.stack(stack)
        gram = stack @ stack.T
        assert torch.allclose(gram, torch.eye(len(stack), dtype=F64), rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "l_max", [4, pytest.param(6, marks=pytest.mark.slow), pytest.param(8, marks=pytest.mark.slow)]
)
def test_order_five_channels_at_high_degrees(l_max):
    """Sampled tuples to l_max 8: invariance, orthonormality, sign rule."""
    wigner = [_wigner(l_max, q) for q in _rotations(13, count=2)]
    found = {}
    for channel in channels(5, l_max):
        found.setdefault(channel.degrees, []).append(channel)
        assert channel.value[0] > 0 and channel.value.abs().min() > 1e-9
    tuples = sorted(found)
    for degrees in tuples[:: len(tuples) // 40] + [(l_max,) * 4, (l_max, l_max - 1) * 2]:
        stack = [channel.dense() for channel in found[degrees]]
        for c, d in itertools.product(stack, wigner):
            assert torch.allclose(_moved(c, degrees, d), c, rtol=0, atol=1e-13)
        flat = torch.stack(stack).reshape(len(stack), -1)
        gram = flat @ flat.T
        assert torch.allclose(gram, torch.eye(len(stack), dtype=F64), rtol=0, atol=3e-14)


@pytest.mark.slow
def test_order_five_channels_span_the_invariants():
    """Channels span the null space of D(Q_1) - I and D(Q_2) - I, degrees <= 2."""
    wigner = [_wigner(2, q) for q in _rotations(11, count=2)]
    found = {}
    for channel in channels(5, 2):
        found.setdefault(channel.degrees, []).append(channel.dense().reshape(-1))
    for degrees in itertools.product(range(3), repeat=4):
        size = math.prod(2 * l + 1 for l in degrees)
        blocks = []
        for d in wigner:
            kron = d[degrees[0]]
            for l in degrees[1:]:
                kron = torch.kron(kron, d[l])
            blocks.append(kron - torch.eye(size, dtype=F64))
        s, v = torch.linalg.svd(torch.cat(blocks))[1:]
        null = v[s < 1e-10]
        dimension = round(_character_dimension(degrees))
        assert len(null) == dimension and abs(_character_dimension(degrees) - dimension) < 1e-12
        # odd sum: invariants change sign under inversion, not channels
        if sum(degrees) % 2 or dimension == 0:
            assert degrees not in found
            continue
        stack = torch.stack(found[degrees])
        assert len(stack) == dimension
        assert torch.allclose(stack @ null.T @ null, stack, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "degrees", [(3, 4, 5, 4), (6, 2, 5, 3), (4, 4, 4, 4), (8, 8, 8, 8), (8, 1, 7, 2), (5, 5, 6, 6)]
)
def test_order_five_counts_against_characters(degrees):
    l_max = max(degrees)
    count = sum(d == degrees for d, _ in channel_labels(5, l_max))
    assert count == round(_character_dimension(degrees)) > 0


@pytest.mark.parametrize(("l_max", "count"), [(2, 55), (4, 585), (6, 2975), (8, 10209)])
def test_number_of_order_five_channels(l_max, count):
    labels = channel_labels(5, l_max)
    assert len(labels) == count and labels == sorted(set(labels))
    characters = sum(
        round(_character_dimension(d))
        for d in itertools.product(range(l_max + 1), repeat=4)
        if sum(d) % 2 == 0
    )
    assert characters == count
    for d, (big_l,) in labels:
        assert max(d) <= l_max and sum(d) % 2 == 0
        assert abs(d[0] - d[1]) <= big_l <= d[0] + d[1] and abs(d[2] - d[3]) <= big_l <= d[2] + d[3]
    if l_max <= 4:
        assert [(c.degrees, c.intermediate) for c in channels(5, l_max)] == labels
        for order in (3, 4):
            found = channels(order, l_max)
            assert channel_labels(order, l_max) == [(c.degrees, ()) for c in found]
            assert all(c.intermediate == () for c in found)


def test_number_of_order_five_nonzeros():
    """Tensor sizes at l_max = 4."""
    assert sum(len(channel.value) for channel in channels(5, 4)) == 121_243
    triples = {(d[i], d[i + 1], *big_l) for d, big_l in channel_labels(5, 4) for i in (0, 2)}
    assert sum(int((invariant(*t) != 0).sum()) for t in triples) == 3_741


def test_order_five_and_invariant_are_deterministic():
    """Same bits across calls and thread counts, orders 3 to 5 and pair invariants."""

    def all_channels():
        return channels(3, 6) + channels(4, 6) + channels(5, 4)

    threads = torch.get_num_threads()
    first = all_channels()
    pairs = [invariant(*t) for t in _triangles(6)]
    torch.set_num_threads(1)
    try:
        single = all_channels()
        single_pairs = [invariant(*t) for t in _triangles(6)]
    finally:
        torch.set_num_threads(threads)
    for other in (single, all_channels()):
        for a, b in zip(first, other, strict=True):
            assert (a.degrees, a.intermediate) == (b.degrees, b.intermediate)
            assert torch.equal(a.index, b.index) and torch.equal(a.value, b.value)
    assert all(torch.equal(a, b) for a, b in zip(pairs, single_pairs, strict=True))
    w = invariant(2, 3, 4, dtype=torch.float32)
    assert w.dtype == torch.float32 and torch.equal(w, invariant(2, 3, 4).float())


def _exact(l_max: int, xyz: torch.Tensor) -> torch.Tensor:
    """calY at exact binary inputs, 40 digits."""
    out = torch.empty(len(xyz), (l_max + 1) ** 2, dtype=F64)
    with mpmath.workdps(40):
        for j, poly in enumerate(solid._polynomials(l_max)):
            l = math.isqrt(j)
            norm = solid._norm(l, abs(j - l * l - l))
            for n, p in enumerate(xyz.double().tolist()):
                x = [mpmath.mpf(v) for v in p]
                total = sum(
                    mpmath.mpf(v.numerator) / v.denominator * x[0] ** a * x[1] ** b * x[2] ** c
                    for (a, b, c), v in poly.items()
                )
                out[n, j] = float(norm * total)
    return out


@pytest.mark.parametrize("dtype, bound", [(F64, 2e-15), (torch.float32, 1e-6)])
def test_against_exact_values(dtype: torch.dtype, bound: float):
    """Within the bound of exact values at l <= 8."""
    xyz = torch.cat([torch.nn.functional.normalize(_points(60), dim=1), torch.eye(3, dtype=F64)])
    xyz = xyz.to(dtype)
    assert ((solid_harmonics(8, xyz).double() - _exact(8, xyz)).abs() <= bound).all()


def test_derivatives_of_every_order():
    """gradcheck and gradgradcheck at l_max 6; third derivatives at l_max 4."""
    xyz = _points(4).requires_grad_()
    assert torch.autograd.gradcheck(lambda p: solid_harmonics(6, p), (xyz,))
    assert torch.autograd.gradgradcheck(lambda p: solid_harmonics(6, p), (xyz,))
    rows, table, _ = solid._constants(4, F64, torch.device("cpu"))

    def plain(p: torch.Tensor) -> torch.Tensor:
        powers = p[:, None] ** torch.arange(5, dtype=F64)
        x, y, z = powers.flatten().index_select(0, rows).view(3, -1)
        return x * y * z @ table

    third = [
        torch.func.jacrev(torch.func.jacrev(torch.func.jacrev(f)))
        for f in (lambda p: solid_harmonics(4, p), plain)
    ]
    for p in _points(3):
        a, b = third[0](p), third[1](p)
        assert torch.allclose(a, b, rtol=0, atol=1e-13 * b.abs().max())


class _Count(TorchDispatchMode):
    """Counts operations that are not views."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += not func.is_view
        return func(*args, **(kwargs or {}))


def test_fixed_number_of_operations():
    """Operation count does not grow with l_max."""
    counts = []
    for l_max in (1, 4, 8):
        xyz = _points(50).requires_grad_()
        solid_harmonics(l_max, xyz)
        with _Count() as forward:
            y = solid_harmonics(l_max, xyz)
        with _Count() as backward:
            torch.autograd.grad(y.sum(), xyz)
        counts.append((forward.count, backward.count))
    assert counts[0] == counts[1] == counts[2] and counts[0][0] <= 7 and counts[0][1] <= 5


def test_gradient_table_is_exact():
    """G of solid._tables has the sparsity of exact derivatives; first derivatives within 8e-15."""
    _, _, grad = solid._tables(8)
    nonzeros = (grad.reshape(81, 3, 64) != 0).sum(-1)
    assert (nonzeros[:, 2] <= 1).all() and (nonzeros[:, :2] <= 2).all()
    xyz = torch.cat([torch.nn.functional.normalize(_points(40, 5), dim=1), torch.eye(3, dtype=F64)])
    jac = torch.func.vmap(torch.func.jacrev(lambda p: solid_harmonics(8, p)))(xyz)
    exact = torch.empty_like(jac)
    with mpmath.workdps(40):
        for j, poly in enumerate(solid._polynomials(8)):
            l = math.isqrt(j)
            norm = solid._norm(l, abs(j - l * l - l))
            for n, p in enumerate(xyz.tolist()):
                x = [mpmath.mpf(v) for v in p]
                for a in range(3):
                    total = sum(
                        mpmath.mpf(v.numerator)
                        / v.denominator
                        * t[a]
                        * math.prod(x[k] ** (t[k] - (k == a)) for k in range(3))
                        for t, v in poly.items()
                        if t[a]
                    )
                    exact[n, j, a] = float(norm * total)
    assert ((jac - exact).abs() <= 8e-15).all()


class _Allocated(TorchDispatchMode):
    """Bytes of new non-view outputs."""

    def __init__(self):
        super().__init__()
        self.bytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not func.is_view and not func._schema.is_mutable:
            for t in out if isinstance(out, (tuple, list)) else (out,):
                self.bytes += t.numel() * t.element_size() if isinstance(t, torch.Tensor) else 0
        return out


def test_forward_memory():
    """The forward allocates only the gathered powers, the output and the power table."""
    n = 10_000
    for l_max in (4, 8):
        xyz = _points(n)
        solid_harmonics(l_max, xyz)
        with _Allocated() as allocated:
            solid_harmonics(l_max, xyz)
        monomials = math.comb(l_max + 3, 3)
        rows = 3 * monomials + (l_max + 1) ** 2 + 6 * (l_max + 1)
        assert allocated.bytes <= rows * n * 8


@pytest.mark.parametrize(
    "dtype, bounds", [(F64, (6e-15, 4e-14, 2.5e-13)), (torch.float32, (3e-6, 1.6e-5, 8e-5))]
)
def test_equals_the_recurrence(dtype: torch.dtype, bounds: tuple[float, float, float]):
    """Against solid_harmonics_recurrence at l_max 8: values and two derivatives within bounds
    times |x|^(l - order)."""
    xyz = _points(2000).to(dtype)
    xyz = xyz / xyz.norm(dim=1, keepdim=True) * torch.linspace(0.5, 2, 2000, dtype=dtype)[:, None]
    size = xyz.double().norm(dim=1, keepdim=True) ** _degrees(8)
    new, old = solid_harmonics(8, xyz), solid_harmonics_recurrence(8, xyz)
    assert ((new - old).double().abs() <= bounds[0] * size).all()
    f = [lambda p, h=h: h(8, p) for h in (solid_harmonics, solid_harmonics_recurrence)]
    for order in (1, 2):
        f = [torch.func.jacrev(g) for g in f]
        p = xyz[: 200 : 10 ** (order - 1)]
        a, b = (torch.func.vmap(g)(p).double().flatten(2) for g in f)
        scale = size[: 200 : 10 ** (order - 1)] / p.double().norm(dim=1, keepdim=True) ** order
        assert ((a - b).abs() <= bounds[order] * scale[..., None]).all()


def test_chunks_of_points(monkeypatch):
    """Chunking above memory.BUDGET agrees within 16 ulp of each column's largest value: a matrix
    product of fewer rows may sum in another order (BLAS kernels of x86-64 depend on the row
    count; 4.5 ulp with one-point chunks on arm64)."""
    xyz = _points(1000).requires_grad_()
    probe = torch.randn(1000, 81, dtype=F64, generator=torch.Generator().manual_seed(2))
    results, counts = [], []
    # one chunk, then chunks of 30 (forward) and 100 (backward)
    for budget in (memory.BUDGET["cpu"], 100 * (3 * 64 + 3)):
        monkeypatch.setitem(memory.BUDGET, "cpu", budget)
        with _Count() as count:
            y = solid_harmonics(8, xyz)
            (g,) = torch.autograd.grad((y * probe).sum(), xyz, create_graph=True)
            (h,) = torch.autograd.grad(g.square().sum(), xyz)
        results.append((y, g, h))
        counts.append(count.count)
    for a, b in zip(*results, strict=True):
        assert ((a - b).abs() <= 16 * torch.finfo(F64).eps * a.abs().amax(0)).all()
    assert counts[1] > counts[0]
    with _Count() as small:
        solid_harmonics(8, xyz[:300])
    with _Count() as large:
        solid_harmonics(8, xyz[:1000])
    assert small.count < large.count
