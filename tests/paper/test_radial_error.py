"""Tests of scripts.paper.radial_error."""

import math
from functools import cache

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
from scipy.special import erf

from dualectic.decomposition.angular import sphere_rule, spherical_harmonics
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coupling import coupling
from scripts.paper.radial_error import (
    FINE_RULE,
    INDEX_CHOICES,
    Rule,
    _rotation,
    angular_matrix,
    centre_pairs,
    centres,
    components,
    condition_number,
    frame_coefficients,
    frame_max,
    pair_errors,
    radial_errors,
    radial_matrix,
    radial_space,
    random_frames_max,
)
from scripts.paper.truncation import c_inf, tau2

MU, NU = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
REF = RadialBasis()
PAIR = (1.0, 0.75, 45.0)


@cache
def _components(r: float, r_prime: float, gamma: float):
    return components(*centres(r, r_prime, gamma))


def _entries(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Six entries (mu <= nu) of T_1(p - c), [..., 6]."""
    v = p - c
    r = np.linalg.norm(v, axis=-1)
    d = erf(r) - 2 * r / math.sqrt(math.pi) * (1 + 2 * r * r / 3) * np.exp(-r * r)
    e = v / r[..., None]
    return (d / r**3)[..., None] * (3 * e[..., MU] * e[..., NU] - np.equal(MU, NU))


def test_rules():
    u, w = Rule().radii()
    assert len(u) == 518 and len(FINE_RULE.radii()[0]) == 860
    assert len(sphere_rule(Rule().sphere)[0]) == 48 * 96
    assert len(sphere_rule(FINE_RULE.sphere)[0]) == 72 * 144
    assert w.sum().item() == pytest.approx(6 * 1.25**13, rel=1e-14)
    assert (w * u * u * torch.exp(-u * u)).sum().item() == pytest.approx(
        math.sqrt(math.pi) / 4, 1e-14
    )


@pytest.mark.parametrize("a0", [0.5, 1.0, 2.0])
def test_centre_pairs(a0):
    """S(a0) has 67 distinct pairs."""
    radii = [0, a0 / 2, 3 * a0 / 4, a0]
    gammas = [0, 15, 30, 45, 60, 90, 135, 180]
    full = [(r, rp, g) for r in radii for rp in radii if rp <= r for g in gammas]
    full += [(a0, a0, g) for g in (2.5, 5, 7.5, 10, 20, 25, 35, 40, 50, 75, 105, 120, 150, 165)]
    full.append((a0, a0, 172.5))

    def key(t):
        return tuple(np.round(torch.cat(centres(*t)).numpy(), 12))

    pairs = centre_pairs(a0)
    assert len(pairs) == 67 == len({key(t) for t in pairs})
    assert {key(t) for t in pairs} == {key(t) for t in full}
    assert all(0 <= rp <= r <= a0 for r, rp, _ in pairs)


def test_n_against_direct_quadrature():
    """N against an independent quadrature."""
    a, b = (c.numpy() for c in centres(*PAIR))
    x, w = np.polynomial.legendre.leggauss(12)
    edges = np.concatenate([np.arange(41) / 5, 8 * 1.2 ** np.arange(1, 27)])
    mid, half = (edges[1:] + edges[:-1])[:, None] / 2, (edges[1:] - edges[:-1])[:, None] / 2
    u, wu = (mid + half * x).ravel(), (half * w).ravel()
    z, wz = np.polynomial.legendre.leggauss(40)
    zz, phi = np.meshgrid(z, np.arange(80) * np.pi / 40, indexing="ij")
    s = np.sqrt(1 - zz * zz)
    dirs = np.stack([zz, s * np.cos(phi), s * np.sin(phi)], -1).reshape(-1, 3)
    wd = np.repeat(wz * np.pi / 40, 80)
    n = np.zeros((36, 36))
    for k in range(0, len(u), 40):
        p = u[k : k + 40, None, None] * dirs
        f = (_entries(p, a)[..., :, None] * _entries(p, b)[..., None, :]).reshape(-1, 36)
        n += (f * ((wu * u * u)[k : k + 40, None] * wd).reshape(-1, 1)).T @ f
    got = _components(*PAIR).n.numpy()
    assert np.abs(got - n).max() < 1e-12 * np.abs(n).max()


def test_origin_closed_form():
    """At a = a' = 0: no angular error for l_max >= 4; N for T_33 T_33 in closed form."""
    comp = _components(0.0, 0.0, 0.0)
    n = comp.n.numpy()
    for l in (4, 8):
        assert np.abs(n - angular_matrix(comp, l).numpy()).max() < 1e-12 * np.abs(n).max()

    def t4u2(u):
        d = erf(u) - 2 * u / math.sqrt(math.pi) * (1 + 2 * u * u / 3) * math.exp(-u * u)
        return (d / u**3) ** 4 * u * u if u > 0 else 0.0

    radial = quad(t4u2, 0, 4, epsabs=0)[0] + quad(t4u2, 4, np.inf, epsabs=0)[0]
    poly = np.polynomial.Polynomial([-1, 0, 3]) ** 4
    sphere = 2 * math.pi * (poly.integ()(1) - poly.integ()(-1))
    assert n[2 * 6 + 2, 2 * 6 + 2] == pytest.approx(radial * sphere, rel=1e-11)


def test_radial_space():
    u, w = Rule().radii()
    for basis in (REF, RadialBasis(q=1.2, n_s=16)):
        for l in (0, 3, 8):
            q = radial_space(basis, l, u, w)
            assert torch.allclose(q.T @ q, torch.eye(basis.n_rad, dtype=q.dtype), atol=1e-13)
            for s, p in basis.rungs():
                g = w.sqrt() * u ** (l + 2 * p + 1) * torch.exp(-u * u / (2 * s * s))
                assert torch.linalg.norm(g - q @ (q.T @ g)) < 1e-12 * torch.linalg.norm(g)


def test_frame_coefficients():
    """x . (T_6 (x) T'_6) = (f_i^T T f_j) (f_k^T T' f_l)."""
    rng = np.random.default_rng(3)
    t, tp = (m + m.T for m in rng.standard_normal((2, 3, 3)))
    rot = Rotation.random(4, random_state=3).as_matrix()
    for ij in np.ndindex(3, 3):
        for kl in np.ndindex(3, 3):
            f = [rot[..., :, i] for i in (*ij, *kl)]
            want = np.einsum("ra,ab,rb->r", f[0], t, f[1]) * np.einsum(
                "ra,ab,rb->r", f[2], tp, f[3]
            )
            got = frame_coefficients(rot, ij, kl) @ np.outer(t[MU, NU], tp[MU, NU]).ravel()
            np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
    for v in (np.zeros(3), np.array([0.3, -1.2, 2.0]), np.array([1e-9, 0, 0])):
        np.testing.assert_allclose(_rotation(v), Rotation.from_rotvec(v).as_matrix(), atol=1e-15)


def test_errors_against_direct_fit():
    """rho_rad and rho_ang against a numpy least-squares fit."""
    a, b = centres(*PAIR)
    t = np.array([0.4, -0.9, 1.3])
    ij, kl = (0, 1), (2, 2)
    rot = torch.from_numpy(_rotation(t))
    u, w = Rule().radii()
    x, v = sphere_rule(Rule().sphere)
    p = u[:, None, None] * x
    f = [rot[:, i] for i in (*ij, *kl)]
    prod = torch.einsum("a,ndab,b->nd", f[0], coupling(p - a, 1.0), f[1])
    prod = prod * torch.einsum("a,ndab,b->nd", f[2], coupling(p - b, 1.0), f[3])
    norm2 = (w * u * u) @ (prod * prod) @ v
    flm = (prod * v) @ spherical_harmonics(8, x) * (w.sqrt() * u)[:, None]
    res = 0.0
    for l in range(9):
        g = np.stack(
            [
                (w.sqrt() * u ** (l + 2 * pp + 1) * torch.exp(-u * u / (2 * s * s))).numpy()
                for s, pp in REF.rungs()
            ],
            1,
        )
        g /= np.linalg.norm(g, axis=0)
        h = flm[:, l * l : (l + 1) ** 2].numpy()
        res += np.sum((h - g @ np.linalg.lstsq(g, h, rcond=None)[0]) ** 2)
    comp = _components(*PAIR)
    xc = frame_coefficients(_rotation(t), ij, kl)
    n, gm = comp.n.numpy(), radial_matrix(comp, REF).numpy()
    assert xc @ n @ xc == pytest.approx(norm2.item(), rel=1e-12)
    assert math.sqrt(xc @ gm @ xc / (xc @ n @ xc)) == pytest.approx(
        math.sqrt(res / norm2), rel=1e-10
    )
    ang = n - angular_matrix(comp, 8).numpy()
    want = math.sqrt(1 - (flm * flm).sum().item() / norm2.item())
    assert math.sqrt(xc @ ang @ xc / (xc @ n @ xc)) == pytest.approx(want, rel=1e-10)


def test_rotation_of_both_centres():
    """Rotating both centres leaves the maximum over frames unchanged."""
    t = np.array([0.7, 0.2, -0.5])
    rot = _rotation(t)
    a, b = centres(*PAIR)
    turned = components(*(torch.from_numpy(rot.T) @ c for c in (a, b)))
    comp = _components(*PAIR)
    mats = [
        (c.n.numpy(), radial_matrix(c, REF).numpy(), angular_matrix(c, 8).numpy())
        for c in (comp, turned)
    ]
    for ij, kl in INDEX_CHOICES:
        x, e = frame_coefficients(rot, ij, kl), frame_coefficients(np.eye(3), ij, kl)
        (n, g, le), (n2, g2, le2) = mats
        assert e @ n2 @ e == pytest.approx(x @ n @ x, rel=1e-12)
        assert e @ g2 @ e == pytest.approx(x @ g @ x, rel=1e-10)
        assert e @ (n2 - le2) @ e == pytest.approx(x @ (n - le) @ x, rel=1e-9)
    (n, g, _), (n2, g2, _) = mats
    assert frame_max(g2, n2) == pytest.approx(frame_max(g, n), rel=1e-10)


def test_frame_max_against_random_rotations():
    comp = _components(*PAIR)
    n, g = comp.n.numpy(), radial_matrix(comp, REF).numpy()
    best, sampled = frame_max(g, n), random_frames_max(g, n, 4000)
    assert sampled <= best * (1 + 1e-12) and sampled > best * (1 - 2e-3)
    for ij, kl in INDEX_CHOICES:
        x = frame_coefficients(np.eye(3), ij, kl)
        assert math.sqrt(x @ g @ x / (x @ n @ x)) <= best * (1 + 1e-12)


@pytest.mark.slow
def test_first_row():
    """First row of Table tab:radial and delta_rad / (c_inf tau)."""
    torch.set_num_threads(2)
    scale = c_inf(1.0) * math.sqrt(tau2(1.0))
    for a0, rho, delta in [
        (0.5, 8.4729e-5, 3.16e-6),
        (1.0, 8.8849e-4, 4.03e-5),
        (2.0, 1.9656e-2, 8.91e-4),
    ]:
        e = radial_errors(a0, [REF])
        assert float(f"{e.rho[0]:.4e}") == rho
        assert float(f"{e.delta[0] / scale:.2e}") == delta


def test_angular_error_at_the_maximum():
    """rho_ang at l_max 8, (2, 2, 30 deg): 50.500183 per cent, printed 50."""
    comp = _components(2.0, 2.0, 30.0)
    n = comp.n.numpy()
    ang = frame_max(n - angular_matrix(comp, 8).numpy(), n)
    assert 100 * ang == pytest.approx(50.500183, abs=2e-6)


@pytest.mark.slow
def test_maximum_at_equal_centres():
    """The maximum over S(a0) is rho_rad(a0, a0, 0) (Appendix app:radial_test)."""
    torch.set_num_threads(2)
    a0 = 0.5
    rho = {c: pair_errors(*c, [REF]).rho[0] for c in centre_pairs(a0)}
    for (r, rp, g), value in rho.items():
        later = [v for (s, sp, h), v in rho.items() if (s, sp) == (r, rp) and h > g]
        assert all(v <= value for v in later)
    at_zero = {(r, rp): v for (r, rp, g), v in rho.items() if g == 0}
    for (r, rp), value in at_zero.items():
        bigger = [v for (s, sp), v in at_zero.items() if s == r and sp > rp]
        bigger += [v for (s, sp), v in at_zero.items() if sp == rp and s > r]
        assert all(v > value for v in bigger)
    assert max(rho, key=rho.get) == (a0, a0, 0)


def test_condition_number_is_largest_for_l_0():
    numbers = [condition_number(REF, l) for l in range(9)]
    assert numbers == sorted(numbers, reverse=True)
