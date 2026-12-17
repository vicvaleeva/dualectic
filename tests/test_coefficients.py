"""Tests of dualectic.decomposition.coefficients against quadratures and exact cluster rings."""

import itertools
import math

import numpy as np
import pytest
import torch

from dualectic.decomposition import coefficients
from dualectic.decomposition.angular import (
    channels,
    solid_harmonics,
    sphere_rule,
    spherical_harmonics,
)
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coefficients import (
    Quadrature,
    chain,
    compute,
    load,
    project,
    provenance,
    reverse,
    save,
)
from dualectic.decomposition.coupling import coupling
from dualectic.decomposition.patterns import weights
from dualectic.reference import dipole_matrix

F64 = torch.float64
SMALL = RadialBasis(n_s=4, p_h=3, l_max=2)  # free-space integrals to r = 10
REFERENCE = RadialBasis()


def _rel(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """Largest difference relative to the largest entry of b."""
    big = max(y.abs().max().item() for y in b)
    return max((x - y).abs().max().item() for x, y in zip(a, b, strict=True)) / big


def _frame(u: torch.Tensor) -> torch.Tensor:
    """Orthonormal frame rows with e3 = u / |u|."""
    e3 = u / u.norm()
    a = torch.tensor([1.0, 0.0, 0.0] if abs(e3[0]) < 0.9 else [0.0, 1.0, 0.0], dtype=F64)
    e1 = a - (a @ e3) * e3
    e1 = e1 / e1.norm()
    return torch.stack([e1, torch.linalg.cross(e3, e1), e3])


def _sphere(n_theta: int, n_phi: int, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre in cos(theta) about frame[2] times uniform azimuths."""
    x, wx = gauss_legendre([-1.0, 1.0], n_theta)
    phi = torch.arange(n_phi, dtype=F64) * 2 * math.pi / n_phi
    s = (1 - x * x).sqrt()[:, None]
    local = torch.stack([s * phi.cos(), s * phi.sin(), x[:, None].expand(-1, n_phi)], -1)
    w = (wx[:, None] * torch.full((n_phi,), 2 * math.pi / n_phi, dtype=F64)).reshape(-1)
    return local.reshape(-1, 3) @ frame, w


def _brute_chain(basis: RadialBasis, parts: tuple[str, str], u: torch.Tensor) -> torch.Tensor:
    """int phi_{beta l mu}(p) T^a(p) T^b(p - u) dp: [n_rad, (l_max + 1)^2, 3, 3]."""
    r, wr = gauss_legendre(np.arange(0, 10.01, 0.25), 8)
    dirs, wd = _sphere(64, 12, _frame(u))
    y = spherical_harmonics(basis.l_max, dirs)
    rad = torch.cat(
        [basis.radial(l, r)[..., None].expand(-1, -1, 2 * l + 1) for l in range(basis.l_max + 1)],
        dim=-1,
    )
    out = 0
    for i in range(len(r)):
        p = r[i] * dirs
        m = coupling(p, 1.0, parts[0]) @ coupling(p - u, 1.0, parts[1])
        out = out + torch.einsum("d,bn,dn,dik->bnik", wr[i] * r[i] ** 2 * wd, rad[i], y, m)
    return out


@pytest.mark.parametrize(
    ("u", "parts"),
    [
        ((0.0, 0.0, 1.3), ("full", "full")),
        ((0.7, -1.1, 2.0), ("near", "far")),
        ((0.7, -1.1, 2.0), ("far", "near")),
    ],
)
def test_chain_against_quadrature(u: tuple[float, ...], parts: tuple[str, str]):
    """Eq. eq:first_chain against quadrature of Eq. eq:chain; 1e-10."""
    basis = RadialBasis(n_s=4, p_h=3, l_max=3)
    point = torch.tensor(u, dtype=F64)
    brute = _brute_chain(basis, parts, point)
    for l in range(basis.l_max + 1):
        z = chain(basis, l, parts, point)
        assert z.shape == (basis.n_rad, 2 * l + 1, 3, 3)
        expected = brute[:, l * l : (l + 1) ** 2]
        assert (z - expected).abs().max() < 1e-10 * brute.abs().max()


@pytest.mark.slow
def test_order3_against_quadrature():
    """c^l = sqrt(4 pi) int u^2 R_{beta_2 l}(u) int phi_{beta_1 l 0}(p) sum_xi lambda_xi
    Tr[T^xi0(p) T^xi1(p - u z) T^xi2(u z)] dp du, l <= 8; 1e-9."""
    basis = RadialBasis(n_s=4, p_h=3, l_max=8)
    r, wr = gauss_legendre(np.arange(0, 10.01, 0.25), 8)
    dirs, wd = _sphere(64, 2, torch.eye(3, dtype=F64))
    points = (r[:, None, None] * dirs).reshape(-1, 3)
    wp = ((wr * r * r)[:, None] * wd).reshape(-1)
    y = spherical_harmonics(basis.l_max, dirs)
    phi = [
        (basis.radial(l, r)[:, None, :] * y[None, :, l * l + l, None]).reshape(-1, basis.n_rad)
        for l in range(basis.l_max + 1)
    ]
    first = {p: coupling(points, 1.0, p) for p in ("near", "far")}
    u, wu = gauss_legendre([0.0, 8.0], 48)
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    inner = []
    for v in u:
        second = {p: coupling(points - v * ez, 1.0, p) for p in ("near", "far")}
        third = {p: coupling(v * ez, 1.0, p) for p in ("near", "far")}
        f = 0
        for xi, lam in weights(3).items():
            a, b, c = ("near" if x else "far" for x in xi)
            f = f + float(lam) * torch.einsum("pij,pjk,ki->p", first[a], second[b], third[c])
        inner.append(torch.stack([(f * wp) @ ph for ph in phi]))
    inner = torch.stack(inner)
    expected = [
        math.sqrt(4 * math.pi)
        * torch.einsum("u,ub,uz->bz", wu * u * u, inner[:, l], basis.radial(l, u))
        for l in range(basis.l_max + 1)
    ]
    got = compute(3, basis)
    assert _rel(got, expected) < 1e-10
    assert all(_rel([c], [e]) < 1e-9 for c, e in zip(got, expected, strict=True))


@pytest.mark.parametrize("pattern", [None, (True, False, False, True)])
def test_invariant_channels(pattern: tuple[bool, ...] | None):
    """c_nu of Eq. eq:coefficients_one_variable equals sum_sigma c^sigma C^sigma (Eq.
    eq:channels) and vanishes outside the channels."""
    basis = SMALL
    parts = ("full",) * 4 if pattern is None else tuple("near" if x else "far" for x in pattern)
    r, wr = gauss_legendre([0.0, 8.0], 48)
    dirs, wd = sphere_rule(14)
    points = (r[:, None, None] * dirs).reshape(-1, 3)
    wp = ((wr * r * r)[:, None] * wd).reshape(-1)
    y = spherical_harmonics(basis.l_max, points)
    radii = points.norm(dim=-1)
    degrees = range(basis.l_max + 1)
    phi = [basis.radial(l, radii)[:, :, None] * y[:, None, l * l : (l + 1) ** 2] for l in degrees]
    # at n = 4 the chain of nu_1 over couplings 0, 1 is that of nu_3 over 3, 2
    fwd = [chain(basis, l, parts[:2], points) for l in degrees]
    last = coupling(points, 1.0, parts[2])[:, None, None]
    for order in (3, 4):
        xi = None if pattern is None else pattern[:order]
        coefficients = project(order, basis, None if xi is None else {xi: 1.0})
        chans = channels(order, basis.l_max)
        by_degrees = {
            ch.degrees: (c, ch.dense()) for ch, c in zip(chans, coefficients, strict=True)
        }
        big = max(c.abs().max() for c in coefficients)
        for ls in itertools.product(degrees, repeat=order - 1):
            tr = torch.einsum("pxaik,pycik->pxayc", fwd[ls[0]], last if order == 3 else fwd[ls[2]])
            full = torch.einsum("p,pzb,pxayc->xazbyc", wp, phi[ls[1]], tr)
            expected = torch.zeros_like(full)
            if ls in by_degrees:
                c, cc = by_degrees[ls]
                if order == 3:
                    expected = (c[:, None, :, None] * cc[None, :, None, :])[..., None, None]
                else:
                    expected = c[:, None, :, None, :, None] * cc[None, :, None, :, None, :]
            assert (full - expected).abs().max() < 1e-10 * big, (order, ls)


def test_patterns_sum_to_ring_kernel():
    """Eq. eq:pattern_kernel: psi_n is the sum over patterns."""
    for order in (3, 4):
        every = {xi: 1.0 for xi in itertools.product((True, False), repeat=order)}
        assert _rel(project(order, SMALL, every), compute(order, SMALL, assigned=False)) < 1e-13


def test_reversal():
    """The reversed ring is the same kernel."""
    for order in (3, 4):
        c = compute(order, SMALL, assigned=False)
        assert _rel(reverse(order, c, SMALL.l_max), c) < 1e-13
        shipped = load(order, REFERENCE)
        assert _rel(reverse(order, shipped, REFERENCE.l_max), shipped) < 1e-13


def test_table_matches_compute():
    """The shipped table equals compute(), independent of l_max, within 1e-12 of the largest
    entry: quadrature sums with cancellation, whose last bits follow the platform's libm and BLAS
    (4e-15 on arm64, 1.0e-13 on x86-64)."""
    basis = RadialBasis(l_max=2)
    for order in (3, 4):
        shipped = load(order, basis)
        assert [c.shape for c in shipped] == [(16,) * (order - 1)] * len(channels(order, 2))
        assert _rel(shipped, compute(order, basis)) < 1e-12
    assert load(4, basis, torch.float32)[0].dtype == torch.float32
    with pytest.raises(FileNotFoundError):
        load(3, RadialBasis(q=1.5))


def test_save_and_provenance(tmp_path, monkeypatch):
    """save round-trips through load and provenance."""
    info = provenance(REFERENCE)
    assert info["basis"] == {"q": 1.25, "n_s": 13, "p_h": 3, "l_max": 8}
    assert info["quadrature"]["nodes"] == 12 and len(info["git_head"]) == 40
    assert {"numpy", "scipy", "mpmath", "torch", "date", "git_status_sources"} <= set(info)
    assert set(info["sources_sha256"]) == {
        f"{m}.py" for m in ("coefficients", "angular", "basis", "coupling", "patterns")
    }
    assert max(info["self_check_reversal"].values()) < 1e-13
    monkeypatch.setattr(coefficients, "_DATA", tmp_path)
    basis = RadialBasis(q=1.5, n_s=2, p_h=1, l_max=1)
    g = torch.Generator().manual_seed(0)
    tables = {
        n: [torch.rand((3,) * (n - 1), generator=g, dtype=F64) for _ in channels(n, 1)]
        for n in (3, 4, 5)
    }
    save(basis, tables, '{"note": "test"}')
    assert provenance(basis) == {"note": "test"}
    for n in (3, 4, 5):
        assert all(torch.equal(x, y) for x, y in zip(load(n, basis), tables[n], strict=True))


def _cluster(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms at density 1, minimum distance 0.8, with weights."""
    g = torch.Generator().manual_seed(seed)
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) * n ** (1 / 3)
        if all((p - q).norm() >= 0.8 for q in points):
            points.append(p)
    return torch.stack(points), 0.5 + torch.rand(n, generator=g, dtype=F64)


def _atomic_base(
    basis: RadialBasis, pos: torch.Tensor, w: torch.Tensor, eta: float
) -> torch.Tensor:
    """A[j, beta, l^2 + l + mu] = sum_i w_i phi^(eta)_{beta l mu}(r_i - r_j)."""
    d = pos[None, :, :] - pos[:, None, :]
    r = d.norm(dim=-1)
    y = solid_harmonics(basis.l_max, d / torch.where(r > 0, r, 1.0)[..., None])
    return torch.cat(
        [
            torch.einsum("i,jib,jim->jbm", w, basis.radial(l, r, eta), y[..., l * l : (l + 1) ** 2])
            for l in range(basis.l_max + 1)
        ],
        dim=-1,
    )


def _energy(
    order: int, coefficients: list[torch.Tensor], a: torch.Tensor, w: torch.Tensor, l_max: int
) -> torch.Tensor:
    """E_n = sum_j w_j sum_sigma sum c^sigma_beta C^sigma_mu prod_m A_{beta_m l_m mu_m}(r_j) (Eq.
    eq:energy_coefficients)."""
    e = 0
    for ch, c in zip(channels(order, l_max), coefficients, strict=True):
        b = [a[:, :, l * l : (l + 1) ** 2] for l in ch.degrees]
        if order == 3:
            m = torch.einsum("jam,jbn,mn->ab", b[0] * w[:, None, None], b[1], ch.dense())
        else:
            x = torch.einsum("mno,jco->jcmn", ch.dense(), b[2])
            x = torch.einsum("jcmn,jbn->jcbm", x, b[1])
            m = torch.einsum("jcbm,jam->abc", x, b[0] * w[:, None, None])
        e = e + (c * m).sum()
    return e


def _exact(order: int, pos: torch.Tensor, w: torch.Tensor, eta: float) -> torch.Tensor:
    """Tr[(W T)^n] (Lemma lem:cycles_from_stars)."""
    s = w.sqrt().repeat_interleave(3)
    return torch.linalg.matrix_power(
        s[:, None] * dipole_matrix(pos, eta) * s[None, :], order
    ).trace()


def _error(order: int, l_max: int, pos: torch.Tensor, w: torch.Tensor) -> float:
    """Relative error of decomposed E_n."""
    basis = RadialBasis(l_max=l_max)
    e = _energy(order, load(order, basis), _atomic_base(basis, pos, w, 1.0), w, l_max)
    return (e / _exact(order, pos, w, 1.0) - 1).item()


@pytest.mark.parametrize("order", [3, 4])
def test_cluster_energy(order: int):
    """Error decreases with l_max, below 5e-4 at l_max 8."""
    pos, w = _cluster(20, seed=1)
    errors = [abs(_error(order, l_max, pos, w)) for l_max in (2, 4, 8)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 5e-4


@pytest.mark.slow
def test_quadrature_converged():
    """A finer rule changes the table by less than 1e-12; compute() as in
    test_table_matches_compute."""
    finer = Quadrature(nodes=16, r_max=80.0, k_max=18.0)
    for order in (3, 4):
        shipped = load(order, REFERENCE)
        assert _rel(project(order, REFERENCE, weights(order), finer), shipped) < 1e-12
        assert _rel(compute(order, REFERENCE), shipped) < 1e-12
