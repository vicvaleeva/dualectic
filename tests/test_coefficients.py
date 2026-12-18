"""Tests of dualectic.decomposition.coefficients against quadratures and exact cluster rings."""

import itertools
import math

import numpy as np
import pytest
import torch

from dualectic.decomposition import coefficients
from dualectic.decomposition.angular import (
    channel_labels,
    channels,
    half,
    paths,
    solid_harmonics,
    sphere_rule,
    spherical_harmonics,
)
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coefficients import (
    Chains,
    Quadrature,
    chain,
    compute,
    join,
    load,
    project,
    provenance,
    reverse,
    ring,
    save,
)
from dualectic.decomposition.coupling import coupling
from dualectic.decomposition.patterns import weights
from dualectic.longrange.contract import contract
from dualectic.longrange.fields import cluster_base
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
    assert info["quadrature"]["nodes"] == 12
    assert {"numpy", "scipy", "mpmath", "torch", "date"} <= set(info)
    assert not any("git" in key or "sha256" in key for key in info)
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


TINY = RadialBasis(n_s=2, p_h=1, l_max=1)  # free-space integrals to r = 7
ODD = (True, False, True, False, False)  # the pattern <><>>


def _phi(basis: RadialBasis, points: torch.Tensor) -> torch.Tensor:
    """phi_{beta l mu}(points) for all l <= l_max, [..., n_rad, (l_max + 1)^2]."""
    r, y = points.norm(dim=-1), spherical_harmonics(basis.l_max, points)
    return torch.cat(
        [
            basis.radial(l, r)[..., None] * y[..., None, l * l : (l + 1) ** 2]
            for l in range(basis.l_max + 1)
        ],
        dim=-1,
    )


def _chains(basis: RadialBasis, parts: tuple[str, str], points: torch.Tensor) -> torch.Tensor:
    """Z_{beta l mu}(points) for all l <= l_max, [n, n_rad, (l_max + 1)^2, 3, 3]."""
    return torch.cat([chain(basis, l, parts, points) for l in range(basis.l_max + 1)], dim=2)


def _wigner(rot: torch.Tensor) -> torch.Tensor:
    """D with Y_l(R x) = D Y_l(x) for l <= 1, block diagonal, [4, 4]."""
    x, w = sphere_rule(4)
    return torch.einsum(
        "n,na,nb->ab", w, spherical_harmonics(1, x @ rot.T), spherical_harmonics(1, x)
    )


def _by_degrees(order: int, l_max: int) -> dict[tuple[int, ...], list]:
    """The channels of each tuple of degrees, in the order of angular.channels."""
    out: dict[tuple[int, ...], list] = {}
    for ch in channels(order, l_max):
        out.setdefault(ch.degrees, []).append(ch)
    return out


def _brute_order5(parts: tuple[str, ...]) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Order-5 coefficients for TINY: c = int phi_nu3(v) Tr[Z_{nu1 nu2}(v) Z_nu4(v)^T] dv (Eq.
    eq:coefficients_one_variable, m = 3). Returns the channel components and the full tensor
    [n_rad, 4] * 4."""
    r, wr = gauss_legendre(np.arange(0, 7.01, 0.25), 4)
    dirs, wd = _sphere(24, 10, torch.eye(3, dtype=F64))
    p = (r[:, None, None] * dirs).reshape(-1, 3)
    wp = ((wr * r * r)[:, None] * wd).reshape(-1)
    zw = torch.einsum("n,nbmij,ncq->nbmcqij", wp, _chains(TINY, parts[:2], p), _phi(TINY, p))
    u, wu = gauss_legendre([0.0, 7.0], 40)
    axis = u[:, None] * torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    second = torch.stack(
        [torch.einsum("nbmcqij,njk->bmcqik", zw, coupling(p - v, 1.0, parts[2])) for v in axis]
    )
    last = _chains(TINY, (parts[4], parts[3]), axis)
    wu = wu * u * u
    on_axis = []
    for ch in channels(5, 1):
        s = [slice(l * l, (l + 1) ** 2) for l in ch.degrees]
        on_axis.append(
            4
            * math.pi
            * torch.einsum(
                "u,ubmcqik,udsik,uer,mqrs->bced",
                wu,
                second[:, :, s[0], :, s[1]],
                last[:, :, s[3]],
                _phi(TINY, axis)[:, :, s[2]],
                ch.dense(),
            )
        )
    full = 0
    points, weights_d = sphere_rule(14)
    for d, w in zip(points, weights_d, strict=True):
        rot = _frame(d).T
        dm = _wigner(rot)
        z2 = torch.einsum("pm,qn,ij,ubmcnjk,lk->ubpcqil", dm, dm, rot, second, rot)
        z4 = torch.einsum("pm,ij,ubmjk,lk->ubpil", dm, rot, last, rot)
        full = full + torch.einsum(
            "u,ubmcqik,udsik,uer->bmcqerds", w * wu, z2, z4, _phi(TINY, u[:, None] * d)
        )
    return on_axis, full


def test_order5_against_quadrature():
    """Every channel at l_max 1 and the full tensor c_nu = sum_sigma c^sigma C^sigma by an
    independent route, pattern ODD."""
    on_axis, full = _brute_order5(tuple("near" if x else "far" for x in ODD))
    got = project(5, TINY, {ODD: 1.0})
    assert _rel(got, on_axis) < 1e-12
    expected = torch.zeros_like(full)
    for ch, c in zip(channels(5, 1), got, strict=True):
        s = [slice(l * l, (l + 1) ** 2) for l in ch.degrees]
        expected[:, s[0], :, s[1], :, s[2], :, s[3]] += torch.einsum(
            "abcd,mnrs->ambncrds", c, ch.dense()
        )
    assert (expected - full).abs().max() < 1e-12 * full.abs().max()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("degrees", "pattern"),
    [((3, 3, 3, 3), None), ((1, 2, 3, 2), (True, False, False, True, False))],
)
def test_order5_higher_degrees(degrees: tuple[int, ...], pattern: tuple[bool, ...] | None):
    """One tuple of degrees <= 3; 1e-10."""
    basis = RadialBasis(n_s=2, p_h=1, l_max=3)
    parts = ("full",) * 5 if pattern is None else tuple("near" if x else "far" for x in pattern)
    l1, l2, l3, l4 = degrees
    r, wr = gauss_legendre(np.arange(0, 7.01, 0.25), 4)
    dirs, wd = _sphere(32, 16, torch.eye(3, dtype=F64))
    p = (r[:, None, None] * dirs).reshape(-1, 3)
    wp = ((wr * r * r)[:, None] * wd).reshape(-1)
    phi2 = _phi(basis, p)[..., l2 * l2 : (l2 + 1) ** 2]
    zw = torch.einsum("n,nbmij,ncq->nbmcqij", wp, chain(basis, l1, parts[:2], p), phi2)
    u, wu = gauss_legendre([0.0, 7.0], 40)
    axis = u[:, None] * torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    second = torch.stack(
        [torch.einsum("nbmcqij,njk->bmcqik", zw, coupling(p - v, 1.0, parts[2])) for v in axis]
    )
    last = chain(basis, l4, (parts[4], parts[3]), axis)
    phi3 = _phi(basis, axis)[..., l3 * l3 : (l3 + 1) ** 2]
    tables = Chains(basis)
    got = ring(tables, degrees, None if pattern is None else {pattern: 1.0})
    for ch, c in zip(_by_degrees(5, basis.l_max)[degrees], got, strict=True):
        expected = torch.einsum(
            "u,ubmcqik,udsik,uer,mqrs->bced",
            4 * math.pi * wu * u * u,
            second,
            last,
            phi3,
            ch.dense(),
        )
        assert (c - expected).abs().max() < 1e-10 * expected.abs().max()


@pytest.mark.slow
def test_order5_against_grid():
    """Channels of (1, 1, 1, 1) by trapezoid sums with FFT convolutions: c = h^6 sum_u sum_v
    Tr[F(u) T^xi2(u - v) G(v)^T]."""
    basis = RadialBasis(n_s=1, p_h=1, l_max=1)
    parts = ("far", "near", "near", "far", "near")
    h, n, size = 0.25, 48, 100
    x = h * (torch.arange(n, dtype=F64) - (n - 1) / 2)  # avoids the origin
    grid = torch.cartesian_prod(x, x, x)
    d = torch.arange(size, dtype=F64)
    d = h * torch.where(d < n, d, d - size)  # wrapped grid differences
    differences = torch.cartesian_prod(d, d, d)
    t_hat = {
        part: torch.fft.rfftn(
            coupling(differences, 1.0, part).reshape(size, size, size, 3, 3), dim=(0, 1, 2)
        )
        for part in set(parts[1:4])
    }

    def conv(f: torch.Tensor, part: str) -> torch.Tensor:
        """h^3 sum_p f(p) T^part(u - p) at the grid points."""
        out = []
        for g in f.reshape(-1, n, n, n, 3, 3):
            g_hat = torch.fft.rfftn(g, s=(size,) * 3, dim=(0, 1, 2))
            z = torch.fft.irfftn(g_hat @ t_hat[part], s=(size,) * 3, dim=(0, 1, 2))
            out.append(z[:n, :n, :n])
        return h**3 * torch.stack(out).reshape(f.shape)

    phi = _phi(basis, grid)[..., 1:].reshape(-1, 6).T  # [(beta, mu), n^3] of degree 1
    z1 = conv(phi[..., None, None] * coupling(grid, 1.0, parts[0]), parts[1])
    z4 = conv(phi[..., None, None] * coupling(grid, 1.0, parts[4]), parts[3])
    f = (phi[None, :, :, None, None] * z1[:, None]).reshape(36, -1)
    c = torch.stack(
        [h**3 * f @ conv(phi[b][:, None, None] * z4, parts[2]).reshape(6, -1).T for b in range(6)],
        dim=1,
    ).reshape(2, 3, 2, 3, 2, 3, 2, 3)  # (beta_1, mu_1, ..., beta_4, mu_4)
    tables = Chains(basis)
    got = ring(tables, (1, 1, 1, 1), {tuple(p == "near" for p in parts): 1.0})
    expected = 0
    for ch, x in zip(_by_degrees(5, 1)[1, 1, 1, 1], got, strict=True):
        expected = expected + torch.einsum("abcd,mnrs->ambncrds", x, ch.dense())
    assert (c - expected).abs().max() < 1e-11 * c.abs().max()


def test_order5_patterns_and_reversal():
    """Patterns sum to psi_5; reversal; float32 tables."""
    tables = Chains(SMALL)
    every = {xi: 1.0 for xi in itertools.product((True, False), repeat=5)}
    degrees = sorted(_by_degrees(5, SMALL.l_max))
    whole = [c for d in degrees for c in ring(tables, d)]
    assert _rel([c for d in degrees for c in ring(tables, d, every)], whole) < 1e-13
    assert _rel(reverse(5, whole, SMALL.l_max), whole) < 1e-13
    assigned = [c for d in degrees for c in ring(tables, d, weights(5))]
    assert _rel(reverse(5, assigned, SMALL.l_max), assigned) < 1e-13
    single = Chains(SMALL, dtype=torch.float32)
    low = [c for d in degrees for c in ring(single, d, weights(5))]
    assert low[0].dtype == torch.float32 and _rel(low, assigned) < 2e-5


def _energy5(
    c: list[torch.Tensor], basis: RadialBasis, pos: torch.Tensor, w: torch.Tensor, eta: float = 1.0
) -> torch.Tensor:
    """Decomposed E_5, c^(eta) = eta^9 c."""
    base = cluster_base(pos, w, basis, eta)
    return eta**9 * (w * contract(base, channels(5, basis.l_max), c)).sum()


def test_order5_rotation_and_eta():
    """Rotation invariance and c^(eta) = eta^9 c^(1)."""
    pos, w = _cluster(12, seed=2)
    o = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(3), dtype=F64))[0]
    basis = RadialBasis(l_max=1)
    c = compute(5, basis)
    e = _energy5(c, basis, pos, w)
    assert abs(_energy5(c, basis, pos @ o.T, w) / e - 1) < 1e-12
    eta = 0.8
    at_eta = _energy5(c, basis, pos, w, eta) / _exact(5, pos, w, eta)
    scaled = _energy5(c, basis, eta * pos, w) / _exact(5, eta * pos, w, 1.0)
    assert abs(at_eta - scaled) < 1e-12


def _pattern_exact(pos: torch.Tensor, w: torch.Tensor, pattern: tuple[bool, ...]) -> torch.Tensor:
    """Exact E_5[psi_5^xi] = Tr[prod_m W^(1/2) T^xi_m W^(1/2)]."""
    s, n = w.sqrt().repeat_interleave(3), len(w)
    m = torch.eye(3 * n, dtype=F64)
    for x in pattern:
        t = coupling(pos[:, None] - pos[None], 1.0, "near" if x else "far")
        m = m @ (s[:, None] * t.transpose(1, 2).reshape(3 * n, 3 * n) * s[None, :])
    return m.trace()


@pytest.mark.slow
def test_order5_cluster_energy():
    """E_5 against Tr[(W T)^5]: kept weights exact (1e-12), assigned kernel decreasing to below
    3e-3, ring kernel within 2e-2, patterns within 10 %."""
    pos, w = _cluster(20, seed=1)
    exact = _exact(5, pos, w, 1.0)
    every = list(itertools.product((True, False), repeat=5))
    single = {xi: _pattern_exact(pos, w, xi) for xi in every}
    assigned = sum(float(lam) * single[xi] for xi, lam in weights(5).items())
    assert abs(assigned / exact - 1) < 1e-12
    basis = RadialBasis(l_max=4)
    tables = Chains(basis)
    base = cluster_base(pos, w, basis)
    kinds = {"assigned": weights(5), "ring": None} | {xi: {xi: 1.0} for xi in every}
    e = dict.fromkeys(itertools.product(kinds, (2, 3, 4)), 0.0)
    for d, chans in _by_degrees(5, 4).items():
        for kind, lam in kinds.items():
            if kind in single and max(d) > 3:
                continue
            site = (w * contract(base, chans, ring(tables, d, lam))).sum()
            for l_max in range(max(*d, 2), 5):
                e[kind, l_max] = e[kind, l_max] + site
    errors = [abs(e["assigned", l_max] / exact - 1) for l_max in (2, 3, 4)]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 3e-3
    assert max(abs(e["ring", l_max] / exact - 1) for l_max in (2, 3, 4)) < 2e-2
    assert max(abs(e[xi, 3] / single[xi] - 1) for xi in every) < 0.1


@pytest.mark.slow
def test_order5_quadrature_converged():
    """A finer rule changes the order-5 coefficients by less than 1e-12."""
    basis = RadialBasis(l_max=4)
    degrees = [(0, 0, 0, 0), (1, 1, 1, 1), (2, 3, 1, 4), (4, 0, 4, 0), (4, 4, 4, 4)]
    finer = Chains(basis, Quadrature(nodes=16, r_max=80.0, k_max=18.0))
    tables = Chains(basis)
    got = [c for d in degrees for c in ring(tables, d, weights(5))]
    assert _rel(got, [c for d in degrees for c in ring(finer, d, weights(5))]) < 1e-12


# any order: chains from the pivot joined in the middle (Chains, join, ring)


def _whole(
    chains: Chains, degrees: tuple[int, ...], a: int, lam: dict | None
) -> torch.Tensor | float:
    """sum_sigma c^sigma C^sigma of one tuple of degrees with the chains joined after a
    variables, over every pair of paths that meet: [beta_1.., mu_1..]."""
    n, b, out = len(degrees), len(degrees) - a, 0.0
    for p in paths(degrees[:a]):
        for q in paths(degrees[::-1][:b]):
            if (p[-1] if p else degrees[0]) != (q[-1] if q else degrees[-1]):
                continue
            c = join(chains, (degrees[:a], p), (degrees[::-1][:b], q), lam)
            second = half(degrees[::-1][:b], q).transpose(*range(b - 1, -1, -1), b)
            dense = np.tensordot(half(degrees[:a], p), second, ([-1], [-1]))
            big_l = p[-1] if p else degrees[0]
            out = out + c.reshape(*c.shape, *[1] * n) * math.sqrt(2 * big_l + 1) * dense
    return out


@pytest.mark.parametrize("order", [3, 4])
def test_join_reproduces_orders_3_and_4(order: int):
    """join at every position gives the coefficients of project, 1e-12."""
    chains = Chains(SMALL)
    for lam in (None, weights(order)):
        for ch, c in zip(channels(order, 2), project(order, SMALL, lam), strict=True):
            expected = c.reshape(*c.shape, *[1] * (order - 1)) * ch.dense()
            for a in range(1, order - 1):
                got = _whole(chains, ch.degrees, a, lam)
                assert (got - expected).abs().max() < 1e-12 * c.abs().max()


@pytest.mark.parametrize(
    "degrees", [(0, 0, 0, 0), (1, 0, 0, 1), (1, 1, 1, 1), (0, 0, 0, 0, 0), (1, 1, 0, 1, 1)]
)
def test_join_position(degrees: tuple[int, ...]):
    """Orders 5 and 6: the kernel of one tuple of degrees does not depend on where the chains
    are joined, 1e-12; ring is the join in the middle."""
    order, chains = len(degrees) + 1, Chains(TINY)
    for lam in (None, weights(order)):
        whole = [_whole(chains, degrees, a, lam) for a in range(1, order - 1)]
        middle = whole[order // 2 - 1]
        assert all((x - middle).abs().max() < 1e-12 * middle.abs().max() for x in whole)
        expected = 0.0
        for ch, c in zip(_by_degrees(order, 1)[degrees], ring(chains, degrees, lam), strict=True):
            expected = expected + c.reshape(*c.shape, *[1] * (order - 1)) * ch.dense()
        assert (expected - middle).abs().max() < 1e-12 * middle.abs().max()


def test_order6_patterns_and_reversal():
    """Order 6 at l_max 1: 26 channels in the order of channel_labels; reversal; patterns sum to
    psi_6; float32."""
    basis = RadialBasis(n_s=1, p_h=1, l_max=1)
    whole = project(6, basis)
    assert len(whole) == len(channel_labels(6, 1)) == 26
    assert all(c.shape == (basis.n_rad,) * 5 for c in whole)
    assert _rel(reverse(6, whole, 1), whole) < 1e-12
    chains, single = Chains(basis), Chains(basis, dtype=torch.float32)
    every = {xi: 1.0 for xi in itertools.product((True, False), repeat=6)}
    d = (1, 1, 0, 0, 0)
    assert _rel(ring(chains, d, every), ring(chains, d)) < 1e-12
    assigned, low = ring(chains, d, weights(6)), ring(single, d, weights(6))
    assert low[0].dtype == torch.float32 and _rel(low, assigned) < 2e-5


@pytest.mark.slow
def test_order6_cluster_energy():
    """E_6 of a 12-atom cluster at l_max 1 with the assigned kernel: rotation invariance and the
    regression of its truncation error against Tr[(W T)^6], -8.47 %."""
    pos, w = _cluster(12, seed=2)
    basis = RadialBasis(l_max=1)
    chans, c = channels(6, 1), compute(6, basis)
    o = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(3), dtype=F64))[0]
    e = (w * contract(cluster_base(pos, w, basis), chans, c)).sum()
    turned = (w * contract(cluster_base(pos @ o.T, w, basis), chans, c)).sum()
    assert abs(turned / e - 1) < 1e-11
    assert abs(e / _exact(6, pos, w, 1.0) - 1 + 0.08474486) < 1e-6
