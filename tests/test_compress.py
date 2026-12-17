"""Tests of dualectic.decomposition.compress: the metric against quadrature, fits against closed
forms, exact low-rank tensors and an autograd gradient, and the shipped factors against the
uncompressed ring sums."""

import hashlib
import math
import string

import numpy as np
import pytest
import scipy.linalg
import torch

from dualectic.decomposition import coefficients
from dualectic.decomposition import compress as compress_module
from dualectic.decomposition.angular import channel_labels, channels
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.compress import (
    compress,
    fit,
    fit_cp,
    label,
    load,
    metric,
    provenance,
    save,
    stars,
)
from dualectic.longrange.contract import contract, contract_cp
from dualectic.longrange.fields import cluster_base, reciprocal_base
from dualectic.systems import padded
from tests.systems import reference_systems

F64 = torch.float64
REFERENCE = RadialBasis()
RIDGE = 1e-2  # ridge as a fraction of the squared residual


def _cp(factors: list[torch.Tensor]) -> torch.Tensor:
    idx = string.ascii_lowercase[: len(factors)]
    return torch.einsum(",".join(i + "z" for i in idx) + "->" + idx, *factors)


def _root(g: torch.Tensor) -> torch.Tensor:
    """The principal square root by scipy.linalg.sqrtm."""
    return torch.from_numpy(np.real(scipy.linalg.sqrtm(g.numpy())))


def _weighted(x: torch.Tensor, roots: list[torch.Tensor]) -> torch.Tensor:
    """(G_1^(1/2) x .. x G_m^(1/2)) x."""
    for k, root in enumerate(roots):
        x = torch.tensordot(root, x.movedim(k, 0), dims=1).movedim(0, k)
    return x


def _cosine(x: torch.Tensor, factors: list[torch.Tensor]) -> float:
    """Largest cosine between a Jacobian column of the CP form and the autograd gradient of 1/2
    ||cp - x||^2 + lambda/2 sum ||F||^2, lambda = RIDGE ||cp - x||^2 / sum ||F||^2."""
    fs = [f.clone().requires_grad_() for f in factors]
    residual = _cp(fs) - x
    squares = float(residual.detach().square().sum())
    lam = RIDGE * squares / sum(float(f.square().sum()) for f in factors)
    objective = 0.5 * residual.square().sum() + 0.5 * lam * sum(f.square().sum() for f in fs)
    grads = torch.autograd.grad(objective, fs)
    norms = torch.stack([f.norm(dim=0) for f in factors])
    cosines = [
        g.abs() / (norms.prod(0) / norms[k]) / math.sqrt(squares) for k, g in enumerate(grads)
    ]
    return max(float(c.max()) for c in cosines)


def _metric_by_quadrature(l: int, basis: RadialBasis, eta: float) -> torch.Tensor:
    """Eq. eq:metric: v_beta(d) = int_{z < d} phi^(eta)_{beta l 0} by Gauss-Legendre panels in
    cylinder coordinates (rho, z), depths d = 0, 0.25 / eta, .., 10 / eta; azimuth integral is 2
    pi."""
    from dualectic.decomposition.angular import spherical_harmonics

    rho_edges = np.r_[np.arange(0, 6, 0.25), np.arange(6, 72, 1.0)] / eta
    z_edges = np.r_[np.arange(-72, -6, 1.0), np.arange(-6, 10.01, 0.25)] / eta
    r, wr = gauss_legendre(rho_edges, 10)
    z, wz = gauss_legendre(z_edges, 10)
    panel_top = torch.from_numpy(z_edges[1:]).repeat_interleave(10)
    points = torch.stack(torch.broadcast_tensors(r[:, None], 0 * r[:, None], z[None]), dim=-1)
    u = points.norm(dim=-1)
    y = spherical_harmonics(l, points)[..., l * l + l]
    phi = basis.radial(l, u, eta) * y[..., None]
    columns = torch.einsum("r,rzb->zb", 2 * math.pi * r * wr, phi) * wz[:, None]
    depths = 0.25 * torch.arange(41, dtype=F64) / eta
    v = torch.stack([columns[panel_top <= d + 1e-12].sum(0) for d in depths])
    g = torch.eye(basis.n_rad, dtype=F64) + eta**3 * v.T @ v / 41
    if l == 0:
        origin = basis.radial(0, torch.zeros(1, dtype=F64), eta)[0] / math.sqrt(4 * math.pi)
        g = g + torch.outer(origin, origin) / eta**3
    return g


@pytest.mark.parametrize("l, eta", [(0, 0.7), (2, 1.6)])
def test_metric_against_quadrature(l, eta):
    """The closed-form metric against quadrature; G_l does not depend on eta."""
    expected = _metric_by_quadrature(l, REFERENCE, eta)
    g = metric(l, REFERENCE)
    assert (g - expected).abs().max() < 1e-12 * expected.abs().max()


def test_metric_symmetric_positive_definite():
    for l in range(REFERENCE.l_max + 1):
        g = metric(l, REFERENCE)
        assert torch.equal(g, g.T)  # symmetrised in metric
        assert torch.linalg.eigvalsh(g).min() >= 1 - 1e-12
    assert metric(1, REFERENCE, torch.float32).dtype == torch.float32


def _soft_thresholded(s: torch.Tensor, rank: int) -> tuple[torch.Tensor, float]:
    """Singular values (s_i - lambda)_+ of the minimiser of 1/2 ||X - A B^T||^2 + lambda/2
    (||A||^2 + ||B||^2) at the fixed point lambda = RIDGE ||X - A B^T||^2 / (||A||^2 + ||B||^2),
    and the relative error."""
    lam = 0.0
    for _ in range(200):
        kept = (s[:rank] - lam).clamp(min=0)
        squares = float((s[:rank] - kept).square().sum() + s[rank:].square().sum())
        lam = RIDGE * squares / (2 * float(kept.sum()))
    return kept, math.sqrt(squares) / float(s.norm())


@pytest.mark.parametrize(
    "l", [pytest.param(0, marks=pytest.mark.slow), pytest.param(4, marks=pytest.mark.slow), 8]
)
def test_order3_svd_and_the_general_fit(l):
    """Order 3: fit is the weighted truncated SVD; fit_cp on two variables gives the
    soft-thresholded singular values."""
    c = coefficients.load(3, REFERENCE)[l]
    g = metric(l, REFERENCE)
    weighted = _weighted(c, [_root(g)] * 2)
    u, s, vh = torch.linalg.svd(weighted)
    for rank in (4, 8, 12):
        result = fit(c, [g, g], rank, seed=0)
        assert [f.shape for f in result.factors] == [(16, rank)] * 2
        assert result.error == pytest.approx(float(s[rank:].norm() / s.norm()), rel=1e-12)
        general = fit_cp(weighted, rank, seed=0)
        kept, error = _soft_thresholded(s, rank)
        expected = (u[:, :rank] * kept) @ vh[:rank]
        assert general.converged and general.error == pytest.approx(error, rel=1e-9)
        assert (_cp(general.factors) - expected).norm() < 1e-8 * expected.norm()


def test_order3_full_rank_is_exact():
    c = coefficients.load(3, REFERENCE)[2]
    g = metric(2, REFERENCE)
    for rank in (16, 20):
        result = fit(c, [g, g], rank, seed=0)
        assert result.error < 1e-15 and result.factors[0].shape == (16, rank)
        assert (_cp(result.factors) - c).abs().max() < 1e-12 * c.abs().max()


@pytest.mark.parametrize(
    "degrees, rank",
    [
        ((2, 2, 2), 17),
        ((1, 0, 1, 2), 6),
        pytest.param((1, 0, 1, 2), 12, marks=pytest.mark.slow),
        pytest.param((3, 5, 4), 20, marks=pytest.mark.slow),
    ],
)
def test_exact_low_rank_recovered(degrees, rank):
    """Exact CP-rank-R tensors with real metrics are recovered to rounding, rank above n_rad at
    three variables and at shape (16,) * 4."""
    metrics = [metric(l, REFERENCE) for l in degrees]
    g = torch.Generator().manual_seed(7)
    c = _cp([torch.randn(16, rank, generator=g, dtype=F64) for _ in degrees])
    result = fit(c, metrics, rank, seed=5)
    assert [u.shape for u in result.factors] == [(16, rank)] * len(degrees)
    assert result.error < 1e-13  # converged is undefined: the residual is rounding
    assert (_cp(result.factors) - c).norm() < 1e-11 * c.norm()


@pytest.mark.slow
@pytest.mark.parametrize("degrees, rank", [((1, 0, 1), 6), ((0, 4, 4), 12)])
def test_converged_on_real_channels(degrees, rank):
    """On real channels of order 4 the fit converges and the ridge objective gradient has cosine
    at most 1e-8 with every Jacobian column."""
    c = coefficients.load(4, REFERENCE)[[ch.degrees for ch in channels(4, 8)].index(degrees)]
    metrics = [metric(l, REFERENCE) for l in degrees]
    result = fit(c, metrics, rank, seed=17)
    assert result.converged and 0 < result.steps < compress_module._STEPS
    roots = [_root(g) for g in metrics]
    weighted = [root @ u for root, u in zip(roots, result.factors, strict=True)]
    assert _cosine(_weighted(c, roots), weighted) <= 1e-8


def test_dtype_and_device_of_the_input():
    """fit_cp keeps the input dtype."""
    g = torch.Generator().manual_seed(3)
    x = _cp([torch.randn(5, 2, generator=g, dtype=F64) for _ in range(4)]).float()
    result = fit_cp(x, 2, seed=0)
    assert all(f.dtype == torch.float32 and f.device == x.device for f in result.factors)
    assert result.error < 1e-5


@pytest.fixture(scope="module")
def small_set() -> list:
    """compress at order 4, l_max 2, rank 4, seed 3, one start."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(compress_module, "_STARTS", 1)
        return compress(4, RadialBasis(l_max=2), [4] * len(channels(4, 2)), seed=3)


def _degrees(order: int, l_max: int) -> list[tuple[int, ...]]:
    return [ch.degrees for ch in channels(order, l_max)]


def test_fits_reproducible_from_the_seed(small_set, monkeypatch):
    """Bit for bit with the same seed (at another l_max), different with another seed."""
    monkeypatch.setattr(compress_module, "_STARTS", 1)
    basis, ranks = RadialBasis(l_max=1), [4] * len(channels(4, 1))
    a = compress(4, basis, ranks, seed=3)
    b = compress(4, basis, ranks, seed=4)
    same = [_degrees(4, 2).index(d) for d in _degrees(4, 1)]
    assert [f.error for f in a] == [small_set[i].error for i in same]
    for x, y, i in zip(a, b, same, strict=True):
        assert all(torch.equal(u, v) for u, v in zip(x.factors, small_set[i].factors, strict=True))
        assert not any(torch.equal(u, v) for u, v in zip(x.factors, y.factors, strict=True))


def _near(u: torch.Tensor, v: torch.Tensor) -> bool:
    """u within 1e-5 of the largest entry of v."""
    return bool((u - v).abs().max() < 1e-5 * v.abs().max())


def _refit(f, error: float, factors: list[torch.Tensor]) -> None:
    """Fit f reproduces a fit made with another thread count: the error within 1e-9, the factors as
    _near. The number of steps may differ."""
    assert abs(f.error - error) < 1e-9
    assert all(_near(u, v) for u, v in zip(f.factors, factors, strict=True))


def test_fits_independent_of_the_thread_count():
    """One and four threads agree as in _refit. A refit of the shipped channel (7, 3, 8) at rank 16
    reaches a similar error: which local minimum is found depends on the platform (0.0180 on
    macOS, as shipped, 0.0176 on Linux)."""
    i = _degrees(4, 8).index((7, 3, 8))
    ch, c = channels(4, 8)[i], coefficients.load(4, REFERENCE)[i]
    metrics = [metric(l, REFERENCE) for l in ch.degrees]
    threads = torch.get_num_threads()
    try:
        results = []
        for n in (1, 4):
            torch.set_num_threads(n)
            results.append(fit(c, metrics, 16, seed=compress_module._seed(0, 4, ch)))
    finally:
        torch.set_num_threads(threads)
    a, b = results
    _refit(b, a.error, a.factors)
    shipped = provenance(REFERENCE, 16)["weighted_errors"]["4"]["7_3_8"]
    assert a.converged and a.error == pytest.approx(shipped, rel=0.1)


def test_reversed_channels(small_set):
    """(l_1, l_2, l_3) and (l_3, l_2, l_1) get reversed factors with the sign of
    coefficients.reverse and the same error."""
    tensors = [_cp(f.factors) for f in small_set]
    reversed_tensors = coefficients.reverse(4, tensors, 2)
    degrees = _degrees(4, 2)
    pairs = [(i, degrees.index(d[::-1])) for i, d in enumerate(degrees) if d != d[::-1]]
    assert len(pairs) == 6
    for i, j in pairs:
        t, r = tensors[i], reversed_tensors[i]
        assert (t - r).abs().max() < 1e-14 * t.abs().max()
        assert small_set[i].error == small_set[j].error


@pytest.mark.parametrize("l_max, expected", [(4, 13_908), (6, 77_532), (8, 283_464)])
def test_stars(l_max, expected):
    ranks = [24 if ch.degrees == (0, 0, 0) else 12 for ch in channels(4, l_max)]
    assert stars(4, l_max, ranks) == expected


def test_label():
    assert [label(ch) for ch in channels(4, 2)][:2] == ["0_0_0", "0_1_1"]


def test_save_and_load(tmp_path, monkeypatch):
    """Orders 3 and 4 share a file; a smaller l_max gets its channels by label, a larger one
    raises ValueError, a missing rank FileNotFoundError."""
    monkeypatch.setattr(compress_module, "_DATA", tmp_path)
    basis = RadialBasis(q=1.5, n_s=2, p_h=1, l_max=2)
    g = torch.Generator().manual_seed(0)
    factors = {
        n: [
            [torch.randn(3, 1 + i % 5, generator=g, dtype=F64) for _ in range(n - 1)]
            for i in range(len(channel_labels(n, 2)))
        ]
        for n in (3, 4)
    }
    path = save(basis, 7, factors, '{"note": "test"}')
    assert path.name == "factors_q1.5_ns2_ph1_r7.npz"
    assert provenance(basis, 7) == {"note": "test"}
    for n in (3, 4):
        for x, y in zip(load(n, basis, 7), factors[n], strict=True):
            assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
        small, labels = RadialBasis(q=1.5, n_s=2, p_h=1, l_max=1), channel_labels(n, 2)
        for lab, x in zip(channel_labels(n, 1), load(n, small, 7), strict=True):
            y = factors[n][labels.index(lab)]
            assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
        with pytest.raises(ValueError, match="up to l_max = 2, not 3"):
            load(n, RadialBasis(q=1.5, n_s=2, p_h=1, l_max=3), 7)
    assert load(4, basis, 7, torch.float32)[0][0].dtype == torch.float32
    with pytest.raises(FileNotFoundError, match="rank 16 is not shipped"):
        load(3, basis)


def test_shipped_factors():
    """Shipped set of rank 16: order 4 at rank 16 (32 in (0, 0, 0)), order 3 at rank 16;
    provenance hash of the coefficient table; stored weighted errors recomputed to 1e-12; order-4
    channels stationary (cosine <= 1e-6) except (0, 0, 0) (error below 1e-6); smaller l_max gets
    the same factors."""
    rank = 16
    info = provenance(REFERENCE, rank)
    assert info["basis"] == {"q": 1.25, "n_s": 13, "p_h": 3, "l_max": 8}
    table = compress_module._DATA / info["coefficients_file"]
    assert hashlib.sha256(table.read_bytes()).hexdigest() == info["coefficients_sha256"]
    assert info["seed"] == 0 and info["rank"] == rank and len(info["git_head"]) == 40
    assert all(info["converged"]["3"].values())
    roots = [_root(metric(l, REFERENCE)) for l in range(9)]
    for order in (3, 4):
        chans, cs = channels(order, 8), coefficients.load(order, REFERENCE)
        factors = load(order, REFERENCE, rank)
        for ch, c, us in zip(chans, cs, factors, strict=True):
            r = 16 if order == 3 else (2 * rank if ch.degrees == (0, 0, 0) else rank)
            assert [u.shape for u in us] == [(16, r)] * (order - 1)
            g = [roots[l] for l in ch.degrees]
            x = _weighted(c, g)
            error = float((_weighted(_cp(us), g) - x).norm() / x.norm())
            stored = info["weighted_errors"][str(order)][label(ch)]
            assert error == pytest.approx(stored, abs=1e-12)
            if order == 4 and ch.degrees == (0, 0, 0):
                assert error < 1e-6
            elif order == 4:
                cosine = _cosine(x, [root @ u for root, u in zip(g, us, strict=True)])
                assert cosine <= 1e-6, ch
    shipped, index = load(4, REFERENCE, rank), _degrees(4, 8)
    for ch, us in zip(channels(4, 4), load(4, RadialBasis(l_max=4), rank), strict=True):
        same = shipped[index.index(ch.degrees)]
        assert all(torch.equal(u, v) for u, v in zip(us, same, strict=True))


def test_default_rank_is_16():
    assert all(
        torch.equal(u, v)
        for us, vs in zip(load(4, REFERENCE), load(4, REFERENCE, 16), strict=True)
        for u, v in zip(us, vs, strict=True)
    )
    assert provenance(REFERENCE) == provenance(REFERENCE, 16)


@pytest.fixture(scope="module")
def ring_sums() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Atomic bases of reference_systems(7) (unit weights, eta = 1, l_max 8, slabs padded by 5
    s_max) and the uncompressed order-4 ring sums."""
    chans, cs = channels(4, 8), coefficients.load(4, REFERENCE)
    s_max = 0.5 * REFERENCE.q ** (REFERENCE.n_s - 1)
    out = {}
    for name, (positions, cell, periodic) in reference_systems(7).items():
        weights_ = torch.ones(positions.shape[0], dtype=F64)
        if cell is None:
            base = cluster_base(positions, weights_, REFERENCE)
        else:
            cell = padded(positions, cell, periodic, 5 * s_max)
            base = reciprocal_base(positions, weights_, cell, REFERENCE)
        out[name] = base, contract(base, chans, cs).sum()
    return out


def _changes(rank: int, ring_sums: dict) -> dict[str, float]:
    """Change of the order-4 ring sum from compressing at the given rank, per cent."""
    chans, factors = channels(4, 8), load(4, REFERENCE, rank)
    return {
        name: float(100 * (contract_cp(base, chans, factors).sum() - full) / full.abs())
        for name, (base, full) in ring_sums.items()
    }


@pytest.mark.slow
def test_regression_energy_change_from_compressing(ring_sums):
    """At the default rank the order-4 ring sum changes by less than 0.05 per cent on all eleven
    systems."""
    change = _changes(16, ring_sums)
    assert max(abs(v) for v in change.values()) < 0.05, change
