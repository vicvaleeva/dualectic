"""Tests of dualectic.decomposition.compress: the metric against quadrature, fits against closed
forms, exact low-rank tensors and an autograd gradient, and the shipped factors against the
uncompressed ring sums."""

import json
import math
import shutil
import string
import threading

import numpy as np
import pytest
import scipy.linalg
import torch

from dualectic.decomposition import coefficients
from dualectic.decomposition import compress as compress_module
from dualectic.decomposition.angular import channel_labels, channels, intermediates
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coefficients import Chains, ring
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
from dualectic.decomposition.patterns import weights
from dualectic.longrange.contract import contract, contract_cp
from dualectic.longrange.fields import cluster_base, reciprocal_base
from dualectic.systems import padded
from scripts.precompute import make_ring_factors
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
            seed = compress_module._seed(0, 4, ch.degrees, ch.intermediate)
            results.append(fit(c, metrics, 16, seed=seed))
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
    labels = [label(ch) for ch in channels(5, 1)]
    assert "1_1_1_1_L0" in labels and "1_1_1_1_L2" in labels and len(set(labels)) == len(labels)


def test_save_and_load(tmp_path, monkeypatch):
    """Orders 3 and 4 share a file, order 5 has its own; a smaller l_max gets its channels by
    label, a larger one raises ValueError, a missing rank FileNotFoundError."""
    monkeypatch.setattr(compress_module, "_DATA", tmp_path)
    basis = RadialBasis(q=1.5, n_s=2, p_h=1, l_max=2)
    g = torch.Generator().manual_seed(0)
    factors = {
        n: [
            [torch.randn(3, 1 + i % 5, generator=g, dtype=F64) for _ in range(n - 1)]
            for i in range(len(channel_labels(n, 2)))
        ]
        for n in (3, 4, 5)
    }
    with pytest.raises(ValueError, match="separate files"):
        save(basis, 7, factors, "{}")
    four = save(basis, 7, {3: factors[3], 4: factors[4]}, '{"note": "test"}')
    five = save(basis, 7, {5: factors[5]}, '{"order": 5}')
    assert four.name == "factors_q1.5_ns2_ph1_r7.npz"
    assert five.name == "factors5_q1.5_ns2_ph1_r7.npz"
    assert provenance(basis, 7) == {"note": "test"} and provenance(basis, 7, 5) == {"order": 5}
    for n in (3, 4, 5):
        for x, y in zip(load(n, basis, 7), factors[n], strict=True):
            assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
        small, labels = RadialBasis(q=1.5, n_s=2, p_h=1, l_max=1), channel_labels(n, 2)
        for lab, x in zip(channel_labels(n, 1), load(n, small, 7), strict=True):
            y = factors[n][labels.index(lab)]
            assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
        with pytest.raises(ValueError, match="up to l_max = 2, not 3"):
            load(n, RadialBasis(q=1.5, n_s=2, p_h=1, l_max=3), 7)
    assert load(5, basis, 7, torch.float32)[0][0].dtype == torch.float32
    with pytest.raises(FileNotFoundError, match="precompute/make_factors.py"):
        load(3, basis)
    with pytest.raises(FileNotFoundError, match="precompute/make_ring_factors.py"):
        load(5, basis)


def test_user_directory(tmp_path, monkeypatch):
    """Files are written to $DUALECTIC_DATA and read from there before the package."""
    monkeypatch.setenv("DUALECTIC_DATA", str(tmp_path / "own"))
    basis = RadialBasis(l_max=0)
    factors = [[torch.full((16, 2), 3.0, dtype=F64) for _ in range(4)]]
    path = save(basis, 12, {5: factors}, "{}")
    assert path == tmp_path / "own" / "factors5_q1.25_ns13_ph3_r12.npz"
    assert torch.equal(load(5, basis, 12)[0][0], factors[0][0])  # not the shipped rank 12
    assert load(4, basis, 16)[0][0].shape == (16, 32)  # no own file: the shipped one
    monkeypatch.delenv("DUALECTIC_DATA")
    assert load(5, basis, 12)[0][0].shape == (16, 24)


def test_shipped_factors():
    """Shipped set of rank 16: order 4 at rank 16 (32 in (0, 0, 0)), order 3 at rank 16;
    stored weighted errors recomputed to 1e-12; order-4
    channels stationary (cosine <= 1e-6) except (0, 0, 0) (error below 1e-6); smaller l_max gets
    the same factors."""
    rank = 16
    info = provenance(REFERENCE, rank)
    assert info["basis"] == {"q": 1.25, "n_s": 13, "p_h": 3, "l_max": 8}
    assert (compress_module._DATA / info["coefficients_file"]).exists()
    assert info["seed"] == 0 and info["rank"] == rank
    assert not any("git" in key or "sha256" in key for key in info)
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


# orders from 5: the pipeline of scripts/precompute/make_ring_factors.py and the shipped factors

TINY5 = RadialBasis(n_s=2, p_h=1, l_max=1)  # n_rad = 3, 10 channels in 8 tuples, 6 orbits


def _results(out) -> dict[str, dict]:
    """Result files of a run by name, without fit times."""
    found = {}
    for path in sorted(out.glob("d_*.pt")):
        result = torch.load(path)
        for entry in result["channels"].values():
            entry.pop("seconds")
        found[path.name] = result
    return found


def _same(a: dict, b: dict, near: bool = False) -> bool:
    """Equal results, tensors bit for bit; near: floats within 1e-9, tensors as _near and steps
    not compared (runs with other BLAS sums)."""
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, dict):
            if not _same(x, y, near):
                return False
        elif isinstance(x, list):
            same = _near if near else torch.equal
            if not all(same(u, v) for u, v in zip(x, y, strict=True)):
                return False
        elif near and key == "steps":
            continue
        elif near and isinstance(x, float):
            if abs(x - y) >= 1e-9:
                return False
        elif x != y:
            return False
    return True


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """make_ring_factors.run at order 5 on TINY5, rank 2, seed 4, one shard."""
    out = tmp_path_factory.mktemp("tiny")
    make_ring_factors.run(out, 5, TINY5, 2, 4, (0, 1), "cpu")
    return out


def test_pipeline_against_fit(tiny_run):
    """Each fitted channel is compress.fit of coefficients.ring with the seed of
    compress._seed on one thread, bit for bit; reversed channels carry their partner's factors
    with the reverse sign and their recomputed error."""
    tables = Chains(TINY5)
    metrics = [metric(l, TINY5) for l in range(2)]
    roots = [_root(g) for g in metrics]
    results = {}
    for path in tiny_run.glob("d_*.pt"):
        results |= torch.load(path)["channels"]
    assert sorted(results) == sorted(compress_module._label(*lab) for lab in channel_labels(5, 1))
    reversed_ = 0
    for d in sorted({d for d, _ in channel_labels(5, 1)}):
        for inter, c in zip(intermediates(d), ring(tables, d, weights(5)), strict=True):
            name = compress_module._label(d, inter)
            stored = results[name]
            g = [roots[l] for l in d]
            if stored["reversed"]:
                reversed_ += 1
                assert stored["defect"] < 1e-12
                x = _weighted(c, g)
                error = float((_weighted(_cp(stored["factors"]), g) - x).norm() / x.norm())
                assert error == pytest.approx(stored["error"], abs=1e-12)
                continue
            rank, threads = 4 if name == "0_0_0_0_L0" else 2, torch.get_num_threads()
            torch.set_num_threads(1)  # as make_ring_factors: the same BLAS sums
            try:
                seed = compress_module._seed(4, 5, d, inter)
                f = fit(c, [metrics[l] for l in d], rank, seed)
            finally:
                torch.set_num_threads(threads)
            assert (f.error, f.steps, f.converged) == tuple(
                stored[k] for k in ("error", "steps", "converged")
            )
            assert all(torch.equal(u, v) for u, v in zip(f.factors, stored["factors"], strict=True))
    assert reversed_ == 2


def test_shards(tiny_run, tmp_path, monkeypatch):
    """Shards partition the orbits; orbits and reversals cover the degree tuples; three shards
    give the files of one."""
    for l_max, n in ((4, 5), (8, 64)):
        orbits = make_ring_factors.orbits(5, l_max)
        parts = [make_ring_factors.shard(5, l_max, i, n) for i in range(n)]
        assert [d for p in parts for d in p] == orbits and all(parts)
        tuples = {d for d, _ in channel_labels(5, l_max)}
        assert {*orbits, *(d[::-1] for d in orbits)} == tuples and len(set(orbits)) == len(orbits)
    for i in range(3):
        make_ring_factors.run(tmp_path, 5, TINY5, 2, 4, (i, 3), "cpu")
    assert _same(_results(tmp_path), _results(tiny_run))
    files = []
    for out in (tiny_run, tmp_path):
        monkeypatch.setattr(compress_module, "_DATA", out)
        files.append(np.load(make_ring_factors.assemble(out, 5, TINY5, 2, 4)))
    a, b = files
    assert a.files == b.files and len(a.files) == 1 + 4 * 10
    assert all(np.array_equal(a[k], b[k]) for k in a.files if k != "provenance")
    info = json.loads(str(a["provenance"]))
    assert info["rank"] == 2 and info["seed"] == 4 and info["summary"]["reversed"] == 2
    assert len(info["converged"]) == 10
    assert not any("git" in key or "sha256" in key for key in info)
    assert len(load(5, TINY5, 2)) == 10  # the assembled file is the one that load reads


def test_resumed(tiny_run, tmp_path):
    """A resumed interrupted run gives the files of an uninterrupted run; results of another rank
    stop it."""
    for path in tiny_run.glob("d_*.pt"):
        shutil.copy(path, tmp_path / path.name)
    for name in ("d_0_1_1_0.pt", "d_1_1_0_0.pt", "d_0_1_0_1.pt", "d_1_0_1_0.pt"):
        (tmp_path / name).unlink()
    (tmp_path / "d_1_0_1_0.part").write_bytes(b"cut off")
    make_ring_factors.run(tmp_path, 5, TINY5, 2, 4, (0, 1), "cpu")
    assert _same(_results(tmp_path), _results(tiny_run))
    with pytest.raises(SystemExit, match="other parameters"):
        make_ring_factors.run(tmp_path, 5, TINY5, 3, 4, (0, 1), "cpu")
    with pytest.raises(SystemExit, match="other parameters"):
        make_ring_factors.run(tmp_path, 5, TINY5, 2, 4, (0, 1), "cpu", steps=50)


def test_step_limit():
    """limit caps the Gauss-Newton steps of every start; a capped fit is not converged."""
    x = torch.randn(4, 4, 4, generator=torch.Generator().manual_seed(0), dtype=F64)
    capped, free = fit_cp(x, 3, 0, limit=2), fit_cp(x, 3, 0)
    assert capped.steps == 2 and not capped.converged
    assert free.converged and free.steps > 2 and abs(free.error - capped.error) < 0.05


@pytest.mark.parametrize("l_max", [0, pytest.param(1, marks=pytest.mark.slow)])
def test_order6_pipeline(l_max, tmp_path, monkeypatch):
    """Order 6 on a small basis, rank 2: the table goes to $DUALECTIC_DATA and load reads it; the
    stored errors are those against coefficients.ring; at l_max 1 some channels carry reversed
    factors."""
    monkeypatch.setenv("DUALECTIC_DATA", str(tmp_path / "tables"))
    basis = RadialBasis(n_s=2, p_h=1, l_max=l_max)
    make_ring_factors.run(tmp_path, 6, basis, 2, 0, (0, 1), "cpu")
    path = make_ring_factors.assemble(tmp_path, 6, basis, 2, 0)
    assert path.parent == tmp_path / "tables" and path.name.startswith("factors6_")
    info, labels = provenance(basis, 2, 6), channel_labels(6, l_max)
    factors = load(6, basis, 2)
    assert info["order"] == 6 and len(factors) == len(labels) == (26 if l_max else 1)
    assert (info["summary"]["reversed"] > 0) == (l_max > 0)
    assert 0 < info["summary"]["fit_seconds"] < 600 and info["fit"]["steps"] == 20_000
    chains, roots = Chains(basis), [_root(metric(l, basis)) for l in range(l_max + 1)]
    for d in sorted({d for d, _ in labels}):
        for inter, c in zip(intermediates(d), ring(chains, d, weights(6)), strict=True):
            us, name = factors[labels.index((d, inter))], compress_module._label(d, inter)
            assert [u.shape for u in us] == [(3, 2 if any(d) else 4)] * 5
            g = [roots[l] for l in d]
            x = _weighted(c, g)
            error = float((_weighted(_cp(us), g) - x).norm() / x.norm())
            assert error == pytest.approx(info["weighted_errors"][name], abs=1e-12)
    with pytest.raises(FileNotFoundError, match="precompute/make_ring_factors.py"):
        load(7, basis, 2)


def test_concurrent_writers(tmp_path, monkeypatch):
    """Two writers of the same result both finish and the file is complete."""
    save, barrier, errors = torch.save, threading.Barrier(2), []

    def slow(obj, f):
        save(obj, f)
        barrier.wait(timeout=30)

    def writer():
        try:
            make_ring_factors._write(tmp_path / "d_1_1_1_1.pt", {"x": torch.arange(5)})
        except Exception as error:  # collected for the assertion below
            errors.append(error)

    monkeypatch.setattr(torch, "save", slow)
    threads = [threading.Thread(target=writer) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert torch.equal(torch.load(tmp_path / "d_1_1_1_1.pt")["x"], torch.arange(5))


@pytest.mark.slow
def test_pipeline_independent_of_threads(tmp_path):
    """One and three threads agree as in _same(near) for orbit (0, 0, 1, 1), rank 3, l_max 1."""
    basis, threads = RadialBasis(l_max=1), torch.get_num_threads()
    assert make_ring_factors.shard(5, 1, 1, 4) == [(0, 0, 1, 1)]
    try:
        for n in (1, 3):
            torch.set_num_threads(n)
            (tmp_path / str(n)).mkdir()
            make_ring_factors.run(tmp_path / str(n), 5, basis, 3, 0, (1, 4), "cpu")
            assert torch.get_num_threads() == n
    finally:
        torch.set_num_threads(threads)
    results = _results(tmp_path / "1")
    assert sorted(results) == ["d_0_0_1_1.pt", "d_1_1_0_0.pt"]
    assert _same(results, _results(tmp_path / "3"), near=True)


# Shipped order-5 factors of rank 12: channels stopped at the 20 000-step cap
CAPPED5 = (
    "1_1_2_2_L0 1_1_2_4_L2 1_1_3_3_L2 2_2_1_1_L0 2_2_4_4_L4 3_2_1_4_L3 3_3_1_1_L2 3_4_1_4_L3"
    " 3_4_4_3_L5 4_1_2_3_L3 4_1_4_3_L3 4_2_1_1_L2 4_4_2_2_L4 4_4_4_4_L6"
).split()


def _check_shipped5(tuples: list[tuple[int, ...]], flipped: list[tuple[int, ...]]) -> None:
    """Shipped order-5 factors: l_max 4, seed 0, rank 12 (24 in (0, 0, 0, 0; 0)); a smaller l_max
    gets its channels, a larger one raises ValueError; on the given tuples and their reversals
    the stored errors match computed coefficients and the factors are stationary for the ridge
    objective: cosine <= 1e-8, plus 1e-12 over the error for the rounding of the coefficients,
    which differs between platforms."""
    info = provenance(REFERENCE, 12, 5)
    assert info["basis"] == {"q": 1.25, "n_s": 13, "p_h": 3, "l_max": 4}
    assert info["rank"] == 12 and info["seed"] == 0
    assert sorted(k for k, v in info["converged"].items() if not v) == sorted(CAPPED5)
    assert len(info["converged"]) == 585
    basis = RadialBasis(l_max=4)
    factors, labels = load(5, basis, 12), channel_labels(5, 4)
    for lab, us in zip(labels, factors, strict=True):
        r = 24 if lab == ((0, 0, 0, 0), (0,)) else 12
        assert [u.shape for u in us] == [(16, r)] * 4
    for l_max in (0, 2):
        small = load(5, RadialBasis(l_max=l_max), 12)
        for lab, us in zip(channel_labels(5, l_max), small, strict=True):
            same = factors[labels.index(lab)]
            assert all(torch.equal(u, v) for u, v in zip(us, same, strict=True))
    with pytest.raises(ValueError, match="up to l_max = 4, not 5"):
        load(5, RadialBasis(l_max=5), 12)
    tables = Chains(basis)
    roots = [_root(metric(l, REFERENCE)) for l in range(5)]
    for d in sorted({*tuples, *(t[::-1] for t in tuples)}):
        for inter, c in zip(intermediates(d), ring(tables, d, weights(5)), strict=True):
            us, name = factors[labels.index((d, inter))], compress_module._label(d, inter)
            g = [roots[l] for l in d]
            x = _weighted(c, g)
            error = float((_weighted(_cp(us), g) - x).norm() / x.norm())
            assert error == pytest.approx(info["weighted_errors"][name], abs=1e-12)
            assert info["reversed"][name] == (d in flipped)
            cosine = _cosine(x, [root @ u for root, u in zip(g, us, strict=True)])
            assert cosine <= 1e-8 + 1e-12 / error


def test_shipped_order5_factors():
    """Two tuples and their reversals."""
    _check_shipped5([(0, 0, 0, 0), (0, 0, 1, 1)], [(1, 1, 0, 0)])


@pytest.mark.slow
def test_shipped_order5_factors_more():
    """More tuples, a capped channel among them."""
    tuples = [(0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 0, 0), (2, 2, 4, 4), (4, 4, 4, 4)]
    _check_shipped5(tuples, [(1, 1, 0, 0), (4, 4, 2, 2)])
