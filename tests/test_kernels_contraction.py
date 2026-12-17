"""Tests of kernel K2, dualectic.kernels.contraction, against contract.contract_cp."""

import pytest
import torch

from dualectic.decomposition import compress
from dualectic.decomposition.angular import channel_labels, channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.kernels import contraction
from dualectic.kernels.contraction import site_sums
from dualectic.longrange.contract import contract_cp, pair_channels
from dualectic.longrange.fields import cluster_base
from dualectic.longrange.rings import ring_energy

F64, F32 = torch.float64, torch.float32
TINY = RadialBasis(n_s=2, p_h=1, l_max=2)


def _chans(order: int, l_max: int) -> list:
    return pair_channels(l_max) if order == 5 else channels(order, l_max)


def _factors(order: int, basis: RadialBasis) -> list[list[torch.Tensor]]:
    """Shipped rank-16 factors at orders 3 and 4; random rank-8 factors for four variables."""
    if order != 5:
        return compress.load(order, basis)
    g = torch.Generator().manual_seed(5)
    return [
        [torch.randn(basis.n_rad, 8, generator=g, dtype=F64) for _ in range(4)]
        for _ in channel_labels(5, basis.l_max)
    ]


def _random_factors(chans: list, n_rad: int, g: torch.Generator) -> list[list[torch.Tensor]]:
    """Ranks 1 to 7, different per channel."""
    k = len(chans[0].degrees)
    return [
        [torch.randn(n_rad, 1 + i % 7, generator=g, dtype=F64) for _ in range(k)]
        for i in range(len(chans))
    ]


def _cluster(n: int, basis: RadialBasis, g: torch.Generator, dtype=F64) -> torch.Tensor:
    positions = 2.5 * torch.rand(n, 3, generator=g, dtype=F64)
    alpha = 0.5 + torch.rand(n, generator=g, dtype=F64)
    return cluster_base(positions, alpha, basis).to(dtype)


def _compare(base: torch.Tensor, chans: list, factors: list, bound: float, twin=None, **kw) -> None:
    """Relative error of site sums and their base gradient, kernel against twin."""
    g = torch.Generator().manual_seed(99)
    w = torch.randn(base.shape[0], generator=g, dtype=F64).to(base.dtype)
    x = base.detach().requires_grad_()
    found = site_sums(x, chans, factors, **kw)
    (grad,) = torch.autograd.grad((w * found).sum(), x)
    y = (base if twin is None else twin).detach().requires_grad_()
    expected = contract_cp(y, chans, factors)
    (want,) = torch.autograd.grad((w.to(y.dtype) * expected).sum(), y)
    assert found.dtype == base.dtype and grad.dtype == base.dtype
    assert (found - expected).abs().max() <= bound * expected.abs().max()
    assert (grad - want).abs().max() <= bound * want.abs().max()


SLOW = pytest.mark.slow
CASES = [(3, 4), (4, 4), (5, 4), pytest.param(3, 8, marks=SLOW), pytest.param(4, 8, marks=SLOW)]


@pytest.mark.parametrize("order, l_max", CASES)
def test_shipped_factors_on_cluster_bases(order, l_max):
    """float64 to rounding, float32 within 1e-5."""
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = _factors(order, basis)
    base = _cluster(6, basis, torch.Generator().manual_seed(order + 10 * l_max))
    _compare(base, chans, factors, 1e-13)
    _compare(base.float(), chans, factors, 1e-5, twin=base)


@pytest.mark.parametrize("order", [3, 4, 5])
@pytest.mark.parametrize("dtype, bound", [(F64, 1e-13), (F32, 1e-5)])
def test_random_bases_and_ranks_above_n_rad(order, dtype, bound):
    g = torch.Generator().manual_seed(order)
    chans = _chans(order, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(9, TINY.n_rad, 9, generator=g, dtype=dtype)
    _compare(base, chans, factors, bound)


def test_chunks_that_split_unevenly(monkeypatch):
    """Chunks of 3 + 3 + 1 atoms equal one chunk."""
    g = torch.Generator().manual_seed(5)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64).requires_grad_()
    whole = site_sums(base, chans, factors)
    (grad,) = torch.autograd.grad(whole.sum(), base)
    _, per_atom = contraction.plan(chans, factors, F64, base.device)
    monkeypatch.setattr(contraction, "BUDGET", 3 * (per_atom + 2 * base[0].numel()) * 8)
    sizes = []
    chunk = contraction._chunk
    monkeypatch.setattr(contraction, "_chunk", lambda a, *r: sizes.append(len(a)) or chunk(a, *r))
    split = site_sums(base, chans, factors)
    (grad_split,) = torch.autograd.grad(split.sum(), base)
    assert sizes == [3, 3, 1]
    assert torch.allclose(split, whole, rtol=1e-14, atol=0)
    assert torch.allclose(grad_split, grad, rtol=1e-13, atol=1e-15 * grad.abs().max())


@pytest.mark.parametrize("order", [3, 4, 5])
def test_alpha_eta_and_positions_through_ring_energy(order):
    """Through ring_energy: equal energy and gradients in positions, alpha and eta."""
    l_max = 2
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = _factors(order, basis)
    g = torch.Generator().manual_seed(20 + order)
    positions = (2.5 * torch.rand(6, 3, generator=g, dtype=F64)).requires_grad_()
    alpha = (0.5 + torch.rand(6, generator=g, dtype=F64)).requires_grad_()
    eta = torch.tensor(1.3, dtype=F64, requires_grad=True)
    base = cluster_base(positions, alpha, basis, eta)
    leaves = (positions, alpha, eta)
    energy = eta ** (1.5 * (order + 1)) * (alpha * site_sums(base, chans, factors)).sum()
    found = torch.autograd.grad(energy, leaves, retain_graph=True)
    expected = ring_energy(base, alpha, chans, factors, eta)
    want = torch.autograd.grad(expected, leaves)
    assert abs(float(energy.detach() - expected.detach())) < 1e-13 * abs(float(expected.detach()))
    for a, b in zip(found, want, strict=True):
        assert (a - b).abs().max() < 1e-12 * b.abs().max()


def test_second_derivative_raises():
    """create_graph backward raises."""
    g = torch.Generator().manual_seed(7)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(3, TINY.n_rad, 9, generator=g, dtype=F64).requires_grad_()
    site = site_sums(base, chans, factors)
    with pytest.raises(RuntimeError, match="differentiable once"):
        torch.autograd.grad(site.sum(), base, create_graph=True)
    (grad,) = torch.autograd.grad(site.sum(), base)
    assert grad.grad_fn is None


def test_constant_factors_and_no_grad():
    """Factors requiring grad are refused; no-grad sums agree."""
    g = torch.Generator().manual_seed(8)
    chans = channels(3, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64).requires_grad_()
    with pytest.raises(ValueError, match="constants"):
        site_sums(base, chans, [[u.requires_grad_() for u in us] for us in factors])
    factors = [[u.detach() for u in us] for us in factors]
    with torch.no_grad():
        plain = site_sums(base, chans, factors)
    assert plain.grad_fn is None
    assert torch.equal(plain, site_sums(base, chans, factors).detach())
    assert torch.allclose(plain, contract_cp(base, chans, factors).detach(), rtol=1e-13, atol=0)


def test_factors_changed_in_place_and_no_atoms():
    """In-place factor changes replan; no atoms gives empty outputs."""
    g = torch.Generator().manual_seed(11)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(5, TINY.n_rad, 9, generator=g, dtype=F64)
    before = site_sums(base, chans, factors)
    with torch.no_grad():
        for us in factors:
            us[0].mul_(2)
    assert torch.allclose(site_sums(base, chans, factors), 2 * before, rtol=1e-13, atol=0)
    empty = torch.zeros(0, TINY.n_rad, 9, dtype=F64, requires_grad=True)
    site = site_sums(empty, chans, factors)
    (grad,) = torch.autograd.grad(site.sum(), empty)
    assert site.shape == (0,) and grad.shape == empty.shape
