"""Tests of kernel K2 by matrix products and generated code, dualectic.kernels.rings_warp, against
contract.contract_cp and kernels.contraction on Warp's CPU backend. Skipped without warp."""

import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic.decomposition import compress  # noqa: E402
from dualectic.decomposition.angular import channels  # noqa: E402
from dualectic.decomposition.basis import RadialBasis  # noqa: E402
from dualectic.kernels import contraction, rings_warp  # noqa: E402
from dualectic.kernels.rings_warp import site_sums  # noqa: E402
from dualectic.longrange.contract import contract_cp, pair_channels  # noqa: E402
from dualectic.longrange.fields import cluster_base  # noqa: E402
from dualectic.longrange.rings import ring_energy  # noqa: E402

F64, F32 = torch.float64, torch.float32
TINY = RadialBasis(n_s=2, p_h=1, l_max=2)
SLOW = pytest.mark.slow


def _chans(order: int, l_max: int) -> list:
    return pair_channels(l_max) if order == 5 else channels(order, l_max)


def _random_factors(chans: list, n_rad: int, g: torch.Generator) -> list[list[torch.Tensor]]:
    """Ranks 2 to 7, different per channel: pieces of two columns, some padded."""
    k = len(chans[0].degrees)
    return [
        [torch.randn(n_rad, 2 + i % 6, generator=g, dtype=F64) for _ in range(k)]
        for i in range(len(chans))
    ]


def _compare(base, chans, factors, bound, twin=contract_cp, reference=None) -> None:
    """Relative error of site sums and their base gradient, kernel against twin."""
    g = torch.Generator().manual_seed(99)
    w = torch.randn(base.shape[0], generator=g, dtype=F64).to(base.dtype)
    x = base.detach().requires_grad_()
    found = site_sums(x, chans, factors)
    (grad,) = torch.autograd.grad((w * found).sum(), x)
    y = (base if reference is None else reference).detach().requires_grad_()
    expected = twin(y, chans, factors)
    (want,) = torch.autograd.grad((w.to(y.dtype) * expected).sum(), y)
    assert found.dtype == base.dtype and grad.dtype == base.dtype
    assert (found - expected).abs().max() <= bound * expected.abs().max()
    assert (grad - want).abs().max() <= bound * want.abs().max()


@pytest.mark.parametrize(
    "order, l_max", [(3, 4), (4, 4), (5, 4), pytest.param(3, 8, marks=SLOW), (4, 5)]
)
def test_shipped_factors_on_cluster_bases(order, l_max):
    """Shipped factors (one channel of twice the rank): float64 within 1e-13, float32 1e-5."""
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = compress.load(order, basis, rank=12 if order == 5 else 16)
    g = torch.Generator().manual_seed(order + 10 * l_max)
    positions = 2.5 * torch.rand(5, 3, generator=g, dtype=F64)
    base = cluster_base(positions, 0.5 + torch.rand(5, generator=g, dtype=F64), basis)
    _compare(base, chans, factors, 1e-13)
    _compare(base.float(), chans, factors, 1e-5, reference=base)


@pytest.mark.parametrize("order", [3, 4, 5])
@pytest.mark.parametrize("dtype, bound", [(F64, 1e-13), (F32, 1e-5)])
def test_random_bases_and_ranks(order, dtype, bound):
    """Against contract_cp and the PyTorch kernel, ranks that differ per channel."""
    g = torch.Generator().manual_seed(order)
    chans = _chans(order, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(9, TINY.n_rad, 9, generator=g, dtype=dtype)
    _compare(base, chans, factors, bound)
    _compare(base, chans, factors, bound, twin=contraction.site_sums)


def test_chunks(monkeypatch):
    """Chunks of two atoms give the values of one chunk to rounding; an odd last chunk."""
    g = torch.Generator().manual_seed(4)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64).requires_grad_()
    whole = site_sums(base, chans, factors)
    (grad,) = torch.autograd.grad(whole.sum(), base)
    per_atom = rings_warp._per_atom(rings_warp._cached(chans, factors, F64, base.device).us)
    monkeypatch.setattr(rings_warp, "CHUNK", 2 * per_atom)
    assert [s.stop - s.start for s in rings_warp._chunks(7, per_atom)] == [2, 2, 2, 1]
    parts = site_sums(base, chans, factors)
    (grad_parts,) = torch.autograd.grad(parts.sum(), base)
    assert torch.allclose(parts, whole, rtol=1e-13, atol=0)
    assert torch.allclose(grad_parts, grad, rtol=1e-13, atol=1e-13 * float(grad.abs().max()))


def test_alpha_eta_and_positions_through_ring_energy():
    """Through ring_energy(generated=True): equal energy and gradients in positions, alpha, eta."""
    order, l_max = 4, 2
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = compress.load(order, basis)
    g = torch.Generator().manual_seed(24)
    positions = (2.5 * torch.rand(6, 3, generator=g, dtype=F64)).requires_grad_()
    alpha = (0.5 + torch.rand(6, generator=g, dtype=F64)).requires_grad_()
    eta = torch.tensor(1.3, dtype=F64, requires_grad=True)
    leaves = (positions, alpha, eta)
    base = cluster_base(positions, alpha, basis, eta)
    energy = ring_energy(base, alpha, chans, factors, eta, generated=True)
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
    assert site_sums(base.detach(), chans, factors).grad_fn is None
    assert torch.equal(plain, site_sums(base, chans, factors).detach())
    assert torch.allclose(plain, contract_cp(base, chans, factors).detach(), rtol=1e-13, atol=0)


def test_base_that_does_not_fit_raises_and_a_larger_l_max_works():
    """Mismatched bases raise ValueError; a higher l_max works, with zero gradient above."""
    g = torch.Generator().manual_seed(12)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    for shape in [(3, TINY.n_rad, 4), (3, TINY.n_rad + 1, 9), (3, TINY.n_rad, 10)]:
        with pytest.raises(ValueError, match="does not fit"):
            site_sums(torch.randn(shape, generator=g, dtype=F64), chans, factors)
    _compare(torch.randn(5, TINY.n_rad, 16, generator=g, dtype=F64), chans, factors, 1e-13)


def test_four_variable_channels_raise():
    """Channels of four variables are refused (PairChannels are the form to use); ring_energy
    then takes its other kernels."""
    g = torch.Generator().manual_seed(5)
    chans = channels(5, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64)
    with pytest.raises(ValueError, match="two or three variables"):
        site_sums(base, chans, factors)
    assert not rings_warp.supports(chans)
    assert rings_warp.supports(pair_channels(TINY.l_max))
    assert rings_warp.supports(channels(4, TINY.l_max))
    w = torch.ones(4, dtype=F64)  # ring_energy falls back to the other kernels
    assert ring_energy(base, w, chans, factors, generated=True) == ring_energy(
        base, w, chans, factors
    )


@pytest.mark.parametrize(
    "order, l_max, dtype, bound",
    [
        (6, 1, F64, 1e-13),
        (6, 2, F64, 1e-13),
        (6, 2, F32, 1e-5),
        (7, 1, F64, 1e-13),
        (7, 1, F32, 1e-5),
        pytest.param(7, 2, F64, 1e-13, marks=SLOW),
        (8, 1, F64, 1e-13),
    ],
)
def test_orders_above_five(order, l_max, dtype, bound):
    """Halves of three and four variables by their chains of couplings: the site sums and
    their base gradient of contract.contract_cp."""
    g = torch.Generator().manual_seed(order + l_max)
    chans = pair_channels(l_max, order=order)
    factors = _random_factors(chans, TINY.n_rad, g)
    assert rings_warp.supports(chans)
    base = torch.randn(5, TINY.n_rad, (l_max + 1) ** 2, generator=g, dtype=dtype)
    _compare(base, chans, factors, bound, reference=base.double())


def test_orders_above_five_in_ring_energy(monkeypatch):
    """ring_energy with generated takes rings_warp at order 6; fused alone the plain route."""
    g = torch.Generator().manual_seed(6)
    chans = pair_channels(1, order=6)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(3, TINY.n_rad, 4, generator=g, dtype=F64, requires_grad=True)
    w = torch.rand(3, generator=g, dtype=F64)
    calls = []
    inner = rings_warp.site_sums
    monkeypatch.setattr(rings_warp, "site_sums", lambda *x: calls.append(1) or inner(*x))
    plain = ring_energy(base, w, chans, factors)
    (want,) = torch.autograd.grad(plain, base, retain_graph=True)
    assert torch.equal(ring_energy(base, w, chans, factors, fused="warp"), plain) and not calls
    found = ring_energy(base, w, chans, factors, generated=True)
    (grad,) = torch.autograd.grad(found, base)
    assert len(calls) == 1 and abs(found / plain - 1) < 1e-13
    assert (grad - want).abs().max() < 1e-13 * want.abs().max()
    with pytest.raises(ValueError, match="two or three variables"):
        site_sums(base[..., :1], channels(5, 0), [[torch.randn(TINY.n_rad, 2, dtype=F64)] * 4])


def test_factors_changed_in_place_one_atom_and_no_atoms():
    """In-place factor changes replan; one atom; no atoms."""
    g = torch.Generator().manual_seed(11)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(5, TINY.n_rad, 9, generator=g, dtype=F64)
    before = site_sums(base, chans, factors)
    with torch.no_grad():
        for us in factors:
            us[0].mul_(2)
    assert torch.allclose(site_sums(base, chans, factors), 2 * before, rtol=1e-13, atol=0)
    _compare(base[:1], chans, factors, 1e-13)
    empty = torch.zeros(0, TINY.n_rad, 9, dtype=F64, requires_grad=True)
    site = site_sums(empty, chans, factors)
    (grad,) = torch.autograd.grad(site.sum(), empty)
    assert site.shape == (0,) and grad.shape == empty.shape


def test_version_floor(monkeypatch):
    """An old Warp raises RuntimeError naming both versions."""
    monkeypatch.setattr(wp, "__version__", "1.13.4")
    with pytest.raises(RuntimeError, match=r"warp-lang >= 1\.14, found 1\.13\.4"):
        rings_warp._require()


def test_worth():
    """Off CUDA site_sums is always taken; the numbers of B of a call add up over its orders."""
    g = torch.Generator().manual_seed(4)
    orders = []
    for order in (3, 4):
        chans = channels(order, TINY.l_max)
        orders.append((chans, _random_factors(chans, TINY.n_rad, g)))
    base = torch.randn(6, TINY.n_rad, 9, generator=g, dtype=F64)
    each = [rings_warp._per_atom(rings_warp._cached(c, f, F64, base.device).us) for c, f in orders]
    assert rings_warp.numbers(base, orders) == 6 * sum(each) > 0
    assert rings_warp.worth(base, orders) and rings_warp.SMALL == 2**25
