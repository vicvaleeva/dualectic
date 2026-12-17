"""Tests of kernel K2 in Warp, dualectic.kernels.contraction_warp, against contract.contract_cp
and kernels.contraction on Warp's CPU backend. Skipped without warp."""

import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic.decomposition import compress  # noqa: E402
from dualectic.decomposition.angular import channel_labels, channels  # noqa: E402
from dualectic.decomposition.basis import RadialBasis  # noqa: E402
from dualectic.kernels import contraction, contraction_warp  # noqa: E402
from dualectic.kernels.contraction_warp import site_sums  # noqa: E402
from dualectic.longrange.contract import contract_cp, pair_channels  # noqa: E402
from dualectic.longrange.fields import cluster_base  # noqa: E402
from dualectic.longrange.rings import ring_energy  # noqa: E402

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


def _cluster(n: int, basis: RadialBasis, g: torch.Generator) -> torch.Tensor:
    positions = 2.5 * torch.rand(n, 3, generator=g, dtype=F64)
    alpha = 0.5 + torch.rand(n, generator=g, dtype=F64)
    return cluster_base(positions, alpha, basis)


def _compare(base, chans, factors, bound, twin=contract_cp, reference=None, **kw) -> None:
    """Relative error of site sums and their base gradient, kernel against twin."""
    g = torch.Generator().manual_seed(99)
    w = torch.randn(base.shape[0], generator=g, dtype=F64).to(base.dtype)
    x = base.detach().requires_grad_()
    found = site_sums(x, chans, factors, **kw)
    (grad,) = torch.autograd.grad((w * found).sum(), x)
    y = (base if reference is None else reference).detach().requires_grad_()
    expected = twin(y, chans, factors)
    (want,) = torch.autograd.grad((w.to(y.dtype) * expected).sum(), y)
    assert found.dtype == base.dtype and grad.dtype == base.dtype
    assert (found - expected).abs().max() <= bound * expected.abs().max()
    assert (grad - want).abs().max() <= bound * want.abs().max()


SLOW = pytest.mark.slow
CASES = [(3, 4, False), (4, 4, False), (5, 4, False)]
CASES += [pytest.param(*c, marks=SLOW) for c in [(3, 8, False), (4, 8, False), (4, 8, True)]]
CASES += [pytest.param(5, 4, True, marks=SLOW)]


@pytest.mark.parametrize("order, l_max, gemm", CASES)
def test_shipped_factors_on_cluster_bases(order, l_max, gemm):
    """float64 within 1e-13, float32 within 1e-5."""
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = _factors(order, basis)
    base = _cluster(5, basis, torch.Generator().manual_seed(order + 10 * l_max))
    _compare(base, chans, factors, 1e-13, gemm=gemm)
    _compare(base.float(), chans, factors, 1e-5, reference=base, gemm=gemm)


@pytest.mark.parametrize("order", [3, 4, 5])
@pytest.mark.parametrize("dtype, bound", [(F64, 1e-13), (F32, 1e-5)])
def test_random_bases_and_ranks_above_n_rad(order, dtype, bound):
    """Against contract_cp and the PyTorch kernel."""
    g = torch.Generator().manual_seed(order)
    chans = _chans(order, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(9, TINY.n_rad, 9, generator=g, dtype=dtype)
    _compare(base, chans, factors, bound)
    _compare(base, chans, factors, bound, twin=contraction.site_sums)


def test_order_5_as_channels():
    """Four-variable channels (channels(5, l_max)) on the Warp kernel."""
    g = torch.Generator().manual_seed(5)
    chans = channels(5, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64)
    _compare(base, chans, factors, 1e-13)


def test_blocks():
    """Other block shapes: split ranks, idle lanes, partial blocks, padded rounds."""
    if not contraction_warp._CPU_BLOCKS:
        pytest.skip("this Warp runs every block on the CPU as one lane")
    g = torch.Generator().manual_seed(4)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64)
    _compare(base, chans, factors, 1e-13, block=(2, 3, 4))


def test_alpha_eta_and_positions_through_ring_energy():
    """Through ring_energy: equal energy and gradients in positions, alpha and eta."""
    order, l_max = 4, 2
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
    assert site_sums(base.detach(), chans, factors).grad_fn is None
    assert torch.equal(plain, site_sums(base, chans, factors).detach())
    assert torch.allclose(plain, contract_cp(base, chans, factors).detach(), rtol=1e-13, atol=0)


def test_base_that_does_not_fit_raises_and_a_larger_l_max_works():
    """Mismatched bases raise ValueError; a higher l_max works."""
    g = torch.Generator().manual_seed(12)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    for shape in [(3, TINY.n_rad, 4), (3, TINY.n_rad + 1, 9), (3, TINY.n_rad, 10)]:
        with pytest.raises(ValueError, match="does not fit"):
            site_sums(torch.randn(shape, generator=g, dtype=F64), chans, factors)
    _compare(torch.randn(5, TINY.n_rad, 16, generator=g, dtype=F64), chans, factors, 1e-13)


def test_streams_are_kept_per_device(monkeypatch):
    """Stream views are cached per (device, handle)."""

    class Stream:
        def __init__(self, device_index: int) -> None:
            self.device_index, self.cuda_stream = device_index, 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Stream(device.index))
    monkeypatch.setattr(contraction_warp.wp, "stream_from_torch", lambda s: s)
    monkeypatch.setattr(contraction_warp, "_STREAMS", {})
    devices = [torch.device("cuda", i) for i in (0, 1, 0)]
    found = [contraction_warp._stream(d) for d in devices]
    assert [s.device_index for s in found] == [0, 1, 0] and found[0] is found[2]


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


@pytest.mark.slow
@pytest.mark.parametrize("gemm", [False, True])
@pytest.mark.parametrize("adjoint", [False, True])
def test_tile_matmul_by_strides(gemm, adjoint):
    """tile_matmul stays off cuBLASDx."""
    for dtype in (wp.float64, wp.float32):
        kernel = contraction_warp._kernel(False, 3, 2, 3, dtype, (1, 2, 16), gemm, adjoint)
        assert kernel.module.options["enable_mathdx_gemm"] is False


def test_cpu_without_cpu_blocks(monkeypatch):
    """Without CPU blocks each block runs as one thread."""
    monkeypatch.setattr(contraction_warp, "_CPU_BLOCKS", False)
    g = torch.Generator().manual_seed(13)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(5, TINY.n_rad, 9, generator=g, dtype=F64)
    _compare(base, chans, factors, 1e-13, block=(2, 2, 4))


def test_version_floor(monkeypatch):
    """An old Warp raises RuntimeError naming both versions."""
    monkeypatch.setattr(wp, "__version__", "1.13.4")
    with pytest.raises(RuntimeError, match=r"warp-lang >= 1\.14, found 1\.13\.4"):
        contraction_warp._require()
