"""Tests of dualectic.longrange.stack, forced on the CPU (stack.STACKED = True), against the
dense routes; the model on that route; route choice; padded rank columns."""

from collections import Counter

import pytest
import torch

from dualectic.decomposition import compress
from dualectic.decomposition.angular import channel_labels, channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.kernels import contraction
from dualectic.kernels.contraction import site_sums
from dualectic.longrange import stack
from dualectic.longrange.contract import contract_cp, invariants, pair_channels
from dualectic.longrange.fields import cluster_base
from tests.test_host_traffic import CELLS, _model, _probe, _step

F64, F32 = torch.float64, torch.float32
TINY = RadialBasis(n_s=2, p_h=1, l_max=2)
# (n_max, with_ace, create_graph, dtype, finite) for the host round-trip probe
CASES = [
    pytest.param(4, True, True, F64, False, id="n4-ace-training"),
    pytest.param(4, False, False, F64, False, id="n4-alpha-fused"),
    pytest.param(4, True, True, F32, False, id="n4-ace-float32-training"),
]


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
    """Ranks 2 to 7, so that pieces of R0 = 2 are padded."""
    k = len(chans[0].degrees)
    return [
        [torch.randn(n_rad, 2 + i % 6, generator=g, dtype=F64) for _ in range(k)]
        for i in range(len(chans))
    ]


def _stacked(monkeypatch) -> None:
    monkeypatch.setattr(stack, "STACKED", True)


def _relative(found: torch.Tensor, expected: torch.Tensor) -> float:
    return float((found - expected).abs().max() / expected.abs().max())


def _kernel(base: torch.Tensor, chans: list, factors: list) -> tuple[torch.Tensor, ...]:
    """Site sums and the gradient of sum_j w_j site_j, through the kernel."""
    w = torch.randn(base.shape[0], generator=torch.Generator().manual_seed(99), dtype=F64)
    x = base.detach().requires_grad_()
    site = site_sums(x, chans, factors)
    return site.detach(), torch.autograd.grad((w.to(base.dtype) * site).sum(), x)[0]


@pytest.mark.parametrize(
    "order, l_max",
    [
        (3, 2),
        (4, 4),
        (5, 2),
        pytest.param(4, 8, marks=pytest.mark.slow),
        pytest.param(5, 4, marks=pytest.mark.slow),
    ],
)
def test_kernel_against_the_dense_route(monkeypatch, order, l_max):
    """float64 to rounding; float32 within 3 times the dense float32 error."""
    basis = RadialBasis(l_max=l_max)
    chans = _chans(order, l_max)
    factors = _factors(order, basis)
    g = torch.Generator().manual_seed(order + 10 * l_max)
    base = cluster_base(2.5 * torch.rand(5, 3, generator=g, dtype=F64), torch.ones(5), basis)
    dense = [_kernel(b, chans, factors) for b in (base, base.float())]
    _stacked(monkeypatch)
    found = [_kernel(b, chans, factors) for b in (base, base.float())]
    for a, b in zip(found[0], dense[0], strict=True):
        assert _relative(a, b) < 1e-13
    for a, b, exact in zip(found[1], dense[1], dense[0], strict=True):
        assert a.dtype == F32
        assert _relative(a.double(), exact) <= 3 * max(_relative(b.double(), exact), 3e-7)


@pytest.mark.parametrize("order", [3, 4, 5])
def test_twin_against_the_dense_route(monkeypatch, order):
    """Values and first and second derivatives to rounding."""
    g = torch.Generator().manual_seed(order)
    chans = _chans(order, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64)
    direction = torch.randn(base.shape, generator=g, dtype=F64)

    def evaluate() -> list[torch.Tensor]:
        x = base.clone().requires_grad_()
        us = [[u.clone().requires_grad_() for u in v] for v in factors]
        per_rank = invariants(x, chans, us, per_rank=True)
        per_channel = invariants(x, chans, us)
        energy = (per_rank**2).sum() + per_channel.sum()
        grads = torch.autograd.grad(energy, [x, *us[0], *us[-1]], create_graph=True)
        (second,) = torch.autograd.grad((grads[0] * direction).sum(), x)
        return [per_rank, per_channel, *grads, second]

    dense = evaluate()
    _stacked(monkeypatch)
    for a, b in zip(evaluate(), dense, strict=True):
        assert a.shape == b.shape
        assert _relative(a.detach(), b.detach()) < 1e-13


def test_order_five_through_channels_and_pairs(monkeypatch):
    """Four-variable channels agree as channels and as pairs."""
    _stacked(monkeypatch)
    g = torch.Generator().manual_seed(12)
    pairs = pair_channels(TINY.l_max)
    factors = _random_factors(pairs, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64)
    a, b = _kernel(base, channels(5, TINY.l_max), factors), _kernel(base, pairs, factors)
    for x, y in zip(a, b, strict=True):
        assert _relative(x, y) < 1e-13
    assert _relative(contract_cp(base, pairs, factors), a[0]) < 1e-13


def test_chunks(monkeypatch):
    """Chunks give the values of one chunk."""
    _stacked(monkeypatch)
    g = torch.Generator().manual_seed(5)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64)
    whole, terms = _kernel(base, chans, factors), invariants(base, chans, factors, True)
    ranks = tuple(us[0].shape[1] for us in factors)
    s = stack.stack(tuple(chans), ranks, TINY.n_rad, TINY.l_max, F64, base.device)
    monkeypatch.setattr(contraction, "BUDGET", 3 * (s.per_atom + 2 * base[0].numel()) * 8)
    monkeypatch.setattr(stack, "_BUDGET", s.per_atom)
    sizes = []
    chunk = contraction._stacked_chunk
    monkeypatch.setattr(
        contraction, "_stacked_chunk", lambda a, *r: sizes.append(len(a)) or chunk(a, *r)
    )
    split = _kernel(base, chans, factors)
    assert sizes == [3, 3, 1]
    for a, b in zip(split, whole, strict=True):
        assert _relative(a, b) < 1e-14
    assert _relative(invariants(base, chans, factors, True), terms) < 1e-14


def test_no_atoms_and_no_grad(monkeypatch):
    """No atoms give [0] (site sums) and [0, n_out] (twin); without grad no graph is kept."""
    _stacked(monkeypatch)
    g = torch.Generator().manual_seed(8)
    chans = channels(3, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    empty = torch.zeros(0, TINY.n_rad, 9, dtype=F64, requires_grad=True)
    site = site_sums(empty, chans, factors)
    (grad,) = torch.autograd.grad(site.sum(), empty)
    assert site.shape == (0,) and grad.shape == empty.shape
    four = channels(4, TINY.l_max)
    more = _random_factors(four, TINY.n_rad, g)
    terms = invariants(empty, four, more, per_rank=True)
    (grad,) = torch.autograd.grad(terms.sum(), empty)
    assert terms.shape == (0, sum(us[0].shape[1] for us in more)) and grad.shape == empty.shape
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64, requires_grad=True)
    with torch.no_grad():
        plain = site_sums(base, chans, factors)
    assert plain.grad_fn is None
    assert _relative(plain, contract_cp(base, chans, factors).detach()) < 1e-14


def test_batched_gradient(monkeypatch):
    """A batched gradient equals the dense route's."""
    g = torch.Generator().manual_seed(11)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(3, TINY.n_rad, 9, generator=g, dtype=F64)

    def jacobian() -> torch.Tensor:
        x = base.clone().requires_grad_()
        terms = invariants(x, chans, factors, per_rank=True)
        eye = torch.eye(terms.numel(), dtype=F64).view(-1, *terms.shape)
        return torch.autograd.grad(terms, x, eye, is_grads_batched=True)[0]

    dense = jacobian()
    _stacked(monkeypatch)
    assert _relative(jacobian(), dense) < 1e-13


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device (MPS)")
def test_tables_of_channels_on_another_device():
    """Tables of channels on another device equal those on the host."""
    mps = torch.device("mps")
    chans = channels(4, TINY.l_max)
    moved = [type(c)(c.degrees, c.index.to(mps), c.value.float().to(mps), ()) for c in chans]
    ranks, cpu = (2,) * len(chans), torch.device("cpu")
    a = stack.stack(tuple(chans), ranks, TINY.n_rad, TINY.l_max, F32, cpu)
    b = stack.stack(tuple(moved), ranks, TINY.n_rad, TINY.l_max, F32, cpu)
    assert torch.equal(a.products, b.products)
    assert torch.equal(a.forward.to_dense(), b.forward.to_dense())
    g = torch.Generator().manual_seed(10)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64)
    expected = contract_cp(base, chans, factors)
    on_mps = [[u.float().to(mps) for u in us] for us in factors]
    for fn in (site_sums, contract_cp):
        found = fn(base.float().to(mps), moved, on_mps).cpu().double()
        assert _relative(found, expected) < 1e-5


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device (MPS)")
def test_kernel_with_factors_on_another_device(monkeypatch):
    """K2 accepts factors on another device."""
    _stacked(monkeypatch)
    g = torch.Generator().manual_seed(13)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(4, TINY.n_rad, 9, generator=g, dtype=F64)
    moved = [[u.float().to("mps") for u in us] for us in factors]
    expected = site_sums(base, chans, [[u.float().double() for u in us] for us in factors])
    assert torch.equal(site_sums(base, chans, moved), expected)


def test_route_by_device_and_forced(monkeypatch):
    """Dense on CPU and MPS, stacked elsewhere; STACKED forces either."""
    devices = [torch.device(d) for d in ("cpu", "mps", "cuda", "cuda:1", "xpu")]
    assert [stack.stacked(d) for d in devices] == [False, False, True, True, True]
    for forced in (True, False):
        monkeypatch.setattr(stack, "STACKED", forced)
        assert all(stack.stacked(d) is forced for d in devices)


def test_padded_rank_columns_add_exact_zeros():
    """Padded columns are exact zeros."""
    g = torch.Generator().manual_seed(4)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(5, TINY.n_rad, 9, generator=g, dtype=F64)
    ranks = tuple(us[0].shape[1] for us in factors)
    s = stack.stack(tuple(chans), ranks, TINY.n_rad, TINY.l_max, F64, base.device)
    u = stack.stacked_factors(s, factors, F64)
    padded = s.columns == sum(v.shape[1] for us in factors for v in us)
    assert padded.any() and not u[:, padded].any()
    h = stack._half_rows(s, stack.table(s, base.permute(2, 1, 0), u))
    terms = (s.segments @ (h[: s.width] * h[s.width :])).view(-1, base.shape[0])
    empty = s.per_channel.to_dense().sum(0) == 0
    assert empty.any() and terms[~empty].abs().min() > 0 and not terms[empty].any()


def test_model_on_the_stacked_route(monkeypatch):
    """The model on the stacked route equals the dense route, n_max 4."""
    model, inputs = _model(4, False, F64)

    def step() -> list[torch.Tensor]:
        out = []
        for create_graph in (False, True):
            model.zero_grad()
            e, f, s = model(cell=CELLS[0], create_graph=create_graph, **inputs)
            out += [e.detach(), f.detach(), s.detach()]
            if create_graph:
                (e + f.square().sum() + s.square().sum()).backward()
                out += [p.grad.clone() for p in model.parameters() if p.grad is not None]
        return out

    dense = step()
    _stacked(monkeypatch)
    found = step()
    built, plans = stack.stack.cache_info().misses, list(contraction._PLANS)
    assert len(found) == len(dense) > 6
    for a, b in zip(found, dense, strict=True):
        assert _relative(a, b) < 1e-12
    for a, b in zip(step(), found, strict=True):
        assert torch.equal(a, b)
    assert stack.stack.cache_info().misses == built and list(contraction._PLANS) == plans


@pytest.mark.parametrize("n_max, with_ace, create_graph, dtype, finite", CASES)
def test_stacked_route_has_no_host_round_trip(
    monkeypatch, n_max, with_ace, create_graph, dtype, finite
):
    """No host round trip on the second step."""
    _stacked(monkeypatch)
    assert _probe(monkeypatch, n_max, with_ace, create_graph, dtype, finite) == Counter()


def test_stacked_tables_are_built_outside_inference_mode(monkeypatch):
    """Tables built under inference_mode serve autograd."""
    _stacked(monkeypatch)
    stack.stack.cache_clear()
    contraction._PLANS.clear()
    model, inputs = _model(4, False, F64)
    with torch.inference_mode():
        model.energy(cell=CELLS[0], fused=True, **inputs)
    for create_graph in (False, True):
        _step(model, inputs, CELLS[0], None, create_graph)


def test_single_chunk_without_checkpoint(monkeypatch):
    """Inside first_order one chunk skips the checkpoint, several keep it; values and gradients
    bit for bit, also of the model with an ACE on the plain path."""
    _stacked(monkeypatch)
    calls, wrapped = [], stack.checkpoint
    monkeypatch.setattr(stack, "checkpoint", lambda *a, **k: calls.append(1) or wrapped(*a, **k))
    g = torch.Generator().manual_seed(6)
    chans = channels(4, TINY.l_max)
    factors = _random_factors(chans, TINY.n_rad, g)
    base = torch.randn(7, TINY.n_rad, 9, generator=g, dtype=F64)

    def evaluate() -> list[torch.Tensor]:
        x = base.clone().requires_grad_()
        terms = invariants(x, chans, factors, per_rank=True)
        return [terms.detach(), *torch.autograd.grad(terms.square().sum(), x)]

    found = []
    whole = stack._BUDGET
    for first, budget in ((False, whole), (True, whole), (True, 1)):
        monkeypatch.setattr(stack, "_BUDGET", budget)
        calls.clear()
        with stack.first_order() if first else torch.enable_grad():
            found.append(evaluate())
        assert len(calls) == (7 if budget == 1 else 0 if first else 1)
    for a, b in zip(found[1], found[0], strict=True):
        assert torch.equal(a, b)
    model, inputs = _model(4, True, F64)
    model.fused = False
    monkeypatch.setattr(stack, "_BUDGET", whole)
    calls.clear()
    eager = model(cell=CELLS[0], **inputs)
    assert not calls
    monkeypatch.setattr(stack, "first_order", lambda **_: torch.enable_grad())
    for a, b in zip(eager, model(cell=CELLS[0], **inputs), strict=True):
        assert torch.equal(a, b)
    assert calls
