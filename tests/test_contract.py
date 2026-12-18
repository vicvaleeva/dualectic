"""Tests of dualectic.longrange.contract."""

import string

import pytest
import torch

from dualectic.decomposition.angular import (
    Channel,
    channel_labels,
    channels,
    sphere_rule,
    spherical_harmonics,
)
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import load
from dualectic.longrange import contract as contract_module
from dualectic.longrange import stack
from dualectic.longrange.contract import contract, contract_cp, invariants, pair_channels
from dualectic.longrange.fields import cluster_base

F64 = torch.float64
TINY = RadialBasis(n_s=2, p_h=1, l_max=2)


def _base(n: int, basis: RadialBasis, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    positions = 2.0 * torch.rand(n, 3, generator=g, dtype=F64)
    return cluster_base(positions, 0.5 + torch.rand(n, generator=g, dtype=F64), basis)


def _random(shape, g: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=F64)


def _dense_site_sums(base: torch.Tensor, chans: list[Channel], tensors: list[torch.Tensor]):
    """sum_nu c_nu prod_m A_{nu_m}(r_j) over all nu (Eq. eq:channels), [N]."""
    n, n_rad, width = base.shape
    k = len(chans[0].degrees)
    c = torch.zeros((n_rad, width) * k, dtype=F64)
    radial, angular = string.ascii_lowercase[:k], string.ascii_lowercase[k : 2 * k]
    outer = f"{radial},{angular}->" + "".join(b + m for b, m in zip(radial, angular, strict=True))
    for channel, t in zip(chans, tensors, strict=True):
        block = []
        for l in channel.degrees:
            block += [slice(None), slice(l * l, (l + 1) ** 2)]
        c[tuple(block)] += torch.einsum(outer, t, channel.dense())
    letters = string.ascii_lowercase[:k]
    flat = base.reshape(n, -1)
    spec = letters + "," + ",".join("z" + x for x in letters) + "->z"
    return torch.einsum(spec, c.reshape((n_rad * width,) * k), *[flat] * k)


def _one_variable() -> list[Channel]:
    """Degree-0 channel of one variable, C = 1."""
    return [Channel((0,), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, dtype=F64), ())]


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_contract_against_dense_sum(order):
    l_max = 1 if order == 5 else TINY.l_max
    basis = RadialBasis(n_s=2, p_h=1, l_max=l_max)
    base = _base(4, basis, order)
    chans = _one_variable() if order == 2 else channels(order, l_max)
    g = torch.Generator().manual_seed(10 + order)
    tensors = [_random((basis.n_rad,) * (order - 1), g) for _ in chans]
    expected = _dense_site_sums(base, chans, tensors)
    assert torch.allclose(contract(base, chans, tensors), expected, rtol=1e-12, atol=1e-12)


def _factors(count: int, variables: int, seed: int) -> list[list[torch.Tensor]]:
    """Random factors of ranks 1 to 7."""
    g = torch.Generator().manual_seed(seed)
    return [[_random((TINY.n_rad, 1 + i % 7), g) for _ in range(variables)] for i in range(count)]


def _expand(factors: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """Expanded CP tensors (Eq. eq:sacp)."""
    letters = string.ascii_lowercase[: len(factors[0])]
    spec = ",".join(x + "z" for x in letters) + "->" + letters
    return [torch.einsum(spec, *us) for us in factors]


@pytest.mark.parametrize("order", [3, 4])
def test_contract_cp_against_contract(order):
    base = _base(5, TINY, 20 + order)
    chans = channels(order, TINY.l_max)
    factors = _factors(len(chans), order - 1, order)
    a, b = contract_cp(base, chans, factors), contract(base, chans, _expand(factors))
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-12 * b.abs().max())


@pytest.mark.parametrize("l_max", [4, pytest.param(8, marks=pytest.mark.slow)])
def test_pair_channels_are_the_channels_of_order_five(l_max):
    """Pair channels equal the four-variable channels to rounding."""
    pairs, chans = pair_channels(l_max), channels(5, l_max)
    assert [(p.degrees, p.intermediate) for p in pairs] == channel_labels(5, l_max)
    for p, c in zip(pairs, chans, strict=True):
        dense = p.dense()
        assert (dense - c.dense()).abs().max() < 1e-14
        assert dense.flatten()[dense.flatten().abs() > 1e-12][0] > 0
    first = {}
    for p in pairs:
        assert first.setdefault((*p.degrees[:2], *p.intermediate), p.first) is p.first


def test_order_five_through_pair_tensors():
    """Pair route against the four-index route and the uncompressed contraction, l_max 3."""
    l_max = 3
    basis = RadialBasis(n_s=2, p_h=1, l_max=l_max)
    base = _base(4, basis, 30 + l_max)
    pairs, chans = pair_channels(l_max), channels(5, l_max)
    assert any(sum(p.degrees[:2]) + p.intermediate[0] & 1 for p in pairs)
    factors = _factors(len(chans), 4, l_max)
    a = contract_cp(base, pairs, factors)
    for b in (contract_cp(base, chans, factors), contract(base, chans, _expand(factors))):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12 * b.abs().max())


@pytest.mark.parametrize(("order", "l_max"), [(6, 2), (7, 1)])
@pytest.mark.parametrize("stacked", [False, True])
def test_higher_orders_through_pair_tensors(order, l_max, stacked, monkeypatch):
    """Orders 6 and 7: the pair channels are the channels, halves are shared, and the compressed
    contraction equals the uncompressed one on both routes."""
    monkeypatch.setattr(stack, "STACKED", stacked)
    basis = RadialBasis(n_s=2, p_h=1, l_max=l_max)
    base = _base(3, basis, 40 + order)
    pairs, chans = pair_channels(l_max, order=order), channels(order, l_max)
    assert [(p.degrees, p.intermediate) for p in pairs] == channel_labels(order, l_max)
    for p, c in zip(pairs, chans, strict=True):
        assert (p.dense() - c.dense()).abs().max() < 1e-14
    assert len({id(p.first) for p in pairs}) < len(pairs)
    factors = _factors(len(chans), order - 1, order)
    a, b = contract_cp(base, pairs, factors), contract(base, chans, _expand(factors))
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-12 * b.abs().max())


def test_four_variables_against_dense_sum():
    """Pair route against the dense sum, l <= 2."""
    basis = RadialBasis(n_s=2, p_h=1, l_max=2)
    base = _base(3, basis, 40)
    chans = channels(5, 2)
    factors = _factors(len(chans), 4, 40)
    expected = _dense_site_sums(base, chans, _expand(factors))
    found = contract_cp(base, pair_channels(2), factors)
    assert torch.allclose(found, expected, rtol=1e-12, atol=1e-12 * expected.abs().max())


@pytest.mark.parametrize("order", [3, 4, 5])
def test_invariants_are_the_terms_of_the_site_sums(order):
    """Invariant (sigma, r) is channel sigma's site sum with factor column r alone."""
    base = _base(3, TINY, 50 + order)
    chans = pair_channels(TINY.l_max) if order == 5 else channels(order, TINY.l_max)
    factors = _factors(len(chans), order - 1, 50 + order)
    terms, sums = invariants(base, chans, factors, per_rank=True), invariants(base, chans, factors)
    assert terms.shape == (3, sum(us[0].shape[1] for us in factors))
    assert sums.shape == (3, len(chans))
    size = terms.abs().max()
    for s in range(len(chans)):
        expected = contract(base, [chans[s]], _expand([factors[s]]))
        assert (sums[:, s] - expected).abs().max() < 1e-13 * size
        before = sum(us[0].shape[1] for us in factors[:s])
        for r in range(factors[s][0].shape[1]):
            expected = contract(base, [chans[s]], _expand([[u[:, r : r + 1] for u in factors[s]]]))
            assert (terms[:, before + r] - expected).abs().max() < 1e-13 * size
    assert (contract_cp(base, chans, factors) - sums.sum(1)).abs().max() < 1e-13 * size


def _wigner(l_max: int, rotation: torch.Tensor) -> list[torch.Tensor]:
    """D^l(Q) with Y_l(Q x) = D^l(Q) Y_l(x)."""
    x, w = sphere_rule(2 * l_max)
    y, yq = spherical_harmonics(l_max, x), spherical_harmonics(l_max, x @ rotation.mT)
    return [
        (yq[:, l * l : (l + 1) ** 2].mT * w) @ y[:, l * l : (l + 1) ** 2] for l in range(l_max + 1)
    ]


@pytest.mark.parametrize("order", [3, 4, 5])
def test_invariants_under_rotations_of_the_base(order):
    """Every (sigma, r) term is invariant under O(3) on the base."""
    l_max = 3
    basis = RadialBasis(n_s=2, p_h=1, l_max=l_max)
    g = torch.Generator().manual_seed(60 + order)
    base = _random((4, basis.n_rad, (l_max + 1) ** 2), g)
    chans = pair_channels(l_max) if order == 5 else channels(order, l_max)
    factors = _factors(len(chans), order - 1, 60 + order)
    terms = invariants(base, chans, factors, per_rank=True)
    q, _ = torch.linalg.qr(_random((3, 3), g))
    for rotation in (q * torch.linalg.det(q), -q * torch.linalg.det(q)):
        d = torch.block_diag(*_wigner(l_max, rotation))
        rotated = invariants(base @ d.mT, chans, factors, per_rank=True)
        assert (rotated - terms).abs().max() < 1e-12 * terms.abs().max()


def test_chunks(monkeypatch):
    """One atom per chunk gives the same site sums."""
    base = _base(5, TINY, 6)
    chans = channels(4, TINY.l_max)
    g = torch.Generator().manual_seed(6)
    tensors = [_random((TINY.n_rad,) * 3, g) for _ in chans]
    factors = [[_random((TINY.n_rad, 5), g) for _ in range(3)] for _ in chans]
    pairs = pair_channels(TINY.l_max)
    more = [[_random((TINY.n_rad, 4), g) for _ in range(4)] for _ in pairs]
    a, b = contract(base, chans, tensors), contract_cp(base, chans, factors)
    c = invariants(base, pairs, more, per_rank=True)
    monkeypatch.setattr(contract_module, "_CHUNK", 1)
    assert torch.allclose(contract(base, chans, tensors), a, rtol=1e-14, atol=0)
    assert torch.allclose(contract_cp(base, chans, factors), b, rtol=1e-14, atol=0)
    assert torch.allclose(invariants(base, pairs, more, per_rank=True), c, rtol=1e-14, atol=0)


def test_no_atoms():
    """No atoms: empty outputs and gradient."""
    basis = RadialBasis(l_max=2)
    base = torch.zeros(0, basis.n_rad, 9, dtype=torch.float64, requires_grad=True)
    factors = [[torch.ones(basis.n_rad, 2, dtype=torch.float64)] * 3 for _ in channels(3, 2)]
    site = contract(base, channels(3, 2), load(3, basis)) + contract_cp(
        base, channels(3, 2), factors
    )
    terms = invariants(base, channels(3, 2), factors, per_rank=True)
    (grad,) = torch.autograd.grad(site.sum() + terms.sum(), base)
    assert site.shape == (0,) and terms.shape == (0, 2 * len(factors)) and grad.shape == base.shape


@pytest.mark.slow
def test_contract_chunks_per_channel(monkeypatch):
    """Chunks are sized per channel: 64 atoms are one chunk at l_max 8."""
    g = torch.Generator().manual_seed(9)
    chans = channels(4, 8)
    base = _random((64, 16, 81), g)
    tensors = [_random((16, 16, 16), g) for _ in chans]
    sizes = []
    plain = contract_module.checkpoint
    monkeypatch.setattr(
        contract_module,
        "checkpoint",
        lambda f, b, *a, **k: sizes.append(len(b)) or plain(f, b, *a, **k),
    )
    contract(base, chans, tensors)
    assert sizes == [64] * len(chans)


def test_gradients_first_and_second_order(monkeypatch):
    """gradcheck and gradgradcheck, one atom per chunk."""
    monkeypatch.setattr(contract_module, "_CHUNK", 1)
    basis = RadialBasis(n_s=2, p_h=0, l_max=2)
    g = torch.Generator().manual_seed(4)
    base = _random((2, basis.n_rad, 9), g).requires_grad_()
    chans = [c for c in channels(4, 2) if max(c.degrees) <= 1 or c.degrees == (2, 2, 2)]
    tensors = [_random((2, 2, 2), g).requires_grad_() for _ in chans]
    factors = [[_random((2, 3), g).requires_grad_() for _ in range(3)] for _ in chans]
    leaves = [u for us in factors for u in us]

    def full(b, *t):
        return contract(b, chans, list(t))

    def cp(b, *u):
        return contract_cp(b, chans, [list(u[3 * s : 3 * s + 3]) for s in range(len(chans))])

    pairs = [p for p in pair_channels(2) if p.degrees in ((1, 1, 1, 1), (2, 1, 2, 1))]
    more = [[_random((2, 2), g).requires_grad_() for _ in range(4)] for _ in pairs]

    def pair(b, *u):
        return invariants(b, pairs, [list(u[4 * s : 4 * s + 4]) for s in range(len(pairs))], True)

    cases = ((full, (base, *tensors)), (cp, (base, *leaves)))
    for f, args in (*cases, (pair, (base, *[u for us in more for u in us]))):
        assert torch.autograd.gradcheck(f, args)
        assert torch.autograd.gradgradcheck(f, args)


def test_float32():
    base = _base(6, TINY, 5)
    chans = channels(4, TINY.l_max)
    g = torch.Generator().manual_seed(5)
    tensors = [_random((TINY.n_rad,) * 3, g) for _ in chans]
    factors = [[_random((TINY.n_rad, 4), g) for _ in range(3)] for _ in chans]
    pairs = pair_channels(TINY.l_max)
    more = [[_random((TINY.n_rad, 4), g) for _ in range(4)] for _ in pairs]
    single = pair_channels(TINY.l_max, torch.float32)
    assert single[0].first.dtype == torch.float32
    cases = ((contract, chans, tensors), (contract_cp, chans, factors), (invariants, pairs, more))
    for f, chs, data in (*cases, (invariants, single, more)):
        a, b = f(base, chs, data), f(base.float(), chs, data)
        assert b.dtype == torch.float32
        assert (b.double() - a).abs().max() < 1e-5 * a.abs().max()
