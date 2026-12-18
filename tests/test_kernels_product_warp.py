"""Tests of the ACE product stage in Warp, dualectic.kernels.product_warp, against
shortrange.ace.sites on Warp's CPU device. Skipped without warp."""

import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic import kernels  # noqa: E402
from dualectic.kernels import product_warp  # noqa: E402
from dualectic.longrange.stack import first_order  # noqa: E402
from dualectic.shortrange.ace import ACE, sites  # noqa: E402
from dualectic.shortrange.neighbours import neighbour_list  # noqa: E402

F64, F32 = torch.float64, torch.float32
CELL = torch.tensor([[6.0, 0.0, 0.0], [1.0, 5.5, 0.0], [-0.5, 0.7, 6.2]], dtype=F64)
CUTOFF = 4.0


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def _ace(l_max: int, nu_max: int, dtype: torch.dtype, n_species: int = 2, rank: int = 2) -> ACE:
    return ACE(n_species, 3, 4, l_max, nu_max, rank, CUTOFF, torch.Generator().manual_seed(5)).to(
        dtype
    )


def _base(seed: int, n: int, ace: ACE, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """A random base [n, K, (l_max + 1)^2] and species."""
    g = torch.Generator().manual_seed(seed)
    shape = (n, ace.embedding.shape[1], (ace.l_max + 1) ** 2)
    base = torch.randn(shape, generator=g, dtype=F64).to(dtype)
    return base, torch.randint(0, ace.embedding.shape[0], (n,), generator=g)


def _system(seed: int, n: int, n_species: int):
    """n atoms in CELL with their edges within CUTOFF."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 3, generator=g, dtype=F64) @ CELL
    species = torch.randint(0, n_species, (n,), generator=g)
    return x, species, CELL.clone(), neighbour_list(x, CELL, CUTOFF)


EQUALS_CASES = [(0, 2, F64), (1, 1, F64), (2, 4, F64), (4, 3, F64), (3, 4, F32)]


@pytest.mark.parametrize(("l_max", "nu_max", "dtype"), EQUALS_CASES)
def test_equals_twin(l_max: int, nu_max: int, dtype):
    """Values and gradients in base, factors and readout: float64 within 1e-13, float32 5e-6."""
    ace = _ace(l_max, nu_max, dtype)
    base, species = _base(l_max + nu_max, 17, ace, dtype)
    base.requires_grad_()
    inputs = [base, ace.readout, *ace.factors]
    weights = torch.linspace(-1, 2, 17, dtype=dtype)
    results = []
    for fn in (product_warp.sites, None):
        if fn is None:
            site, log_alpha = sites(base, species, ace.channels, ace.factors, ace.readout)
        else:
            site, log_alpha = fn(base, species, list(ace.factors), ace.readout)
        loss = (weights * site).sum() + log_alpha.exp().sum()
        results.append([site, log_alpha, *torch.autograd.grad(loss, inputs)])
    bound = 1e-13 if dtype == F64 else 5e-6
    for a, b in zip(*results, strict=True):
        assert a.dtype == dtype and a.shape == b.shape and _relative(a, b) < bound
    with torch.no_grad():
        got = product_warp.sites(base, species, list(ace.factors), ace.readout)
    for a, b in zip(got, results[1][:2], strict=True):
        assert _relative(a, b) < bound


def test_chunks_and_no_atoms(monkeypatch):
    """Chunks of 2 atoms give the gradients of one chunk; no atoms give empty results."""
    ace = _ace(2, 4, F64)
    base, species = _base(6, 7, ace, F64)
    inputs = [base.requires_grad_(), ace.readout, *ace.factors]
    results = []
    per_atom = product_warp._per_atom(product_warp._setup(base, ace.readout, inputs[2:])[3])
    for size in (2**27, 2 * per_atom):
        monkeypatch.setattr(product_warp, "CHUNK", size)
        site, log_alpha = product_warp.sites(base, species, list(ace.factors), ace.readout)
        results.append([site, *torch.autograd.grad((site * log_alpha).sum(), inputs)])
    assert all(_relative(a, b) < 1e-13 for a, b in zip(*results, strict=True))
    none = product_warp.sites(base[:0], species[:0], list(ace.factors), ace.readout)
    assert [len(x) for x in none] == [0, 0]


def test_gradcheck():
    """gradcheck in base, factors and readout."""
    ace = _ace(2, 4, F64)
    base, species = _base(3, 4, ace, F64)
    u = [t.detach().clone().requires_grad_() for t in ace.factors]
    w = ace.readout.detach().clone().requires_grad_()

    def fn(a, w, *u):
        return product_warp.sites(a, species, list(u), w)

    assert torch.autograd.gradcheck(fn, (base.requires_grad_(), w, *u))


def test_one_launch_per_call_and_pruned_gradients(monkeypatch):
    """One launch forward, one backward; parameter gradients only when asked; no create_graph."""
    calls = []
    original = product_warp._launch
    monkeypatch.setattr(product_warp, "_launch", lambda *a: calls.append(a) or original(*a))
    ace = _ace(2, 3, F64)
    base, species = _base(4, 10, ace, F64)
    base.requires_grad_()
    site, log_alpha = product_warp.sites(base, species, list(ace.factors), ace.readout)
    assert len(calls) == 1
    torch.autograd.grad(site.sum() + log_alpha.sum(), base)
    assert len(calls) == 2 and calls[1][0].key != calls[0][0].key
    assert calls[1][-2] == 0  # no invariants without the gradient of the readout
    site, _ = product_warp.sites(base, species, list(ace.factors), ace.readout)
    site.sum().backward()
    assert calls[3][-2] == 1
    assert all(p.grad is not None for p in (ace.readout, *ace.factors))
    site, _ = product_warp.sites(base, species, list(ace.factors), ace.readout)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad((site * site).sum(), base, create_graph=True)


def test_shapes_and_extras(monkeypatch):
    """Inconsistent readout rejected; "+product" is an extra of every base; without the engine
    query of torch a clear RuntimeError."""
    ace = _ace(2, 3, F64)
    base, species = _base(5, 3, ace, F64)
    with pytest.raises(ValueError, match="readout"):
        product_warp.sites(base, species, list(ace.factors), ace.readout[:, 1:])
    with monkeypatch.context() as m:
        m.delattr(torch._C, "_will_engine_execute_node")
        with pytest.raises(
            RuntimeError, match='"product" needs torch._C._will_engine_execute_node'
        ):
            product_warp.sites(base, species, list(ace.factors), ace.readout)
    cpu = torch.device("cpu")
    assert kernels.extras("warp+ace+product", cpu) == {"ace", "product"}
    assert kernels.resolve("auto+product", cpu, F64, 2) == (True, True)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_ace_and_parameter_gradients(dtype):
    """ACE with product equals the plain path: values, positions, cell and parameter gradients."""
    ace = _ace(3, 3, dtype)
    x, species, cell, edges = _system(5, 30, 2)
    x, cell = x.to(dtype).requires_grad_(), cell.to(dtype).requires_grad_()
    inputs = [x, cell, *ace.parameters()]
    results = []
    for fused, product in ((False, False), ("warp", True), (False, True)):
        site, log_alpha = ace(x, species, cell, edges, fused, product=product)
        loss = site.sum() + log_alpha.exp().sum()
        results.append([site, log_alpha, *torch.autograd.grad(loss, inputs)])
    bound = 1e-12 if dtype == F64 else 2e-5
    for want, *got in zip(*results, strict=True):
        assert all(_relative(a, want) < bound for a in got)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_energies_in_one_pass(monkeypatch, dtype):
    """energy_only inside first_order(inputs_only=True): the site energies and their base
    gradient of the two-pass route, no log polarisabilities, no parameter gradients; elsewhere
    both outputs as before."""
    ace = _ace(3, 4, dtype)
    base, species = _base(8, 9, ace, dtype)
    base.requires_grad_()
    weights = torch.linspace(-1, 2, 9, dtype=dtype)
    args = (base, species, list(ace.factors), ace.readout)
    site, log_alpha = product_warp.sites(*args, energy_only=True)
    assert log_alpha is not None
    (want,) = torch.autograd.grad((weights * site).sum(), base)
    bound = 1e-13 if dtype == F64 else 5e-6
    per_atom = product_warp._per_atom(product_warp._setup(base, ace.readout, args[2])[3])
    for size in (2**27, 2 * per_atom):
        monkeypatch.setattr(product_warp, "CHUNK", size)
        with first_order(inputs_only=True):
            one, none = product_warp.sites(*args, energy_only=True)
            got = torch.autograd.grad((weights * one).sum(), [base, ace.readout], allow_unused=True)
            with torch.no_grad():
                plain, _ = product_warp.sites(*args, energy_only=True)
        assert none is None and got[1] is None and one.dtype == dtype
        assert _relative(one, site) < bound and _relative(got[0], want) < bound
        assert _relative(plain, site) < bound
    with first_order(inputs_only=True):
        one, _ = product_warp.sites(*args, energy_only=True)
        with pytest.raises(RuntimeError, match="first derivatives only"):
            torch.autograd.grad((one * one).sum(), base, create_graph=True)
        empty, none = product_warp.sites(base[:0], species[:0], *args[2:], energy_only=True)
        assert len(empty) == 0 and none is None
    with first_order():
        assert product_warp.sites(*args, energy_only=True)[1] is not None


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("kinds", ["mixed", "sorted", "one", "absent"])
def test_both_outputs_in_one_pass(monkeypatch, dtype, kinds):
    """Inside first_order(inputs_only=True) both outputs and their base gradient of the two-pass
    route, for atoms in any order of species, in chunks, and for a species without atoms."""
    ace = _ace(3, 4, dtype, n_species=3)
    base, species = _base(8, 11, ace, dtype)
    species = {
        "mixed": species,
        "sorted": species.sort().values,
        "one": torch.full_like(species, 1),
        "absent": species.clamp(max=1) * 2,
    }[kinds]
    base.requires_grad_()
    weights = torch.linspace(-1, 2, 22, dtype=dtype).view(11, 2)
    args = (base, species, list(ace.factors), ace.readout)
    want = torch.stack(product_warp.sites(*args), 1)
    (want_g,) = torch.autograd.grad((weights * want).sum(), base)
    bound = 1e-13 if dtype == F64 else 5e-6
    per_atom = product_warp._per_atom(product_warp._setup(base, ace.readout, args[2])[3])
    for size in (2**27, 4 * per_atom, 2 * per_atom, per_atom):
        monkeypatch.setattr(product_warp, "CHUNK", size)
        with first_order(inputs_only=True):
            got = torch.stack(product_warp.sites(*args), 1)
            grads = torch.autograd.grad(
                (weights * got).sum(), [base, *ace.factors], allow_unused=True
            )
        assert got.dtype == dtype and all(g is None for g in grads[1:])
        assert _relative(got, want) < bound and _relative(grads[0], want_g) < bound
    unsorted = bool((species[1:] < species[:-1]).any())
    assert (product_warp._groups(species, 3)[0] is not None) == unsorted
    species.add_(0)  # a new version: read again
    assert product_warp._groups(species, 3)[2] == torch.bincount(species, minlength=3).tolist()


@pytest.mark.parametrize("long_range", [False, True])
def test_model_forces_only_and_one_pass(monkeypatch, long_range):
    """Dualectic.forward with stress=False gives the energy and forces of the full call bit for
    bit and no stress; the one-pass product stage equals the two-pass route."""
    from dualectic.decomposition.basis import RadialBasis
    from dualectic.model import Dualectic

    ace = _ace(2, 3, F64, n_species=2)
    fused = "warp+ace+spread+product+rings+pair"
    model = Dualectic(RadialBasis(l_max=4), n_max=3, ace=ace, long_range=long_range, fused=fused)
    x, species, cell, edges = _system(3, 20, 2)
    e, f, s = model(x, cell, species, edges=edges)
    e0, f0, s0 = model(x, cell, species, edges=edges, stress=False)
    assert s is not None and s0 is None and torch.equal(e, e0) and torch.equal(f, f0)
    monkeypatch.setattr(product_warp, "inputs_only", lambda: False)  # two passes
    e1, f1, s1 = model(x, cell, species, edges=edges)
    assert _relative(e1, e) < 1e-13 and _relative(f1, f) < 1e-12 and _relative(s1, s) < 1e-12
    model.fused = False
    e2, f2, _ = model(x, cell, species, edges=edges, stress=False)
    assert _relative(e2, e) < 1e-12 and _relative(f2, f) < 1e-10
