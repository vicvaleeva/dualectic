"""Tests of the ACE edge stage in Warp, dualectic.kernels.edges_warp, against
shortrange.ace.edge_sums on Warp's CPU device. Skipped without warp."""

import numpy as np
import pytest
import torch
from ase import Atoms

wp = pytest.importorskip("warp")

from dualectic.calculator import Calculator  # noqa: E402
from dualectic.decomposition.basis import RadialBasis  # noqa: E402
from dualectic.kernels import edges_warp  # noqa: E402
from dualectic.model import Dualectic  # noqa: E402
from dualectic.shortrange.ace import ACE, edge_sums  # noqa: E402
from dualectic.shortrange.neighbours import neighbour_list  # noqa: E402
from tests.systems import bulk  # noqa: E402

F64, F32 = torch.float64, torch.float32
CELL = torch.tensor([[6.0, 0.0, 0.0], [1.0, 5.5, 0.0], [-0.5, 0.7, 6.2]], dtype=F64)
CUTOFF = 4.0


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def _system(seed: int, n: int, n_species: int, periodic: bool, skin: float = 0.0):
    """n atoms in CELL or a cluster, with shuffled edges within CUTOFF + skin."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 3, generator=g, dtype=F64) @ CELL
    species = torch.randint(0, n_species, (n,), generator=g)
    cell = CELL.clone() if periodic else None
    i, j, s = neighbour_list(x, cell, CUTOFF + skin)
    order = torch.randperm(len(i), generator=g)
    return x, species, cell, (i[order], j[order], s[order])


EQUALS_CASES = [(*c, True, d) for d in (F64, F32) for c in [(0, 1), (2, 3), (4, 2), (8, 3)]]
EQUALS_CASES += [(2, 3, False, F64)]


@pytest.mark.parametrize(("l_max", "n_species", "periodic", "dtype"), EQUALS_CASES)
def test_equals_twin(l_max: int, n_species: int, periodic: bool, dtype):
    """Values and gradients: float64 within 1e-13, float32 within 5e-6."""
    x, species, cell, edges = _system(l_max, 20, n_species, periodic, skin=1.0)
    x = x.to(dtype).requires_grad_()
    cell = None if cell is None else cell.to(dtype).clone().requires_grad_()
    args = (species, cell, edges, n_species, 5, l_max, CUTOFF)
    mine, twin = edges_warp.edge_sums(x, *args), edge_sums(x, *args)
    bound = 1e-13 if dtype == F64 else 5e-6
    assert mine.dtype == dtype and mine.shape == twin.shape and _relative(mine, twin) < bound
    probe = torch.randn(twin.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    inputs = (x,) if cell is None else (x, cell)
    got = torch.autograd.grad((mine * probe.to(dtype)).sum(), inputs)
    want = torch.autograd.grad((twin * probe.to(dtype)).sum(), inputs)
    for a, b in zip(got, want, strict=True):
        assert _relative(a, b) < bound
    with torch.no_grad():
        assert _relative(edges_warp.edge_sums(x, *args), twin) < bound


def test_gradcheck():
    """gradcheck in positions and cell."""
    x, species, cell, edges = _system(3, 6, 2, True)
    x, cell = x.requires_grad_(), cell.clone().requires_grad_()
    fn = lambda a, c: edges_warp.edge_sums(a, species, c, edges, 2, 3, 3, CUTOFF)  # noqa: E731
    assert torch.autograd.gradcheck(fn, (x, cell))


def test_no_edges_and_beyond_the_cutoff():
    """Edges at or beyond the cutoff give exact zeros and zero gradients."""
    x = torch.tensor([[0.0, 0.0, 0.0], [CUTOFF, 0.0, 0.0]], dtype=F64, requires_grad=True)
    species = torch.tensor([0, 1])
    none = tuple(torch.zeros(0, dtype=torch.int64) for _ in range(2))
    p = edges_warp.edge_sums(
        x, species, None, (*none, torch.zeros(0, 3, dtype=torch.int64)), 2, 3, 2, CUTOFF
    )
    assert torch.equal(p, torch.zeros(4, 3, 9, dtype=F64))
    cell = 2 * CUTOFF * torch.eye(3, dtype=F64).requires_grad_()
    edges = (
        torch.tensor([0, 1, 0]),
        torch.tensor([1, 0, 0]),
        torch.tensor([[0, 0, 0]] * 2 + [[1, 0, 0]]),
    )
    p = edges_warp.edge_sums(x, species, cell, edges, 2, 3, 2, CUTOFF)
    grads = torch.autograd.grad(p.sum(), (x, cell))
    for t in (p, *grads):
        assert torch.equal(t, torch.zeros_like(t))


def test_one_launch_per_call_and_no_second_derivatives(monkeypatch):
    calls = []
    original = edges_warp._launch
    monkeypatch.setattr(edges_warp, "_launch", lambda *a: calls.append(a[0].key) or original(*a))
    x, species, cell, edges = _system(4, 10, 2, True)
    x = x.requires_grad_()
    p = edges_warp.edge_sums(x, species, cell, edges, 2, 4, 2, CUTOFF)
    assert len(calls) == 1
    (g,) = torch.autograd.grad((p * p).sum(), x)
    assert len(calls) == 2 and calls[1] != calls[0]
    p = edges_warp.edge_sums(x, species, cell, edges, 2, 4, 2, CUTOFF)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad((p * p).sum(), x, create_graph=True)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_ace_and_parameter_gradients(dtype):
    """ACE with "warp" equals the plain path, parameter gradients included."""
    ace = ACE(2, 4, 4, 3, 3, 2, CUTOFF, torch.Generator().manual_seed(5)).to(dtype)
    x, species, cell, edges = _system(5, 30, 2, True)
    x, cell = x.to(dtype).requires_grad_(), cell.to(dtype).clone().requires_grad_()
    inputs = [x, cell, *ace.parameters()]
    results = []
    for fused in (False, "warp"):
        site, log_alpha = ace(x, species, cell, edges, fused)
        loss = site.sum() + log_alpha.exp().sum()
        results.append([site, log_alpha, *torch.autograd.grad(loss, inputs)])
    bound = 1e-12 if dtype == F64 else 2e-5
    for a, b in zip(*results, strict=True):
        assert _relative(a, b) < bound


def _atoms(n: int) -> Atoms:
    x, cell, _, species = bulk(n)
    return Atoms(
        [["C", "H"][s] for s in species.tolist()], positions=x.numpy(), cell=cell.numpy(), pbc=True
    )


@pytest.mark.parametrize("dtype", [F64, F32])
def test_model_and_capture_with_extras(dtype):
    """ "warp+ace+spread" against "warp": 1e-12 (float64), 8e-7, 6e-5, 2e-5 (float32); capture
    against eager."""
    ace = ACE(2, 4, 4, 2, 3, 2, CUTOFF, torch.Generator().manual_seed(5))
    model = Dualectic(RadialBasis(l_max=2), 4, 16, ace).to(dtype)
    x, cell, _, species = bulk(64)
    x, cell = x.to(dtype), cell.to(dtype)
    edges = neighbour_list(x, cell, CUTOFF)
    out = {}
    for fused in ("warp", "warp+ace+spread"):
        model.fused = fused
        out[fused] = model(x, cell, species, None, edges=edges)
    for a, b in zip(*out.values(), strict=True):
        assert _relative(a, b) < (1e-12 if dtype == F64 else 1e-5)
    e, f, _ = model(x, cell, species, None, create_graph=True, edges=edges)
    assert f.requires_grad
    steps = {}
    rng = np.random.default_rng(0)
    moves = [rng.normal(scale=0.01, size=(64, 3)) for _ in range(3)]
    for capture in (False, True):
        calc, atoms, steps[capture] = (
            Calculator(model, species=["C", "H"], capture=capture),
            _atoms(64),
            [],
        )
        if capture:
            calc.replay.margin = 0.0  # the plan of the cell itself, as the eager calculator
        for move in moves:
            atoms.positions = atoms.positions + move
            calc.calculate(atoms, ["energy", "forces", "stress"])
            steps[capture].append(
                [np.asarray(calc.results[k]) for k in ("energy", "forces", "stress")]
            )
    for a, b in zip(steps[True], steps[False], strict=True):
        for u, v in zip(a, b, strict=True):
            assert np.abs(u - v).max() <= (1e-12 if dtype == F64 else 1e-5) * np.abs(v).max()
