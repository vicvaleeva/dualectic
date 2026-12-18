"""Tests of the spectral sums of the pair term in Warp, dualectic.kernels.pair_warp, against
the autograd route of longrange.pair on Warp's CPU backend. Skipped without warp."""

import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic.kernels import pair_warp  # noqa: E402
from dualectic.longrange import pair  # noqa: E402
from dualectic.longrange.rings import pair_energy  # noqa: E402

F64 = torch.float64
TRICLINIC = torch.tensor([[11.0, 0.0, 0.0], [3.0, 9.5, 0.0], [-2.0, 1.5, 13.1]], dtype=F64)
CUBE = 9.37 * torch.eye(3, dtype=F64)  # mesh (25, 25, 25): odd axes


def _system(cell: torch.Tensor, n: int = 30) -> tuple:
    g = torch.Generator().manual_seed(n)
    x = torch.rand(n, 3, generator=g, dtype=F64) @ cell
    return x, 0.5 + torch.rand(n, generator=g, dtype=F64)


@pytest.mark.parametrize("cell", [TRICLINIC, CUBE], ids=["triclinic", "odd"])
def test_energy_and_gradients_equal_the_autograd_route(cell):
    """Energy and gradients in positions, weights, cell and eta within 1e-13."""
    x, w = _system(cell)
    leaves = [t.clone().requires_grad_() for t in (x, w, cell, torch.tensor(0.4, dtype=F64))]
    out = []
    for kernel in (False, True):
        e = pair.mesh_pair_energy(*leaves, kernel=kernel)
        out.append((e.detach(), *torch.autograd.grad(e, leaves)))
    for a, b in zip(*out, strict=True):
        assert (a - b).abs().max() <= 1e-13 * b.abs().max()


def test_against_the_reciprocal_sum():
    """The kernel route gives rings.pair_energy of the cell."""
    x, w = _system(TRICLINIC)
    found = pair.mesh_pair_energy(x, w, TRICLINIC, 0.4, kernel=True)
    assert abs(float(found / pair_energy(x, w, 0.4, TRICLINIC) - 1)) < 1e-9


def test_no_grad_and_second_derivative():
    """Without gradients the sums agree; create_graph backward raises."""
    x, w = _system(CUBE)
    with torch.no_grad():
        a = pair.mesh_pair_energy(x, w, CUBE, 0.4, kernel=True)
        b = pair.mesh_pair_energy(x, w, CUBE, 0.4)
    assert a.grad_fn is None and abs(float(a / b - 1)) < 1e-13
    x = x.requires_grad_()
    e = pair.mesh_pair_energy(x, w, CUBE, 0.4, kernel=True)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad(e, x, create_graph=True)


def test_spectrum_of_another_mesh_raises():
    """A half spectrum that is not of the mesh raises ValueError."""
    q_hat = torch.zeros(4, 4, 3, 2, dtype=F64)
    with pytest.raises(ValueError, match="is not of mesh"):
        pair_warp.sums(q_hat, torch.eye(3, dtype=F64), (4, 4, 6), 14)


def test_version_floor(monkeypatch):
    """An old Warp raises RuntimeError naming both versions."""
    monkeypatch.setattr(wp, "__version__", "1.13.4")
    with pytest.raises(RuntimeError, match=r"warp-lang >= 1\.14, found 1\.13\.4"):
        pair_warp._require()
