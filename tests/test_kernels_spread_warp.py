"""Tests of spreading in Warp, dualectic.kernels.spread_warp, against kernels.spread on Warp's
CPU device. Skipped without warp."""

import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic import kernels  # noqa: E402
from dualectic.decomposition.basis import RadialBasis  # noqa: E402
from dualectic.kernels import spread, spread_warp  # noqa: E402
from dualectic.model import Dualectic  # noqa: E402
from tests.systems import bulk  # noqa: E402

F64, F32 = torch.float64, torch.float32

# axes shorter than the window wrap the mesh
CASES = [
    (((5, 7, 6), (9, 4, 11)), (8, 14)),
    (((3, 4, 5), (12, 10, 8), (6, 6, 6)), (14, 2, 10)),
]


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def _twin(u, w, shapes, orders):
    return torch.cat(
        [spread.spread(u[k], w, s, p) for k, (s, p) in enumerate(zip(shapes, orders, strict=True))]
    )


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize(("shapes", "orders"), CASES)
def test_equals_twin(shapes, orders, dtype):
    """float64 within 1e-13, float32 within 2e-6."""
    g = torch.Generator().manual_seed(len(shapes))
    u = torch.rand(len(shapes), 13, 3, generator=g, dtype=F64) * 30 - 10
    w = torch.rand(13, generator=g, dtype=F64).to(dtype)
    bound = 1e-13 if dtype == F64 else 2e-6
    with torch.no_grad():
        assert (
            _relative(spread_warp.meshes(u, w, shapes, orders), _twin(u, w, shapes, orders)) < bound
        )
    u, w = u.requires_grad_(), w.requires_grad_()
    mine, twin = spread_warp.meshes(u, w, shapes, orders), _twin(u, w, shapes, orders)
    assert mine.dtype == dtype and mine.shape == twin.shape
    probe = torch.randn(twin.shape, generator=g, dtype=F64).to(dtype)
    got = torch.autograd.grad((mine * probe).sum(), (u, w))
    want = torch.autograd.grad((twin * probe).sum(), (u, w))
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and _relative(a, b) < bound


def test_gradcheck():
    """gradcheck in u and the weights."""
    g = torch.Generator().manual_seed(2)
    u = (torch.rand(2, 4, 3, generator=g, dtype=F64) * 9).requires_grad_()
    w = torch.rand(4, generator=g, dtype=F64).requires_grad_()
    shapes, orders = ((4, 5, 3), (6, 3, 4)), (4, 6)
    assert torch.autograd.gradcheck(lambda a, b: spread_warp.meshes(a, b, shapes, orders), (u, w))


def test_one_launch_per_call(monkeypatch):
    """One launch forward, one backward."""
    calls = []
    original = spread_warp._launch
    monkeypatch.setattr(spread_warp, "_launch", lambda *a: calls.append(a[0].key) or original(*a))
    shapes, orders = CASES[1]
    u = torch.rand(3, 9, 3, dtype=F64, requires_grad=True)
    w = torch.rand(9, dtype=F64, requires_grad=True)
    q = spread_warp.meshes(u, w, shapes, orders)
    assert len(calls) == 1
    q.sum().backward()
    assert len(calls) == 2 and calls[1] != calls[0]
    with torch.no_grad():
        spread_warp.meshes(u, w, shapes, orders)
    assert len(calls) == 3


def test_second_derivatives_are_refused():
    u = torch.rand(1, 5, 3, dtype=F64, requires_grad=True)
    w = torch.rand(5, dtype=F64, requires_grad=True)
    q = spread_warp.meshes(u, w, ((4, 4, 4),), (6,))
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad((q * q).sum(), u, create_graph=True)


def test_int32_bound():
    with pytest.raises(ValueError, match="int32"):
        spread_warp._layout(((2048, 1024, 1024),), (8,), torch.device("cpu"))


def test_model_with_spread():
    """ "warp+spread" against "warp" within 1e-12, float64."""
    x, cell, alpha, _ = bulk(64)
    model = Dualectic(RadialBasis(l_max=2), 2, 16).to(F64)
    model.fused = "warp"
    want = model(x, cell, None, alpha)
    model.fused = "warp+spread"
    assert kernels.extras(model.fused, x.device) == {"spread"}
    got = model(x, cell, None, alpha)
    for a, b in zip(got, want, strict=True):
        assert _relative(a, b) < 1e-12
