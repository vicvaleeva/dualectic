"""Tests of K1 in Warp, dualectic.kernels.gather_warp, against mesh._gather and kernels.gather on
Warp's CPU backend. Skipped without warp."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

wp = pytest.importorskip("warp")

from dualectic.decomposition.angular import channels  # noqa: E402
from dualectic.decomposition.basis import RadialBasis  # noqa: E402
from dualectic.decomposition.coefficients import load  # noqa: E402
from dualectic.kernels import gather as torch_kernel  # noqa: E402
from dualectic.kernels import gather_warp  # noqa: E402
from dualectic.longrange import mesh  # noqa: E402
from dualectic.longrange.rings import ring_energy  # noqa: E402

F64, F32 = torch.float64, torch.float32


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def _operators(h: torch.Tensor, l_max: int, dtype: torch.dtype) -> list[torch.Tensor]:
    """The operators M^(l) of mesh._operators as a list."""
    return [m.contiguous() for m in mesh._blocks(mesh._operators(h, l_max).to(dtype), l_max)]


def _torch_kernel(u, field, shape, order, ops):
    """kernels.gather on one mesh with the operators as a list."""
    return torch_kernel.gather(u[None], field, (shape,), order, torch.block_diag(*ops)[None])[0]


# (l_max, spline order, mesh shape, rungs, dtype): axes shorter than the window, which wraps up to
# three times
CASES = [(4, 14, (5, 3, 17), 3, F64), (8, 14, (6, 16, 5), 2, F32)]


@pytest.mark.parametrize(("l_max", "order", "shape", "r", "dtype"), CASES)
def test_equals_twins(l_max: int, order: int, shape: tuple[int, int, int], r: int, dtype):
    """Values and gradients of <V, probe> in u, field and operators, alone and together, against
    mesh._gather and kernels.gather; 11 atoms, negative u included. float64 within 1e-13, float32
    within 2e-6, relative."""
    g = torch.Generator().manual_seed(4 + l_max + order)
    u = torch.rand(11, 3, generator=g, dtype=F64) * torch.tensor([40.0, 30.0, 20.0]) - 15
    field = torch.randn(int(np.prod(shape)), r, generator=g, dtype=F64).to(dtype)
    h = torch.randn(3, 3, generator=g, dtype=F64)
    ops = _operators(h, l_max, dtype)
    probe = torch.randn(11, r, (l_max + 1) ** 2, generator=g, dtype=F64).to(dtype)
    bound = 1e-13 if dtype == F64 else 2e-6
    twins = (mesh._gather, _torch_kernel)
    with torch.no_grad():
        mine = gather_warp.gather(u, field, shape, order, ops)
        for twin in twins:
            assert _relative(mine, twin(u, field, shape, order, ops)) < bound
    for chosen in ([0], [1], [2], [0, 1, 2]):
        results = []
        for fn in (gather_warp.gather, *twins):
            inputs = [u.clone(), field.clone(), [m.clone() for m in ops]]
            leaves = [t for i in chosen for t in (inputs[i] if i == 2 else [inputs[i]])]
            for t in leaves:
                t.requires_grad_()
            v = fn(inputs[0], inputs[1], shape, order, inputs[2])
            results.append((v.detach(), *torch.autograd.grad((v * probe).sum(), leaves)))
        for twin in results[1:]:
            for a, b in zip(results[0], twin, strict=True):
                assert a.dtype == b.dtype and _relative(a, b) < bound


SHAPES = ((4, 13, 7), (5, 3, 17), (9, 6, 11))  # all non-cubic; the first two shorter than P - 1


def _blocks(l_max: int) -> torch.Tensor:
    """1 on the diagonal blocks M^(l) of an operator [(l_max + 1)^2, n], else 0."""
    return torch.block_diag(
        *[torch.ones(2 * l + 1, (l + 1) * (l + 2) // 2) for l in range(l_max + 1)]
    )


def _meshes_inputs(n: int, l_max: int, r: int, dtype, seed: int, shapes=SHAPES):
    """u [M, n, 3] with far atoms (|u| up to 3e5), a cluster in one cell and a repeated atom;
    fields [points, R], block-diagonal ops [M, (l_max + 1)^2, n], and a probe, in dtype."""
    g = torch.Generator().manual_seed(seed)
    m = len(shapes)
    u = torch.rand(m, n, 3, generator=g, dtype=F64) * 40 - 15
    u[:, : n // 3] += torch.randint(-3, 4, (m, 1, 3), generator=g) * 1e5
    u[:, n // 3 : 2 * n // 3] = 2 + 0.2 * u[:, n // 3 : 2 * n // 3] / 40
    u[:, -1] = u[:, 0]
    points = sum(int(np.prod(s)) for s in shapes)
    fields = torch.randn(points, r, generator=g, dtype=F64).to(dtype)
    ops = mesh._operators(torch.randn(m, 3, 3, generator=g, dtype=F64), l_max).to(dtype)
    probe = torch.randn(m, n, r, (l_max + 1) ** 2, generator=g, dtype=F64).to(dtype)
    return u, fields, ops, probe


def _strided(u, fields, ops) -> tuple[torch.Tensor, ...]:
    """The same values as strided views: u offset in a larger tensor, column-major fields,
    operators with column stride 2."""
    pad = torch.zeros_like(u[:1])
    wide = torch.stack([ops, torch.zeros_like(ops)], -1).flatten(-2)
    return torch.cat([pad, u, pad])[1:-1], fields.mT.contiguous().mT, wide[..., ::2]


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize(("l_max", "order"), [(0, 6), (4, 10), (6, 12)])
def test_meshes_equal_twin(l_max: int, order: int, dtype):
    """meshes on three meshes against kernels.gather.gather with strided inputs: values and
    gradients, float64 within 1e-13, float32 within 2e-6."""
    n = 12
    *inputs, probe = _meshes_inputs(n, l_max, 2, dtype, 10 * l_max + n)
    u, fields, ops = _strided(*inputs)
    assert u.storage_offset() > 0 and not fields.is_contiguous() and ops.stride(-1) == 2
    bound = 1e-13 if dtype == F64 else 2e-6
    with torch.no_grad():
        mine = gather_warp.meshes(u, fields, SHAPES, order, ops)
        twin = torch_kernel.gather(u, fields, SHAPES, order, ops)
    assert mine.shape == (3, n, 2, (l_max + 1) ** 2) and _relative(mine, twin) < bound
    mask = _blocks(l_max).to(dtype)
    for chosen in ([0], [1], [2], [0, 1, 2]):
        results = []
        for fn in (gather_warp.meshes, torch_kernel.gather):
            leaves = [t.clone().requires_grad_(i in chosen) for i, t in enumerate(inputs)]
            x, f, o = _strided(*leaves)
            v = fn(x, f, SHAPES, order, o)
            grads = torch.autograd.grad((v * probe).sum(), [leaves[i] for i in chosen])
            grads = [g * mask if i == 2 else g for i, g in zip(chosen, grads, strict=True)]
            results.append([v.detach(), *grads])
        for a, b in zip(*results, strict=True):
            assert a.dtype == b.dtype and _relative(a, b) < bound


def test_meshes_gradcheck():
    """gradcheck of meshes in u, fields and operators (off-block gradient zero), float64."""
    shapes = ((3, 4, 5), (2, 3, 7))
    u, fields, ops, _ = _meshes_inputs(4, 2, 2, F64, 3, shapes)
    u = u.frac() + torch.tensor([1.0, -2.0, 3.0], dtype=F64)  # away from the knots
    inputs = tuple(t.requires_grad_() for t in (u, fields, ops))
    assert torch.autograd.gradcheck(
        lambda x, f, o: gather_warp.meshes(x, f, shapes, 6, o), inputs, atol=1e-9, rtol=1e-7
    )


def test_shared_points():
    """An atom repeated k times: field gradient k times one atom's, equal values per copy."""
    shape, order = (3, 4, 5), 6
    g = torch.Generator().manual_seed(2)
    u = torch.rand(1, 1, 3, generator=g, dtype=F64) * 10
    fields = torch.randn(60, 3, generator=g, dtype=F64, requires_grad=True)
    ops = mesh._operators(torch.eye(3, dtype=F64), 2)[None]
    one, many = (
        gather_warp.meshes(u.expand(1, k, 3), fields, (shape,), order, ops) for k in (1, 7)
    )
    assert _relative(many, one.expand_as(many)) < 1e-15
    (g1,), (g7,) = (torch.autograd.grad(v.sum(), fields) for v in (one, many))
    assert _relative(g7, 7 * g1) < 1e-14


def test_one_launch_per_call(monkeypatch):
    """meshes launches one kernel and converts four tensors (mesh table cached), five when it
    keeps its moments; the backward launches one more, eleven conversions in all."""
    leaves = [t.requires_grad_() for t in _meshes_inputs(5, 2, 2, F64, 1)[:3]]
    gather_warp.meshes(*leaves[:2], SHAPES, 10, leaves[2])  # builds the table
    counts = {"launch": 0, "from_torch": 0}
    for name in counts:
        real = getattr(wp, name)

        def counted(*a, real=real, name=name, **k):
            counts[name] += 1
            return real(*a, **k)

        monkeypatch.setattr(wp, name, counted)
    v = gather_warp.meshes(*leaves[:2], SHAPES, 10, leaves[2])
    assert counts == {"launch": 1, "from_torch": 5}
    torch.autograd.grad(v.sum(), leaves)
    assert counts == {"launch": 2, "from_torch": 11}


def test_second_derivatives_are_refused():
    """A create_graph backward raises."""
    g = torch.Generator().manual_seed(9)
    u = (10 * torch.rand(5, 3, generator=g, dtype=F64)).requires_grad_()
    field = torch.randn(4 * 5 * 6, 1, generator=g, dtype=F64)
    ops = _operators(torch.eye(3, dtype=F64), 2, F64)
    v = gather_warp.gather(u, field, (4, 5, 6), 10, ops)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad((v * v).sum(), u, create_graph=True)


@pytest.mark.parametrize("n", [1, 6])
def test_views(n: int):
    """Strided inputs and an expanded cotangent give the results of contiguous inputs; one atom;
    inference mode."""
    g = torch.Generator().manual_seed(n)
    shape, order = (5, 6, 7), 10
    u = torch.rand(n, 3, generator=g, dtype=F64) * 30 - 15
    field = torch.randn(int(np.prod(shape)), 3, generator=g, dtype=F64)
    ops = _operators(torch.randn(3, 3, generator=g, dtype=F64), 4, F64)
    results = []
    for strided in (False, True):
        leaves = [u.clone(), field.clone(), *(m.clone() for m in ops)]
        for t in leaves:
            t.requires_grad_()
        x, f, *o = leaves
        if strided:
            x, f, *o = (t.mT.contiguous().mT for t in (x, f, *o))
            assert not f.is_contiguous() and not o[1].is_contiguous()
        v = gather_warp.gather(x, f, shape, order, o)
        # the cotangent of sum() reaches the backward expanded (stride 0)
        results.append((v.detach(), *torch.autograd.grad(v.sum(), leaves)))
    for a, b in zip(*results, strict=True):
        assert _relative(a, b) < 1e-15
    with torch.inference_mode():
        assert _relative(gather_warp.gather(u, field, shape, order, ops), results[0][0]) < 1e-15


def _system() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """14 atoms in a triclinic cell, some moved out by up to two lattice vectors, weights in
    [0.5, 1.5]; float32-representable."""
    g = torch.Generator().manual_seed(1)
    cell = 1.07 * torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)
    frac = torch.rand(14, 3, generator=g, dtype=F64) + torch.randint(-2, 3, (14, 3), generator=g)
    w = 0.5 + torch.rand(14, generator=g, dtype=F64)
    return tuple(t.float().double() for t in (frac @ cell, w, cell))


def _energy(x, w, cell, basis: RadialBasis, fused: bool, dtype) -> tuple[torch.Tensor, ...]:
    """Base and E_3 of the shipped coefficients, forces and strain derivative."""
    x = x.to(dtype).requires_grad_()
    strain = torch.zeros(3, 3, dtype=dtype, requires_grad=True)
    deform = torch.eye(3, dtype=dtype) + (strain + strain.mT) / 2
    w = w.to(dtype)
    base = mesh.mesh_base(x @ deform.mT, w, cell.to(dtype) @ deform.mT, basis, fused=fused)
    e = ring_energy(base, w, channels(3, basis.l_max), load(3, basis, dtype))
    return base.detach(), e.detach(), *torch.autograd.grad(e, (x, strain))


@pytest.mark.parametrize(
    ("l_max", "dtype"), [(4, F32), pytest.param(8, F64, marks=pytest.mark.slow)]
)
def test_mesh_base_end_to_end(monkeypatch, l_max: int, dtype):
    """mesh_base(fused=True) with gather_warp.meshes patched in against the plain path. float64:
    within max(1e-13, ten times the plain path's change under a one-ulp move). float32: E_3,
    forces and strain within 8e-7, 6e-5, 2e-5, and the base within three times the plain path's
    error against float64."""
    basis = RadialBasis(l_max=l_max)
    x, w, cell = _system()
    plain = _energy(x, w, cell, basis, False, dtype)
    monkeypatch.setattr(mesh, "kernel", SimpleNamespace(gather=gather_warp.meshes))
    fused = _energy(x, w, cell, basis, True, dtype)
    if dtype == F64:
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(5), dtype=F64)
        moved = _energy(x * (1 + 2e-16 * noise), w, cell, basis, False, dtype)
        for a, b, c in zip(fused, plain, moved, strict=True):
            assert _relative(a, b) < max(1e-13, 10 * _relative(c, b))
    else:
        (b1, e1, f1, s1), (b0, e0, f0, s0) = fused, plain
        rms = f0.double().pow(2).mean().sqrt()
        assert abs(e1.item() / e0.item() - 1) < 8e-7 and _relative(s1, s0) < 2e-5
        assert ((f1 - f0).abs().max() / rms).item() < 6e-5
        exact = _energy(x, w, cell, basis, False, F64)[0]
        assert _relative(b1, exact) < 3 * _relative(b0, exact)


def test_kernel_names_and_version_floor(monkeypatch):
    """Each (spline order, l_max, dtype) has its own stable kernel names; meshes of 2^31 points
    or more and a Warp below the floor are refused."""
    names = {
        (o, l, d): [k.key for k in (gather_warp._kernel(o, l, d), *gather_warp._reusing(o, l, d))]
        for o in (10, 14)
        for l in (2, 4)
        for d in (F64, F32)
    }
    assert names[10, 2, F64] == [f"k1{c}_p10_l2_float64" for c in "fms"]
    assert len({k for keys in names.values() for k in keys}) == 3 * len(names)
    with pytest.raises(ValueError, match="int32, got 2147483648 points"):
        gather_warp._layout(((2**11, 2**10, 2**9), (2**10, 2**10, 2**10)), torch.device("cpu"))
    monkeypatch.setattr(wp, "__version__", "1.13.4")
    with pytest.raises(RuntimeError, match=r"warp-lang >= 1\.14, found 1\.13\.4"):
        gather_warp._require()
