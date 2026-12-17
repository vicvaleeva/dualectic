"""Tests of K1, dualectic.kernels.gather, against mesh._gather under autograd."""

import numpy as np
import pytest
import torch

from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import load
from dualectic.kernels.gather import _numbers, _pad, gather
from dualectic.longrange import mesh
from dualectic.longrange.mesh import mesh_base
from dualectic.longrange.rings import ring_energy
from tests.systems import random_packing

F64, F32 = torch.float64, torch.float32
L2, L4, L8 = RadialBasis(l_max=2), RadialBasis(l_max=4), RadialBasis(l_max=8)
# 1.07 keeps |a| / spacing off the integers, where mesh shapes jump
TRICLINIC = 1.07 * torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)


def _cell(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(positions, weights in [0.5, 1.5], cell), float32-representable: 14 atoms in a triclinic
    cell (some outside it), 27 atoms in a cube of edge 3, 8 atoms in a cube of edge 6."""
    g = torch.Generator().manual_seed(1)
    if name == "triclinic":
        frac = torch.rand(14, 3, generator=g, dtype=F64) + torch.randint(
            -2, 3, (14, 3), generator=g
        )
        x, cell = frac @ TRICLINIC, TRICLINIC
    else:
        edge, n = (3.0, 27) if name == "cubic" else (6.0, 8)
        x = random_packing(np.random.default_rng(2), [edge] * 3, n)
        cell = edge * torch.eye(3, dtype=F64)
    w = 0.5 + torch.rand(len(x), generator=g, dtype=F64)
    return tuple(t.float().double() for t in (x, w, cell))


def _derivatives(x, w, cell, basis, fused: bool, dtype=F64):
    """The base and the gradients in positions, weights, cell and eta of sum(base * probe +
    base^2 / 2)."""
    leaves = [t.to(dtype).requires_grad_() for t in (x, w, cell, torch.tensor(1.1, dtype=F64))]
    a = mesh_base(*leaves[:3], basis, leaves[3], fused=fused)
    probe = torch.randn(a.shape, generator=torch.Generator().manual_seed(3), dtype=F64).to(dtype)
    return a.detach(), *torch.autograd.grad((a * probe + a * a / 2).sum(), leaves)


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


SLOW = pytest.mark.slow
CASES = [("triclinic", L2), ("triclinic", L4), ("cubic", L4), ("dilute", L4), ("triclinic", L8)]
CASES += [pytest.param(n, L8, marks=SLOW) for n in ("cubic", "dilute")]


@pytest.mark.parametrize(("name", "basis"), CASES)
def test_equals_twin_float64(name: str, basis: RadialBasis):
    """Base and gradients, fused against twin in float64: within max(1e-13, ten times the twin's
    change under a one-ulp move of the positions)."""
    x, w, cell = _cell(name)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(5), dtype=F64)
    plain = _derivatives(x, w, cell, basis, fused=False)
    moved = _derivatives(x * (1 + 2e-16 * noise), w, cell, basis, fused=False)
    fused = _derivatives(x, w, cell, basis, fused=True)
    for a, b, c in zip(fused, plain, moved, strict=True):
        assert _relative(a, b) < max(1e-13, 10 * _relative(c, b))


def _ring(x, w, cell, basis, fused: bool, dtype):
    """E_3 of the shipped coefficients, its forces and strain derivative, in dtype."""
    x = x.to(dtype).requires_grad_()
    strain = torch.zeros(3, 3, dtype=dtype, requires_grad=True)
    deform = torch.eye(3, dtype=dtype) + (strain + strain.mT) / 2
    w = w.to(dtype)
    base = mesh_base(x @ deform.mT, w, cell.to(dtype) @ deform.mT, basis, fused=fused)
    e = ring_energy(base, w, channels(3, basis.l_max), load(3, basis, dtype))
    return e.detach(), *torch.autograd.grad(e, (x, strain))


def _errors(a, b) -> tuple[float, float, float]:
    """(E, forces, strain derivative) errors: energy relative to E, forces to the RMS force,
    strain to its largest entry."""
    (e1, f1, s1), (e0, f0, s0) = a, b
    rms = f0.double().pow(2).mean().sqrt()
    return abs(e1.item() / e0.item() - 1), ((f1 - f0).abs().max() / rms).item(), _relative(s1, s0)


@pytest.mark.parametrize(
    ("name", "basis"),
    [
        *((n, L4) for n in ("triclinic", "cubic", "dilute")),
        pytest.param("triclinic", L8, marks=SLOW),
    ],
)
def test_equals_twin_float32(name: str, basis: RadialBasis):
    """float32 E_3, forces and strain, fused against twin, within 8e-7, 6e-5, 2e-5; on the dilute
    cell within three times the twin's error against float64."""
    x, w, cell = _cell(name)
    twin, fused = (_ring(x, w, cell, basis, f, F32) for f in (False, True))
    if name != "dilute":
        assert np.less(_errors(fused, twin), (8e-7, 6e-5, 2e-5)).all()
    else:
        exact = _ring(x, w, cell, basis, False, F64)
        assert np.less(_errors(fused, exact), np.multiply(3, _errors(twin, exact))).all()


@pytest.mark.parametrize("dtype", [F64, F32])
def test_uneven_chunks_and_partial_gradients(dtype: torch.dtype):
    """The kernel against mesh._gather per mesh: two meshes of two fields, chunks of 3, 3, 3, 1
    atoms, meshes smaller than the stencil (window wraps), l_max 4, P = 10; values and gradients
    in u, fields and operators, alone and together, and without autograd."""
    g = torch.Generator().manual_seed(4)
    shapes, order = ((4, 13, 7), (6, 3, 5)), 10
    u = torch.rand(2, 10, 3, generator=g, dtype=F64) * torch.tensor([40.0, 30.0, 20.0]) - 15
    fields = torch.randn(4 * 13 * 7 + 6 * 3 * 5, 2, generator=g, dtype=F64).to(dtype)
    ops = mesh._operators(torch.randn(2, 3, 3, generator=g, dtype=F64), 4).to(dtype)
    probe = torch.randn(2, 10, 2, 25, generator=g, dtype=F64).to(dtype)
    blocks = mesh._samples(4, torch.device("cpu"))[2].mT.to(dtype)
    bound = 1e-13 if dtype == F64 else 2e-6

    def twin(u, fields, shapes, order, ops):
        parts = fields.split([int(np.prod(s)) for s in shapes])
        return torch.stack(
            [
                mesh._gather(u[m], parts[m], shapes[m], order, mesh._blocks(ops[m], 4))
                for m in range(len(shapes))
            ]
        )

    with torch.no_grad():
        assert (
            _relative(gather(u, fields, shapes, order, ops, 3), twin(u, fields, shapes, order, ops))
            < bound
        )
    for chosen in ([0], [1], [2], [0, 1, 2]):
        results = []
        for fn in (twin, lambda *a: gather(*a, size=3)):
            inputs = [t.clone() for t in (u, fields, ops)]
            leaves = [inputs[i].requires_grad_() for i in chosen]
            v = fn(inputs[0], inputs[1], shapes, order, inputs[2])
            grads = torch.autograd.grad((v * probe).sum(), leaves)
            results.append(
                (
                    v.detach(),
                    *(g * (blocks if i == 2 else 1) for i, g in zip(chosen, grads, strict=True)),
                )
            )
        for a, b in zip(*results, strict=True):
            assert _relative(b, a) < bound


def test_padding():
    """Padding at i holds the point (i - P + 1) mod K of its mesh, also when the stencil wraps
    more than once; exact."""
    g = torch.Generator().manual_seed(7)
    shapes, order, r = ((1, 5, 3), (2, 3, 17)), 10, 2
    fields = torch.randint(-9, 10, (sum(int(np.prod(s)) for s in shapes), r), generator=g).double()
    pad, at = _pad(fields, shapes, order), 0
    for shape, field in zip(shapes, fields.split([int(np.prod(s)) for s in shapes]), strict=True):
        big = [k + order - 1 for k in shape]
        i = [(torch.arange(n) - order + 1) % k for n, k in zip(big, shape, strict=True)]
        wrapped = field.view(*shape, r)[
            i[0][:, None, None], i[1][None, :, None], i[2][None, None, :]
        ]
        assert torch.equal(pad[at : at + int(np.prod(big))].view(*big, r), wrapped)
        at += int(np.prod(big))
    assert at == len(pad)


def test_second_derivatives_are_refused():
    """A create_graph backward through the fused gather raises."""
    x, w, cell = _cell("triclinic")
    x.requires_grad_()
    e = (mesh_base(x, w, cell, L2, fused=True) ** 2).sum()
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.autograd.grad(e, x, create_graph=True)


def test_forces_and_stress_against_finite_differences():
    """Forces and strain derivative of E_3 on the fused base against five-point differences (h =
    1e-4), float64, l_max 4, triclinic cell."""
    x, w, cell = _cell("triclinic")
    chans, coef = channels(3, 4), load(3, L4)

    def energy(positions, strain):
        deform = torch.eye(3, dtype=F64) + (strain + strain.mT) / 2
        base = mesh_base(positions @ deform.mT, w, cell @ deform.mT, L4, fused=True)
        return ring_energy(base, w, chans, coef)

    def difference(f, step):
        return (8 * (f(step) - f(-step)) - (f(2 * step) - f(-2 * step))) / (12 * h)

    _, f, s = _ring(x, w, cell, L4, True, F64)
    h, zero = 1e-4, torch.zeros(3, 3, dtype=F64)
    with torch.no_grad():
        for i, a in ((0, 0), (5, 1), (13, 2)):
            step = torch.zeros_like(x)
            step[i, a] = h
            fd = difference(lambda d: energy(x + d, zero), step)
            assert f[i, a].item() == pytest.approx(fd.item(), rel=1e-8, abs=1e-9)
        for a, b in ((0, 0), (0, 2), (1, 1)):
            step = torch.zeros(3, 3, dtype=F64)
            step[a, b] = h
            fd = difference(lambda d: energy(x, d), step)
            assert s[a, b].item() == pytest.approx(fd.item(), rel=1e-8, abs=1e-9)


def test_flat_numbers_in_int64():
    """Flat indices pass 2^31 without wrapping and are int32 below."""
    index = torch.tensor([2**28 + 5, 3], dtype=torch.int32)
    flat = _numbers(index, 16, (2**28 + 6) * 16)
    assert flat.tolist() == [i * 16 + r for i in (2**28 + 5, 3) for r in range(16)]
    assert flat.dtype == torch.int64 and _numbers(index[1:], 16, 64).dtype == torch.int32
