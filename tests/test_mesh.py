"""Tests of dualectic.longrange.mesh against the direct reciprocal sums of
dualectic.longrange.fields: fields, ring energies, forces and strain derivatives in float64 and
float32, B-splines, Euler factors, finite differences, translations and mesh planes."""

import itertools
import math

import numpy as np
import pytest
import torch
from scipy.interpolate import BSpline
from torch.utils._python_dispatch import TorchDispatchMode

from dualectic import memory
from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import load
from dualectic.kernels import gather as k1
from dualectic.kernels import spread as spreading
from dualectic.longrange import mesh, meshplan, pair, spectra
from dualectic.longrange.fields import reciprocal_base
from dualectic.longrange.mesh import mesh_base
from dualectic.longrange.rings import ring_energy
from dualectic.systems import padded
from tests.systems import random_packing, reference_systems

F64 = torch.float64
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)
SMALL = RadialBasis(q=2.0, n_s=4, p_h=1, l_max=3)  # widths 0.5, 1, 2, 4: three meshes
L4, L8 = RadialBasis(l_max=4), RadialBasis(l_max=8)


@pytest.fixture(scope="module")
def systems() -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """name -> (positions, weights, cell): periodic reference systems, a padded slab, a triclinic
    cell, an elongated cell and a one-atom cell; all values representable in float32."""
    out = {}
    for name, (x, cell, periodic) in reference_systems(7).items():
        if cell is not None:
            if not all(periodic):
                cell = padded(x, cell, periodic, 5 * 0.5 * L8.q ** (L8.n_s - 1))
            out[name] = (x, torch.ones(x.shape[0], dtype=F64), cell)
    rng = np.random.default_rng(11)
    cell = torch.tensor([[3.3, 0, 0], [1.5, 2.9, 0], [1.6, 0.9, 2.8]], dtype=F64)
    out["triclinic"] = (_packing(rng, cell, 27), 0.5 + torch.from_numpy(rng.random(27)), cell)
    x = random_packing(rng, [2.63, 3.07, 9.41], 76)
    w = 0.5 + torch.from_numpy(rng.random(76))
    out["elongated"] = (x, w, torch.diag(torch.tensor([2.63, 3.07, 9.41], dtype=F64)))
    cell = torch.tensor([[1.13, 0, 0], [0.41, 1.21, 0], [-0.3, 0.37, 1.29]], dtype=F64)
    out["one"] = (torch.tensor([[0.3, 2.1, -1.7]], dtype=F64), torch.tensor([1.4], dtype=F64), cell)
    return {k: tuple(t.float().double() for t in v) for k, v in out.items()}


def _packing(rng: np.random.Generator, cell: torch.Tensor, n: int) -> torch.Tensor:
    """n points uniform in the cell, at least 0.8 apart (minimum image), [n, 3]."""
    images = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=F64) @ cell
    points = torch.empty(0, 3, dtype=F64)
    while points.shape[0] < n:
        p = torch.from_numpy(rng.random(3)) @ cell
        if points.shape[0] == 0 or (points[:, None] - p + images).norm(dim=-1).min() >= 0.8:
            points = torch.cat([points, p[None]])
    return points


def _triclinic(n: int = 14, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in TRICLINIC with weights in [0.5, 1.5], moved up to two cells out of the cell."""
    g = torch.Generator().manual_seed(seed)
    frac = torch.rand(n, 3, generator=g, dtype=F64) + torch.randint(-2, 3, (n, 3), generator=g)
    return frac @ TRICLINIC, 0.5 + torch.rand(n, generator=g, dtype=F64)


def _error(a: torch.Tensor, b: torch.Tensor, l: int | None = None) -> float:
    """max |a - b| over the columns of degree l (all if None), relative to max |b| there."""
    cols = slice(None) if l is None else slice(l * l, (l + 1) ** 2)
    return ((a - b)[..., cols].abs().max() / b[..., cols].abs().max()).item()


def _strained(base_of, positions, cell, strain):
    """base_of(positions, cell) after the symmetric strain (strain + strain^T) / 2 of both."""
    deform = torch.eye(3, dtype=positions.dtype) + (strain + strain.mT) / 2
    return base_of(positions @ deform.mT, cell @ deform.mT)


def _rings(base_of, positions, weights, cell, basis):
    """[(E, dE/dr, dE/d strain)] of E_3, E_4 of the shipped coefficients, in the dtype of
    positions."""
    out = []
    for n in (3, 4):
        x = positions.clone().requires_grad_()
        strain = torch.zeros(3, 3, dtype=positions.dtype, requires_grad=True)
        base = _strained(base_of, x, cell, strain)
        e = ring_energy(base, weights, channels(n, basis.l_max), load(n, basis))
        out.append((e.detach(), *torch.autograd.grad(e, (x, strain))))
    return out


def _rms(a: torch.Tensor) -> torch.Tensor:
    return a.pow(2).mean().sqrt()


def _ring_errors(systems, name, basis, dtype):
    """Errors of E_3, E_4 (relative to the energy), forces (to the RMS force) and strain
    derivatives (to the largest entry): mesh_base in dtype against reciprocal_base in float64."""
    x, w, cell = systems[name]
    exact = _rings(lambda p, c: reciprocal_base(p, w, c, basis), x, w, cell, basis)
    x, w, cell = (t.to(dtype) for t in (x, w, cell))
    approx = _rings(lambda p, c: mesh_base(p, w, c, basis), x, w, cell, basis)
    errors = []
    for (e, f, s), (e1, f1, s1) in zip(exact, approx, strict=True):
        assert e1.dtype == dtype
        force = (_rms(f1.double() - f) / _rms(f)).item() if x.shape[0] > 1 else 0.0
        stress = ((s1.double() - s).abs().max() / s.abs().max()).item()
        errors.append((abs(e1.item() / e.item() - 1), force, stress))
    return [max(column) for column in zip(*errors, strict=True)]


# ---------------------------------------------------------------------------------------------
# splines and Euler factors


@pytest.mark.parametrize("order", [8, 14])
def test_spline_pieces_against_scipy(order: int):
    """Polynomial pieces of M_P and its derivatives to order 8 equal scipy's B-spline on the
    knots 0..P, within 1e-14 of the largest value."""
    c = spectra._spline(order, 8)
    spline = BSpline.basis_element(np.arange(order + 1), extrapolate=False)
    t = np.linspace(0, 0.999, 9)
    for d in range(min(8, order - 1) + 1):
        f = spline.derivative(d) if d else spline
        scale = np.abs(f(np.linspace(0, order, 2001)[1:-1])).max()
        for n in range(order):
            assert np.abs(np.polyval(c[d, n, ::-1], t) - f(t + n)).max() < 1e-14 * scale


@pytest.mark.parametrize("order", [8, 10, 14])
def test_euler_factor_against_poisson_sum(order: int):
    """R_P(m) = sum_n M_P(n) cos(2 pi m (n - P/2) / K) equals sum_j sinc(theta / 2 + pi j)^P,
    theta = 2 pi m / K, within 1e-13, and is positive for even P up to the Nyquist frequency."""
    k = 12
    m = np.arange(-k // 2, k // 2 + 1)
    j = np.arange(-2000, 2001)
    theta = 2 * np.pi * m[:, None] / k + 2 * np.pi * j
    poisson = np.sinc(theta / (2 * np.pi)) ** order
    r = spectra._euler(order, k, m)
    assert np.abs(r - poisson.sum(1)).max() < 1e-13 and r.min() > 0


@pytest.mark.parametrize("order", [10, 14])
def test_float32_weights_are_rounded_float64(order: int):
    """float32 gather weights are the float64 weights rounded; float64 weights match scipy's
    B-spline derivatives within 1e-13."""
    u = 40 * torch.rand(500, 3, generator=torch.Generator().manual_seed(12), dtype=F64)
    g0, w64 = mesh._weights(u, order, 8, F64)
    g1, w32 = mesh._weights(u, order, 8, torch.float32)
    assert torch.equal(g0, g1) and torch.equal(w32, w64.float())
    spline = BSpline.basis_element(np.arange(order + 1), extrapolate=False)
    t = (u - g0).numpy()[..., None] + np.arange(order)
    for d in range(9):
        exact = spline.derivative(d)(t) if d else spline(t)
        assert np.abs(w64[..., d, :].numpy() - exact).max() < 1e-13 * np.abs(exact).max()


def test_odd_order_is_refused():
    positions, weights = _triclinic(3)
    with pytest.raises(ValueError):
        mesh_base(positions, weights, TRICLINIC, SMALL, order=7)


# ---------------------------------------------------------------------------------------------
# fields against the reciprocal sum


@pytest.mark.parametrize(
    ("name", "basis", "bound", "bound_l"),
    [
        ("bulk4", L4, 3e-5, 2e-3),
        ("force32", L8, 3e-4, 1.5e-2),
    ],
)
def test_against_reciprocal_base(systems, name, basis, bound, bound_l):
    """mesh_base equals reciprocal_base within the given bound of the largest |A|, and within
    bound_l per degree."""
    positions, w, cell = systems[name]
    a, b = mesh_base(positions, w, cell, basis), reciprocal_base(positions, w, cell, basis)
    assert a.shape == b.shape and a.dtype == F64
    assert _error(a, b) < bound
    assert max(_error(a, b, l) for l in range(basis.l_max + 1)) < bound_l


def test_triclinic_cell_atoms_outside():
    """Triclinic cell, random weights, atoms outside the cell: mesh_base within 3e-6 of
    reciprocal_base (SMALL basis)."""
    positions, w = _triclinic()
    a = mesh_base(positions, w, TRICLINIC, SMALL)
    assert _error(a, reciprocal_base(positions, w, TRICLINIC, SMALL)) < 3e-6


def test_convergence_in_resolution_and_order(systems):
    """Ring energy errors fall by more than 3 per step in the points per width and in the spline
    order."""
    exact = _exact_rings(systems, "dilute64", L4)
    by_res = [_ring_errors_at(systems, "dilute64", L4, exact, resolution=c) for c in (2, 3, 5)]
    by_order = [_ring_errors_at(systems, "dilute64", L4, exact, order=p) for p in (6, 8, 10)]
    assert all(x > 3 * y for x, y in itertools.pairwise(by_res))
    assert all(x > 3 * y for x, y in itertools.pairwise(by_order))


def _exact_rings(systems, name, basis) -> list[float]:
    """E_3, E_4 from reciprocal_base."""
    x, w, cell = systems[name]
    base = reciprocal_base(x, w, cell, basis)
    return [ring_energy(base, w, channels(n, basis.l_max), load(n, basis)).item() for n in (3, 4)]


def _ring_errors_at(systems, name, basis, exact=None, **settings) -> float:
    """Largest error of E_3, E_4 relative to the ring energy, mesh_base with settings."""
    x, w, cell = systems[name]
    exact = _exact_rings(systems, name, basis) if exact is None else exact
    base = mesh_base(x, w, cell, basis, **settings)
    errors = []
    for n, e in zip((3, 4), exact, strict=True):
        e1 = ring_energy(base, w, channels(n, basis.l_max), load(n, basis))
        errors.append(abs(e1.item() / e - 1))
    return max(errors)


def test_skewed_basis_of_the_lattice(systems):
    """The base depends on the lattice, not on its basis: force32 in a skewed basis (mesh_base
    reduces the cell first) gives the base within 1e-11, E_3, E_4 within 3e-8, RMS forces within
    3e-6 and strain derivatives within 3e-8."""
    positions, _, cell = systems["force32"]
    skewed = torch.tensor([[1.0, 0, 0], [2, 1, 0], [1, 1, 1]], dtype=F64) @ cell
    w = 0.5 + torch.rand(32, generator=torch.Generator().manual_seed(9), dtype=F64)
    a = mesh_base(positions, w, skewed, L8)
    assert _error(a, mesh_base(positions, w, cell, L8), 8) < 1e-11
    exact = _rings(lambda x, c: reciprocal_base(x, w, c, L4), positions, w, skewed, L4)
    approx = _rings(lambda x, c: mesh_base(x, w, c, L4), positions, w, skewed, L4)
    for (e, f, s), (e1, f1, s1) in zip(exact, approx, strict=True):
        assert abs(e1 / e - 1) < 3e-8
        assert _rms(f1 - f) < 3e-6 * _rms(f)
        assert (s1 - s).abs().max() < 3e-8 * s.abs().max()


@pytest.mark.parametrize("eta", [0.4, 2.5])
def test_scaling_in_eta(eta: float):
    """phi^(eta) = eta^(3/2) phi^(1)(eta .): the error at eta equals that of the scaled system at
    eta = 1 (rel 1e-6) and stays below 2e-5."""
    positions, w = _triclinic(8, 1)
    a = mesh_base(positions, w, TRICLINIC, SMALL, eta)
    error = _error(a, reciprocal_base(positions, w, TRICLINIC, SMALL, eta))
    x, cell = eta * positions, eta * TRICLINIC
    scaled = _error(mesh_base(x, w, cell, SMALL), reciprocal_base(x, w, cell, SMALL))
    assert error == pytest.approx(scaled, rel=1e-6) and error < 2e-5


def test_lattice_shifts_and_chunks(monkeypatch):
    """Lattice translations change the base within 1e-12; chunks of a few atoms (memory.BUDGET)
    give the base of one chunk within 1e-13."""
    positions, w = _triclinic(10, 2)
    a = mesh_base(positions, w, TRICLINIC, SMALL)
    shifts = torch.randint(-3, 4, (10, 3), generator=torch.Generator().manual_seed(3))
    moved = positions + shifts.to(F64) @ TRICLINIC
    assert _error(mesh_base(moved, w, TRICLINIC, SMALL), a) < 1e-12
    order = mesh._defaults(SMALL.l_max)[0]
    sizes = []

    def recorded(per_atom: int, device: torch.device) -> int:
        sizes.append(memory.chunk(per_atom, device))
        return sizes[-1]

    for module in (mesh, k1, spreading):
        monkeypatch.setattr(module, "chunk", recorded)
    monkeypatch.setitem(memory.BUDGET, "cpu", 9 * order**3)  # after calls with the default
    for fused in (False, True):
        assert _error(mesh_base(positions, w, TRICLINIC, SMALL, fused=fused), a) < 1e-13
    assert len(sizes) == 6 and max(sizes) < 10  # per path: the spreading, two groups of gathers


@pytest.mark.parametrize(
    ("basis", "energy"), [(L4, 3e-8), pytest.param(L8, 3e-8, marks=pytest.mark.slow)]
)
def test_translation_aliasing(systems, basis, energy):
    """A translation changes the mesh base by 0.2 to 3 times its error against reciprocal_base
    (spline aliasing), and E_3 by less than the given bound."""
    positions, w, cell = systems["bulk4"]
    chans, c = channels(3, basis.l_max), load(3, basis)
    a = mesh_base(positions, w, cell, basis)
    e = ring_energy(a, w, chans, c)
    error = _error(a, reciprocal_base(positions, w, cell, basis))
    g = torch.Generator().manual_seed(4)
    changes, energies = [], []
    for _ in range(4):
        b = mesh_base(positions + torch.rand(3, generator=g, dtype=F64), w, cell, basis)
        changes.append(_error(b, a))
        energies.append(abs(ring_energy(b, w, chans, c) / e - 1).item())
    assert 0.2 * error < max(changes) < 3 * error
    assert max(energies) < energy


# ---------------------------------------------------------------------------------------------
# energies, forces and strain derivatives, float64 and float32

NAMES = ["bulk4", "bulk6", "force32", "dilute64", "dilute27", "slab5x3", "triclinic", "elongated"]
CASES = [(n, b) for b in (L4, L8) for n in [*NAMES, "one"]]
FAST64 = {("bulk4", 4), ("force32", 8), ("one", 8)}
FAST32 = {("dilute27", 8), ("slab5x3", 4)}


def _marked(cases, fast):
    return [
        pytest.param(n, b, marks=() if (n, b.l_max) in fast else pytest.mark.slow) for n, b in cases
    ]


@pytest.mark.parametrize(("name", "basis"), _marked(CASES, FAST64))
def test_ring_energies_forces_stress(systems, name, basis):
    """E_3, E_4, forces and strain derivatives from mesh_base against reciprocal_base in float64:
    energy 1e-6, RMS force 1e-4, strain 3e-6."""
    e, f, s = _ring_errors(systems, name, basis, F64)
    assert e < 1e-6 and f < 1e-4 and s < 3e-6


@pytest.mark.parametrize(
    ("name", "basis"), _marked([*CASES, ("cube512", L4), ("cube512", L8)], FAST32)
)
def test_float32(systems, name, basis):
    """float32 in, float32 out, against reciprocal_base in float64: energy 1e-6, RMS force 1e-4,
    strain 3e-6."""
    if name == "cube512":
        x = random_packing(np.random.default_rng(8), [8.0] * 3, 512)
        systems = {name: (x, torch.ones(512, dtype=F64), 8 * torch.eye(3, dtype=F64))}
    e, f, s = _ring_errors(systems, name, basis, torch.float32)
    assert e < 1e-6 and f < 1e-4 and s < 3e-6


@pytest.mark.slow
@pytest.mark.parametrize(("basis", "orders"), [(L4, (8, 10)), (L8, (12, 14))])
def test_spline_order_rule(systems, basis, orders):
    """The default spline order brings the energies within 1e-6; one order lower does not."""
    errors = [_ring_errors_at(systems, "dilute27", basis, order=p) for p in orders]
    assert errors[0] > 1e-6 > errors[1]


# ---------------------------------------------------------------------------------------------
# derivatives


@pytest.mark.parametrize("fused", [False, True])
def test_gradients_against_finite_differences(fused: bool):
    """Derivatives of a random contraction of the base in positions, weights, strain and eta
    against central differences (h = 1e-5), by autograd and by the fused gather adjoint: rel
    1e-7, abs 5e-8."""
    positions, w = _triclinic(5, 5)
    probe = torch.randn(5, SMALL.n_rad, 16, generator=torch.Generator().manual_seed(6), dtype=F64)

    def f(x, weights, strain, eta):
        def base_of(p, c):
            return mesh_base(p, weights, c, SMALL, eta, fused=fused)

        return (_strained(base_of, x, TRICLINIC, strain) * probe).sum()

    x = positions.clone().requires_grad_()
    wr = w.clone().requires_grad_()
    strain = torch.zeros(3, 3, dtype=F64, requires_grad=True)
    eta = torch.tensor(1.15, dtype=F64, requires_grad=True)
    grads = torch.autograd.grad(f(x, wr, strain, eta), (x, wr, strain, eta))
    h = 1e-5
    zero = torch.zeros(3, 3, dtype=F64)
    with torch.no_grad():
        for i, a in ((0, 0), (3, 2)):
            step = torch.zeros_like(positions)
            step[i, a] = h
            fd = (f(positions + step, w, zero, 1.15) - f(positions - step, w, zero, 1.15)) / (2 * h)
            assert grads[0][i, a].item() == pytest.approx(fd.item(), rel=1e-7, abs=5e-8)
        step = torch.zeros_like(w)
        step[2] = h
        fd = (f(positions, w + step, zero, 1.15) - f(positions, w - step, zero, 1.15)) / (2 * h)
        assert grads[1][2].item() == pytest.approx(fd.item(), rel=1e-7, abs=5e-8)
        for a, b in ((0, 0), (0, 2), (1, 1)):
            step = torch.zeros(3, 3, dtype=F64)
            step[a, b] = h
            fd = (f(positions, w, step, 1.15) - f(positions, w, -step, 1.15)) / (2 * h)
            assert grads[2][a, b].item() == pytest.approx(fd.item(), rel=1e-7, abs=5e-8)
        fd = (f(positions, w, zero, 1.15 + h) - f(positions, w, zero, 1.15 - h)) / (2 * h)
        assert grads[3].item() == pytest.approx(fd.item(), rel=1e-7, abs=5e-8)


def test_filtered_adjoint():
    """spectra._filtered against the same expression under autograd: values (1e-14), first
    derivatives (1e-13), gradcheck, a Hessian-vector product (1e-12) and gradgradcheck of the
    real projection. Five meshes in two runs, laid out run by run, rung by rung."""
    fine, order = (6, 5, 8), 10
    layout = (
        ((6, 5, 8), ((0.5, 0), (0.5, 1))),
        ((4, 3, 4), ((1.3, 0), (0.9, 2))),
        ((4, 4, 6), ((1.1, 0), (1.0, 1))),
        ((2, 3, 4), ((1.7, 0),)),
        ((3, 2, 2), ((0.8, 1),)),
    )
    g = torch.Generator().manual_seed(12)
    q = torch.randn(6, 5, 5, generator=g, dtype=torch.complex128).requires_grad_()
    inverse = torch.eye(3, dtype=F64) / 2.5 + 0.05 * torch.randn(3, 3, generator=g, dtype=F64)
    inverse.requires_grad_()
    volume = torch.tensor(15.0, dtype=F64, requires_grad=True)
    m = torch.cartesian_prod(*(torch.fft.fftfreq(k, 1 / k) for k in fine[:2]), torch.arange(5.0))

    def twin(q, inverse, volume):
        k2 = (2 * math.pi * m.double() @ inverse.mT).square().sum(-1)
        k2 = torch.where(k2 > 0, k2, 1.0)
        runs = {}
        for shape, rungs in layout:
            (i0, f0), (i1, f1), (i2, f2) = (
                spectra._axis(shape[a], fine[a], a == 2, order) for a in range(3)
            )
            index = torch.as_tensor(((i0[:, None, None] * 5 + i1[:, None]) * 5 + i2).ravel())
            factor = math.prod(shape) * f0[:, None, None] * f1[:, None] * f2
            factor = torch.as_tensor(factor.ravel()).index_fill(0, torch.tensor([0]), 0.0)
            s, p = torch.tensor(rungs, dtype=F64).T[..., None]
            k = k2.index_select(0, index)
            filt = torch.exp(-0.5 * s * s * k + p * k.log())
            y = q.flatten().index_select(0, index) * (filt * (factor / volume))  # [R, points]
            runs.setdefault(len(rungs), []).append(y)
        return torch.cat([torch.cat(ys, 1).flatten() for ys in runs.values()])

    def mine(q, inverse, volume):
        return spectra._filtered(q, inverse, volume, fine, layout, order)

    inputs = (q, inverse, volume)
    probe = torch.randn(twin(*inputs).shape, generator=g, dtype=torch.complex128)
    first = [torch.autograd.grad((f(*inputs) * probe).real.sum(), inputs) for f in (mine, twin)]
    assert torch.allclose(mine(*inputs), twin(*inputs), rtol=1e-14, atol=0)
    for a, b in zip(*first, strict=True):
        assert torch.allclose(a, b, rtol=1e-13, atol=1e-13 * b.abs().max().item())
    assert torch.autograd.gradcheck(mine, inputs)
    real = (torch.view_as_real(q.detach()).requires_grad_(), inverse, volume)
    assert torch.autograd.gradgradcheck(
        lambda q, i, v: (mine(torch.view_as_complex(q), i, v) * probe).real.sum(), real
    )
    v = (torch.randn(q.shape, generator=g, dtype=torch.complex128), torch.randn(3, 3, generator=g))
    second = []
    for f in (mine, twin):
        d = torch.autograd.grad((f(*inputs) * probe).real.sum(), inputs, create_graph=True)
        s = (d[0] * v[0].conj()).real.sum() + (d[1] * v[1].double()).sum() + d[2]
        second.append(torch.autograd.grad(s, inputs))
    for a, b in zip(*second, strict=True):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12 * b.abs().max().item())


def test_fields_of_runs():
    """spectra._fields splits the layout of _filtered into the inverse FFT of each mesh's block,
    bit for bit; the backward pass concatenates the expected number of times."""
    layout = (
        ((6, 5, 8), ((0.5, 0), (0.5, 1))),
        ((4, 3, 4), ((1.3, 0), (0.9, 2))),
        ((4, 4, 6), ((1.1, 0), (1.0, 1))),
        ((2, 3, 4), ((1.7, 0),)),
        ((3, 2, 2), ((0.8, 1),)),
    )
    sizes = [s[0] * s[1] * (s[2] // 2 + 1) for s, _ in layout]
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2 * sum(sizes[:3]) + sum(sizes[3:]), generator=g, dtype=torch.complex128)
    head, tail = x.split([2 * sum(sizes[:3]), sum(sizes[3:])])
    rows = head.view(2, -1).split(sizes[:3], 1) + tail.split(sizes[3:])
    for f, y, (s, rungs) in zip(spectra._fields(x, layout), rows, layout, strict=True):
        assert torch.equal(f, torch.fft.irfftn(y.reshape(len(rungs), s[0], s[1], -1), s=s))
    cats = []

    class Cats(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            cats.append(func is torch.ops.aten.cat.default)
            return func(*args, **(kwargs or {}))

    x.requires_grad_()
    for some, expected in ((layout, 2), (layout[:1] + layout[3:], 1)):
        size = sum(len(r) * s[0] * s[1] * (s[2] // 2 + 1) for s, r in some)
        fields, cats[:] = spectra._fields(x[:size], some), []
        with Cats():
            torch.autograd.grad(sum(f.sum() for f in fields), x)
        assert sum(cats) == expected


def test_second_derivatives():
    """gradgradcheck in positions and cell with a fixed output gradient and eps 1e-5 (atol 1e-7,
    rtol 1e-5)."""
    positions, w = _triclinic(3, 7)
    probe = torch.randn(3, SMALL.n_rad, 16, generator=torch.Generator().manual_seed(8), dtype=F64)

    def f(x, cell):
        return (mesh_base(x, w, cell, SMALL) * probe).sum()

    # the mesh shapes are step functions of the cell: 1.07 keeps |a| / spacing off the integers
    inputs = (positions.clone().requires_grad_(), (1.07 * TRICLINIC).requires_grad_())
    grad = torch.tensor(0.7, dtype=F64, requires_grad=True)
    assert torch.autograd.gradgradcheck(f, inputs, (grad,), eps=1e-5, atol=1e-7, rtol=1e-5)


def test_continuity_across_mesh_planes():
    """An atom crossing a mesh plane: one-sided differences over 1e-7 on both sides agree with
    the gradient (rel 1e-5) on every mesh."""
    cell = 3 * torch.eye(3, dtype=F64)
    order, c = mesh._defaults(SMALL.l_max)
    lengths = cell.norm(dim=1).tolist()
    shapes = {meshplan._shape(lengths, max(1 / 6, s / c))[0] for s, _ in SMALL.rungs()}
    planes = (1.0, 0.75)
    assert shapes == {18, 15, 8, 4} and order % 2 == 0
    assert all(any((k * x / 3).is_integer() for x in planes) for k in shapes)
    positions, w = _triclinic(6, 9)
    positions = positions @ torch.linalg.inv(TRICLINIC) @ cell
    probe = torch.randn(6, SMALL.n_rad, 16, generator=torch.Generator().manual_seed(2), dtype=F64)

    def f(x):
        return (mesh_base(x, w, cell, SMALL) * probe).sum()

    for plane in planes:
        x = positions.clone()
        x[0, 0] = plane
        x.requires_grad_()
        g = torch.autograd.grad(f(x), x)[0][0, 0]
        with torch.no_grad():
            for side in (1, -1):
                step = torch.zeros_like(positions)
                step[0, 0] = side * 1e-7
                fd = side * (f(x + step) - f(x)) / 1e-7
                assert fd.item() == pytest.approx(g.item(), rel=1e-5)


class _HostReads(TorchDispatchMode):
    """Counts host-data tensor creations (aten.lift_fresh) and host reads
    (aten._local_scalar_dense) while not paused."""

    def __init__(self):
        super().__init__()
        self.count, self.paused = 0, False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        reads = (torch.ops.aten.lift_fresh.default, torch.ops.aten._local_scalar_dense.default)
        self.count += func in reads and not self.paused
        return func(*args, **(kwargs or {}))


def test_host_reads_and_caches(monkeypatch: pytest.MonkeyPatch):
    """After a first call on a mesh shape, a call on a slightly strained cell reads no host data
    outside meshplan.plan; tables are built outside inference mode; the caches are bounded, the
    mesh-sized ones to two mesh shapes (k1 layouts: four)."""
    caches = [
        mesh._samples,
        mesh._scales,
        spectra._spectra,
        spectra._powers,
        spectra._quadratic,
        mesh._coefficients,
        mesh._columns,
        mesh._onb,
        mesh._mean,
        meshplan.counts,
        meshplan._matrix,
        pair._tables,
        k1._layout,
    ]
    assert all(c.cache_info().maxsize is not None for c in caches)
    assert spectra._spectra.cache_info().maxsize == 2 and pair._tables.cache_info().maxsize == 2
    assert k1._layout.cache_info().maxsize == 4
    for c in caches:
        c.cache_clear()
    x, w = _triclinic(10, 4)

    def run(cell: torch.Tensor) -> None:
        y, c = x.clone().requires_grad_(), cell.clone().requires_grad_()
        for fused in (False, True):
            torch.autograd.grad(mesh_base(y, w, c, SMALL, 0.9, fused=fused).sum(), (y, c))
        torch.autograd.grad(pair.mesh_pair_energy(y, w, c, 0.9), (y, c))

    with torch.inference_mode():
        mesh_base(x, w, 1.21 * TRICLINIC, SMALL, 0.9)
        pair.mesh_pair_energy(x, w, 1.21 * TRICLINIC, 0.9)
    run(1.21 * TRICLINIC)
    reads, plans = _HostReads(), []

    plan = meshplan.plan

    def paused(*args):
        reads.paused = True
        plans.append(plan(*args))
        reads.paused = False
        return plans[-1]

    monkeypatch.setattr(meshplan, "plan", paused)
    with reads:
        run(1.21 * 1.001 * TRICLINIC)
    assert reads.count == 0 and len(plans) == 3
    spacings = [max(1 / 6, s / mesh._defaults(3)[1]) for s, _ in SMALL.rungs()]
    shapes = [meshplan.plan(c * TRICLINIC, 0.9, spacings)[1] for c in (1.21, 1.21 * 1.001)]
    assert shapes[0] == shapes[1]


class _Operations(TorchDispatchMode):
    """Counts the operations that are not views."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += not func.is_view
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("l_max, bound", [(4, 5e-15), (8, 3e-13)])
def test_operators_of_all_meshes_from_one_evaluation(l_max: int, bound: float):
    """_operators(cell^-1) * _scales equals _operators of cell^-1 diag(K) per mesh within bound
    of the largest entry, is block diagonal, and costs as many operations for one mesh as for
    four."""
    inverse = torch.linalg.inv(1.21 * TRICLINIC).requires_grad_()
    shapes = ((36, 32, 40), (24, 20, 27), (12, 10, 15), (5, 6, 8))
    ops = mesh._operators(inverse, l_max) * mesh._scales(shapes, l_max, inverse.device)
    degree = torch.cat([torch.full((2 * l + 1,), l) for l in range(l_max + 1)])
    columns = torch.cat([torch.full((math.comb(l + 2, 2),), l) for l in range(l_max + 1)])
    for op, shape in zip(ops.detach(), shapes, strict=True):
        twin = mesh._operators(inverse.detach() * torch.tensor(shape, dtype=F64), l_max)
        assert ((op - twin).abs() <= bound * twin.abs().max()).all()
        assert (op[degree[:, None] != columns] == 0).all()
    counts = []
    for some in (shapes[:1], shapes):
        with _Operations() as count:
            m = mesh._operators(inverse, l_max) * mesh._scales(some, l_max, inverse.device)
            torch.autograd.grad(m.sum(), inverse)
        counts.append(count.count)
    assert counts[0] == counts[1]


def test_plan_passed_in():
    """A plan passed in by the caller gives the same values bit for bit and gradients within
    1e-15 of the largest entry."""
    x, w = _triclinic(10, 4)
    cell = (1.21 * TRICLINIC).requires_grad_()
    reduced, shapes = meshplan.plan(cell, 0.9, [*mesh.spacings(SMALL), pair.SPACING])
    a = mesh_base(x, w, cell, SMALL, 0.9, plan=(reduced, shapes[:-1]))
    b = pair.mesh_pair_energy(x, w, cell, 0.9, plan=(reduced, shapes[-1:]))
    (grad,) = torch.autograd.grad(a.sum() + b, cell)
    c, d = mesh_base(x, w, cell, SMALL, 0.9), pair.mesh_pair_energy(x, w, cell, 0.9)
    assert torch.equal(a, c) and torch.equal(b, d)
    (twin,) = torch.autograd.grad(c.sum() + d, cell)
    assert torch.allclose(grad, twin, rtol=0, atol=1e-15 * twin.abs().max().item())


def test_plan_margin():
    """Margin 0 gives the plan bit for bit; a margin takes the shapes of the longer cell with the
    reduction of the cell itself."""
    spacings = [*mesh.spacings(SMALL), pair.SPACING]
    cell = 1.21 * TRICLINIC
    reduced, shapes = meshplan.plan(cell, 0.9, spacings)
    zero, wide, longer = (
        meshplan.plan(cell * f, 0.9, spacings, m) for f, m in ((1, 0), (1, 0.05), (1.05, 0))
    )
    assert torch.equal(zero[0], reduced) and zero[1] == shapes
    assert torch.equal(wide[0], reduced) and wide[1] == longer[1] != shapes


def test_volume_without_error_check():
    """meshplan.volume against |det|: values 6e-15, first derivatives 1e-15, second 1.5e-13 of
    the largest entry; no host read in the backward pass."""
    g = torch.Generator().manual_seed(9)
    cells = [torch.randn(3, 3, generator=g, dtype=F64) for _ in range(20)]
    for cell in [*cells, TRICLINIC.flip(0)]:
        results = []
        for f in (meshplan.volume, lambda c: torch.linalg.det(c).abs()):
            c = cell.clone().requires_grad_()
            (d,) = torch.autograd.grad(f(c), c, create_graph=True)
            results.append((f(c), d, torch.autograd.grad(d.square().sum(), c)[0]))
        for (a, b), bound in zip(zip(*results, strict=True), (6e-15, 1e-15, 1.5e-13), strict=True):
            assert ((a - b).abs() <= bound * b.abs().max()).all()
    checks = []

    class Checks(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            checks.append(func is torch.ops.aten._linalg_check_errors.default)
            return func(*args, **(kwargs or {}))

    counts = []
    for f in (meshplan.volume, torch.linalg.det):
        c, checks[:] = TRICLINIC.clone().requires_grad_(), []
        with Checks():
            (d,) = torch.autograd.grad(f(c), c, create_graph=True)
            torch.autograd.grad(d.sum(), c)
        counts.append(sum(checks))
    assert counts == [0, 1]
