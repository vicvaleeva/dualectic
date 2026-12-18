"""Tests of dualectic.model: the long-range part against rings and pseudo-MBD, invariances,
derivatives, the ACE coupling, scaling in eta, float32 and the fused kernels. Angstrom and eV."""

import itertools
import math

import pytest
import torch
from torch.func import functional_call

import dualectic.kernels.gather
import dualectic.longrange.rings
from dualectic.decomposition import compress
from dualectic.decomposition.angular import channel_labels, channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.decomposition.coefficients import load
from dualectic.longrange.fields import cluster_base
from dualectic.longrange.mesh import mesh_base
from dualectic.longrange.rings import kappa, long_range_energy, pair_energy, ring_energy
from dualectic.model import ALPHA, ETA, OMEGA0, Dualectic
from dualectic.reference import coupling_matrices, energy, ring_sums
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import neighbour_list
from dualectic.systems import padded

F64 = torch.float64
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64) / ETA
L2, L4, L8 = RadialBasis(l_max=2), RadialBasis(l_max=4), RadialBasis(l_max=8)
TAYLOR = 1 / torch.arange(2, 5, dtype=F64)


def _triclinic(n: int = 14, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in TRICLINIC, density 0.8 eta^3, alpha = ALPHA w, w in [0.5, 1.5]."""
    g = torch.Generator().manual_seed(seed)
    shifts = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=F64) @ TRICLINIC
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) @ TRICLINIC
        if all((p - q + shifts).norm(dim=-1).min() >= 0.8 / ETA for q in points):
            points.append(p)
    return torch.stack(points), ALPHA * (0.5 + torch.rand(n, generator=g, dtype=F64))


def _cluster(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in a cube, density eta^3, alpha = ALPHA w, w in [0.5, 1.5]."""
    g = torch.Generator().manual_seed(seed)
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) * n ** (1 / 3)
        if all((p - q).norm() >= 0.8 for q in points):
            points.append(p)
    return torch.stack(points) / ETA, ALPHA * (0.5 + torch.rand(n, generator=g, dtype=F64))


def _systems() -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """(positions, alpha, cell) of the triclinic cell and of a 20-atom cluster."""
    return [(*_triclinic(), TRICLINIC), (*_cluster(20, 3), None)]


def _ace(seed: int, n_species: int = 2) -> ACE:
    """A small ACE (l_max 2, order 3, cutoff 4 Angstrom)."""
    return ACE(n_species, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(seed))


def _species(n: int, seed: int) -> torch.Tensor:
    return torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(seed))


def _orders(model: Dualectic, positions, cell, alpha) -> torch.Tensor:
    """-(omega0 kappa_n / (2 pi)) E_n, n = 2, 3, 4."""
    out = []
    for i in range(3):
        with torch.no_grad():
            model.series.copy_(torch.eye(3, dtype=F64)[i])
        out.append(model.energy(positions, cell, alpha=alpha).detach())
    with torch.no_grad():
        model.series.copy_(TAYLOR)
    return torch.stack(out)


def _rotation(seed: int) -> torch.Tensor:
    q, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=F64)
    )
    return q * torch.linalg.det(q)


# ---------------------------------------------------------------------------------------------
# the long-range part against rings and pseudo-MBD


def test_units():
    """Default constants in Angstrom and eV."""
    assert ETA == 0.4
    assert OMEGA0 == pytest.approx(0.43 * 27.211386, rel=1e-8)
    assert ALPHA == pytest.approx(10 * 0.52917721**3, rel=1e-8)
    assert ALPHA * ETA**3 == pytest.approx(0.09484, rel=1e-4)


def test_long_range_equals_rings():
    """Without an ACE the energy is rings.long_range_energy (1e-14 cluster, 1e-12 cell)."""
    model = Dualectic(L4, rank=None)
    rings = [(channels(n, 4), load(n, L4)) for n in (3, 4)]
    for x, alpha, cell in _systems():
        if cell is None:
            base = cluster_base(x, alpha, L4, ETA)
        else:
            base = mesh_base(x, alpha, cell, L4, ETA)
        bound = 1e-14 if cell is None else 1e-12
        expected = long_range_energy(x, alpha, OMEGA0, ETA, base, rings, cell)
        got = model.energy(x, cell, alpha=alpha)
        assert abs(got / expected - 1) < bound
        pair = Dualectic(L4, n_max=2, rank=None).energy(x, cell, alpha=alpha)
        assert (
            abs(pair / (-OMEGA0 * kappa(2) / (4 * math.pi) * pair_energy(x, alpha, ETA, cell)) - 1)
            < bound
        )


def _richardson(a: torch.Tensor, b: torch.Tensor, n: int, m: int, power: float) -> torch.Tensor:
    return b + (b - a) / ((m / n) ** power - 1)


def test_cell_against_pseudo_mbd():
    """Triclinic cell against extrapolated ring sums: order 2 (2e-5), orders 3 and 4 at the
    regression errors (2e-4), total vs truncated series (4e-5)."""
    x, alpha = _triclinic()
    sums, full = [], []
    for n in (12, 14):
        matrices, weights = coupling_matrices(x, ETA, TRICLINIC, (n,) * 3)
        s, interval = ring_sums(matrices, weights, alpha, 4)
        sums.append(s)
        full.append(energy(matrices, weights, alpha, torch.full((14,), OMEGA0, dtype=F64)))
    assert -0.70 < interval[0] < -0.69 and 0.34 < interval[1] < 0.35
    exact = torch.tensor([-OMEGA0 * kappa(n) / (2 * math.pi) for n in (2, 3, 4)], dtype=F64)
    exact = exact * _richardson(*sums, 12, 14, 3)
    truncated = exact @ TAYLOR
    full = _richardson(*full, 12, 14, 3)
    assert round(100 * (truncated / full - 1).item(), 3) == 0.861
    measured = {4: (-0.0866, -0.2752), 8: (0.0104, 0.0953)}
    for basis in (L4, L8):
        model = Dualectic(basis, rank=None)
        errors = 100 * (_orders(model, x, TRICLINIC, alpha) / exact - 1)
        assert abs(errors[0]) < 2e-5
        assert torch.allclose(errors[1:], torch.tensor(measured[basis.l_max], dtype=F64), atol=2e-4)
        total = model.energy(x, TRICLINIC, alpha=alpha)
        assert abs(total / truncated - 1) < 4e-5


def test_cluster_against_pseudo_mbd():
    """Cluster: order 2 (1e-12), orders 3 and 4 at the regression errors (2e-4), total vs
    truncated series (1.5e-5)."""
    x, alpha = _cluster(40, 10)
    matrices, weights = coupling_matrices(x, ETA)
    sums, interval = ring_sums(matrices, weights, alpha, 4)
    full = energy(matrices, weights, alpha, torch.full((40,), OMEGA0, dtype=F64))
    assert -0.36 < interval[0] < -0.35 and 0.19 < interval[1] < 0.20
    exact = sums * torch.tensor([-OMEGA0 * kappa(n) / (2 * math.pi) for n in (2, 3, 4)], dtype=F64)
    truncated = exact @ TAYLOR
    assert round(100 * (truncated / full - 1).item(), 3) == 0.164
    measured = {4: (-0.1698, -0.4690), 8: (0.0201, 0.0323)}
    for basis in (L4, L8):
        model = Dualectic(basis, rank=None)
        errors = 100 * (_orders(model, x, None, alpha) / exact - 1)
        assert abs(errors[0]) < 1e-12
        assert torch.allclose(errors[1:], torch.tensor(measured[basis.l_max], dtype=F64), atol=2e-4)
        assert abs(model.energy(x, None, alpha=alpha) / truncated - 1) < 1.5e-5


PLANE = torch.tensor([[3.2, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.2]], dtype=F64) / ETA


def _slab(n: int = 16, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """n atoms in PLANE, thickness 2.2 / eta, alpha = ALPHA w."""
    g = torch.Generator().manual_seed(seed)
    shifts = torch.tensor([(i, j, 0) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=F64) @ PLANE
    points: list[torch.Tensor] = []
    while len(points) < n:
        p = torch.rand(3, generator=g, dtype=F64) @ PLANE
        if all((p - q + shifts).norm(dim=-1).min() >= 0.8 / ETA for q in points):
            points.append(p)
    return torch.stack(points), ALPHA * (0.5 + torch.rand(n, generator=g, dtype=F64))


def test_padded_slab_against_pseudo_mbd():
    """Padded slab against Bloch sums of the plane lattice: order 2 off by the vacuum images,
    orders 3 and 4 at the regression errors (2e-4)."""
    x, alpha = _slab()
    flags = (True, True, False)
    sums, full = [], []
    for n in (14, 18):
        matrices, weights = coupling_matrices(x, ETA, PLANE, (n, n, 1), periodic=flags)
        s, interval = ring_sums(matrices, weights, alpha, 4)
        sums.append(s)
        full.append(energy(matrices, weights, alpha, torch.full((16,), OMEGA0, dtype=F64)))
    assert -0.36 < interval[0] < -0.35 and 0.21 < interval[1] < 0.22
    exact = torch.tensor([-OMEGA0 * kappa(n) / (2 * math.pi) for n in (2, 3, 4)], dtype=F64)
    exact = exact * _richardson(*sums, 14, 18, 3)
    full = _richardson(*full, 14, 18, 3)
    assert round(100 * (exact @ TAYLOR / full - 1).item(), 3) == 0.085
    cell = padded(x, PLANE, flags, 5 * 0.5 * L4.q ** (L4.n_s - 1) / ETA)
    errors = 100 * (_orders(Dualectic(L4, rank=None), x, cell, alpha) / exact - 1)
    assert abs(errors[0] - 7.16e-4) < 1e-5
    assert torch.allclose(errors[1:], torch.tensor((0.2650, -2.2482), dtype=F64), atol=2e-4)


def test_compressed_against_uncompressed():
    """Rank-16 factors change E^(3) + E^(4) by less than 0.05 % (triclinic cell)."""
    x, alpha = _triclinic()
    for basis in (L4, L8):
        exact, compressed = Dualectic(basis, rank=None), Dualectic(basis, rank=16)
        a, b = _orders(exact, x, TRICLINIC, alpha), _orders(compressed, x, TRICLINIC, alpha)
        assert a[0] == b[0]
        assert abs(b[1:].sum() / a[1:].sum() - 1) < 5e-4


def test_n_max_values():
    """n_max from 2 gives n_max - 1 series weights; n_max 1 raises ValueError, an order without
    a table FileNotFoundError."""
    for n in (2, 3, 4, 5):
        assert len(Dualectic(L4, n_max=n).series) == n - 1
    with pytest.raises(ValueError, match="ring orders start at 2"):
        Dualectic(L4, n_max=1)
    with pytest.raises(FileNotFoundError, match="make_ring_factors.py"):
        Dualectic(L4, n_max=6)


def test_order_6(tmp_path, monkeypatch):
    """n_max = 6 with tables of the user's directory (here random factors of rank 2, l_max 1, for
    orders 5 and 6) adds -(omega0 kappa_6 s_6 / (2 pi)) E_6; forces by differences."""
    monkeypatch.setenv("DUALECTIC_DATA", str(tmp_path))
    basis, g = RadialBasis(l_max=1), torch.Generator().manual_seed(6)
    for n in (5, 6):
        factors = [
            [0.3 * torch.randn(basis.n_rad, 2, generator=g, dtype=torch.float64) for _ in d]
            for d, _ in channel_labels(n, 1)
        ]
        compress.save(basis, 2, {n: factors}, "{}")
    five = Dualectic(basis, n_max=5, rank_high=2)
    six = Dualectic(basis, n_max=6, rank_high=2)
    assert len(six.series) == 5 and six.rank_high == 2
    x, alpha, cell = _systems()[1]
    _, chans, data = six._rings[-1]
    base = cluster_base(x, alpha, basis, ETA)
    e6 = ring_energy(base, alpha, chans, data, ETA)
    extra = six.energy(x, cell, alpha=alpha) - five.energy(x, cell, alpha=alpha)
    assert torch.allclose(extra, -OMEGA0 / (2 * math.pi) * kappa(6) / 6 * e6, rtol=1e-10)
    _, forces, _ = six(x, cell, alpha=alpha)
    h, d = 1e-4, torch.zeros_like(x)
    d[3, 1] = 1.0
    fd = six.energy(x + h * d, cell, alpha=alpha) - six.energy(x - h * d, cell, alpha=alpha)
    assert abs(forces[3, 1] + fd / (2 * h)) < 1e-7 * forces.abs().max()


def test_order_5():
    """n_max = 5 adds -(omega0 kappa_5 s_5 / (2 pi)) E_5; forces by differences; an l_max
    without order-5 factors is refused."""
    four, five = Dualectic(L4), Dualectic(L4, n_max=5)
    for x, alpha, cell in _systems():
        base = (
            cluster_base(x, alpha, L4, ETA) if cell is None else mesh_base(x, alpha, cell, L4, ETA)
        )
        _, chans, data = five._rings[-1]
        e5 = ring_energy(base, alpha, chans, data, ETA)
        extra = five.energy(x, cell, alpha=alpha) - four.energy(x, cell, alpha=alpha)
        assert torch.allclose(extra, -OMEGA0 / (2 * math.pi) * kappa(5) / 5 * e5, rtol=1e-10)
        _, forces, _ = five(x, cell, alpha=alpha)
        h, d = 1e-4, torch.zeros_like(x)
        d[3, 1] = 1.0
        fd = five.energy(x + h * d, cell, alpha=alpha) - five.energy(x - h * d, cell, alpha=alpha)
        assert abs(forces[3, 1] + fd / (2 * h)) < 1e-7 * forces.abs().max()
    with pytest.raises(ValueError, match="up to l_max = 4, not 8"):
        Dualectic(L8, n_max=5)
    with pytest.raises(FileNotFoundError, match="make_ring_factors.py"):
        Dualectic(L4, n_max=5, rank_high=7)


# ---------------------------------------------------------------------------------------------
# invariances


def _transformed(x, alpha, species, cell):
    """(name, positions, alpha, species, cell, force map) per transformation."""
    n = x.shape[0]
    rot = _rotation(4)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(5))
    shift = torch.tensor([0.37, -1.21, 2.9], dtype=F64)
    basis_change = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, -1.0, 1.0]], dtype=F64)
    return [
        ("translation", x + shift, alpha, species, cell, lambda f: f),
        ("rotation", x @ rot.mT, alpha, species, cell @ rot.mT, lambda f: f @ rot),
        ("permutation", x[perm], alpha[perm], species[perm], cell, lambda f: f[perm.argsort()]),
        ("lattice basis", x, alpha, species, basis_change @ cell, lambda f: f),
    ]


def _on_meshes_of(model: Dualectic, cell: torch.Tensor, other: torch.Tensor) -> tuple:
    """Plan of other with the mesh shapes of cell; other's reduced basis is cell's up to a
    rotation (Gram matrices within 1e-12)."""
    (a, shapes), (b, _) = model.plan(cell), model.plan(other)
    gram, gram_b = a @ a.mT, b @ b.mT
    assert (gram - gram_b).abs().max() < 1e-12 * gram.abs().max()
    return b, shapes


def test_invariance():
    """Invariance under translation, rotation, permutation, lattice basis and supercell: mesh
    accuracy (5e-7, 7e-5 of the RMS force, stress 1e-7 of the largest) for translation and
    supercell, else rounding (energy 1e-13, forces and stress 1e-12 of the largest) on the
    meshes of the cell (_on_meshes_of): a
    reduced length at a whole number of spacings (|b| = 15 spacings of 1/6 here) may round to a
    mesh one point longer (rotation on x86-64, 1.45e-11 of the energy)."""
    x, alpha = _triclinic()
    species = _species(14, 6)
    model = Dualectic(L4, rank=None, ace=_ace(6))
    e, f, stress = model(x, TRICLINIC, species, alpha)
    rms = f.pow(2).mean().sqrt()
    rot = _rotation(4)  # that of _transformed
    for name, y, a, s, cell, back in _transformed(x, alpha, species, TRICLINIC):
        plan = _on_meshes_of(model, TRICLINIC, cell)
        e2, f2, s2 = model(y, cell, s, a, plan=plan)
        mesh = name == "translation"
        assert abs(e2 / e - 1) < (5e-7 if mesh else 1e-13), name
        error = (back(f2) - f).abs().max()
        assert error < (7e-5 * rms if mesh else 1e-12 * f.abs().max()), name
        s2 = rot.mT @ s2 @ rot if name == "rotation" else s2
        assert (s2 - stress).abs().max() < (1e-7 if mesh else 1e-12) * stress.abs().max(), name
    big = torch.cat([x, x + TRICLINIC[0]])
    big_cell = TRICLINIC * torch.tensor([[2.0], [1.0], [1.0]], dtype=F64)
    e2 = model.energy(big, big_cell, species.repeat(2), alpha.repeat(2))
    assert abs(e2 / (2 * e) - 1) < 5e-7


def test_one_atom_in_a_narrow_cell():
    """One atom in a cell narrower than the cutoff: no force; supercell has 8 times the energy."""
    cell = torch.tensor([[1.3, 0.0, 0.0], [0.4, 1.2, 0.0], [-0.2, 0.3, 1.5]], dtype=F64) / ETA
    x = torch.tensor([[0.3, 0.1, -0.2]], dtype=F64)
    species = torch.tensor([1])
    model = Dualectic(L4, rank=None, ace=_ace(9))
    e, f, s = model(x, cell, species)
    assert f.abs().max() < 1e-9
    shifts = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=F64) @ cell
    e8, _, s8 = model(x + shifts, 2 * cell, species.repeat(8))
    assert abs(e8 / (8 * e) - 1) < 1e-10
    assert (s8 - s).abs().max() < 1e-9 * s.abs().max()


# ---------------------------------------------------------------------------------------------
# derivatives


def test_forces_and_stress_against_finite_differences():
    """Forces and stress of the default model (rank 16, fused on the CPU) equal central
    differences (h = 1e-5, rel 1e-7); the deformation derivative is symmetric. The cell is
    stretched so that the differences cross no change of mesh shape."""
    x, _ = _triclinic(8, 2)
    x, cell = 1.02 * x, 1.02 * TRICLINIC
    species = _species(8, 2)
    model = Dualectic(L4, ace=_ace(2))
    _, forces, stress = model(x, cell, species)
    volume = torch.linalg.det(cell).abs()
    h = 1e-5

    def strained(eps):
        deform = torch.eye(3, dtype=F64) + eps
        return model.energy(x @ deform.mT, cell @ deform.mT, species).detach()

    with torch.no_grad():
        for i, a in ((0, 0), (3, 2), (7, 1)):
            step = torch.zeros(8, 3, dtype=F64)
            step[i, a] = h
            fd = model.energy(x + step, cell, species) - model.energy(x - step, cell, species)
            assert abs(-forces[i, a] / (fd / (2 * h)) - 1) < 1e-7
        for a, b in ((0, 0), (0, 2), (1, 1), (2, 1), (2, 2)):
            eps = torch.zeros(3, 3, dtype=F64)
            eps[a, b] += h / 2
            eps[b, a] += h / 2
            fd = (strained(eps) - strained(-eps)) / (2 * h * volume)
            assert abs(stress[a, b] / fd - 1) < 1e-7
    eps = torch.zeros(3, 3, dtype=F64, requires_grad=True)
    deform = torch.eye(3, dtype=F64) + eps
    (g,) = torch.autograd.grad(model.energy(x @ deform.mT, cell @ deform.mT, species), eps)
    assert (g - g.mT).abs().max() < 1e-12 * g.abs().max()
    assert torch.allclose(g / volume, stress, rtol=0, atol=1e-12 * stress.abs().max())
    y, alpha = _cluster(12, 4)
    cluster = Dualectic(L4)
    _, forces, stress = cluster(y, None, alpha=alpha)
    assert stress is None
    with torch.no_grad():
        for i, a in ((0, 0), (5, 1), (11, 2)):
            step = torch.zeros(12, 3, dtype=F64)
            step[i, a] = h
            fd = cluster.energy(y + step, None, alpha=alpha)
            fd = (fd - cluster.energy(y - step, None, alpha=alpha)) / (2 * h)
            assert abs(-forces[i, a] / fd - 1) < 1e-7


def test_force_loss_gradcheck():
    """A force and stress loss passes gradcheck in every parameter."""
    x, _ = _triclinic(5, 3)
    species = _species(5, 3)
    model = Dualectic(L2, rank=None, ace=_ace(3))
    names = [name for name, _ in model.named_parameters()]

    def loss(*values):
        e, f, s = functional_call(
            model,
            dict(zip(names, values, strict=True)),
            (x, TRICLINIC, species),
            {"create_graph": True},
        )
        return (e - 1) ** 2 + f.pow(2).sum() + s.pow(2).sum()

    params = tuple(p.detach().clone().requires_grad_() for p in model.parameters())
    assert {"eta", "omega0", "series", "ace.readout"} <= set(names)
    assert torch.autograd.gradcheck(loss, params, fast_mode=True)


def test_second_derivatives_on_a_mesh_point():
    """An atom on a mesh point: finite second derivatives equal to differences (1e-7, 1e-8)."""
    x, alpha = _triclinic(6, 4)
    x[0] = 0.0
    model = Dualectic(L2, rank=None)
    y = x.clone().requires_grad_()
    (g,) = torch.autograd.grad(model.energy(y, TRICLINIC, alpha=alpha), y, create_graph=True)
    (row,) = torch.autograd.grad(g[0, 1], y)
    h = 1e-5

    def gradient(step: float) -> torch.Tensor:
        z = x.clone()
        z[0, 1] += step
        z.requires_grad_()
        return torch.autograd.grad(model.energy(z, TRICLINIC, alpha=alpha), z)[0]

    fd = (gradient(h) - gradient(-h)) / (2 * h)
    assert row.isfinite().all()
    assert (row - fd).abs().max() < 1e-7 * row.abs().max()

    plan = model.plan(TRICLINIC)  # fixed meshes: a shape may change between eta - h and eta + h

    def loss() -> torch.Tensor:
        return model(x, TRICLINIC, alpha=alpha, create_graph=True, plan=plan)[1].square().sum()

    (d_eta,) = torch.autograd.grad(loss(), model.eta)
    values, h = [], 1e-6
    for step in (h, -2 * h, h):
        with torch.no_grad():
            model.eta += step
        values.append(loss().detach())
    fd = (values[0] - values[1]) / (2 * h)
    assert d_eta.isfinite()
    assert abs(d_eta / fd - 1) < 1e-8


def test_cutoff_and_profiler_ranges():
    """cutoff is the ACE's; profiler ranges per stage."""
    assert Dualectic(L2, ace=_ace(0)).cutoff == 4.0
    assert Dualectic(L2).cutoff is None
    x, alpha = _triclinic(5, 3)
    with torch.profiler.profile() as prof:
        Dualectic(L2, n_max=4, rank=None).energy(x, TRICLINIC, alpha=alpha)
    names = [e.name for e in prof.events()]
    assert names.count("dualectic.pair") == 1
    assert names.count("dualectic.base") == 1
    assert names.count("dualectic.contract") == 2


# ---------------------------------------------------------------------------------------------
# the ACE, the scaling law, determinism, precision


def test_edges_given():
    """Given neighbour lists give the default bits, or 1e-14 with a skin."""
    x, alpha = _triclinic()
    species = _species(14, 7)
    model = Dualectic(L4, n_max=2, ace=_ace(7))
    for cell in (TRICLINIC, None):
        exact = neighbour_list(x, cell, model.ace.cutoff)
        wide = neighbour_list(x, cell, model.ace.cutoff + 1.5)
        assert len(wide[0]) > len(exact[0])
        e = model.energy(x, cell, species)
        assert torch.equal(model.energy(x, cell, species, edges=exact), e)
        assert abs(model.energy(x, cell, species, edges=wide) / e - 1) < 1e-14
        for create_graph in (False, True):
            reference = model(x, cell, species, create_graph=create_graph)
            for got in (
                model(x, cell, species, create_graph=create_graph, edges=exact),
                model(x, cell, species, create_graph=create_graph, edges=wide),
            ):
                for a, b in zip(got[:2], reference[:2], strict=True):
                    assert (a - b).abs().max() <= 1e-13 * b.abs().max()
    empty = tuple(torch.zeros(0, dtype=torch.int64) for _ in range(2)) + (
        torch.zeros(0, 3, dtype=torch.int64),
    )
    long_only = Dualectic(L4, n_max=2)
    e = long_only.energy(x, TRICLINIC, alpha=alpha)
    assert torch.equal(long_only.energy(x, TRICLINIC, alpha=alpha, edges=empty), e)


def test_ace_coupling():
    """The short-range energy adds to E_LR of alpha = exp(log alpha) of the readout."""
    x, _ = _triclinic()
    species = _species(14, 7)
    ace = _ace(7)
    site, log_alpha = ace(x, species, TRICLINIC, neighbour_list(x, TRICLINIC, ace.cutoff))
    both = Dualectic(L4, rank=None, ace=ace)
    long_only = Dualectic(L4, rank=None)
    expected = site.sum() + long_only.energy(x, TRICLINIC, alpha=log_alpha.exp())
    assert abs(both.energy(x, TRICLINIC, species) / expected - 1) < 1e-14
    no_short = Dualectic(L4, rank=None, ace=ace, short_range=False)
    e = no_short.energy(x, TRICLINIC, species)
    assert abs(e / long_only.energy(x, TRICLINIC, alpha=log_alpha.exp()) - 1) < 1e-14
    readout, embedding = torch.autograd.grad(e, (ace.readout, ace.embedding))
    assert readout[..., 0].abs().max() == 0 and readout[..., 1].abs().min() > 0
    assert embedding.abs().min() > 0
    short_only = Dualectic(L4, rank=None, ace=ace, long_range=False)
    assert short_only.energy(x, TRICLINIC, species) == site.sum()


def test_scaling_in_eta():
    """E_LR(lambda r, lambda cell, eta / lambda, lambda^3 alpha) = E_LR(r, cell, eta, alpha),
    1e-13, on the meshes of the unscaled cell (its plan: a length at a whole number of mesh
    spacings, as |b| of TRICLINIC, may round to a mesh one point longer when scaled)."""
    scale = 1.7
    model = Dualectic(L4, rank=None)
    scaled = Dualectic(L4, rank=None, eta=ETA / scale)
    for x, alpha, cell in _systems():
        e = model.energy(x, cell, alpha=alpha)
        big, plan = (None, None) if cell is None else (scale * cell, model.plan(cell))
        e2 = scaled.energy(scale * x, big, alpha=scale**3 * alpha, plan=plan)
        assert abs(e2 / e - 1) < 1e-13


def test_determinism_and_float32():
    """Same generator, same bits; float32 within 1e-6 (energy), 2e-5 (forces, stress)."""
    x, _ = _triclinic()
    species = _species(14, 8)
    model = Dualectic(L4, rank=None, ace=_ace(8))
    e, f, s = model(x, TRICLINIC, species)
    e2, f2, s2 = Dualectic(L4, rank=None, ace=_ace(8))(x, TRICLINIC, species)
    assert torch.equal(e, e2) and torch.equal(f, f2) and torch.equal(s, s2)
    model.float()
    out = model(x.float(), TRICLINIC.float(), species)
    assert all(t.dtype == torch.float32 for t in out)
    e32, f32, s32 = (t.double() for t in out)
    assert abs(e32 / e - 1) < 1e-6
    assert (f32 - f).abs().max() < 2e-5 * f.abs().max()
    assert (s32 - s).abs().max() < 2e-5 * s.abs().max()


# ---------------------------------------------------------------------------------------------
# the fused kernels of the inference path


def _compare(a, b, rms: bool = False) -> tuple[float, float, float]:
    """Energy, force and stress errors of two forward outputs."""
    (e, f, s), (e2, f2, s2) = ([t if t is None else t.double() for t in o] for o in (a, b))
    scale = f2.pow(2).mean().sqrt() if rms else f2.abs().max()
    ds = 0.0 if s is None else ((s - s2).abs().max() / s2.abs().max()).item()
    return abs(e / e2 - 1).item(), ((f - f2).abs().max() / scale).item(), ds


def test_fused_routing(monkeypatch):
    """Which path calls K1 and K2."""
    calls: list[str] = []
    for module, name in (
        (dualectic.kernels.gather, "gather"),
        (dualectic.longrange.rings, "site_sums"),
    ):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, f=real, n=name: calls.append(n) or f(*a))
    x, _ = _triclinic(6, 4)
    species = _species(6, 4)
    model = Dualectic(L2, ace=_ace(4))
    for cell, kernels in ((TRICLINIC, {"gather", "site_sums"}), (None, {"site_sums"})):
        model(x, cell, species)
        assert set(calls) == kernels and calls.count("site_sums") == 2
        calls.clear()
        model(x, cell, species, create_graph=True)
        model.energy(x, cell, species)
        model.fused = False
        model(x, cell, species)
        model.fused = True
        assert calls == []


@pytest.mark.parametrize(("with_ace", "n_max"), [(True, 4), (False, 5)])
def test_fused_equals_plain(with_ace: bool, n_max: int):
    """Fused against plain: float64 1e-13 / 1e-12; float32 energy 8e-7, forces 6e-5, stress 2e-5."""
    model, single = (
        Dualectic(L4, n_max=n_max, ace=_ace(11) if with_ace else None) for _ in range(2)
    )
    single.float()
    for x, alpha, cell in _systems():
        species = _species(len(x), 12)
        args = (x, cell, species, None) if with_ace else (x, cell, None, alpha)
        fused = model(*args)
        model.fused = False
        plain = model(*args)
        model.fused = True
        de, df, ds = _compare(fused, plain)
        assert de < 1e-13 and df < 1e-12 and ds < 1e-12
        if with_ace:
            params = list(model.ace.parameters())
            got = torch.autograd.grad(model.energy(*args, fused=True), params)
            expected = torch.autograd.grad(model.energy(*args), params)
            for g, h in zip(got, expected, strict=True):
                assert (g - h).abs().max() <= 1e-12 * h.abs().max()
        out = single(*(t.float() if t is not None and t.is_floating_point() else t for t in args))
        assert all(t is None or t.dtype == torch.float32 for t in out)
        de, df, ds = _compare(out, plain, rms=True)
        assert de < 8e-7 and df < 6e-5 and ds < 2e-5
