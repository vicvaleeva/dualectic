"""Tests of dualectic.shortrange.ace."""

import itertools
import math
import string

import numpy as np
import pytest
import scipy.special
import torch

from dualectic.decomposition.angular import channels, spherical_harmonics
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import neighbour_list
from tests.systems import random_packing

F64 = torch.float64
CUTOFF = 3.0
SHEAR = torch.tensor([[1.0, 0.0, 0.0], [0.3, 1.1, 0.0], [-0.2, 0.25, 0.9]], dtype=F64)


def _model(seed: int, n_species: int = 3, nu_max: int = 4, l_max: int = 3) -> ACE:
    return ACE(n_species, 6, 5, l_max, nu_max, 3, CUTOFF, torch.Generator().manual_seed(seed))


def _system(periodic: bool, seed: int, n: int = 20, n_species: int = 3):
    """Sheared random packing of n atoms, periodic or a cluster."""
    rng = np.random.default_rng(seed)
    positions = random_packing(rng, [3.5] * 3, n, periodic=(periodic,) * 3) @ SHEAR
    cell = 3.5 * SHEAR if periodic else None
    species = torch.from_numpy(rng.integers(0, n_species, n))
    return positions, species, cell


def _energy(model: ACE, positions, species, cell) -> tuple[torch.Tensor, torch.Tensor]:
    return model(positions, species, cell, neighbour_list(positions, cell, model.cutoff))


def _forces(model: ACE, positions, species, cell, create_graph: bool = False):
    x = positions.clone().requires_grad_()
    e, _ = _energy(model, x, species, cell)
    return -torch.autograd.grad(e.sum(), x, create_graph=create_graph)[0]


def _rotation(seed: int, reflect: bool) -> torch.Tensor:
    q, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=torch.Generator().manual_seed(seed), dtype=F64)
    )
    q = q * torch.linalg.det(q)
    return -q if reflect else q


@pytest.mark.parametrize("periodic", [True, False])
def test_atomic_base_against_sum_over_images(periodic):
    """A[i, k, l^2 + l + mu] = sum_j sum_s e_{z_j k} R_{k l}(r) Y_l^mu over images |s_a| <= 4;
    relative 1e-13."""
    model = _model(0, l_max=2)
    positions, species, cell = _system(periodic, 2, n=5)
    positions, cell = 0.7 * positions, None if cell is None else 0.7 * cell
    base = model.atomic_base(positions, species, cell, neighbour_list(positions, cell, CUTOFF))
    expected = torch.zeros_like(base)
    n = np.arange(1, 6)
    emb, w = model.embedding.detach(), model.radial.detach()
    degree = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2])
    shifts = list(itertools.product(range(-4, 5), repeat=3)) if periodic else [(0, 0, 0)]
    images = 0
    for a, b in itertools.product(range(5), repeat=2):
        for shift in shifts:
            d = positions[b] - positions[a]
            if periodic:
                d = d + torch.tensor(shift, dtype=F64) @ cell
            r = float(d.norm())
            if not 0 < r < CUTOFF:
                continue
            images += a == b
            x = r / CUTOFF
            env = (1 - x) ** 3 * (1 + 3 * x + 6 * x**2 + 10 * x**3 + 15 * x**4 + 21 * x**5)
            bessel = math.sqrt(2 / CUTOFF) * n * math.pi / CUTOFF
            bessel = bessel * scipy.special.spherical_jn(0, n * math.pi * x) * env
            radial = torch.einsum("n,lkn->kl", torch.from_numpy(bessel), w)
            y = spherical_harmonics(2, d)
            expected[a] += emb[species[b], :, None] * radial[:, degree] * y
    assert (images > 0) == periodic
    assert (base - expected).abs().max() < 1e-13 * expected.abs().max()


def test_features_against_dense_channels():
    """Feature (nu, sigma, r) = sum_mu C^sigma_mu prod_m B^m_{mu_m}, B^m = U^{sigma,m}[:, r] .
    A[:, :, l_m]; relative 1e-12."""
    model = _model(1, nu_max=4, l_max=2)
    g = torch.Generator().manual_seed(1)
    base = torch.randn(4, 6, 9, generator=g, dtype=F64)
    f = model.features(base).detach()
    assert torch.equal(f[:, 0], torch.ones(4, dtype=F64))
    assert torch.equal(f[:, 1:7], base[..., 0])
    column = 7
    for nu, u in zip(range(2, 5), model.factors, strict=True):
        letters = string.ascii_lowercase[:nu]
        spec = letters + "," + ",".join("z" + x for x in letters) + "->z"
        for sigma, c in enumerate(channels(nu + 1, 2)):
            for r in range(3):
                b = [
                    torch.einsum(
                        "k,zkm->zm", u[sigma, m, :, r].detach(), base[..., l * l : (l + 1) ** 2]
                    )
                    for m, l in enumerate(c.degrees)
                ]
                expected = torch.einsum(spec, c.dense(), *b)
                assert (f[:, column] - expected).abs().max() < 1e-12 * f.abs().max()
                column += 1
    assert column == f.shape[1]


def _transforms(positions, species, cell, seed: int):
    """Equivalent systems and the permutation back to the original atoms."""
    n = positions.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    identity = torch.arange(n)
    out = {
        "translation": (positions + torch.tensor([0.7, -1.3, 2.1], dtype=F64), species, cell),
        "permutation": (positions[perm], species[perm], cell),
    }
    for reflect in (False, True):
        q = _rotation(seed, reflect)
        rotated = None if cell is None else cell @ q.mT
        out["reflection" if reflect else "rotation"] = (positions @ q.mT, species, rotated)
    if cell is not None:
        shifts = torch.randint(-2, 3, (n, 3), generator=g).to(F64)
        out["lattice shifts"] = (positions + shifts @ cell, species, cell)
        unimodular = torch.tensor([[1, 1, 0], [0, 1, 0], [-1, 2, 1]], dtype=F64)
        out["other cell basis"] = (positions, species, unimodular @ cell)
    return {k: (v, perm if k == "permutation" else identity) for k, v in out.items()}


@pytest.mark.parametrize("periodic", [True, False])
def test_invariance(periodic):
    """Invariance under rotation, reflection, translation, permutation, lattice shifts and cell
    basis; relative 1e-12."""
    model = _model(2)
    positions, species, cell = _system(periodic, 3)
    e, a = _energy(model, positions, species, cell)
    scale = e.abs().max()
    for name, (system, perm) in _transforms(positions, species, cell, 3).items():
        e2, a2 = _energy(model, *system)
        assert (e2 - e[perm]).abs().max() < 1e-12 * scale, name
        assert (a2 - a[perm]).abs().max() < 1e-12 * a.abs().max(), name


def test_supercell():
    """A 2 x 1 x 1 supercell repeats every site energy."""
    model = _model(3)
    positions, species, cell = _system(True, 4)
    e, a = _energy(model, positions, species, cell)
    double = torch.cat([positions, positions + cell[0]])
    bigger = torch.cat([2 * cell[:1], cell[1:]])
    e2, a2 = _energy(model, double, torch.cat([species, species]), bigger)
    assert (e2 - torch.cat([e, e])).abs().max() < 1e-12 * e.abs().max()
    assert (a2 - torch.cat([a, a])).abs().max() < 1e-12 * a.abs().max()
    assert abs(float(e2.sum().detach() / e.sum().detach()) - 2) < 1e-12


@pytest.mark.parametrize("periodic", [True, False])
def test_forces_are_equivariant(periodic):
    model = _model(4)
    positions, species, cell = _system(periodic, 5)
    f = _forces(model, positions, species, cell)
    for reflect in (False, True):
        q = _rotation(5, reflect)
        rotated = None if cell is None else cell @ q.mT
        f2 = _forces(model, positions @ q.mT, species, rotated)
        assert (f2 - f @ q.mT).abs().max() < 1e-11 * f.abs().max()


def test_smooth_at_the_cutoff():
    """Energy and force jumps across r_c +- h scale like h^4 and h^3."""
    model = _model(5, nu_max=3)
    species = torch.tensor([0, 1, 2])
    direction = torch.tensor([0.6, 0.0, 0.8], dtype=F64)

    def jumps(h: float) -> tuple[float, float]:
        e, f = [], []
        for r in (CUTOFF - h, CUTOFF + h):
            x = torch.stack(
                [
                    torch.zeros(3, dtype=F64),
                    torch.tensor([-1.2, 0.5, 0.0], dtype=F64),
                    r * direction,
                ]
            )
            e.append(_energy(model, x, species, None)[0].sum().detach())
            f.append(_forces(model, x, species, None))
        return float((e[0] - e[1]).abs()), float((f[0] - f[1]).abs().max())

    (e1, f1), (e2, f2) = jumps(4e-3), jumps(2e-3)
    assert 14 < e1 / e2 < 18
    assert 7 < f1 / f2 < 9
    assert e2 < 1e-10 and f2 < 1e-7


def test_forces_and_stress_against_finite_differences():
    """gradcheck in the positions and a strain."""
    model = _model(6, nu_max=3, l_max=2)
    positions, species, cell = _system(True, 6, n=8)
    edges = neighbour_list(positions, cell, CUTOFF)

    def of_positions(x):
        e, a = model(x, species, cell, edges)
        return e.sum(), a

    def of_strain(eps):
        deform = torch.eye(3, dtype=F64) + eps
        e, a = model(positions @ deform, species, cell @ deform, edges)
        return e.sum(), a

    model.requires_grad_(False)
    assert torch.autograd.gradcheck(of_positions, positions.clone().requires_grad_())
    assert torch.autograd.gradcheck(of_strain, torch.zeros(3, 3, dtype=F64, requires_grad=True))


def test_force_loss_gradient_in_the_parameters():
    """Gradient of sum |F|^2 against central differences."""
    model = _model(7, nu_max=4, l_max=2)
    positions, species, cell = _system(True, 7, n=8)

    def loss() -> torch.Tensor:
        return _forces(model, positions, species, cell, create_graph=True).pow(2).sum()

    entries = [
        (model.embedding, (1, 2)),
        (model.radial, (2, 3, 1)),
        (model.factors[0], (1, 0, 4, 2)),
        (model.factors[2], (7, 3, 1, 0)),
        (model.readout, (int(species[0]), 9, 0)),
    ]
    grads = torch.autograd.grad(loss(), [p for p, _ in entries])
    for (p, index), grad in zip(entries, grads, strict=True):
        values = []
        for step in (1e-5, -2e-5, 1e-5):
            with torch.no_grad():
                p[index] += step
            values.append(float(loss().detach()))
        fd = (values[0] - values[1]) / 2e-5
        assert abs(float(grad[index]) - fd) < 1e-7 * max(1.0, abs(fd)), index


def test_body_order():
    """The three-body part vanishes at nu_max = 1, not at 2."""
    species = torch.tensor([0, 1, 2])
    x = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.2, 0.0], [0.5, 1.3, 0.4]], dtype=F64)
    subsets = [[0, 1, 2], [0, 1], [0, 2], [1, 2], [0], [1], [2]]
    signs = torch.tensor([1, -1, -1, -1, 1, 1, 1], dtype=F64)
    for nu_max in (1, 2):
        model = _model(10, nu_max=nu_max, l_max=2)
        sums = torch.stack(
            [
                torch.stack([v.sum() for v in _energy(model, x[s], species[s], None)])
                for s in subsets
            ]
        ).detach()
        three_body = signs @ sums
        if nu_max == 1:
            assert three_body.abs().max() < 1e-14 * sums.abs().max()
        else:
            assert three_body.abs().min() > 1e-3 * sums.abs().max()


def test_isolated_atom_one_species_and_seed():
    """Isolated atom gives readout constants; seeding is reproducible and leaves the global
    generator alone."""
    x = torch.tensor([[0.0, 0.0, 0.0], [1.1, -0.4, 0.6], [5.0, 0.0, 0.0]], dtype=F64)
    species = torch.zeros(3, dtype=torch.int64)
    state = torch.get_rng_state()
    model = _model(11, n_species=1)
    assert torch.equal(torch.get_rng_state(), state)
    e, a = _energy(model, x, species, None)
    assert torch.equal(torch.stack([e[2], a[2]]), model.readout[0, 0])
    assert e[0] != e[2]
    e2, a2 = _energy(_model(11, n_species=1), x, species, None)
    assert torch.equal(e, e2) and torch.equal(a, a2)


def test_species_relabelling():
    """Permuting species with embedding and readout rows changes nothing."""
    model = _model(8)
    positions, species, cell = _system(True, 8)
    e, a = _energy(model, positions, species, cell)
    swap = torch.tensor([2, 1, 0])
    with torch.no_grad():
        model.embedding.copy_(model.embedding[swap])
        model.readout.copy_(model.readout[swap])
    e2, a2 = _energy(model, positions, swap[species], cell)
    assert (e2 - e).abs().max() < 1e-13 * e.abs().max()
    assert (a2 - a).abs().max() < 1e-13 * a.abs().max()


def test_float32():
    """float32 within 1e-5 of float64 (forces 2e-5)."""
    model = _model(9)
    positions, species, cell = _system(True, 9, n=32)
    e, a = _energy(model, positions, species, cell)
    f = _forces(model, positions, species, cell)
    model.float()
    single = positions.float(), species, cell.float()
    e32, a32 = _energy(model, *single)
    f32 = _forces(model, *single)
    assert e32.dtype == f32.dtype == torch.float32
    assert (e32.double() - e).abs().max() < 1e-5 * e.abs().max()
    assert (a32.double() - a).abs().max() < 1e-5 * a.abs().max()
    assert (f32.double() - f).abs().max() < 2e-5 * f.abs().max()
    model.double()
    assert model.channels[0][0].value.dtype == F64


def _twin_base(model: ACE, positions, species, cell, edges) -> torch.Tensor:
    """Unfactorised atomic base from per-edge tensors [E, K, (l_max + 1)^2]."""
    i, j, shifts = edges
    d = positions.index_select(0, j) - positions.index_select(0, i)
    if cell is not None:
        d = d + shifts.to(positions.dtype) @ cell
    r = torch.linalg.norm(d, dim=-1, keepdim=True)
    x = r / model.cutoff
    envelope = 1 - x**6 * (28 - x * (48 - x * 21))
    n = torch.arange(1, model.radial.shape[2] + 1, dtype=r.dtype)
    bessel = math.sqrt(2 / model.cutoff) * torch.sin(math.pi * n * x) / r * envelope
    degree = torch.arange(model.l_max + 1)
    w = model.radial[degree.repeat_interleave(2 * degree + 1)]
    radial = (bessel @ w.permute(2, 1, 0).flatten(1)).unflatten(1, w.shape[1::-1])
    y = spherical_harmonics(model.l_max, d)
    e = model.embedding.index_select(0, species.index_select(0, j))
    edge = radial * (e[..., None] * y[:, None, :])
    return edge.new_zeros(positions.shape[0], *edge.shape[1:]).index_add(0, i, edge)


def _twin_energy(model: ACE, positions, species, cell, edges) -> torch.Tensor:
    f = model.features(_twin_base(model, positions, species, cell, edges))
    return torch.einsum("nf,nfo->no", f, model.readout.index_select(0, species))[:, 0].sum()


def _new_energy(model: ACE, positions, species, cell, edges) -> torch.Tensor:
    return model(positions, species, cell, edges)[0].sum()


def _derivatives(energy, model: ACE, positions, species, cell, edges):
    """Energy, forces and strain derivative."""
    x = positions.clone().requires_grad_()
    eps = torch.zeros(3, 3, dtype=positions.dtype, requires_grad=True)
    deform = torch.eye(3, dtype=positions.dtype) + eps
    e = energy(model, x @ deform, species, None if cell is None else cell @ deform, edges)
    f, s = torch.autograd.grad(e, [x, eps])
    return e.detach(), -f, s


def _edge_orders(positions, species, cell, seed: int) -> dict:
    """Edge lists: as built, shuffled, sorted by (i, z_j), and with pairs beyond the cutoff."""
    edges = neighbour_list(positions, cell, CUTOFF)
    i, j, s = edges
    perm = torch.randperm(len(i), generator=torch.Generator().manual_seed(seed))
    by_key = torch.argsort(i * 3 + species[j], stable=True)
    bi, bj, bs = neighbour_list(positions, cell, 1.3 * CUTOFF)
    d = positions[bj] - positions[bi] + (0 if cell is None else bs.to(positions.dtype) @ cell)
    far = d.norm(dim=1) >= CUTOFF
    assert far.any()
    skin = (torch.cat([i, bi[far]]), torch.cat([j, bj[far]]), torch.cat([s, bs[far]]))
    return {
        "list": edges,
        "random": tuple(t[perm] for t in edges),
        "sorted": tuple(t[by_key] for t in edges),
        "skin": skin,
    }


# (periodic, n_species, l_max, dtype)
FACTORISED_CASES = [(True, 1, 2, F64), (True, 2, 2, F64), (True, 3, 4, F64), (False, 3, 4, F64)]
FACTORISED_CASES += [(True, 3, 4, torch.float32), (False, 2, 2, torch.float32)]


@pytest.mark.parametrize(("periodic", "n_species", "l_max", "dtype"), FACTORISED_CASES)
def test_factorised_base_against_twin(periodic, n_species, l_max, dtype):
    """Factorised base and derivatives equal the per-edge twin for any edge order; relative 1e-13
    (float64), 1e-5 (float32)."""
    model = _model(12, n_species=n_species, nu_max=3, l_max=l_max).to(dtype)
    positions, species, cell = _system(periodic, 12, n_species=n_species)
    positions, cell = positions.to(dtype), None if cell is None else cell.to(dtype)
    orders = _edge_orders(positions, species, cell, 12)
    base = _twin_base(model, positions, species, cell, orders["list"]).detach()
    twin = _derivatives(_twin_energy, model, positions, species, cell, orders["list"])
    bound = 1e-13 if dtype == F64 else 1e-5
    for name, edges in orders.items():
        values = [model.atomic_base(positions, species, cell, edges).detach()]
        values += _derivatives(_new_energy, model, positions, species, cell, edges)
        for what, a, b in zip(
            "base energy forces strain".split(), values, [base, *twin], strict=True
        ):
            assert (a - b).abs().max() < bound * b.abs().max(), (name, what)


def test_pairs_at_and_beyond_the_cutoff():
    """Pairs at r >= cutoff contribute exact zeros to the base and its derivatives; r = 0 gives
    NaN."""
    model = _model(13, n_species=2, nu_max=3, l_max=2)
    species = torch.tensor([0, 1])
    edges = torch.tensor([0, 1]), torch.tensor([1, 0]), torch.zeros(2, 3, dtype=torch.int64)
    for r, inside in ((CUTOFF, False), (1.2 * CUTOFF, False), (CUTOFF - 0.1, True)):
        x = torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=F64, requires_grad=True)
        base = model.atomic_base(x, species, None, edges)
        weights = torch.randn(base.shape, generator=torch.Generator().manual_seed(13), dtype=F64)
        params = [x, model.radial, model.embedding]
        grads = torch.autograd.grad((weights * base).sum(), params, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), params)
        for t in (base, *grads, *second):
            assert torch.isfinite(t).all()
            assert t.abs().max() > 0 if inside else torch.equal(t, torch.zeros_like(t))
    x = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=F64)
    assert model.atomic_base(x, species, None, edges).isnan().any()
