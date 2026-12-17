"""Tests of dualectic.longrange.fields."""

import itertools
import math

import pytest
import torch

from dualectic.decomposition.angular import sphere_rule, spherical_harmonics
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.longrange import fields
from dualectic.longrange.fields import K_CUT, cluster_base, reciprocal_base
from dualectic.systems import padded
from tests.systems import reference_systems

F64 = torch.float64
# small basis (s_max = 0.98 / eta) with a derivative rung
SMALL = RadialBasis(q=1.25, n_s=4, p_h=1, l_max=3)
REFERENCE = RadialBasis()
TRICLINIC = torch.tensor([[2.6, 0.0, 0.0], [0.7, 2.4, 0.0], [-0.4, 0.5, 2.8]], dtype=F64)


def _atoms(n: int, seed: int, scale: float = 2.5) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    positions = scale * torch.rand(n, 3, generator=g, dtype=F64)
    return positions, 0.5 + torch.rand(n, generator=g, dtype=F64)


def _phi(basis: RadialBasis, d: torch.Tensor) -> torch.Tensor:
    """phi_nu(d) for nonzero d [P, 3]: [P, n_rad, (l_max + 1)^2]."""
    y = spherical_harmonics(basis.l_max, d)
    r = d.norm(dim=-1)
    cols = []
    for l in range(basis.l_max + 1):
        for i in range(l * l, (l + 1) ** 2):
            cols.append(basis.radial(l, r) * y[:, i : i + 1])
    return torch.stack(cols, dim=-1)


def _origin(basis: RadialBasis) -> torch.Tensor:
    """phi_{beta 0 0}(0) = R_{beta 0}(0) Y_0^0, [n_rad]."""
    return basis.radial(0, torch.zeros(1, dtype=F64))[0] / math.sqrt(4 * math.pi)


def _image_sum(positions, weights, cell, basis, r_cut, self_term=True):
    """sum_i w_i sum_L phi(r_i - r_j + L) over images within r_cut, with the d = 0 term."""
    spread = 2 * float(positions.abs().max())
    reach = [math.ceil((r_cut + spread) * float(h)) + 1 for h in torch.linalg.inv(cell).norm(dim=0)]
    shifts = (
        torch.tensor(list(itertools.product(*(range(-m, m + 1) for m in reach))), dtype=F64) @ cell
    )
    out = []
    for j in range(positions.shape[0]):
        d = (positions[:, None] - positions[j] + shifts[None]).reshape(-1, 3)
        w = weights[:, None].expand(-1, shifts.shape[0]).reshape(-1)
        r = d.norm(dim=-1)
        keep = (r <= r_cut) & (r > 0)
        a = torch.zeros(basis.n_rad, (basis.l_max + 1) ** 2, dtype=F64)
        for chunk in torch.nonzero(keep)[:, 0].split(20000):
            a += torch.einsum("p,pbm->bm", w[chunk], _phi(basis, d[chunk]))
        if self_term:
            a[:, 0] += weights[j] * _origin(basis)
        out.append(a)
    return torch.stack(out)


def test_cluster_base_against_pair_sum():
    positions, weights = _atoms(6, 0)
    a = cluster_base(positions, weights, SMALL)
    big = 100 * torch.eye(3, dtype=F64)
    assert torch.allclose(
        a, _image_sum(positions, weights, big, SMALL, 20.0), rtol=0, atol=1e-14 * a.abs().max()
    )
    assert a.shape == (6, SMALL.n_rad, (SMALL.l_max + 1) ** 2)


def test_reciprocal_base_against_image_sum_triclinic():
    """Atoms partly outside the cell; images to 13 s_max."""
    positions, weights = _atoms(4, 1, scale=4.0)
    positions[0] -= 2.0
    a = reciprocal_base(positions, weights, TRICLINIC, SMALL)
    b = _image_sum(positions, weights, TRICLINIC, SMALL, 13.0)
    assert (a - b).abs().max() < 1e-12 * b.abs().max()


@pytest.mark.slow
def test_reciprocal_base_against_image_sum_reference_basis():
    """Reference basis, l_max 8."""
    cell = 1.2 * TRICLINIC
    positions, weights = _atoms(3, 2, scale=3.0)
    a = reciprocal_base(positions, weights, cell, REFERENCE)
    b = _image_sum(positions, weights, cell, REFERENCE, 72.0)
    assert (a - b).abs().max() < 1e-12 * b.abs().max()
    for l in range(REFERENCE.l_max + 1):
        cols = slice(l * l, (l + 1) ** 2)
        assert (a - b)[..., cols].abs().max() < 1e-11 * b[..., cols].abs().max()


def test_self_term_and_k_zero_term():
    """Cell mean of A_{beta 0 0} = sqrt(4 pi) R-hat_{beta 0}(0) sum_i w_i / Omega."""
    positions, weights = _atoms(3, 3)
    a = reciprocal_base(positions, weights, TRICLINIC, SMALL)
    b = _image_sum(positions, weights, TRICLINIC, SMALL, 13.0, self_term=False)
    expected = torch.zeros_like(a)
    expected[:, :, 0] = weights[:, None] * _origin(SMALL)
    assert _origin(SMALL).abs().min() > 1e-3
    assert (a - b - expected).abs().max() < 1e-12 * b.abs().max()
    m = 12
    grid = torch.cartesian_prod(*[torch.arange(m, dtype=F64) / m] * 3) @ TRICLINIC
    probes = torch.cat([positions, grid])
    a = reciprocal_base(
        probes, torch.cat([weights, torch.zeros(m**3, dtype=F64)]), TRICLINIC, SMALL
    )
    u, w = gauss_legendre([i / 2 for i in range(41)], 20)
    r_hat0 = (w * u * u) @ SMALL.radial(0, u)
    mean = math.sqrt(4 * math.pi) * r_hat0 * weights.sum() / torch.linalg.det(TRICLINIC)
    assert torch.allclose(a[3:, :, 0].mean(0), mean, rtol=1e-12, atol=0)


def test_supercell_and_lattice_shifts():
    positions, weights = _atoms(3, 4)
    a = reciprocal_base(positions, weights, TRICLINIC, SMALL)
    shifted = positions + torch.tensor([[1.0, 0, 0], [0, -2, 1], [3, 1, -1]], dtype=F64) @ TRICLINIC
    assert torch.allclose(reciprocal_base(shifted, weights, TRICLINIC, SMALL), a, atol=1e-13)
    copies = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=F64) @ TRICLINIC
    big = (positions[None] + copies[:, None]).reshape(-1, 3)
    cell = torch.diag(torch.tensor([2.0, 2.0, 1.0], dtype=F64)) @ TRICLINIC
    b = reciprocal_base(big, weights.repeat(4), cell, SMALL)
    assert torch.allclose(b, a.repeat(4, 1, 1), atol=1e-13 * a.abs().max())


def test_padded_cell_tends_to_cluster_base():
    positions, weights = _atoms(5, 5, scale=2.0)
    a = cluster_base(positions, weights, SMALL)
    errors = []
    for pad in (3.0, 5.0, 9.0):
        cell = padded(positions, None, (False,) * 3, pad)
        errors.append(float((reciprocal_base(positions, weights, cell, SMALL) - a).abs().max()))
    assert errors[0] > errors[1] > errors[2] and errors[0] > 1e-6
    assert errors[2] < 1e-12 * float(a.abs().max())


def _wigner(l_max: int, rotation: torch.Tensor) -> list[torch.Tensor]:
    """D^l(Q) with Y_l(Q x) = D^l(Q) Y_l(x)."""
    x, w = sphere_rule(2 * l_max)
    y, yq = spherical_harmonics(l_max, x), spherical_harmonics(l_max, x @ rotation.mT)
    return [
        (yq[:, l * l : (l + 1) ** 2].mT * w) @ y[:, l * l : (l + 1) ** 2] for l in range(l_max + 1)
    ]


def test_rotation_of_a_cluster():
    positions, weights = _atoms(7, 6)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(6), dtype=F64))
    a = cluster_base(positions, weights, REFERENCE)
    b = cluster_base(positions @ q.mT, weights, REFERENCE)
    for l, d in enumerate(_wigner(REFERENCE.l_max, q)):
        cols = slice(l * l, (l + 1) ** 2)
        assert torch.allclose(b[..., cols], a[..., cols] @ d.mT, atol=1e-13 * a.abs().max())
        power = torch.einsum("jbm,jcm->jbc", a[..., cols], a[..., cols])
        rotated = torch.einsum("jbm,jcm->jbc", b[..., cols], b[..., cols])
        assert torch.allclose(rotated, power, atol=1e-12 * power.abs().max())


def test_scaling_in_eta():
    """A^(eta)(positions, cell) = eta^(3/2) A^(1)(eta positions, eta cell)."""
    positions, weights = _atoms(4, 7)
    eta = 1.7
    a = cluster_base(positions / eta, weights, SMALL, eta)
    assert torch.allclose(a, eta**1.5 * cluster_base(positions, weights, SMALL), rtol=1e-12, atol=0)
    b = reciprocal_base(positions / eta, weights, TRICLINIC / eta, SMALL, eta)
    c = eta**1.5 * reciprocal_base(positions, weights, TRICLINIC, SMALL)
    assert (b - c).abs().max() < 1e-12 * c.abs().max()


def test_chunks(monkeypatch):
    """Small chunks give the same base."""
    positions, weights = _atoms(4, 9)
    a = cluster_base(positions, weights, SMALL)
    b = reciprocal_base(positions, weights, TRICLINIC, SMALL)
    monkeypatch.setattr(fields, "_CHUNK", 1000)
    assert torch.allclose(cluster_base(positions, weights, SMALL), a, rtol=0, atol=1e-15)
    assert torch.allclose(reciprocal_base(positions, weights, TRICLINIC, SMALL), b, atol=1e-13)


def test_gradients_against_finite_differences(monkeypatch):
    """gradcheck and gradgradcheck over several chunks."""
    positions, weights = _atoms(3, 8)
    g = torch.randn(3, SMALL.n_rad, 16, generator=torch.Generator().manual_seed(8), dtype=F64)
    inputs = (positions, weights, TRICLINIC.clone(), torch.tensor(1.3, dtype=F64))
    inputs = tuple(x.requires_grad_() for x in inputs)

    def periodic(x, w, cell, eta):
        return (g * reciprocal_base(x, w, cell, SMALL, eta, k_cut=10.0)).sum()

    def finite(x, w, eta):
        return (g * cluster_base(x, w, SMALL, eta)).sum()

    monkeypatch.setattr(fields, "_CHUNK", 5000)  # three chunks of wave vectors
    assert torch.autograd.gradcheck(periodic, inputs)
    assert torch.autograd.gradgradcheck(lambda x, w, c: periodic(x, w, c, 1.0), inputs[:3])
    monkeypatch.setattr(fields, "_CHUNK", 100)  # one pivot per chunk
    assert torch.autograd.gradcheck(finite, (inputs[0], inputs[1], inputs[3]))
    assert torch.autograd.gradgradcheck(lambda x, w: finite(x, w, 1.0), inputs[:2])


@pytest.mark.slow
def test_k_cut_convergence():
    """At the default cut the change from cut 30 is below 1e-15, decreasing monotonically."""
    positions, cell, _ = reference_systems()["force32"]
    weights = torch.ones(positions.shape[0], dtype=F64)
    ref = reciprocal_base(positions, weights, cell, REFERENCE, k_cut=30.0)
    errors = [
        float((reciprocal_base(positions, weights, cell, REFERENCE, k_cut=kc) - ref).abs().max())
        for kc in (14.0, 16.0, 18.0, 20.0, K_CUT)
    ]
    scale = float(ref.abs().max())
    assert all(e1 > 50 * e2 for e1, e2 in itertools.pairwise(errors[:-1]))
    assert errors[0] > 1e-5 * scale and errors[-1] < 1e-15 * scale


def test_float32():
    """float32 error against float64, per degree."""
    systems = reference_systems()
    for name, bound in (("cluster64", 1e-5), ("bulk4", 1e-5)):
        positions, cell, _ = systems[name]
        weights = torch.ones(positions.shape[0], dtype=F64)
        if cell is None:
            a, b = (
                cluster_base(positions.to(t), weights.to(t), REFERENCE)
                for t in (F64, torch.float32)
            )
        else:
            a, b = (
                reciprocal_base(positions.to(t), weights.to(t), cell.to(t), REFERENCE)
                for t in (F64, torch.float32)
            )
        assert b.dtype == torch.float32
        for l in range(REFERENCE.l_max + 1):
            cols = slice(l * l, (l + 1) ** 2)
            assert (b[..., cols].double() - a[..., cols]).abs().max() < bound * a[
                ..., cols
            ].abs().max()
