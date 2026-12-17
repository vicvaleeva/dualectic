"""Tests of dualectic.calculator: the ASE calculators of the model and of the pseudo-MBD
reference. Angstrom and eV, float64; 1/eta = 2.5 Angstrom, alpha = 10 bohr^3, omega0 = 0.43 Ha;
packings from dualectic.systems in units 1/eta."""

import math
import warnings

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress
from ase.filters import FrechetCellFilter
from ase.units import Bohr, Hartree
from scipy.integrate import quad
from scipy.special import erf

import dualectic.kernels.gather
import dualectic.longrange.rings
import dualectic.shortrange.neighbours
from dualectic import calculator
from dualectic.calculator import Calculator, PseudoMBD
from dualectic.decomposition.basis import RadialBasis
from dualectic.model import Dualectic as Model
from dualectic.shortrange.ace import ACE
from tests.systems import random_packing, reference_systems

F64 = torch.float64
UNIT = 2.5  # 1/eta in Angstrom
L4 = RadialBasis(l_max=4)
SYSTEMS = reference_systems()


def _atoms(positions, cell, pbc, symbols: str = "C") -> Atoms:
    """Atoms of one symbol (or cycling symbols) from positions and cell in units 1/eta."""
    n = len(positions)
    names = [symbols[i % len(symbols)] for i in range(n)]
    cell = None if cell is None else np.asarray(cell) * UNIT
    return Atoms(names, positions=np.asarray(positions) * UNIT, cell=cell, pbc=pbc)


def _named(name: str, symbols: str = "C") -> Atoms:
    return _atoms(*SYSTEMS[name], symbols)


def _slab() -> Atoms:
    """18 atoms in a slab 3.1 x 2.9 (periodic) x 2 (open) per eta, density eta^3; edges avoid
    multiples of the finest mesh spacing 1 / (6 eta)."""
    flags = (True, True, False)
    box = [3.1, 2.9, 2.0]
    x = random_packing(np.random.default_rng(1), box, 18, periodic=flags)
    return _atoms(x, np.diag(box), flags)


def _cluster(n: int = 20) -> Atoms:
    """n atoms in a cube at density eta^3, open."""
    edge = n ** (1 / 3)
    x = random_packing(np.random.default_rng(2), [edge] * 3, n, periodic=(False,) * 3)
    return _atoms(x, None, False)


def _ace() -> ACE:
    """Small ACE: two species, l_max 2, correlation order 3, cutoff 4 Angstrom."""
    return ACE(2, 4, 4, 2, 3, 2, 4.0, torch.Generator().manual_seed(3))


def _sheared(atoms: Atoms) -> Atoms:
    """The atoms in their cell sheared so that all six stress components differ."""
    out = atoms.copy()
    out.set_cell(
        atoms.cell.array @ np.array([[1.0, 0.04, -0.03], [0.0, 1.02, 0.05], [0.0, 0.0, 0.98]]),
        scale_atoms=True,
    )
    return out


def _orders(atoms: Atoms) -> np.ndarray:
    """The model's E^(n), n = 2..n_max, one series weight at a time."""
    model = atoms.calc.model
    taylor = model.series.detach().clone()
    out = []
    for i in range(len(taylor)):
        with torch.no_grad():
            model.series.copy_(torch.eye(len(taylor), dtype=F64)[i] * taylor)
        atoms.calc.reset()
        out.append(atoms.get_potential_energy())
    with torch.no_grad():
        model.series.copy_(taylor)
    atoms.calc.reset()
    return np.array(out)


def _long_range(direct: bool = False) -> Calculator:
    """Model calculator of the uncompressed long-range part at l_max 4, alpha = 10 bohr^3; finite
    systems by direct sums if direct, else in the padded cell (pair term in free space)."""
    return Calculator(Model(L4, rank=None), alpha=10.0, direct=direct)


# ---------------------------------------------------------------------------------------------
# units


def test_two_atoms_by_hand():
    """Two atoms 3 Angstrom apart, a = alpha D(eta r) / r^3: eigenvalues of M are +-2a, +-a, +-a,
    so E^(2) = -(3/4) omega0 a^2 and E = (omega0 / 2) (sqrt(1 - 2a) + sqrt(1 + 2a) + 2 sqrt(1 -
    a) + 2 sqrt(1 + a) - 6); forces from D'(x) = 8 x^4 exp(-x^2) / (3 sqrt(pi)). Model (n_max 2,
    direct) and pseudo-MBD agree to the precision of the typed constants."""
    r, eta = 3.0, 0.4
    alpha, omega0 = 10 * 0.52917721**3, 0.43 * 27.211386
    x = eta * r
    d = math.erf(x) - 2 * x / math.sqrt(math.pi) * (1 + 2 * x * x / 3) * math.exp(-x * x)
    a = alpha * d / r**3
    da = alpha * (
        eta * 8 * x**4 * math.exp(-x * x) / (3 * math.sqrt(math.pi)) / r**3 - 3 * d / r**4
    )
    pair, dpair = -0.75 * omega0 * a * a, -1.5 * omega0 * a * da
    roots = [math.sqrt(1 + c * a) for c in (-2, 2, -1, -1, 1, 1)]
    full = omega0 / 2 * (sum(roots) - 6)
    dfull = omega0 / 4 * da * sum(c / q for c, q in zip((-2, 2, -1, -1, 1, 1), roots, strict=True))
    u = np.array([1.0, 2.0, -2.0]) / 3
    atoms = Atoms("C2", positions=[[0.1, -0.2, 0.3], [0.1, -0.2, 0.3] + r * u])
    pair_model = Calculator(Model(L4, n_max=2, rank=None), alpha=10.0, direct=True)
    for calc, e, de in ((pair_model, pair, dpair), (PseudoMBD(10.0, (1, 1, 1)), full, dfull)):
        atoms.calc = calc
        assert atoms.get_potential_energy() == pytest.approx(e, rel=1e-7)
        expected = np.array([de * u, -de * u])
        assert np.abs(atoms.get_forces() - expected).max() < 1e-7 * abs(de)
    assert atoms.calc.get_property("ring_energies", atoms)[0] == pytest.approx(pair, rel=1e-7)


def _dense(positions: np.ndarray) -> np.ndarray:
    """3N x 3N coupling of Definition def:damped_dipole_coupling in bohr^-3; positions in
    Angstrom, eta = 0.4 per Angstrom."""
    r = positions / Bohr
    d = r[:, None] - r[None]
    dist = np.linalg.norm(d, axis=-1) + np.eye(len(r))
    x = 0.4 * Bohr * dist
    damp = erf(x) - 2 * x / math.sqrt(math.pi) * (1 + 2 * x * x / 3) * np.exp(-x * x)
    u = d / dist[..., None]
    t = (damp / dist**3)[..., None, None] * (3 * u[..., :, None] * u[..., None, :] - np.eye(3))
    t[np.arange(len(r)), np.arange(len(r))] = 0
    return t.transpose(0, 2, 1, 3).reshape(3 * len(r), 3 * len(r))


def _by_hand(positions: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
    """E^(2) and the pseudo-MBD energy in eV by the frequency integral of Eq. eq:mbd_sum (scipy
    quadrature)."""
    t, a = _dense(positions), np.repeat(alpha, 3)

    def at(omega: float) -> np.ndarray:
        return (a * 0.43**2 / (0.43**2 + omega**2))[:, None] * t

    pair = quad(lambda w: -np.trace(at(w) @ at(w)) / 2, 0, np.inf, epsrel=1e-13)[0]
    full = quad(lambda w: np.linalg.slogdet(np.eye(len(a)) - at(w))[1], 0, np.inf, epsrel=1e-13)[0]
    return pair / (2 * math.pi) * Hartree, full / (2 * math.pi) * Hartree


def test_three_species_by_hand():
    """C, N, O with alpha 10, 7.5, 5.2 bohr^3: model and PseudoMBD pair terms and the pseudo-MBD
    energy against the frequency integral."""
    positions = np.array([[0.0, 0.0, 0.0], [3.2, 0.4, -0.3], [1.1, 2.9, 0.8]])
    alpha = {"C": 10.0, "N": 7.5, "O": 5.2}
    pair, full = _by_hand(positions, np.array([10.0, 7.5, 5.2]))
    atoms = Atoms("CNO", positions=positions)
    atoms.calc = Calculator(Model(L4, n_max=2, rank=None), alpha=alpha, direct=True)
    assert atoms.get_potential_energy() == pytest.approx(pair, rel=1e-12)
    atoms.calc = PseudoMBD(alpha, (1, 1, 1), n_max=2)
    assert atoms.calc.get_property("ring_energies", atoms)[0] == pytest.approx(pair, rel=1e-12)
    assert atoms.get_potential_energy() == pytest.approx(full, rel=1e-9)


# ---------------------------------------------------------------------------------------------
# derivatives


def _check_derivatives(atoms: Atoms) -> tuple[float, float]:
    """Largest relative differences of the forces on atoms 0 and 5 and of the six Voigt stress
    components from ASE central differences (h = 1e-4 Angstrom, strain 1e-5); checks the Voigt
    order xx, yy, zz, yz, xz, xy."""
    forces = atoms.get_forces()
    fd = calculate_numerical_forces(atoms, 1e-4, iatoms=[0, 5])
    df = np.abs(fd - forces[[0, 5]]).max() / np.abs(forces).max()
    stress = atoms.get_stress()
    s = calculate_numerical_stress(atoms, 1e-5, voigt=False)
    voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    return df, np.abs(voigt - stress).max() / np.abs(stress).max()


def test_bulk_derivatives():
    """Forces and all six stress components of the model (ACE, l_max 4) against finite
    differences on a sheared 32-atom cell; bound 1e-6."""
    atoms = _sheared(_named("force32", "CH"))
    atoms.calc = Calculator(Model(L4, rank=None, ace=_ace()), species=["C", "H"])
    df, ds = _check_derivatives(atoms)
    assert df < 1e-6 and ds < 1e-6


# ---------------------------------------------------------------------------------------------
# model against reference


def _reference(atoms: Atoms, grids: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """[E, E^(2), E^(3), E^(4)] of pseudo-MBD, extrapolated in n^-3 from the last two grids if
    two, and the spectral interval on the last."""
    values = []
    for grid in grids:
        atoms.calc = PseudoMBD(10.0, grid)
        ring = atoms.calc.get_property("ring_energies", atoms)
        values.append(np.array([atoms.get_potential_energy(), *ring]))
        interval = atoms.calc.get_property("spectral_interval", atoms)
    if len(grids) == 1:
        return values[0], interval
    (n, *_), (m, *_) = grids
    return values[1] + (values[1] - values[0]) / ((m / n) ** 3 - 1), interval


# name: reference grids, spectral interval, bound on the relative error of E^(2), errors of E^(3)
# and E^(4) (per cent, l_max 4), model total against the truncated series and truncated series
# against pseudo-MBD (per cent)
AGAINST = {
    "cluster64": ([(1, 1, 1)], (-0.36414, 0.20104), 1e-12, (-0.0999, -0.4864), -0.0019, 0.1576),
    "bulk4": ([(6, 6, 6)], (-0.78919, 0.39772), 1e-6, (0.0128, -0.0758), -0.0057, 1.2295),
    "slab5x3": (
        [(8, 8, 1), (12, 12, 1)],
        (-0.53069, 0.32373),
        1e-5,
        (0.1327, -1.0690),
        -0.0368,
        0.3846,
    ),
}


@pytest.mark.parametrize(
    "name", ["cluster64", "bulk4", pytest.param("slab5x3", marks=pytest.mark.slow)]
)
def test_model_against_reference(name: str):
    """Packings (density eta^3, minimum distance 0.8 / eta, seed 7) as cluster, bulk and slab:
    the model (l_max 4, n_max 4) against pseudo-MBD per order and in total, against the
    regression values of AGAINST (within 1e-3 per cent). Reference exact for the cluster, grid
    6^3 for the bulk, n^-3 extrapolation from (8, 8, 1) and (12, 12, 1) for the slab."""
    grids, interval, bound, ring, decomposition, truncation = AGAINST[name]
    atoms = _named(name)
    exact, measured = _reference(atoms, grids)
    atoms.calc = _long_range(direct=True)
    orders = _orders(atoms)
    total = atoms.get_potential_energy()
    assert abs(total / orders.sum() - 1) < 1e-13
    assert np.abs(measured - interval).max() < 1e-5
    assert abs(orders[0] / exact[1] - 1) < bound
    assert np.abs(100 * (orders[1:] / exact[2:] - 1) - ring).max() < 1e-3
    assert abs(100 * (total / exact[1:].sum() - 1) - decomposition) < 1e-3
    assert abs(100 * (exact[1:].sum() / exact[0] - 1) - truncation) < 1e-3


def test_outside_interval():
    """The spectral interval equals that of A^(1/2) T A^(1/2) from _dense; at alpha 80 bohr^3 it
    lies outside (-1, 1) and the energy exists; at 120 the energy raises ValueError (C not
    positive definite)."""
    atoms = _cluster(8)
    t = _dense(atoms.positions)
    for alpha in (80.0, 120.0):
        mu = np.linalg.eigvalsh(alpha * t)
        atoms.calc = PseudoMBD(alpha, (1, 1, 1))
        interval = atoms.calc.get_property("spectral_interval", atoms)
        assert np.abs(interval - mu[[0, -1]]).max() < 1e-13
        assert interval[0] < -1
        if interval[1] < 1:
            assert np.isfinite(atoms.get_potential_energy())
        else:
            with pytest.raises(ValueError, match="not positive definite"):
                atoms.get_potential_energy()


# ---------------------------------------------------------------------------------------------
# supercell, k-grid


def test_supercell():
    """A 2 x 1 x 1 supercell has the same energy per atom, forces and stress, the model to mesh
    accuracy (5e-7 energy and stress, 7e-5 forces)."""
    atoms = _sheared(_named("force32"))
    big = atoms.repeat((2, 1, 1))
    atoms.calc, big.calc = _long_range(), _long_range()
    e, e2 = atoms.get_potential_energy(), big.get_potential_energy()
    f, f2 = atoms.get_forces(), big.get_forces()
    s, s2 = atoms.get_stress(), big.get_stress()
    assert abs(e2 / (2 * e) - 1) < 5e-7
    assert np.abs(f2 - np.tile(f, (2, 1))).max() < 7e-5 * np.sqrt((f * f).mean())
    assert np.abs(s2 - s).max() < 5e-7 * np.abs(s).max()


@pytest.mark.slow
def test_kgrid_convergence():
    """pseudo-MBD energy of the 64-atom bulk on grids n^3, n = 2..8, against the n^-5
    extrapolation from 7^3 and 8^3: within 1e-6 from n = 5, 3e-7 at n = 6."""
    atoms = _named("bulk4")
    energies = []
    for n in range(2, 9):
        atoms.calc = PseudoMBD(10.0, (n, n, n))
        energies.append(atoms.get_potential_energy())
    e = np.array(energies)
    steps = -np.diff(e)
    ratios = (np.arange(3, 8) / np.arange(4, 9)) ** 6
    assert (steps > 0).all() and (steps[1:] < steps[:-1] * ratios).all()
    limit = e[-1] + (e[-1] - e[-2]) / ((8 / 7) ** 5 - 1)
    measured = [9.16e-5, 1.24e-5, 2.64e-6, 8.2e-7, 3.2e-7, 1.5e-7, 7.6e-8]
    assert np.allclose(1 - e / limit, measured, rtol=0.02, atol=0)


# ---------------------------------------------------------------------------------------------
# ASE behaviour, periodicity, options


def test_cache():
    """Results of the model calculator are cached; positions, cell, numbers and pbc trigger
    recomputation; energy alone skips forces, which come with the stress."""
    atoms = _named("force32")
    calc = Calculator(Model(L4, rank=None), alpha={"C": 10.0, "N": 7.0})
    calls = []
    calculate = calc.calculate
    calc.calculate = lambda *args: calls.append(args[1]) or calculate(*args)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    assert atoms.get_potential_energy() == e and calls == [["energy"]]
    f = atoms.get_forces()
    atoms.get_stress()
    atoms.get_potential_energy()
    assert calls == [["energy"], ["forces"]] and "stress" in calc.results
    assert calc.results["energy"] == pytest.approx(e, rel=1e-13)
    energies = [e]
    for change in ("positions", "cell", "numbers", "pbc"):
        if change == "positions":
            atoms.positions[3] += [0.05, 0.0, -0.02]
        elif change == "cell":
            atoms.set_cell(1.01 * atoms.cell.array, scale_atoms=True)
        elif change == "numbers":
            atoms.numbers[3] = 7
        else:
            atoms.pbc = (True, True, False)
        energies.append(atoms.get_potential_energy())
        assert len(calls) == len(energies) + 1 and energies[-1] != energies[-2]
    assert not np.array_equal(atoms.get_forces(), f)


def test_periodicity(monkeypatch: pytest.MonkeyPatch):
    """Slab and wire: energy and forces independent of the non-periodic cell rows (slab to
    rounding, wire to mesh accuracy); pseudo-MBD raises NotImplementedError for a wire; a cluster
    has no stress. Padding 2 s_max."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    for flags in ((True, True, False), (True, False, False)):
        atoms = _slab()
        atoms.pbc = flags
        atoms.calc = _long_range()
        e, f = atoms.get_potential_energy(), atoms.get_forces()
        other = atoms.copy()
        cell = atoms.cell.array.copy()
        cell[2] = [0.3, -0.2, 4.0] if flags[1] else [0.0, 0.0, 0.0]
        if not flags[1]:
            cell[1] = [0.5, 9.0, 0.7]
        other.set_cell(cell)
        other.calc = atoms.calc
        bounds = (
            (1e-12, 1e-10 * np.abs(f).max()) if flags[1] else (5e-7, 7e-5 * np.sqrt((f * f).mean()))
        )
        assert abs(other.get_potential_energy() / e - 1) < bounds[0]
        assert np.abs(other.get_forces() - f).max() < bounds[1]
    atoms.calc = PseudoMBD(10.0, (2, 2, 2))
    with pytest.raises(NotImplementedError, match="one periodic direction"):
        atoms.get_potential_energy()
    cluster = _cluster(8)
    cluster.calc = PseudoMBD(10.0, (1, 1, 1))
    with pytest.raises(PropertyNotImplementedError):
        cluster.get_stress()


def test_slab_orientation(monkeypatch: pytest.MonkeyPatch):
    """The slab rotated (x, y, z) -> (y, z, x) as a left-handed cell open along y: same energy,
    rotated forces and stress, both calculators (model at padding 2 s_max)."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    turn = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    atoms = _slab()
    other = Atoms(atoms.symbols, positions=atoms.positions @ turn.T, pbc=(True, False, True))
    other.set_cell((atoms.cell.array @ turn.T)[[0, 2, 1]])
    for make in (_long_range, lambda: PseudoMBD(10.0, (2, 2, 2))):
        atoms.calc, other.calc = make(), make()
        f = atoms.get_forces()
        s = atoms.get_stress(voigt=False)
        assert other.get_potential_energy() == pytest.approx(atoms.get_potential_energy(), 1e-12)
        assert np.abs(other.get_forces() - f @ turn.T).max() < 1e-12 * np.sqrt((f * f).mean())
        assert (
            np.abs(other.get_stress(voigt=False) - turn @ s @ turn.T).max()
            < 1e-12 * np.abs(s).max()
        )


def test_ase_interfaces():
    """Model calculator: free_energy is the energy; pbc without a cell raises ValueError."""
    atoms = _named("force32")
    atoms.calc = calc = _long_range()
    assert FrechetCellFilter(atoms).get_potential_energy() == atoms.get_potential_energy()
    empty = Atoms("C2", positions=[[0.0, 0.0, 0.0], [3.0, 1.0, 0.5]], pbc=True)
    empty.calc = calc
    with pytest.raises(ValueError, match="zero cell vector"):
        empty.get_potential_energy()


def test_options():
    """The model calculator takes species exactly when the model has an ACE, else alpha."""
    with pytest.raises(ValueError, match="species"):
        Calculator(Model(L4, rank=None))
    with pytest.raises(ValueError, match="species"):
        Calculator(Model(L4, rank=None, ace=_ace()), alpha=10.0, species=["C", "H"])


def test_fused_kernels(monkeypatch: pytest.MonkeyPatch):
    """On the slab the calculator uses the fused kernels K1 and K2 unless model.fused is False:
    float64 agrees with the plain path to rounding, float32 within 8e-7, 6e-5, 2e-5 (energy,
    forces, stress)."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    calls: list[str] = []
    k1, k2 = dualectic.kernels.gather.gather, dualectic.longrange.rings.site_sums
    monkeypatch.setattr(dualectic.kernels.gather, "gather", lambda *a: calls.append("K1") or k1(*a))
    monkeypatch.setattr(
        dualectic.longrange.rings, "site_sums", lambda *a: calls.append("K2") or k2(*a)
    )
    atoms = _slab()
    out = {}
    for fused, dtype in ((True, F64), (False, F64), (True, torch.float32)):
        atoms.calc = Calculator(Model(L4, fused=fused).to(dtype), alpha=10.0)
        calls.clear()
        energy = atoms.get_potential_energy()
        atoms.calc.reset()
        alone = sorted(set(calls))
        out[fused, dtype] = (
            energy,
            atoms.get_potential_energy(),
            atoms.get_forces(),
            atoms.get_stress(),
        )
        assert (alone == sorted(set(calls)) == ["K1", "K2"]) if fused else not calls
    (e, e1, f, s), (e2, e3, f2, s2) = out[True, F64], out[False, F64]
    assert abs(e / e2 - 1) < 1e-13 and abs(e1 / e3 - 1) < 1e-13 and abs(e1 / e - 1) < 1e-13
    assert np.abs(f - f2).max() < 1e-12 * np.abs(f2).max()
    assert np.abs(s - s2).max() <= 1e-12 * np.abs(s2).max()
    _, e, f, s = out[True, torch.float32]
    assert abs(e / e3 - 1) < 8e-7
    assert np.abs(f - f2).max() < 6e-5 * np.sqrt((f2 * f2).mean())
    assert np.abs(s - s2).max() <= 2e-5 * np.abs(s2).max()


def test_finite_systems(monkeypatch: pytest.MonkeyPatch):
    """Finite systems go through the padded cell by default, pair term in free space, and through
    direct sums with direct=True (same bits); no stress. The padded cell runs K1, the direct path
    not. Padding 2 s_max."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    calls: list[int] = []
    k1 = dualectic.kernels.gather.gather
    monkeypatch.setattr(dualectic.kernels.gather, "gather", lambda *a: calls.append(1) or k1(*a))
    atoms = _cluster()
    pair = Model(L4, n_max=2)
    atoms.calc = Calculator(pair, alpha=10.0, direct=True)
    e = atoms.get_potential_energy()
    atoms.calc = Calculator(pair, alpha=10.0)
    assert abs(atoms.get_potential_energy() / e - 1) < 1e-11
    model = Model(L4)
    padded_calc, direct_calc = (
        Calculator(model, alpha=10.0, free_space=False),
        Calculator(model, alpha=10.0, direct=True),
    )
    atoms.calc = direct_calc
    e = atoms.get_potential_energy()
    x = torch.tensor(atoms.positions, dtype=F64)
    alpha = torch.full((len(x),), 10 * Bohr**3, dtype=F64)
    with torch.no_grad():
        assert e == model.energy(x, None, alpha=alpha, fused=True).item()
    f = atoms.get_forces()
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()
    assert not calls
    atoms.calc = padded_calc
    assert abs(atoms.get_potential_energy() / e - 1) < 1e-4 and calls
    assert np.abs(atoms.get_forces() - f).max() < 2e-4 * np.abs(f).max()
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()
    atoms.calc = Calculator(model, alpha=10.0)
    assert abs(atoms.get_potential_energy() / e - 1) < 1e-7
    assert np.abs(atoms.get_forces() - f).max() < 3e-6 * np.abs(f).max()


def test_padded_translation(monkeypatch: pytest.MonkeyPatch):
    """The padded path centres the atoms first: a cluster moved by 4e5 Angstrom has the same
    forces and energy to rounding."""
    monkeypatch.setattr(calculator, "PADDING", 2.0)
    atoms = _cluster(8)
    atoms.calc = _long_range()
    e, f = atoms.get_potential_energy(), atoms.get_forces()
    atoms.positions += [3.1e5, 1.7e5, -2.2e5]
    assert atoms.get_potential_energy() == pytest.approx(e, rel=2e-11)
    assert np.abs(atoms.get_forces() - f).max() < 1e-8 * np.sqrt((f * f).mean())


def _chains(r: float, period: float = 2.5) -> Atoms:
    """Two parallel one-atom chains along z, r Angstrom apart."""
    cell = [[0, 0, 0], [0, 0, 0], [0, 0, period]]
    return Atoms("C2", positions=[[0, 0, 0], [r, 0, 0]], cell=cell, pbc=[False, False, True])


def test_wire_images():
    """Pair energy per period of two chains against the lattice sum of the dimer energy over
    16001 periods, free_space=False: the image error of the vacuum with a warning beyond LIMITS,
    and within 1 % with padding 10; invalid padding raises ValueError."""
    model = Model(L4, n_max=2, rank=None)
    dimer = Atoms("C2", positions=[[0, 0, 0], [7.0, 0, 0]])
    dimer.calc = Calculator(model, alpha=10.0, direct=True)
    t = dualectic.longrange.rings.coupling(torch.tensor([[7.0, 0, 0]], dtype=F64), 1 / UNIT)
    scale = dimer.get_potential_energy() / float((t * t).sum())

    def error(r: float, calc: Calculator) -> float:
        one = Atoms("C", cell=[[0, 0, 0], [0, 0, 0], [0, 0, 2.5]], pbc=[False, False, True])
        e = []
        for atoms in (_chains(r), one):
            atoms.calc = calc
            e.append(atoms.get_potential_energy())
        k = torch.arange(-8000, 8001, dtype=F64)
        u = torch.stack([torch.full_like(k, r), 0 * k, 2.5 * k], -1)
        t = dualectic.longrange.rings.coupling(u, 1 / UNIT)
        return (e[0] - 2 * e[1]) / (scale * float((t * t).sum())) - 1

    with pytest.warns(UserWarning, match="padding >= 6.0") as caught:
        padded = Calculator(model, alpha=10.0, free_space=False)
        assert error(40.0, padded) == pytest.approx(0.0095, abs=5e-4)
        assert error(60.0, padded) == pytest.approx(-0.035, abs=2e-3)
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wider = Calculator(model, alpha=10.0, padding=10.0, free_space=False)
        assert abs(error(60.0, wider)) < 0.01
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="padding"):
            Calculator(model, alpha=10.0, padding=bad)


# ---------------------------------------------------------------------------------------------
# the neighbour list of the ACE across calls


def _short_range(dtype: torch.dtype = F64, skin: float = 1.0) -> Calculator:
    """Model calculator of the small ACE alone with the given skin."""
    model = Model(L4, n_max=2, ace=_ace(), long_range=False).to(dtype)
    return Calculator(model, species=["C", "H"], skin=skin)


def _system_of(kind: str) -> Atoms:
    """Bulk cell of 32 atoms, slab of 18 or cluster of 20, species C and H."""
    atoms = {"bulk": lambda: _named("force32"), "slab": _slab, "cluster": _cluster}[kind]()
    atoms.symbols = ["C", "H"] * (len(atoms) // 2) + ["C"] * (len(atoms) % 2)
    return atoms


def _results(atoms: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
    stress = atoms.get_stress() if atoms.pbc.any() else np.zeros(6)
    return atoms.get_potential_energy(), atoms.get_forces(), stress


@pytest.mark.parametrize(("kind", "dtype"), [("bulk", F64), ("cluster", torch.float32)])
def test_neighbour_cache_over_a_trajectory(kind: str, dtype: torch.dtype):
    """60 steps of displacements, drift and (bulk) strain: with the cache (skin 1 Angstrom)
    outputs equal a rebuild-every-step calculator to rounding, and it rebuilds at most 6 times."""
    atoms = _system_of(kind)
    cached, fresh = _short_range(dtype), _short_range(dtype, skin=0.0)
    rng = np.random.default_rng(15)
    eps = rng.normal(size=(3, 3)) * 1e-4
    cell0, steps = atoms.cell.array.copy(), 60
    bound = (1e-13, 1e-12) if dtype == F64 else (1e-6, 5e-6)
    for step in range(steps):
        atoms.positions += (
            rng.normal(scale=0.05 / 3**0.5, size=atoms.positions.shape) + 0.03 / 3**0.5
        )
        if kind == "bulk":
            atoms.set_cell(cell0 @ (np.eye(3) + step * (eps + eps.T) / 2), scale_atoms=True)
        out = []
        for calc in (cached, fresh):
            atoms.calc = calc
            out.append(_results(atoms))
        (e, f, s), (e2, f2, s2) = out
        assert abs(e / e2 - 1) < bound[0]
        assert np.abs(f - f2).max() < bound[1] * np.abs(f2).max()
        assert np.abs(s - s2).max() <= bound[1] * np.abs(s2).max()
    assert fresh.neighbours.builds == steps and cached.neighbours.builds <= 6


def test_forces_across_rebuilds():
    """With a rebuild at every displaced evaluation (skin below h), forces and stress match ASE
    central differences within 1e-6."""
    for kind in ("bulk", "slab"):
        atoms = _system_of(kind)
        atoms.calc = _short_range(skin=5e-5)
        df, ds = _check_derivatives(atoms)
        assert df < 1e-6 and ds < 1e-6
        assert atoms.calc.neighbours.builds > 12


def test_neighbour_cache_cases(monkeypatch: pytest.MonkeyPatch):
    """Reuse and rebuild of the list per change of positions, symbols, dtype, atom count and pbc,
    each matching a rebuilding calculator (1e-12 float64, 1e-5 float32); no ACE, no list."""
    atoms = _system_of("bulk")
    calc = _short_range()
    atoms.calc = calc
    atoms.get_potential_energy()
    atoms.get_forces()
    assert calc.neighbours.builds == 1

    def check(builds: int, bound: float = 1e-12) -> None:
        got = _results(atoms)
        atoms.calc = Calculator(calc.model, species=["C", "H"], skin=0.0)
        expected = _results(atoms)
        atoms.calc = calc
        assert calc.neighbours.builds == builds
        assert abs(got[0] / expected[0] - 1) < bound
        for a, b in zip(got[1:], expected[1:], strict=True):
            assert np.abs(a - b).max() <= bound * np.abs(b).max()

    atoms.symbols = atoms.symbols[::-1]
    check(1)
    calc.model.float()
    check(1, 1e-5)
    calc.model.double()
    del atoms[3]
    check(2)
    atoms.pbc = (True, True, False)
    check(3)
    monkeypatch.setattr(dualectic.shortrange.neighbours, "_half", None)
    cluster = _cluster(8)
    cluster.calc = _long_range(direct=True)
    cluster.get_forces()
    assert cluster.calc.neighbours is None


def test_species_labels_kept(monkeypatch: pytest.MonkeyPatch):
    """Species labels reach the model as one tensor while symbols are unchanged; other symbols
    give new labels."""
    atoms, calc = _system_of("bulk"), _short_range()
    atoms.calc, seen, energy = calc, [], calc.model.energy

    def recorded(positions, cell, species, *args):
        seen.append(species)
        return energy(positions, cell, species, *args)

    monkeypatch.setattr(calc.model, "energy", recorded)
    for _ in range(2):
        atoms.positions += 0.01
        atoms.get_forces()
    atoms.symbols = atoms.symbols[::-1]
    atoms.get_forces()
    assert seen[0] is seen[1] and seen[2] is not seen[1]
    assert seen[2].tolist() == [["C", "H"].index(s) for s in atoms.get_chemical_symbols()]
