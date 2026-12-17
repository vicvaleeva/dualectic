"""The interaction of two clusters per ring order at growing distance, model (direct sums, l_max 4,
rank 16) against the ring terms of PseudoMBD. Angstrom and eV; 1/eta = 2.5 Angstrom,
alpha = 20 bohr^3, omega0 = 0.43 Ha.

Measured (two clusters of 4 atoms, seed 1): the pair term is exact; the orders 3 and 4 of the
interaction are within 6 % of their reference at 2/eta; from 4/eta on, order 3 is off by about its
own size or more, and order 4 by 4 to 30 % between 8/eta and 16/eta and by more than its size at
24/eta. Their summed error stays below 1 % of the pair interaction up to 24/eta.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.units import Bohr

from dualectic import Dualectic, PseudoMBD, RadialBasis

ALPHA = 20.0  # bohr^3
MODELS = {n: Dualectic(RadialBasis(l_max=4), n_max=n) for n in (2, 3, 4)}


def _cluster(rng: np.random.Generator, n: int) -> np.ndarray:
    """n points in a 4 Angstrom cube, at least 1.4 Angstrom apart, [n, 3]."""
    points = [np.zeros(3)]
    while len(points) < n:
        p = rng.uniform(-2.0, 2.0, 3)
        if min(np.linalg.norm(p - q) for q in points) > 1.4:
            points.append(p)
    return np.array(points)


def _model_terms(positions: np.ndarray) -> np.ndarray:
    """E^(2), E^(3), E^(4) of the model in eV, as differences of n_max."""
    p = torch.tensor(positions, dtype=torch.float64)
    a = torch.full((len(p),), ALPHA * Bohr**3, dtype=torch.float64)
    e = [float(MODELS[n].energy(p, None, alpha=a)) for n in (2, 3, 4)]
    return np.array([e[0], e[1] - e[0], e[2] - e[1]])


def _reference_terms(positions: np.ndarray) -> np.ndarray:
    """E^(2), E^(3), E^(4) of pseudo-MBD in eV."""
    atoms = Atoms(f"C{len(positions)}", positions=positions)
    return PseudoMBD(alpha=ALPHA, kgrid=(1, 1, 1)).get_property("ring_energies", atoms)


def _interactions(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E(a + b) - E(a) - E(b) per order: model, reference."""
    out = []
    for terms in (_model_terms, _reference_terms):
        out.append(terms(np.vstack([a, b])) - terms(a) - terms(b))
    return out[0], out[1]


@pytest.mark.parametrize("distance", [5.0, 10.0, 15.0, 20.0, 30.0, 60.0])
def test_far_parts(distance: float):
    """Pair term exact; orders 3 and 4 within 1 % of the pair interaction at every distance,
    and each within 6 % of its own reference at 2/eta only."""
    rng = np.random.default_rng(1)
    a, b = _cluster(rng, 4), _cluster(rng, 4) + [distance, 0.3, -0.2]
    model, reference = _interactions(a, b)
    error = model - reference
    assert error[0] == pytest.approx(0.0, abs=1e-9 * abs(reference[0]) + 1e-15)  # rounding
    assert abs(error[1] + error[2]) < 1e-2 * abs(reference[0])
    if distance == 5.0:
        assert np.abs(error[1:] / reference[1:]).max() < 0.06
    if distance >= 10.0:  # the limit: order 3 is not resolved apart from the pair interaction
        assert abs(error[1] / reference[1]) > 0.5
