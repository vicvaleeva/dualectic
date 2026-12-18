"""The weighted CP compression of the channel coefficients (Section subsec:compression).

The coefficients c^sigma of each channel, shape (n_rad,) * (n - 1), are approximated by a CP form
of rank R_sigma (Eq. eq:sacp), c^sigma ~ sum_r prod_m U^{sigma,m}_{beta_m r}, by least squares in
||(G_{l_1}^(1/2) x .. x G_{l_(n-1)}^(1/2)) delta c^sigma||_F with G_l of Eq. eq:metric: a
Frobenius CP fit of X = (G^(1/2) x .. x G^(1/2)) c, mapped back with G^(-1/2). Two variables:
truncated SVD. More: alternating least squares, then Levenberg-Marquardt Gauss-Newton, the best
of _STARTS starts, the first from a higher-order SVD. Ranks may exceed n_rad.

The Gauss-Newton stage minimises 1/2 ||X - F||^2 + lambda/2 sum_m ||U^m||^2 with
lambda = _RIDGE ||X - F||^2 / sum_m ||U^m||^2 at the current factors. The ridge prevents
diverging cancelling rank-one terms (a best CP approximation need not exist), removes the
scaling null space, and vanishes with the residual. Stop when every Jacobian column makes a
cosine of at most _ANGLE with the residual, or no damping lowers the objective; _STEPS caps it.

Layout: per ring order a list over angular.channels(n, l_max) of the n - 1 factors
U^{sigma,m} [n_rad, R_sigma] (input of contract.contract_cp). Units eta = 1; for eta every factor
is multiplied by eta^(3(n+1)/(2(n-1))). Channels go by angular.channel_labels.

Files: orders 3 and 4 share factors_*_r{rank}.npz, an order n >= 5 has factors{n}_*_r{rank}.npz
(scripts/precompute/make_ring_factors.py; its uncompressed coefficients are not stored). A file
is read from the directory $DUALECTIC_DATA if it is there, else from the package; files are
written to $DUALECTIC_DATA if set, else to the package.

Sources: damping update of H. B. Nielsen, "Damping parameter in Marquardt's method",
IMM-REP-1999-05, Technical University of Denmark (1999). Non-existence of best low-rank
approximations: V. de Silva and L.-H. Lim, SIAM J. Matrix Anal. Appl. 30, 1084-1127 (2008).
"""

import json
import math
import os
import string
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.special import eval_hermitenorm, ndtr
from torch import Tensor

from dualectic.decomposition import coefficients
from dualectic.decomposition.angular import Channel, channel_labels, channels
from dualectic.decomposition.basis import RadialBasis

_DATA = Path(__file__).parent.parent / "data"
_DEPTHS = 0.25 * np.arange(41)  # eta d = 0, 0.25, .., 10 of Eq. eq:metric
_STARTS = 3
_SWEEPS = 400  # alternating least squares, at most
_STEPS = 20_000  # Gauss-Newton, at most (a safety cap)
_TRIALS = 30  # damping parameters tried in one Gauss-Newton step
_RIDGE = 1e-2  # the ridge as a fraction of the squared residual
_ANGLE = 1e-9  # convergence: largest cosine of a Jacobian column with the residual


class Fit(NamedTuple):
    """Weighted CP fit: factors, weighted relative error, Gauss-Newton steps, and whether it
    converged (rather than reaching _STEPS).
    """

    factors: list[Tensor]
    error: float
    steps: int
    converged: bool


def _half_space(s: float, p: int, l: int, d: np.ndarray) -> np.ndarray:
    """int_{z < d} chi_{s p l 0}(u) du for the rung of Definition def:rungs, in closed form.

    The z-marginal is (-1)^(l+p) Y_l^0(z^) h^(l+2p), h the normal density
    of variance s^2; its integral is (-1)^(p+1) Y_l^0(z^) He_(l+2p-1)(d/s)
    h(d) / s^(l+2p-1), or Y_0^0(z^) Phi(d/s) for l = p = 0.
    """
    y = math.sqrt((2 * l + 1) / (4 * math.pi))
    if l == p == 0:
        return y * ndtr(d / s)
    n = l + 2 * p - 1
    density = np.exp(-0.5 * (d / s) ** 2) / (math.sqrt(2 * math.pi) * s ** (n + 1))
    return (-1) ** (p + 1) * y * eval_hermitenorm(n, d / s) * density


def metric(
    l: int,
    basis: RadialBasis,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """G_l of Eq. eq:metric, [n_rad, n_rad]: I + <v(d) v(d)^T>_d + delta_l0 phi(0) phi(0)^T.

    v_beta(d) = int_{z < d} phi_{beta l 0}, averaged over d = 0, 0.25, .., 10 (units eta = 1).
    """
    rungs = np.stack([_half_space(s, p, l, _DEPTHS) for s, p in basis.rungs()], axis=-1)
    v = torch.from_numpy(rungs) @ basis.onb(l).T
    vv = v.T @ v
    vv = (vv + vv.T) / 2  # exactly symmetric whatever the order of the BLAS sums (same bits if so)
    g = torch.eye(basis.n_rad, dtype=torch.float64) + vv / len(_DEPTHS)
    if l == 0:
        origin = basis.radial(0, torch.zeros(1, dtype=torch.float64))[0] / math.sqrt(4 * math.pi)
        g = g + origin[:, None] * origin[None, :]
    return g.to(dtype=dtype, device=device)


def _full(factors: Sequence[Tensor]) -> Tensor:
    """The CP form sum_r prod_m factors[m][beta_m, r]."""
    idx = string.ascii_lowercase[: len(factors)]
    return torch.einsum(",".join(i + "z" for i in idx) + "->" + idx, *factors)


def _mttkrp(x: Tensor, factors: Sequence[Tensor], k: int) -> Tensor:
    """x contracted with all factors but the k-th, [n_k, R]."""
    idx = string.ascii_lowercase[: x.dim()]
    others = [m for m in range(x.dim()) if m != k]
    spec = idx + "," + ",".join(idx[m] + "z" for m in others) + "->" + idx[k] + "z"
    return torch.einsum(spec, x, *[factors[m] for m in others])


def _hadamard(grams: Sequence[Tensor], skip: tuple[int, ...]) -> Tensor:
    """Entrywise product of the Gram matrices not in skip (all ones if none is left)."""
    out = torch.ones_like(grams[0])
    for m, g in enumerate(grams):
        if m not in skip:
            out = out * g
    return out


def _balanced(factors: list[Tensor]) -> list[Tensor]:
    """Same CP form with columns of equal norm in every factor; a term that vanished is kept."""
    norms = torch.stack([f.norm(dim=0) for f in factors])
    scale = norms.prod(0) ** (1 / len(factors)) / norms
    scale = torch.where(norms.prod(0) > 0, scale, torch.ones_like(scale))
    return [f * s for f, s in zip(factors, scale, strict=True)]


def _als(x: Tensor, factors: list[Tensor]) -> list[Tensor]:
    """Alternating least squares, at most _SWEEPS
    sweeps; stops when ten sweeps gain less than 1e-10."""
    eye = torch.eye(factors[0].shape[1], dtype=x.dtype, device=x.device)
    last = math.inf
    for sweep in range(_SWEEPS):
        for k in range(len(factors)):
            v = _hadamard([f.T @ f for f in factors], (k,))
            ridge = 1e-13 * v.diagonal().mean() * eye
            factors[k] = torch.linalg.solve(v + ridge, _mttkrp(x, factors, k).T).T
        if sweep % 10 == 9:
            error = float((x - _full(factors)).norm())
            if last - error < 1e-10 * error:
                break
            last = error
    return factors


def _normal_matrix(factors: list[Tensor]) -> Tensor:
    """J^T J of the CP form in all factor entries (row-major F_k[i, r]).

    Block (k, k) is I x Gamma_k, block (k, l) has entries F_k[i, s] F_l[j, r] Gamma_kl[r, s], Gamma
    the entrywise product of the Gram matrices of the other factors.
    """
    grams = [f.T @ f for f in factors]
    rows = []
    for k, fk in enumerate(factors):
        row = []
        for l, fl in enumerate(factors):
            if k == l:
                eye = torch.eye(fk.shape[0], dtype=fk.dtype, device=fk.device)
                block = torch.kron(eye, _hadamard(grams, (k,)))
            else:
                block = torch.einsum("rs,is,jr->irjs", _hadamard(grams, (k, l)), fk, fl)
            row.append(block.reshape(fk.numel(), fl.numel()))
        rows.append(torch.cat(row, dim=1))
    return torch.cat(rows)


def _objective(x: Tensor, factors: list[Tensor], ridge: float) -> tuple[Tensor, float]:
    """Residual F - X and 1/2 ||F - X||^2 + ridge/2 sum_m ||U^m||^2."""
    residual = _full(factors) - x
    penalty = sum(float(f.square().sum()) for f in factors)
    return residual, 0.5 * (float(residual.square().sum()) + ridge * penalty)


def _gauss_newton(
    x: Tensor, factors: list[Tensor], limit: int = _STEPS
) -> tuple[list[Tensor], int, bool]:
    """Levenberg-Marquardt Gauss-Newton (H + mu diag H)
    with the ridge; returns factors, steps, converged."""
    shapes = [f.shape for f in factors]
    residual = _full(factors) - x
    mu, nu = 1e-3, 2.0
    for step in range(limit):
        squares = float(residual.square().sum())
        if squares == 0:
            return factors, step, True
        ridge = _RIDGE * squares / sum(float(f.square().sum()) for f in factors)
        cost = 0.5 * (1 + _RIDGE) * squares
        grams = [f.T @ f for f in factors]
        gradient = [_mttkrp(residual, factors, k) + ridge * f for k, f in enumerate(factors)]
        cosine = max(
            float((g.abs() / _hadamard(grams, (k,)).diagonal().sqrt()).max())
            for k, g in enumerate(gradient)
        ) / math.sqrt(squares)
        if cosine <= _ANGLE:
            return factors, step, True
        gradient = torch.cat([g.flatten() for g in gradient])
        h = _normal_matrix(factors)
        h.diagonal().add_(ridge)
        damping = h.diagonal().diag()
        for _ in range(_TRIALS):
            chol, info = torch.linalg.cholesky_ex(h + mu * damping)
            if info:
                mu, nu = mu * nu, 2 * nu
                continue
            delta = torch.cholesky_solve(-gradient[:, None], chol)[:, 0]
            parts = delta.split([math.prod(s) for s in shapes])
            trial = [f + p.view(s) for f, p, s in zip(factors, parts, shapes, strict=True)]
            trial_residual, new = _objective(x, trial, ridge)
            if new < cost:
                predicted = -float(gradient @ delta + 0.5 * delta @ (h @ delta))
                gain = (cost - new) / predicted
                factors, residual = trial, trial_residual
                mu, nu = mu * max(1 / 3, 1 - (2 * gain - 1) ** 3), 2.0
                break
            mu, nu = mu * nu, 2 * nu
        else:
            return factors, step, True
    return factors, limit, False


def _starts(x: Tensor, rank: int, generator: torch.Generator) -> list[list[Tensor]]:
    """_STARTS initial factors: HOSVD vectors (random columns of scale 0.1 beyond) plus noise of
    0.01, then standard normal ones. Drawn on the CPU.
    """

    def normal(n: int, r: int) -> Tensor:
        return torch.randn(n, r, generator=generator, dtype=x.dtype).to(x.device)

    first = []
    for k, n in enumerate(x.shape):
        u = torch.linalg.svd(x.movedim(k, 0).reshape(n, -1), full_matrices=False)[0]
        f = torch.cat([u[:, :rank], 0.1 * normal(n, rank - min(rank, u.shape[1]))], dim=1)
        first.append(f + 0.01 * normal(n, rank))
    return [first] + [[normal(n, rank) for n in x.shape] for _ in range(_STARTS - 1)]


def fit_cp(x: Tensor, rank: int, seed: int, limit: int = _STEPS) -> Fit:
    """CP fit of rank to x (n_1, .., n_m), m >= 2: ALS then Gauss-Newton from _STARTS seeded starts.

    Returns the smallest ||x - fit||_F / ||x||_F; factors [n_k, rank] in the dtype and device of x.
    """
    generator = torch.Generator().manual_seed(seed)
    best = None
    for start in _starts(x, rank, generator):
        factors, steps, converged = _gauss_newton(x, _balanced(_als(x, start)), limit)
        error = float((x - _full(factors)).norm() / x.norm())
        if best is None or math.isnan(best.error) or error < best.error:
            best = Fit(factors, error, steps, converged)
    return best._replace(factors=_balanced(best.factors))


def _roots(g: Tensor) -> tuple[Tensor, Tensor]:
    """G^(1/2) and G^(-1/2) of a symmetric positive definite G."""
    e, q = torch.linalg.eigh(g)
    return (q * e.sqrt()) @ q.T, (q / e.sqrt()) @ q.T


def fit(c: Tensor, metrics: Sequence[Tensor], rank: int, seed: int, limit: int = _STEPS) -> Fit:
    """Factors U^m [n_rad, rank] of Eq. eq:sacp fitted to c (shape (n_rad,) * m, m = len(metrics))
    in ||(G_1^(1/2) x .. x G_m^(1/2)) (c - fit)||_F, and that error relative to the weighted norm
    of c; dtype and device of c.

    m = 2: truncated SVD of G_1^(1/2) c G_2^(1/2) mapped back (Section subsec:compression), singular
    values split evenly, zero columns beyond n_rad. m >= 3: fit_cp of the weighted tensor, at
    most limit Gauss-Newton steps per start. Determined by the seed.
    """
    roots = [_roots(g) for g in metrics]
    x = c
    for k, (half, _) in enumerate(roots):
        x = torch.tensordot(half, x.movedim(k, 0), dims=1).movedim(0, k)
    if len(metrics) == 2:
        u, s, vh = torch.linalg.svd(x)
        pad = x.new_zeros(x.shape[0], max(0, rank - s.numel()))
        root = s[:rank].sqrt()
        weighted = [
            torch.cat([u[:, :rank] * root, pad], 1),
            torch.cat([vh[:rank].T * root, pad], 1),
        ]
        result = Fit(weighted, float(s[rank:].square().sum().sqrt() / x.norm()), 0, True)
    else:
        result = fit_cp(x, rank, seed, limit)
    factors = [inverse @ f for (_, inverse), f in zip(roots, result.factors, strict=True)]
    return result._replace(factors=factors)


def _label(degrees: tuple[int, ...], intermediate: tuple[int, ...]) -> str:
    return "_".join(map(str, degrees)) + "".join(f"_L{l}" for l in intermediate)


def label(channel: Channel) -> str:
    """Channel name: degrees, then L and the intermediate degree ("1_1_2", "1_1_2_2_L2")."""
    return _label(channel.degrees, channel.intermediate)


def _seed(seed: int, order: int, degrees: tuple[int, ...], intermediate: tuple[int, ...]) -> int:
    """Seed of one channel's fit from the set seed and the channel label (independent of l_max)."""
    entropy = [seed, order, *degrees, *intermediate]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def compress(order: int, basis: RadialBasis, ranks: Sequence[int], seed: int) -> list[Fit]:
    """Weighted CP fits of coefficients.load for
    angular.channels(order, basis.l_max), ranks per channel.

    float64 on the CPU. A channel whose coefficients are an earlier channel's reversed (to 1e-12 of
    the largest entry, coefficients.reverse) with the same rank reuses that fit, factors reversed.
    """
    chans, cs = channels(order, basis.l_max), coefficients.load(order, basis)
    metrics = [metric(l, basis) for l in range(basis.l_max + 1)]
    index = {(ch.degrees, ch.intermediate): i for i, ch in enumerate(chans)}
    dims = tuple(range(order - 2, -1, -1))
    fits: list[Fit] = []
    for i, (ch, c, rank) in enumerate(zip(chans, cs, ranks, strict=True)):
        j = index[ch.degrees[::-1], ch.intermediate]
        if j < i and rank == ranks[j]:
            sign = (chans[j].dense().permute(dims) * ch.dense()).sum()
            if (sign * cs[j].permute(dims) - c).abs().max() <= 1e-12 * c.abs().max():
                reverse = fits[j].factors[::-1]
                fits.append(fits[j]._replace(factors=[sign * reverse[0], *reverse[1:]]))
                continue
        start = _seed(seed, order, ch.degrees, ch.intermediate)
        fits.append(fit(c, [metrics[l] for l in ch.degrees], rank, start))
    return fits


def stars(order: int, l_max: int, ranks: Sequence[int]) -> int:
    """sum_sigma R_sigma N_sigma, the stars per atom of Eq. eq:compressed_energy."""
    chans = channels(order, l_max)
    return sum(r * ch.value.numel() for ch, r in zip(chans, ranks, strict=True))


def data_dir() -> Path:
    """Directory new factor files are written to: $DUALECTIC_DATA if set, else the package's."""
    own = os.environ.get("DUALECTIC_DATA")
    return Path(own).expanduser() if own else _DATA


def _name(basis: RadialBasis, rank: int, order: int) -> str:
    """File name of the factors: orders 3 and 4 share one file, a higher order has its own."""
    stem = f"factors{order}" if order >= 5 else "factors"
    return f"{stem}_q{basis.q}_ns{basis.n_s}_ph{basis.p_h}_r{rank}.npz"


def _path(basis: RadialBasis, rank: int, order: int = 4) -> Path:
    """The file to read: in data_dir() if it is there, else in the package."""
    name = _name(basis, rank, order)
    own = data_dir() / name
    return own if own.exists() else _DATA / name


def save(
    basis: RadialBasis, rank: int, factors: dict[int, list[list[Tensor]]], provenance: str
) -> Path:
    """Write factors {order: layout} and provenance (JSON) to data_dir(); returns the path.

    factors holds orders 3 and 4, or one higher order (ValueError otherwise).
    """
    names = {_name(basis, rank, order) for order in factors}
    if len(names) != 1:
        raise ValueError("orders 3 and 4 and every higher order are saved in separate files")
    arrays = {
        f"u{order}_{_label(*lab)}_{m}": u.numpy()
        for order, fs in factors.items()
        for lab, us in zip(channel_labels(order, basis.l_max), fs, strict=True)
        for m, u in enumerate(us)
    }
    path = data_dir() / names.pop()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, provenance=np.array(provenance), **arrays)
    return path


def load(
    order: int,
    basis: RadialBasis,
    rank: int = 16,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> list[list[Tensor]]:
    """Factors of ring order n >= 3 for the radial parameters of basis and the rank.

    Channels of angular.channel_labels(order, basis.l_max). Order 4 has the rank in every
    channel and twice it in (0, 0, 0), order 3 full rank, a higher order the rank and twice it
    in the channel of degrees zero. Shipped: rank 16 for orders 3 and 4 (l_max <= 8), rank 12
    for order 5 (l_max <= 4); scripts/precompute/make_factors.py (orders 3, 4) and
    make_ring_factors.py (higher orders) make others.
    FileNotFoundError if no file exists; ValueError if basis.l_max exceeds the file's.
    """
    path = _path(basis, rank, order)
    script = "make_ring_factors.py" if order >= 5 else "make_factors.py"
    if not path.exists():
        raise FileNotFoundError(
            f"no factors {path.name} in {data_dir()} or the package: make them with "
            f"scripts/precompute/{script}"
        )
    labels = channel_labels(order, basis.l_max)
    with np.load(path) as table:
        if f"u{order}_{_label(*labels[-1])}_0" not in table.files:
            stored = max(int(k.split("_")[1]) for k in table.files if k.startswith(f"u{order}_"))
            raise ValueError(
                f"{path} holds the order-{order} factors up to l_max = {stored}, not "
                f"{basis.l_max}: make them with scripts/precompute/{script}"
            )
        return [
            [
                torch.as_tensor(table[f"u{order}_{_label(*lab)}_{m}"], dtype=dtype, device=device)
                for m in range(order - 1)
            ]
            for lab in labels
        ]


def provenance(basis: RadialBasis, rank: int = 16, order: int = 4) -> dict:
    """Provenance stored with the factors (basis, source hashes, fit parameters, errors, steps)."""
    with np.load(_path(basis, rank, order)) as table:
        return json.loads(str(table["provenance"]))
