"""The angular and radial errors of products of two couplings (Appendix app:radial_test).

In units eta = 1. For centres a, a', the 36 products F_c of the entries of T_eta(. - a) and
T_eta(. - a') are projected onto the real spherical harmonics on the quadrature rule; N, N^<= and
G (Eq. eq:error_ratios) follow, and the frame enters only through x (Eq. eq:max_frames).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from torch import Tensor

from dualectic.decomposition.angular import sphere_rule, spherical_harmonics
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coupling import coupling

# The six distinct entries (mu, nu), mu <= nu, of a symmetric 3 x 3 matrix, in the order of F_c:
# c = 6 e + e' for the entry e of T_eta(. - a) and the entry e' of T_eta(. - a').
_MU = np.array([0, 1, 2, 0, 0, 1])
_NU = np.array([0, 1, 2, 1, 2, 2])
_OFF = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
# The eight index choices (ij)(kl) of the paragraph "All frames", from 0.
INDEX_CHOICES = (
    ((0, 0), (0, 0)),
    ((0, 0), (1, 1)),
    ((0, 0), (0, 1)),
    ((0, 0), (1, 2)),
    ((0, 1), (0, 0)),
    ((0, 1), (2, 2)),
    ((0, 1), (0, 1)),
    ((0, 1), (0, 2)),
)
_GAMMAS = (0, 15, 30, 45, 60, 90, 135, 180)
_GAMMAS_EQUAL = (2.5, 5, 7.5, 10, 20, 25, 35, 40, 50, 75, 105, 120, 150, 165, 172.5)
_CHUNK = 32  # radii per block of products (36 x 32 x 4608 doubles)
_ROTATIONS = 5000  # random rotations per block
_SEED = 0


@dataclass(frozen=True)
class Rule:
    """Quadrature of the paragraph "Quadrature": Gauss-Legendre (`nodes` per interval of `width`)
    on [0, 6] and on [6 1.25^(k-1), 6 1.25^k], k = 1..13, times angular.sphere_rule of degree
    `sphere`. Default 518 radii, 48 x 96 directions; FINE_RULE 860 radii, 72 x 144."""

    width: float = 0.25
    nodes: int = 14
    sphere: int = 95

    def radii(
        self, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None
    ) -> tuple[Tensor, Tensor]:
        """Nodes u_n and weights w_n of the rule in the radius."""
        k = round(6 / self.width)
        edges = [6 * i / k for i in range(k + 1)] + [6 * 1.25**i for i in range(1, 14)]
        return gauss_legendre(edges, self.nodes, dtype, device)


FINE_RULE = Rule(0.2, 20, 143)


def centre_pairs(a0: float) -> list[tuple[float, float, float]]:
    """The 67 triples (r, r', gamma) of the set S(a0) of the paragraph "All centres", gamma in
    degrees; for r' = 0, where the angle plays no role, gamma = 0 only."""
    radii = [0, 0.5 * a0, 0.75 * a0, a0]
    pairs = [(r, rp, g) for r in radii for rp in radii if 0 < rp <= r for g in _GAMMAS]
    return [(r, 0, 0) for r in radii] + pairs + [(a0, a0, g) for g in _GAMMAS_EQUAL]


def centres(
    r: float,
    r_prime: float,
    gamma: float,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """The centres a = (0, 0, r) and a' = r' (sin gamma, 0, cos gamma), gamma in degrees."""
    g = math.radians(gamma)
    a = torch.tensor([0.0, 0.0, r], dtype=dtype, device=device)
    a_prime = torch.tensor([math.sin(g), 0.0, math.cos(g)], dtype=dtype, device=device)
    return a, r_prime * a_prime


@dataclass(frozen=True)
class Components:
    """Products of two couplings on the rule: u, w [n_u]; h = sqrt(w_n) u_n F_{c,lm}(u_n)
    [36, n_u, (l_max + 1)^2], index l^2 + l + m; n, the matrix N [36, 36]."""

    u: Tensor
    w: Tensor
    h: Tensor
    n: Tensor


def components(a: Tensor, a_prime: Tensor, l_max: int = 8, rule: Rule = Rule()) -> Components:
    """F_{c,lm}(u_n) and N of the paragraph "Quadrature" for the centres a, a' [3]."""
    u, w = rule.radii(a.dtype, a.device)
    x, v = sphere_rule(rule.sphere, a.dtype, a.device)
    yv = spherical_harmonics(l_max, x) * v[:, None]
    n = a.new_zeros(36, 36)
    hs = []
    for uc, wc in zip(u.split(_CHUNK), w.split(_CHUNK), strict=True):
        p = uc[:, None, None] * x
        t1, t2 = (coupling(p - c, 1.0)[..., _MU, _NU].permute(2, 0, 1) for c in (a, a_prime))
        f = (t1[:, None] * t2[None]).reshape(36, len(uc), len(x))
        hs.append(f @ yv * (wc.sqrt() * uc)[:, None])
        fw = f * (wc * uc * uc)[:, None] * v
        n += fw.reshape(36, -1) @ f.reshape(36, -1).T
    return Components(u, w, torch.cat(hs, 1), n)


def angular_matrix(comp: Components, l_max: int) -> Tensor:
    """N^<= for the degrees l <= l_max, [36, 36]; x^T (N - N^<=) x is the squared angular error."""
    h = comp.h[:, :, : (l_max + 1) ** 2].reshape(36, -1)
    return h @ h.T


def radial_space(basis: RadialBasis, l: int, u: Tensor, w: Tensor) -> Tensor:
    """Orthonormal basis [n_u, n_rad] of sqrt(w_n) u_n W_l in the weighted samples: the Q of the QR
    factorisation of sqrt(w_n) u_n g(u_n) for g = u^(l + 2p) exp(-u^2 / 2 s^2), (s, p) the rungs."""
    g = torch.stack([u ** (l + 2 * p) * torch.exp(-u * u / (2 * s * s)) for s, p in basis.rungs()])
    g = (w.sqrt() * u) * g
    return torch.linalg.qr((g / torch.linalg.norm(g, dim=1, keepdim=True)).T).Q


def radial_matrix(comp: Components, basis: RadialBasis) -> Tensor:
    """G of the paragraph "Quadrature" for l <= basis.l_max, [36, 36]: the Gram matrix of the
    radial residuals F_{c,lm} - Pi_l F_{c,lm} (Eq. eq:radial_error_channels)."""
    g = comp.h.new_zeros(36, 36)
    for l in range(basis.l_max + 1):
        q = radial_space(basis, l, comp.u, comp.w)
        h = comp.h[:, :, l * l : (l + 1) ** 2]
        res = h - torch.einsum("nb,cbm->cnm", q, torch.einsum("nb,cnm->cbm", q, h))
        res = res.reshape(36, -1)
        g += res @ res.T
    return g


def _rotation(t: np.ndarray) -> np.ndarray:
    """R(t), the rotation by the angle |t| about the axis t (Rodrigues' formula), in the form
    cos|t| I + sinc|t| [t]_x + (1 - cos|t|) / |t|^2 t t^T, which has no singularity at t = 0."""
    a, b, c = t
    th = math.sqrt(a * a + b * b + c * c)
    s = math.sin(th) / th if th else 1.0
    k = 0.5 * (math.sin(th / 2) / (th / 2)) ** 2 if th else 0.5
    co = math.cos(th)
    return np.array(
        [
            [co + k * a * a, k * a * b - s * c, k * a * c + s * b],
            [k * a * b + s * c, co + k * b * b, k * b * c - s * a],
            [k * a * c - s * b, k * b * c + s * a, co + k * c * c],
        ]
    )


def frame_coefficients(rot: np.ndarray, ij: tuple[int, int], kl: tuple[int, int]) -> np.ndarray:
    """x_c = y^ij_{mu nu} y^kl_{mu' nu'} of the paragraph "All frames" for the frames
    f_i = rot e_i, rot [..., 3, 3]; result [..., 36]."""

    def y(i: int, j: int) -> np.ndarray:
        fi, fj = rot[..., :, i], rot[..., :, j]
        return fi[..., _MU] * fj[..., _NU] + _OFF * fi[..., _NU] * fj[..., _MU]

    y1, y2 = y(*ij), y(*kl)
    return (y1[..., :, None] * y2[..., None, :]).reshape(*rot.shape[:-2], 36)


def _objective(
    t: np.ndarray, ij: tuple[int, int], kl: tuple[int, int], m: np.ndarray, n: np.ndarray | None
) -> float:
    """Minus the square of the ratio of Eq. eq:max_frames, or -x^T m x for n = None, at the frame
    R(t) e_i."""
    x = frame_coefficients(_rotation(t), ij, kl)
    value = x @ m @ x
    return -(value if n is None else value / (x @ n @ x))


def frame_max(m: np.ndarray, n: np.ndarray | None = None) -> float:
    """Eq. eq:max_frames: the maximum of (x^T m x / x^T n x)^(1/2) (n None: (x^T m x)^(1/2)) over
    the eight index choices and the frames R(t) e_i, by Nelder-Mead from t = 0 and five seeded
    random starts."""
    random = np.random.default_rng(_SEED).uniform(-np.pi, np.pi, (5, 3))
    starts = np.concatenate([np.zeros((1, 3)), random])
    best = max(
        -minimize(_objective, t0, (ij, kl, m, n), method="Nelder-Mead").fun
        for ij, kl in INDEX_CHOICES
        for t0 in starts
    )
    return math.sqrt(best)


def random_frames_max(m: np.ndarray, n: np.ndarray, count: int = 40_000) -> float:
    """The largest (x^T m x / x^T n x)^(1/2) over `count` random rotations (fixed seed) and all
    81 indices: the check of Eq. eq:max_frames."""
    rots = Rotation.random(count, random_state=_SEED).as_matrix()
    best = 0.0
    for r in np.split(rots, range(_ROTATIONS, count, _ROTATIONS)):
        for ij in np.ndindex(3, 3):
            for kl in np.ndindex(3, 3):
                x = frame_coefficients(r, ij, kl)
                ratio = np.einsum("rc,cd,rd->r", x, m, x) / np.einsum("rc,cd,rd->r", x, n, x)
                best = max(best, ratio.max())
    return math.sqrt(best)


@dataclass(frozen=True)
class Errors:
    """Per basis [n_bases], maximised over frames and indices (and over S(a0) for maxima): rho,
    the radial error relative to the product norm (Eq. eq:error_ratios); delta, the radial error;
    ang, the angular error relative to the product norm at the basis's l_max."""

    rho: np.ndarray
    delta: np.ndarray
    ang: np.ndarray


def pair_errors(
    r: float, r_prime: float, gamma: float, bases: Sequence[RadialBasis], rule: Rule = Rule()
) -> Errors:
    """rho_rad(r, r', gamma) of Eq. eq:max_frames, delta_rad and rho_ang in the same way."""
    comp = components(*centres(r, r_prime, gamma), max(b.l_max for b in bases), rule)
    n = comp.n.numpy()
    ang = {l: frame_max(n - angular_matrix(comp, l).numpy(), n) for l in {b.l_max for b in bases}}
    gs = [radial_matrix(comp, b).numpy() for b in bases]
    return Errors(
        np.array([frame_max(g, n) for g in gs]),
        np.array([frame_max(g) for g in gs]),
        np.array([ang[b.l_max] for b in bases]),
    )


def radial_errors(a0: float, bases: Sequence[RadialBasis], rule: Rule = Rule()) -> Errors:
    """The maxima of Eq. eq:max_centres over the 67 pairs of centres of S(a0)."""
    errs = [pair_errors(*c, bases, rule) for c in centre_pairs(a0)]
    return Errors(*(np.max([getattr(e, k) for e in errs], axis=0) for k in ("rho", "delta", "ang")))


def condition_number(basis: RadialBasis, l: int = 0) -> float:
    """Condition number of the Gram matrix of the normalised radial functions of degree l (last
    column of Table tab:radial at l = 0), from the closed form of Appendix app:radial_test."""
    with mp.workdps(60):

        def entry(s: float, p: int, t: float, r: int) -> mp.mpf:
            e = l + p + r + mp.mpf(3) / 2
            return mp.gamma(e) * (2 / (mp.mpf(s) ** 2 + mp.mpf(t) ** 2)) ** e

        rungs = basis.rungs()
        norm = [mp.sqrt(entry(s, p, s, p)) for s, p in rungs]
        gram = mp.matrix(
            [
                [entry(*a, *b) / (na * nb) for b, nb in zip(rungs, norm, strict=True)]
                for a, na in zip(rungs, norm, strict=True)
            ]
        )
        ev = mp.eigsy(gram, eigvals_only=True)
        return float(ev[len(rungs) - 1] / ev[0])
