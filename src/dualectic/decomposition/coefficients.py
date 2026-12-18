"""The coefficients of the assigned kernel in the orthonormal basis, as free-space
integrals, in the invariant channels (Sections subsec:free_space, subsec:pivot_assignment).

Layout: per ring order a list over angular.channels(n, l_max) of tensors (n_rad,) * (n - 1),
c^sigma of Eq. eq:channels; variable m has degree channel.degrees[m - 1]. Units eta = 1;
c^(eta) = eta^(3(n+1)/2) c^(1) (Section subsec:free_space).

The first chain function Z_nu of Eq. eq:first_chain is a sum over (J, J') of an
angular tensor times z_JJ'(u) Y_J'^M'(u^), with radial integrals on Gauss-Legendre panels
(Quadrature; Eqs. eq:rule_forward and eq:rule_backward). The near-part transform is numerical,
the far part is the full closed form minus it. With m = 2 in Eq. eq:coefficients_one_variable,

    c^sigma = sqrt(4 pi (2 l_2 + 1)) int u^2 R_{beta_2 l_2}(u)
              sum_{mu_1 mu_3} C^sigma_{mu_1 0 mu_3} Tr[Z_fwd(u z) Z_bwd(u z)^T] du,

Z_fwd over couplings 0 and 1; Z_bwd = T(u_2) for n = 3, the chain over couplings 3 and 2 for n = 4.

From order 5 (Chains, join, ring) the variables are split in two halves. Each half is a chain
from the pivot, built one variable at a time on the z axis, and the halves are joined through
the coupling between them in k-space:

    c^sigma = (2 pi^2)^-1 int k^2 t_hat(k) sum_(M, i, j) Y_left[M, i, j](k z^) S(z^)_jj
              Y_right[M, i, j](k z^) dk / sqrt(2L + 1).

Coefficients are computed one tuple of degrees at a time and are not stored.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import logm
from scipy.special import spherical_jn
from torch import Tensor

from dualectic.decomposition import patterns
from dualectic.decomposition.angular import (
    Channel,
    channel_labels,
    channels,
    half,
    intermediates,
    invariant,
    product_coefficients,
    solid_harmonics_recurrence,
    sphere_rule,
    spherical_harmonics,
    split,
    tensor,
)
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coupling import radial, radial_hat
from dualectic.decomposition.patterns import Pattern

_DATA = Path(__file__).parent.parent / "data"
_PART = {True: "near", False: "far"}
_S_Z = torch.tensor([-1.0, -1.0, 2.0], dtype=torch.float64).diag()  # S(z^) = 3 z z^T - I
_JOIN_PANEL = 0.25  # panels of the k-rule of the last integral from order 5


@dataclass(frozen=True)
class Quadrature:
    """Gauss-Legendre rules, `nodes` per panel: r and u panels of 0.25 on [0, 6] and 0.5 on [6,
    r_max]; k panels of 0.125 on [0, k_max].
    """

    nodes: int = 12
    r_max: float = 60.0
    k_max: float = 14.0

    def radii(self) -> tuple[Tensor, Tensor]:
        """Nodes and weights of the rule in r and u."""
        edges = np.r_[np.arange(0, 6, 0.25), np.arange(6, self.r_max + 0.25, 0.5)]
        return gauss_legendre(edges, self.nodes)

    def waves(self, panel: float = 0.125) -> tuple[Tensor, Tensor]:
        """Nodes and weights of the rule in k, panels of width panel."""
        return gauss_legendre(np.arange(0, self.k_max + panel / 2, panel), self.nodes)


def _bessel(order: int, k: Tensor, x: Tensor) -> Tensor:
    """j_order(k x) for all pairs, [len(k), len(x)]."""
    return torch.from_numpy(spherical_jn(order, np.outer(k.numpy(), x.numpy())))


def _pairs(l: int) -> list[tuple[int, int]]:
    """(J, J') of Eq. eq:first_chain: J in l - 2, l, l + 2, J' in J - 2, J, J + 2."""
    return [(j, jp) for j in (l - 2, l, l + 2) if j >= 0 for jp in (j - 2, j, j + 2) if jp >= 0]


def _angular(l: int, a: Tensor) -> Tensor:
    """A[mu, i, k, p, q] = sum_{M, j} a^{l mu, ij}_{JM} a^{JM, jk}_q of Eq. eq:first_chain.

    Shape [2l + 1, 3, 3, P, (l + 5)^2], (J, J') = _pairs(l)[p], q = J'^2 + J' + M'; a from
    Eq. eq:rule_product.
    """
    pairs = _pairs(l)
    out = a.new_zeros(2 * l + 1, 3, 3, len(pairs), (l + 5) ** 2)
    for p, (j, jp) in enumerate(pairs):
        first = a[l * l : (l + 1) ** 2, :, :, j * j : (j + 1) ** 2]
        second = a[j * j : (j + 1) ** 2, :, :, jp * jp : (jp + 1) ** 2]
        out[..., p, jp * jp : (jp + 1) ** 2] = torch.einsum("mijM,Mjkq->mikq", first, second)
    return out


class _Radial:
    """Radial integrals z_JJ'(u) of Eq. eq:first_chain for one basis and Quadrature."""

    def __init__(self, basis: RadialBasis, quadrature: Quadrature, panel: float = 0.125):
        self.basis = basis
        self.r, w = quadrature.radii()
        self.r2w = self.r * self.r * w
        self.k, w = quadrature.waves(panel)
        self.k2w = self.k * self.k * w
        self._j: dict[int, Tensor] = {}
        near = -4 * math.pi * self.bessel(2) @ (radial(self.r, 1.0, "near") * self.r2w)
        full = radial_hat(self.k, 1.0)
        # T-hat^part(k) = t_hat[part](k) S(k^) with S = 3 k^ k^T - I
        self.t_hat = {"full": full, "near": near, "far": full - near}

    def bessel(self, order: int) -> Tensor:
        """j_order(k r) on the rules, [n_k, n_r], cached."""
        if order not in self._j:
            self._j[order] = _bessel(order, self.k, self.r)
        return self._j[order]

    def z(self, l: int, parts: tuple[str, str], u: Tensor | None = None) -> Tensor:
        """z_JJ'(u) for couplings T^a (pivot) and T^b
        (next), [len(u), n_rad, P]; u defaults to the nodes.

        z_JJ'(u) = (2/pi) i^(J'-J) int t_hat^b(k) [int R t^a j_J(k r) r^2 dr] j_J'(k u) k^2 dk.
        """
        a, b = parts
        src = self.basis.radial(l, self.r) * (radial(self.r, 1.0, a) * self.r2w)[:, None]
        pairs = _pairs(l)
        h = {j: self.bessel(j) @ src * (self.t_hat[b] * self.k2w)[:, None] for j, _ in pairs}
        back = {jp: self.bessel(jp) if u is None else _bessel(jp, self.k, u) for _, jp in pairs}
        out = [(2 / math.pi) * (-1) ** ((jp - j) // 2) * (back[jp].T @ h[j]) for j, jp in pairs]
        return torch.stack(out, dim=-1)


def chain(
    basis: RadialBasis,
    l: int,
    parts: tuple[str, str],
    points: Tensor,
    quadrature: Quadrature = Quadrature(),
) -> Tensor:
    """Z_{beta l mu}(u) = int phi_{beta l mu}(u') T^a(u')
    T^b(u' - u) du' (Eqs. eq:chain, eq:first_chain).

    u [..., 3] nonzero, float64 on the CPU, eta = 1; returns [..., n_rad, 2l + 1, 3, 3]. parts
    (a, b) in "full", "near", "far".
    """
    u = points.norm(dim=-1)
    radii, where = u.unique(return_inverse=True)
    z = _Radial(basis, quadrature).z(l, parts, radii)[where]
    y = solid_harmonics_recurrence(l + 4, points / u[..., None])
    angular = torch.einsum("mikpq,...q->...mikp", _angular(l, product_coefficients(l + 2)), y)
    return torch.einsum("...mikp,...bp->...bmik", angular, z)


def _wigner(l: int, rot: Tensor) -> Tensor:
    """D with Y_l^mu(R x) = sum_mu' D[mu, mu'] Y_l^mu'(x) (real harmonics), [2l+1, 2l+1]."""
    x, w = sphere_rule(2 * l)
    y = spherical_harmonics(l, x, solid_harmonics_recurrence)[:, l * l :]
    yr = spherical_harmonics(l, x @ rot.T, solid_harmonics_recurrence)[:, l * l :]
    return torch.einsum("n,na,nb->ab", w, yr, y)


def _axis(big_l: int, sign: int) -> tuple[Tensor, Tensor]:
    """Orthonormal Q [(2L + 1) 9, d] of tensors X[M, i, j] invariant under rotations about z^ and
    sign times the mirror y -> -y, and lam [d] with Q^T (1 x 1 x S(z^)) Q = diag(lam).

    The projector is the mean over 2L + 6 rotations (exact for degree L + 2).
    """
    n, eye = 2 * big_l + 6, torch.eye((2 * big_l + 1) * 9, dtype=torch.float64)
    proj = 0
    for angle in 2 * math.pi * torch.arange(n, dtype=torch.float64) / n:
        c, s = angle.cos().item(), angle.sin().item()
        r = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        proj = proj + torch.kron(_wigner(big_l, r), torch.kron(r, r)) / n
    m = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64).diag()
    proj = proj @ (eye + sign * torch.kron(_wigner(big_l, m), torch.kron(m, m))) / 2
    ev, vec = torch.linalg.eigh((proj + proj.T) / 2)
    q = vec[:, ev > 0.5]
    lam, v = torch.linalg.eigh(q.T @ (_S_Z.diagonal().repeat(3 * (2 * big_l + 1))[:, None] * q))
    return q @ v, lam


def _terms(order: int, weights: Mapping[Pattern, float | Fraction] | None) -> dict:
    """{parts of the n couplings: weight} of sum_xi weights[xi] psi_n^xi, or of psi_n."""
    if weights is None:
        return {("full",) * order: 1.0}
    return {tuple(_PART[x] for x in xi): float(w) for xi, w in weights.items()}


def _generator(big_l: int, axis: int) -> Tensor:
    """Generator of the rotations of tensors X[M, i, j] about a coordinate axis (square)."""
    angle = 1.0 / (big_l + 3)
    i, j = ((1, 2), (2, 0), (0, 1))[axis]
    r = torch.eye(3, dtype=torch.float64)
    r[i, i] = r[j, j] = math.cos(angle)
    r[j, i] = math.sin(angle)
    r[i, j] = -r[j, i]
    rho = torch.kron(_wigner(big_l, r), torch.kron(r, r))
    return torch.from_numpy(logm(rho.numpy()).real) / angle


def _space(big_l: int, sign: int) -> tuple[Tensor, Tensor, list[tuple[int, Tensor]]]:
    """(Q, lam) of _axis and, per degree J of the angular dependence, an orthonormal basis
    [d, r_J] (in the columns of Q) of the tensors on the axis that belong to it.

    A function X(u) with X(R u) = rho(R) X(u) is given by its values on the z axis; their
    components in the eigenspaces J (J + 1) of the Casimir operator have the angular dependence
    of spherical harmonics of degree J.
    """
    q, lam = _axis(big_l, sign)
    casimir = -sum(g @ g for g in (_generator(big_l, axis) for axis in range(3)))
    ev, vec = torch.linalg.eigh(q.T @ casimir @ q)
    j = ((torch.sqrt(1 + 4 * ev.clamp(min=0)) - 1) / 2).round().long()
    if (ev - j * (j + 1)).abs().max() > 1e-8 or len({int(x) % 2 for x in j}) > 1:
        raise ArithmeticError(f"no clean split by degree for L = {big_l}, sign {sign}")
    return q, lam, [(int(x), vec[:, j == x]) for x in j.unique()]


class Chains:
    """Chain functions of the ring kernels of any order on the z axis: one basis, eta = 1, in
    dtype on device.

    For variables 1..m with degrees l and totals A (angular.paths), couplings 0..m-1 with parts p,

        Y_m(u)[M, i, j] = sqrt(2 A_(m-1) + 1) sum_mu half(l, A)[mu, M] phi_(nu_m)(u)
                          int prod_(k<m) phi_(nu_k)(u_k) [T(u_1) T(u_2 - u_1) .. T(u - u_(m-1))]_ij,

    is held by its values on the z axis in the basis Q of _space, [.., n_rad^m, d]. A step
    convolves with the next coupling in k-space (Hankel transforms of the degrees J of _space),
    multiplies by the next basis function and couples its degree. Functions of up to two
    variables are kept; clear() frees them.
    """

    def __init__(
        self,
        basis: RadialBasis,
        quadrature: Quadrature = Quadrature(),
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ):
        self.basis = basis
        self._to = {"dtype": dtype, "device": device}
        self._inner, self._last = (
            _Radial(basis, quadrature),
            _Radial(basis, quadrature, _JOIN_PANEL),
        )
        self._spaces: dict[tuple[int, int], tuple] = {}
        self._kept: dict[tuple, Tensor] = {}
        self.omega = {
            p: (self._last.k2w * t / (2 * math.pi**2)).to(**self._to)
            for p, t in self._last.t_hat.items()
        }

    def clear(self) -> None:
        """Forget the kept functions."""
        self._kept.clear()

    def space(self, big_l: int, sign: int) -> tuple[Tensor, Tensor, list[tuple[int, Tensor]]]:
        """_space in dtype on device, kept."""
        if (big_l, sign) not in self._spaces:
            q, lam, split = _space(big_l, sign)
            split = [(j, v.to(**self._to)) for j, v in split]
            self._spaces[big_l, sign] = q.to(**self._to), lam.to(**self._to), split
        return self._spaces[big_l, sign]

    def _hankel(self, x: Tensor, split: list, rad: _Radial, forward: bool) -> Tensor:
        """Transform of axis values x [n_r, C, d] to the k-rule of rad, over (-i)^parity, or
        back from the k-rule of the inner rule (x over (-i)^parity)."""
        out = 0
        for j, v in split:
            b = rad.bessel(j).to(**self._to)
            if forward:
                kernel = 4 * math.pi * b * rad.r2w.to(**self._to)
            else:
                kernel = (b * rad.k2w.to(**self._to)[:, None]).T / (2 * math.pi**2)
            y = (kernel @ (x @ v).flatten(1)).view(-1, x.shape[1], v.shape[1])
            out = out + (-1) ** ((j - split[0][0]) // 2) * (y @ v.T)
        return out * (-1) ** ((split[0][0] - split[0][0] % 2) // 2)

    def _real(self, degrees: tuple[int, ...], totals: tuple[int, ...], parts: tuple) -> Tensor:
        """Y_m on the nodes of the r-rule, [n_r, n_rad^m, d]."""
        key = (degrees, totals, parts)
        if key in self._kept:
            return self._kept[key]
        l, r = degrees[-1], self._inner.r
        rl = (math.sqrt((2 * l + 1) / (4 * math.pi)) * self.basis.radial(l, r)).to(**self._to)
        if len(degrees) == 1:
            start = torch.zeros(2 * l + 1, 3, 3, dtype=torch.float64)
            start[l] = _S_Z
            start = self.space(l, 1)[0].T @ start.flatten().to(**self._to)
            x = (rl * radial(r, 1.0, parts[0]).to(**self._to)[:, None])[:, :, None] * start
        else:
            before = totals[-2] if len(totals) > 1 else degrees[0]
            signs = (-1) ** (sum(degrees[:-1]) + before), (-1) ** (sum(degrees) + totals[-1])
            q0, lam, split = self.space(before, signs[0])
            x = self._hankel(
                self._real(degrees[:-1], totals[:-1], parts[:-1]), split, self._inner, True
            )
            t_hat = self._inner.t_hat[parts[-1]].to(**self._to)
            x = self._hankel(x * t_hat[:, None, None] * lam, split, self._inner, False)
            w = invariant(before, l, totals[-1], **self._to)[:, l, :]
            q1 = self.space(totals[-1], signs[1])[0]
            couple = torch.einsum(
                "nxe,mn,mxd->ed", q1.view(w.shape[1], 9, -1), w, q0.view(w.shape[0], 9, -1)
            )
            x = torch.einsum("rcd,ed,rb->rcbe", x, math.sqrt(2 * totals[-1] + 1) * couple, rl)
            x = x.flatten(1, 2)
        if len(degrees) <= 2:
            self._kept[key] = x
        return x

    def side(self, degrees: tuple[int, ...], totals: tuple[int, ...], parts: tuple) -> Tensor:
        """Transform of Y_m at the nodes k z^ of the last k-rule, over (-i)^parity,
        [n_rad^m, n_k d]."""
        key = ("side", degrees, totals, parts)
        if key in self._kept:
            return self._kept[key]
        total = totals[-1] if totals else degrees[0]
        split = self.space(total, (-1) ** (sum(degrees) + total))[2]
        x = self._hankel(self._real(degrees, totals, parts), split, self._last, True)
        x = x.transpose(0, 1).flatten(1)
        if len(degrees) <= 2:
            self._kept[key] = x
        return x


def join(
    chains: Chains,
    left: tuple[tuple[int, ...], tuple[int, ...]],
    right: tuple[tuple[int, ...], tuple[int, ...]],
    weights: Mapping[Pattern, float | Fraction] | None = None,
) -> Tensor:
    """Coefficients (n_rad,) * (n - 1) of sum_xi weights[xi] psi_n^xi (psi_n if None) along
    sqrt(2L + 1) sum_M half(left)[.., M] half(right)[.., M], n = a + b + 1.

    left = (degrees, totals) of variables 1..a, right those of variables n-1, .., a+1 (from the
    end), both ending at the total L; the result has its variables in order. The two sides are
    joined through coupling a in k-space on the z axis,
    (2 pi^2)^-1 int k^2 t_hat(k) sum_(M, i, j) Y_left[M, i, j] S(z^)_jj Y_right[M, i, j] dk.
    """
    (ld, lt), (rd, rt) = left, right
    a, b, n = len(ld), len(rd), chains.basis.n_rad
    big_l = lt[-1] if lt else ld[0]
    lam = chains.space(big_l, (-1) ** (sum(ld) + big_l))[1]
    # the left sides (couplings 0..a-1) and middle couplings a of every right side (n-1..a+1)
    sides: dict[tuple[str, ...], list[tuple[tuple[str, ...], str, float]]] = {}
    for parts, w in _terms(a + b + 1, weights).items():
        sides.setdefault(parts[:a:-1], []).append((parts[:a], parts[a], w))
    c = 0
    for back, combos in sides.items():
        fwd = sum(
            w * chains.side(ld, lt, f).view(n**a, -1, len(lam)) * (chains.omega[m][:, None] * lam)
            for f, m, w in combos
        )
        c = c + fwd.flatten(1) @ chains.side(rd, rt, back).T
    c = c.view((n,) * (a + b)).permute(*range(a), *range(a + b - 1, a - 1, -1))
    return (c / math.sqrt(2 * big_l + 1)).contiguous()


def ring(
    chains: Chains,
    degrees: tuple[int, ...],
    weights: Mapping[Pattern, float | Fraction] | None = None,
) -> list[Tensor]:
    """c^sigma (n_rad,) * (n - 1) of the channels of order n >= 5 with these degrees, in the order
    of angular.intermediates, for sum_xi weights[xi] psi_n^xi (psi_n if None); dtype and device
    of chains, eta = 1.
    """
    a, b = split(len(degrees) + 1)
    out = [
        join(
            chains,
            (degrees[:a], inter[: a - 1]),
            (degrees[::-1][:b], inter[::-1][: b - 1]),
            weights,
        )
        for inter in intermediates(degrees)
    ]
    if len(degrees) > 4:
        return out
    # order 5: the channel tensors of angular.tensor have their own signs
    signs = []
    for (big_l,) in intermediates(degrees):
        first, second = half(degrees[:2], (big_l,)), half(degrees[:1:-1], (big_l,))
        mine = math.sqrt(2 * big_l + 1) * np.einsum("abm,dcm->abcd", first, second)
        signs.append(float(np.sign((mine * tensor(degrees, (big_l,))).sum())))
    return [sign * c for sign, c in zip(signs, out, strict=True)]


def project(
    order: int,
    basis: RadialBasis,
    weights: Mapping[Pattern, float | Fraction] | None = None,
    quadrature: Quadrature = Quadrature(),
) -> list[Tensor]:
    """c^sigma of sum_xi weights[xi] psi_n^xi (Eqs. eq:pattern_kernel, eq:assigned_projected), or of
    psi_n (Eq. eq:ring_kernel) if weights is None, n >= 3; float64, CPU, eta = 1.

    From order 5 a channel holds n_rad^(n - 1) numbers: beyond small l_max use Chains and
    ring, one tuple of degrees at a time.
    """
    if order >= 5:
        chains = Chains(basis, quadrature)
        tuples = sorted({d for d, _ in channel_labels(order, basis.l_max)})
        return [c for d in tuples for c in ring(chains, d, weights)]
    terms = _terms(order, weights)
    rad = _Radial(basis, quadrature)
    a = product_coefficients(basis.l_max + 2)
    zhat = solid_harmonics_recurrence(
        basis.l_max + 4, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    )
    # Z_{beta l mu}(u z^)_ik = sum_p theta[l][mu, i, k, p] z_p(u)
    theta = [_angular(l, a) @ zhat[: (l + 5) ** 2] for l in range(basis.l_max + 1)]
    # the forward chains of every backward chain, combined with the weights of the patterns
    fwd: dict[tuple[str, ...], dict[tuple[str, ...], float]] = {}
    for parts, w in terms.items():
        back = fwd.setdefault(parts[:1:-1], {})
        back[parts[:2]] = back.get(parts[:2], 0.0) + w
    needed = {f for back in fwd.values() for f in back} | (set(fwd) if order == 4 else set())
    z = {(l, p): rad.z(l, p) for l in range(basis.l_max + 1) for p in needed}
    zf = {
        (l, b): sum(w * z[l, f] for f, w in back.items())
        for l in range(basis.l_max + 1)
        for b, back in fwd.items()
    }
    rw = [basis.radial(l, rad.r) * rad.r2w[:, None] for l in range(basis.l_max + 1)]
    out = []
    for ch in channels(order, basis.l_max):
        l1, l2, *l3 = ch.degrees
        cz = math.sqrt(4 * math.pi * (2 * l2 + 1)) * ch.dense().select(1, l2)
        c = 0
        if order == 3:
            g = torch.einsum("m,mikp,ik->p", cz, theta[l1], _S_Z)
            for b in fwd:
                c = c + ((zf[l1, b] @ g) * radial(rad.r, 1.0, b[0])[:, None]).T @ rw[l2]
        else:
            g = torch.einsum("mn,mikp,nikq->pq", cz, theta[l1], theta[l3[0]])
            for b in fwd:
                fz = torch.bmm(zf[l1, b] @ g, z[l3[0], b].transpose(1, 2))
                c = c + torch.einsum("uxy,uz->xzy", fz, rw[l2])
        out.append(c)
    return out


def compute(order: int, basis: RadialBasis, assigned: bool = True) -> list[Tensor]:
    """Coefficients of the assigned kernel psi_n^lambda (Definition def:kept), or of psi_n if not
    assigned, n >= 3; float64, CPU, eta = 1.
    """
    return project(order, basis, patterns.weights(order) if assigned else None)


def reverse(order: int, coefficients: list[Tensor], l_max: int) -> list[Tensor]:
    """Coefficients of the reversed ring psi(u_(n-1), ..., u_1), same layout.

    The channel with reversed degrees carries C^sigma with reversed indices, up to the sign rule.
    """
    chans = channels(order, l_max)
    index = {(ch.degrees, ch.intermediate): i for i, ch in enumerate(chans)}
    dims = tuple(range(order - 2, -1, -1))
    out = []
    for ch in chans:
        i = index[ch.degrees[::-1], ch.intermediate[::-1]]
        sign = (chans[i].dense().permute(dims) * ch.dense()).sum()
        out.append(sign * coefficients[i].permute(dims))
    return out


def _path(basis: RadialBasis) -> Path:
    return _DATA / f"coefficients_q{basis.q}_ns{basis.n_s}_ph{basis.p_h}.npz"


def _key(order: int, ch: Channel) -> str:
    return (
        f"c{order}_" + "_".join(map(str, ch.degrees)) + "".join(f"_L{l}" for l in ch.intermediate)
    )


def save(
    basis: RadialBasis,
    tables: Mapping[int, list[Tensor]],
    provenance: str,
    path: Path | None = None,
) -> Path:
    """Write {order: coefficients} and provenance (JSON) to path, by default the shipped data
    file of basis; returns the path."""
    arrays = {
        _key(order, ch): c.numpy()
        for order, cs in tables.items()
        for ch, c in zip(channels(order, basis.l_max), cs, strict=True)
    }
    path = path or _path(basis)
    np.savez(path, provenance=np.array(provenance), **arrays)
    return path


def load(
    order: int,
    basis: RadialBasis,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> list[Tensor]:
    """Shipped coefficients of the assigned kernel for
    basis, channels of angular.channels(order, l_max).

    FileNotFoundError if no table exists; KeyError if basis.l_max exceeds the table's.
    """
    with np.load(_path(basis)) as table:
        return [
            torch.as_tensor(table[_key(order, ch)], dtype=dtype, device=device)
            for ch in channels(order, basis.l_max)
        ]


def provenance(basis: RadialBasis) -> dict:
    """Provenance stored with the table of basis (scripts/precompute/make_coefficients.py)."""
    with np.load(_path(basis)) as table:
        return json.loads(str(table["provenance"]))
