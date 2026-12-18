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

Order 5: with F = phi_nu2 Z_nu1 (couplings 0, 1) and G = phi_nu3 Z_nu4 (couplings 4, 3), joined
through coupling 2 in k-space on the z axis,

    c^sigma = (2 pi^2)^-1 int k^2 t_hat(k) sqrt(2L + 1) sum_M sum_ij
              [W^(l1 l2 L) F-hat(k z^)]_M,ij S(z^)_jj [W^(l3 l4 L) G-hat(k z^)]_M,ij dk.

Tables per (chain degree, factor degree, L) are stored in the basis of _axis (dimension d <= 5),
[n_rad^2, n_k d], so a channel is one matrix product; the k-rule has panels of _PANEL5.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.special import spherical_jn
from torch import Tensor

from dualectic.decomposition import patterns
from dualectic.decomposition.angular import (
    Channel,
    channels,
    invariant,
    product_coefficients,
    solid_harmonics_recurrence,
    sphere_rule,
    spherical_harmonics,
)
from dualectic.decomposition.basis import RadialBasis, gauss_legendre
from dualectic.decomposition.coupling import radial, radial_hat
from dualectic.decomposition.patterns import Pattern

_DATA = Path(__file__).parent.parent / "data"
_PART = {True: "near", False: "far"}
_S_Z = torch.tensor([-1.0, -1.0, 2.0], dtype=torch.float64).diag()  # S(z^) = 3 z z^T - I
_PANEL5 = 0.25  # panels of the k-rule of the last integral of order 5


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


class Order5:
    """Tables shared by the degree tuples of order 5, for one basis, eta = 1, in dtype on device.

    channels holds the channels of every tuple of degrees. The tables of a chain degree are
    computed on first use and kept; make a new object to free them.
    """

    def __init__(
        self,
        basis: RadialBasis,
        quadrature: Quadrature = Quadrature(),
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ):
        self.basis = basis
        self.channels: dict[tuple[int, ...], list[Channel]] = {}
        for ch in channels(5, basis.l_max, dtype, device):
            self.channels.setdefault(ch.degrees, []).append(ch)
        self._to = {"dtype": dtype, "device": device}
        self._rad, last = _Radial(basis, quadrature), _Radial(basis, quadrature, _PANEL5)
        degrees = range(basis.l_max + 1)
        self._bessel = [last.bessel(j).to(**self._to) for j in range(2 * basis.l_max + 5)]
        self._omega = {
            p: (last.k2w * t / (2 * math.pi**2)).to(**self._to) for p, t in last.t_hat.items()
        }
        self._rw = [
            (basis.radial(l, self._rad.r) * self._rad.r2w[:, None]).to(**self._to) for l in degrees
        ]
        a = product_coefficients(basis.l_max + 2)
        self._theta = [_angular(l, a).to(**self._to) for l in degrees]
        self._axis = {
            (big_l, s): tuple(x.to(**self._to) for x in _axis(big_l, s))
            for big_l in range(2 * basis.l_max + 1)
            for s in (1, -1)
        }
        self._w = {
            (l1, l2, big_l): invariant(l1, l2, big_l, dtype, device)
            for l1 in degrees
            for l2 in degrees
            for big_l in range(abs(l1 - l2), l1 + l2 + 1)
        }
        self._z: dict[tuple, Tensor] = {}
        self._tables: dict[tuple, dict[int, Tensor]] = {}

    def _table(self, lc: int, lp: int, parts: tuple[str, str]) -> dict[int, Tensor]:
        """{L: X [n_rad^2, n_k d]}: transform at k z^ of phi_(beta_p lp mu_p) Z_(beta_c lc mu_c),
        coupled by W^(lc lp L), in the basis Q of _axis, divided by (-i)^(lc + lp mod 2).
        """
        key = (lc, lp, parts)
        if key in self._tables:
            return self._tables[key]
        if (lc, parts) not in self._z:
            self._z[lc, parts] = self._rad.z(lc, parts).to(**self._to)
        z, n, top, par = self._z[lc, parts], self.basis.n_rad, lc + lp + 4, (lc + lp) % 2
        x, w = sphere_rule(2 * top, **self._to)
        y = solid_harmonics_recurrence(top, x)
        # F-hat(k z^) = sum_J 4 pi (-i)^J Y_J^0(z^) [Hankel transform of the component Y_J^0]
        js = range(top + 1)
        f = [
            (-1) ** ((j - par) // 2) * math.sqrt(4 * math.pi * (2 * j + 1)) * (j % 2 == par)
            for j in js
        ]
        y0 = y[:, [j * j + j for j in js]] * torch.tensor(f, **self._to)
        ang = torch.einsum("mikpq,nq->nmikp", self._theta[lc], y[:, : (lc + 5) ** 2])
        ang = torch.einsum("n,na,nmikp,nj->maikpj", w, y[:, lp * lp : (lp + 1) ** 2], ang, y0)
        coupled = {}
        for big_l in range(abs(lc - lp), lc + lp + 1):
            q = self._axis[big_l, (-1) ** (lc + lp + big_l)][0].view(2 * big_l + 1, 3, 3, -1)
            coupled[big_l] = torch.einsum("Mikd,abM,abikpj->dpj", q, self._w[lc, lp, big_l], ang)
        prod = (z[:, :, None, :] * self._rw[lp][:, None, :, None]).flatten(1)
        out = dict.fromkeys(coupled, 0)
        for j in range(par, top + 1, 2):
            h = (self._bessel[j] @ prod).view(-1, n, n, z.shape[-1])
            # the component of degree J of F couples to L only for |J - L| <= 2 (S has degree 2)
            for big_l in [big_l for big_l in coupled if abs(j - big_l) <= 2]:
                out[big_l] = out[big_l] + torch.einsum("kxyp,dp->xykd", h, coupled[big_l][..., j])
        self._tables[key] = {big_l: x.reshape(n * n, -1) for big_l, x in out.items()}
        return self._tables[key]


def _terms(order: int, weights: Mapping[Pattern, float | Fraction] | None) -> dict:
    """{parts of the n couplings: weight} of sum_xi weights[xi] psi_n^xi, or of psi_n."""
    if weights is None:
        return {("full",) * order: 1.0}
    return {tuple(_PART[x] for x in xi): float(w) for xi, w in weights.items()}


def order5(
    tables: Order5,
    degrees: tuple[int, int, int, int],
    weights: Mapping[Pattern, float | Fraction] | None = None,
) -> list[Tensor]:
    """c^sigma (n_rad,) * 4 of tables.channels[degrees] (L ascending) for
    sum_xi weights[xi] psi_5^xi, or psi_5 if weights is None; dtype and device of tables, eta = 1.
    """
    l1, l2, l3, l4 = degrees
    n = tables.basis.n_rad
    # the left sides (couplings 0, 1) and middle couplings 2 of every right side (couplings 4, 3)
    sides: dict[tuple[str, ...], list[tuple[tuple[str, ...], str, float]]] = {}
    for parts, w in _terms(5, weights).items():
        sides.setdefault(parts[:2:-1], []).append((parts[:2], parts[2], w))
    out = []
    for ch in tables.channels[tuple(degrees)]:
        (big_l,) = ch.intermediate
        lam = tables._axis[big_l, (-1) ** (l1 + l2 + big_l)][1]
        left = [
            sum(
                w
                * tables._table(l1, l2, f)[big_l].view(n * n, -1, len(lam))
                * (tables._omega[m][:, None] * lam)
                for f, m, w in combos
            ).flatten(1)
            for combos in sides.values()
        ]
        right = [tables._table(l4, l3, b)[big_l] for b in sides]
        c = (torch.cat(left, 1) @ torch.cat(right, 1).T).view(n, n, n, n).transpose(2, 3)
        # C^sigma = s sqrt(2L + 1) sum_M W^(l1 l2 L) W^(l4 l3 L) with s = +-1 and the index swap
        ww = torch.einsum("abM,dcM->abcd", tables._w[l1, l2, big_l], tables._w[l4, l3, big_l])
        out.append(((2 * big_l + 1) * (ww * ch.dense()).sum() * c).contiguous())
    return out


def project(
    order: int,
    basis: RadialBasis,
    weights: Mapping[Pattern, float | Fraction] | None = None,
    quadrature: Quadrature = Quadrature(),
) -> list[Tensor]:
    """c^sigma of sum_xi weights[xi] psi_n^xi (Eqs. eq:pattern_kernel, eq:assigned_projected), or of
    psi_n (Eq. eq:ring_kernel) if weights is None, n in {3, 4, 5}; float64, CPU, eta = 1.

    Order 5 holds n_rad^4 numbers per channel: for l_max above 2 use Order5 and order5, one
    tuple of degrees at a time.
    """
    if order == 5:
        tables = Order5(basis, quadrature)
        return [c for d in sorted(tables.channels) for c in order5(tables, d, weights)]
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
    assigned, n in {3, 4, 5}; float64, CPU, eta = 1.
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
        i = index[ch.degrees[::-1], ch.intermediate]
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
