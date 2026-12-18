"""The short-range part of the model: a one-layer ACE.

A[i, k, l^2 + l + mu] = sum_j e_{z_j k} R_{k l}(r_ij) Y_l^mu(r_ij^) over neighbours j within the
cutoff (images included, i excluded), with K channels k and a learned species embedding e.
Order nu = 1 is the degree-0 part; nu >= 2 is the compressed contraction of longrange.contract
with the channels of nu variables and a factor U^{sigma,m} per variable and channel
(Eq. eq:compressed_energy). Two linear readouts by central species give the site energy and the
log polarisability.

Factorised base, with R_{k l}(r) = sum_n W_{l k n} b_n(r):
    A[i, k, lm] = sum_{b, n} Q_l[(b, n), k] P[i, b, n, lm],   Q_l[(b, n), k] = W_{l k n} e_{b k},
    P[i, b, n, lm] = sum_{j: z_j = b} b_n(r_ij) Y_lm(r_ij^).
Edges carry only b_n Y_lm; learned weights act after the sum. Pairs at r >= r_c are zeroed by
torch.where on the envelope (exact zeros, no NaN); a pair at r = 0 makes the base NaN.

Sources (ideas only, no code copied):
- Factorised edge stage: symmetrix v0.3.1 (https://github.com/wcwitt/symmetrix, MIT), layer 0.
- ACE: R. Drautz, Phys. Rev. B 99, 014104 (2019).
- Tensor-reduced ACE: J. P. Darby et al., Phys. Rev. Lett. 131, 028001 (2023), and the erratum
  of arXiv:2210.01705v3: species embedding; a separate factor per variable.
- Radial basis: J. Gasteiger, J. Gross, S. Guennemann, ICLR 2020, arXiv:2003.03123, Eqs. (7)
  and (8): sqrt(2/r_c) sin(n pi r/r_c)/r times the envelope with p = 6.
"""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from dualectic.decomposition.angular import channels, solid_harmonics
from dualectic.kernels import Fused, warp
from dualectic.longrange.contract import invariants, pair_channels

_P = 6  # exponent of the envelope 1 - x^p (A - x (B - x C)), x = r / r_c
_A, _B, _C = (_P + 1) * (_P + 2) / 2, _P * (_P + 2), _P * (_P + 1) / 2


def edge_sums(
    positions: Tensor,
    species: Tensor,
    cell: Tensor | None,
    edges: tuple[Tensor, Tensor, Tensor],
    n_species: int,
    n_radial: int,
    l_max: int,
    cutoff: float,
) -> Tensor:
    """P[i T + b, n, l^2 + l + mu] = sum_{j: z_j = b} b_n(r_ij) Y_l^mu(r_ij^), without
    sqrt(2 / r_c).

    [N T, n_radial, (l_max + 1)^2] in the dtype of positions, T = n_species; differentiable to every
    order. cell [E, 3, 3] gives each edge its own cell. Twin of kernels.edges_warp.edge_sums.
    """
    i, j, shifts = edges
    d = positions.index_select(0, j) - positions.index_select(0, i)
    if cell is not None and cell.dim() == 3:
        d = d + (shifts.to(positions.dtype)[:, None] @ cell)[:, 0]
    elif cell is not None:
        d = d + shifts.to(positions.dtype) @ cell
    r = torch.linalg.vector_norm(d, dim=-1)
    x = r / cutoff
    envelope = torch.where(r < cutoff, 1 - x**_P * (_A - x * (_B - x * _C)), 0)
    n = torch.arange(1, n_radial + 1, dtype=r.dtype, device=r.device)
    bessel = torch.sin(math.pi * x[:, None] * n) * (envelope / r)[:, None]
    y = solid_harmonics(l_max, d / r[:, None])
    key = i * n_species + species.index_select(0, j)
    p = d.new_zeros(len(positions) * n_species, n_radial, y.shape[1])
    return p.index_add(0, key, bessel[:, :, None] * y[:, None, :])


def _angular(nu_max: int, l_max: int, device: torch.device | None) -> list:
    """Invariant channels of nu = 2..nu_max variables, float64."""
    return [
        pair_channels(l_max, device=device) if nu == 4 else channels(nu + 1, l_max, device=device)
        for nu in range(2, nu_max + 1)
    ]


def features(base: Tensor, channels: list, factors: Sequence[Tensor]) -> Tensor:
    """Invariants [N, 1 + K + rank sum_nu |channels of nu|]: 1, A[:, k, 0], then for nu =
    2..nu_max the terms (sigma, r) of longrange.contract.invariants with U^{sigma,m} =
    factors[nu - 2][sigma, m]; channels as _angular.
    """
    out = [base.new_ones(base.shape[0], 1), base[..., 0]]
    for chans, u in zip(channels, factors, strict=True):
        per_channel = [list(v.unbind(0)) for v in u.unbind(0)]
        out.append(invariants(base, chans, per_channel, per_rank=True))
    return torch.cat(out, dim=1)


def sites(
    base: Tensor, species: Tensor, channels: list, factors: Sequence[Tensor], readout: Tensor
) -> tuple[Tensor, Tensor]:
    """Site energies and log polarisabilities [N]: features times readout[species] [T, width, 2].

    Twin of kernels.product_warp.sites.
    """
    f = features(base, channels, factors)
    out = (f @ readout.transpose(0, 1).flatten(1)).unflatten(1, (-1, 2))
    out = out.take_along_dim(species[:, None, None], 1)
    return out[:, 0, 0], out[:, 0, 1]


class ACE(nn.Module):
    """One-layer ACE with tensor-reduced species and two readouts (module docstring).

    Args:
        n_species: number of species; species are labels 0..n_species-1.
        n_channels: K, channels of the species embedding.
        n_radial: Bessel functions, mixed per degree l <= l_max into R_{k l}.
        l_max: highest degree of the spherical harmonics.
        nu_max: highest correlation order, 1 to 4.
        rank: CP rank per channel of the invariants.
        cutoff: in the length unit of positions (Angstrom with the Calculator).
        generator: CPU torch.Generator; parameters are drawn from it in float64.

    forward returns site energies [N] and log polarisabilities [N]. Example::

        ace = ACE(1, 8, 8, 3, 3, 8, 5.0, torch.Generator().manual_seed(0))
        model = Dualectic(RadialBasis(l_max=4), ace=ace)
    """

    def __init__(
        self,
        n_species: int,
        n_channels: int,
        n_radial: int,
        l_max: int,
        nu_max: int,
        rank: int,
        cutoff: float,
        generator: torch.Generator,
    ):
        super().__init__()
        self.l_max, self.nu_max, self.cutoff = l_max, nu_max, cutoff
        self.channels = _angular(nu_max, l_max, None)

        def normal(*shape: int) -> Tensor:
            return torch.randn(*shape, generator=generator, dtype=torch.float64)

        self.embedding = nn.Parameter(normal(n_species, n_channels))
        self.radial = nn.Parameter(normal(l_max + 1, n_channels, n_radial) / math.sqrt(n_radial))
        self.factors = nn.ParameterList(
            nn.Parameter(normal(len(c), nu, n_channels, rank) / math.sqrt(n_channels))
            for nu, c in enumerate(self.channels, start=2)
        )
        width = 1 + n_channels + rank * sum(len(c) for c in self.channels)
        self.readout = nn.Parameter(normal(n_species, width, 2) / math.sqrt(width))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> "ACE":
        """Module.to and relatives; the channels follow the parameters' device."""
        super()._apply(fn, recurse)
        self.channels = _angular(self.nu_max, self.l_max, self.embedding.device)
        return self

    def atomic_base(
        self,
        positions: Tensor,
        species: Tensor,
        cell: Tensor | None,
        edges: tuple[Tensor, Tensor, Tensor],
        fused: Fused = False,
    ) -> Tensor:
        """A[i, k, l^2 + l + mu] in factorised form, [N, K, (l_max+1)^2].

        edges (i, j, shifts), any order (sorted by i is fastest); cell [3, 3], None, or [E, 3, 3]
        per edge (fused False only). r_ij = r_j - r_i + shifts @ cell, so forces and stress follow
        by autograd. fused "warp" uses kernels.edges_warp (first derivatives only).
        """
        n_species, n_radial = self.embedding.shape[0], self.radial.shape[2]
        sums = warp("edges_warp", positions.device).edge_sums if fused == "warp" else edge_sums
        args = (n_species, n_radial, self.l_max, self.cutoff)
        p = sums(positions, species, cell, edges, *args)
        p = p.view(len(positions), n_species * n_radial, p.shape[2])
        q = torch.einsum("lkn,bk->lbnk", self.radial, self.embedding) * math.sqrt(2 / self.cutoff)
        q = q.flatten(1, 2)
        return torch.cat([q[l].T @ p[..., l * l : (l + 1) ** 2] for l in range(self.l_max + 1)], 2)

    def set_polarisability(self, alpha: Sequence[float]) -> None:
        """The second readout set to give alpha[z] for central species z, whatever the
        environment (alpha in the unit of positions cubed)."""
        with torch.no_grad():
            self.readout[..., 1] = 0
            self.readout[:, 0, 1] = torch.tensor(alpha, dtype=torch.float64).log()

    def features(self, base: Tensor) -> Tensor:
        """Invariants [N, 1 + K + rank sum_nu |channels of nu|] (module function features)."""
        return features(base, self.channels, self.factors)

    def forward(
        self,
        positions: Tensor,
        species: Tensor,
        cell: Tensor | None,
        edges: tuple[Tensor, Tensor, Tensor],
        fused: Fused = False,
        product: bool = False,
        energy_only: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Site energies [N] and log polarisabilities [N] (alpha_j = exp of the second); fused as
        in atomic_base; product runs kernels.product_warp (first derivatives only), where
        energy_only may give None for the second (product_warp.sites)."""
        base = self.atomic_base(positions, species, cell, edges, fused)
        if product:
            stage = warp("product_warp", positions.device)
            return stage.sites(base, species, list(self.factors), self.readout, energy_only)
        return sites(base, species, self.channels, self.factors, self.readout)
