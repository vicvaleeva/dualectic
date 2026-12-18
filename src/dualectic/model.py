"""The Dualectic model: a short-range ACE plus the long-range ring series.

    E = sum_j e_j + E_LR,   E_LR = -(omega0 / (2 pi)) sum_{n=2}^{n_max} kappa_n s_n E_n[psi_n],

with weights w = alpha (Eq. eq:mbd_sum_rings for equal frequencies) and learnable series weights
s_n (1/n initially). n = 2 is the exact pair term, n >= 3 the compressed rings of
Eq. eq:compressed_energy (n = 3, 4 also uncompressed, Eq. eq:energy_coefficients). With an ACE,
alpha_j = exp of its second readout; otherwise the caller gives alpha.

Units: lengths L, eta in 1/L, alpha in L^3, energies in the unit of omega0. The defaults ETA,
OMEGA0, ALPHA are in Angstrom and eV. Coefficients and factors stay float64.

periodic: flags of the rows of cell; where False, the pair term treats that direction in free
space (longrange.freespace) and the higher orders keep the cell as given. None: all periodic.
"""

import math
from collections.abc import Callable
from contextlib import nullcontext

import torch
from ase.units import Bohr, Hartree
from torch import Tensor, nn
from torch.profiler import record_function

from dualectic.decomposition import coefficients, compress
from dualectic.decomposition.angular import channels
from dualectic.decomposition.basis import RadialBasis
from dualectic.kernels import Backend, backend, extras, resolve, warp
from dualectic.kernels.spread import offsets
from dualectic.longrange import batch, freespace, mesh, meshplan, pair, stack
from dualectic.longrange.contract import pair_channels
from dualectic.longrange.fields import cluster_base
from dualectic.longrange.meshplan import counts
from dualectic.longrange.rings import kappa, pair_energy, ring_energy
from dualectic.longrange.spectra import _SPREAD
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import Edges, batch_list, neighbour_list

ETA = 1 / 2.5  # 1/Angstrom
OMEGA0 = 0.43 * Hartree  # eV
ALPHA = 10 * Bohr**3  # Angstrom^3


def _rings(
    basis: RadialBasis, n_max: int, rank: int | None, rank_high: int, device: torch.device
) -> list:
    """(order, channels, coefficients or factors) of orders 3..n_max, float64 on device.

    From order 5: pair channels and compress.load(n, basis, rank_high).
    """
    out = []
    for n in range(3, n_max + 1):
        if n >= 5:
            chans = pair_channels(basis.l_max, device=device, order=n)
            data = compress.load(n, basis, rank=rank_high, device=device)
            out.append((n, chans, data))
            continue
        chans = channels(n, basis.l_max, device=device)
        if rank is None:
            data = coefficients.load(n, basis, device=device)
        else:
            data = compress.load(n, basis, rank=rank, device=device)
        out.append((n, chans, data))
    return out


def _check_inputs(
    has_ace: bool, positions: Tensor, species: Tensor | None, alpha: Tensor | None
) -> None:
    """ValueError unless species [N] is given with an ACE, else alpha [N]."""
    name, value = ("species", species) if has_ace else ("alpha", alpha)
    if value is None or value.shape != positions.shape[:1]:
        shape = None if value is None else tuple(value.shape)
        raise ValueError(f"{name}: expected shape ({len(positions)},), got {shape}")


class Dualectic(nn.Module):
    """Energy, forces and stress of the short-range ACE plus the long-range ring series.

    Args:
        basis: radial basis and l_max of the rings (RadialBasis(l_max=4..8) in the paper).
        n_max: highest ring order, 2 (pair term only) or more; from 5 the order needs its
            table of factors (see rank_high).
        rank: CP rank of orders 3 and 4 (16 is shipped), or None for uncompressed coefficients.
        rank_high: CP rank of orders 5 and above. Shipped: order 5 at rank 12 for l_max <= 4;
            scripts/precompute/make_ring_factors.py makes the others. These orders are
            evaluated in plain PyTorch from order 6.
        ace: short-range model, or None to give alpha per call.
        eta: damping 1/Angstrom (learnable); omega0: frequency in eV (learnable).
        short_range, long_range: switch the parts; without short_range the ACE gives only alpha.
        fused: kernels of the inference path: False (plain PyTorch), True (PyTorch kernels),
            "warp", "auto" (default: Warp on CUDA, PyTorch kernels on the CPU), optionally with
            extras "+ace", "+spread", "+product", "+rings", "+pair" (kernels.EXTRAS).

    Call ``model(positions, cell, alpha=alpha)`` for (energy, forces [N, 3], stress [3, 3]);
    ``model.energy(...)`` for the energy only; ``forward_batch`` for a batch. Example::

        model = Dualectic(RadialBasis(l_max=4))
        e, f, s = model(x, cell, alpha=alpha)  # x [N, 3] Angstrom, alpha [N] Angstrom^3
    """

    def __init__(
        self,
        basis: RadialBasis,
        n_max: int = 4,
        rank: int | None = 16,
        ace: ACE | None = None,
        eta: float = ETA,
        omega0: float = OMEGA0,
        short_range: bool = True,
        long_range: bool = True,
        fused: Backend = "auto",
        rank_high: int = 12,
    ):
        super().__init__()
        if n_max < 2:
            raise ValueError(f"n_max = {n_max}: the ring orders start at 2")
        self.basis, self.n_max, self.rank, self.ace = basis, n_max, rank, ace
        self.rank_high = rank_high
        self.short_range, self.long_range = short_range and ace is not None, long_range
        self.fused = fused
        f64 = torch.float64
        self.eta = nn.Parameter(torch.tensor(eta, dtype=f64))
        self.omega0 = nn.Parameter(torch.tensor(omega0, dtype=f64))
        self.series = nn.Parameter(1 / torch.arange(2, n_max + 1, dtype=f64))
        self._rings = _rings(basis, n_max, rank, rank_high, self.eta.device)

    @property
    def fused(self) -> Backend:
        """Kernels of the inference path (class docstring); checked when set."""
        return self._fused

    @fused.setter
    def fused(self, value: Backend) -> None:
        self._fused = backend(value, kernel=False)

    @property
    def cutoff(self) -> float | None:
        """Cutoff of the ACE in the length unit of positions; None without an ACE."""
        return None if self.ace is None else self.ace.cutoff

    def plan(self, cell: Tensor, margin: float = 0.0) -> meshplan.Plan:
        """Mesh plan of cell [3, 3] (lattice reduction and mesh shapes); margin as in meshplan.plan.

        Given a plan and the ACE's edges, a call reads nothing on the host and can be captured
        in a CUDA graph.
        """
        return meshplan.plan(cell, self.eta, self._spacings(), margin)

    def _spacings(self) -> list[float]:
        """Spacings of the meshes of mesh.mesh_base and pair.mesh_pair_energy, in plan order."""
        return [*(mesh.spacings(self.basis) if self._rings else []), pair.SPACING]

    def _replan(self, plan: meshplan.Plan, cell: Tensor) -> tuple[Tensor, list, Tensor]:
        """Reduced cell eta U cell with U recovered on the device from plan, plan's mesh shapes,
        and whether U is unimodular (bool scalar).

        Differentiable in cell and eta; no host read. U is the identity where it is not
        unimodular, so that the mesh coordinates stay finite (long_range_energy then gives NaN).
        """
        if len(plan[1]) != len(self._spacings()):
            raise ValueError("the plan is not one of this model (Dualectic.plan)")
        with torch.no_grad():
            scaled = self.eta.detach() * cell.detach().double()
            u = torch.round(plan[0].detach() @ torch.linalg.inv_ex(scaled).inverse) + 0.0
            valid = meshplan.volume(u) == 1
            u = u.where(valid, meshplan._matrix((1, 0, 0, 0, 1, 0, 0, 0, 1), u.device))
        return self.eta * (u @ cell.double()), plan[1], valid

    def _spreads(
        self, positions: Tensor, alpha: Tensor, reduced: Tensor, shapes: list
    ) -> tuple[Tensor | None, Tensor]:
        """alpha spread on the finest mesh of mesh_base (None without rings) and the pair mesh, flat
        float64, by one launch of kernels.spread_warp.meshes.
        """
        meshes = ((shapes[0],) if self._rings else ()) + (tuple(shapes[-1]),)
        orders = ((_SPREAD,) if self._rings else ()) + (pair.ORDER,)
        device, f64 = positions.device, torch.float64
        scale = torch.linalg.inv_ex(reduced).inverse * counts(meshes, f64, device)[:, None]
        u = (self.eta * positions.double()) @ scale + offsets(orders, device)
        q = warp("spread_warp", device).meshes(u, alpha.double(), meshes, orders)
        parts = q.split([math.prod(s) for s in meshes])
        return (parts[0] if self._rings else None), parts[-1]

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> "Dualectic":
        """Module.to and relatives; channels and factors follow the device in float64."""
        super()._apply(fn, recurse)
        self._rings = _rings(self.basis, self.n_max, self.rank, self.rank_high, self.eta.device)
        return self

    def long_range_energy(
        self,
        positions: Tensor,
        alpha: Tensor,
        cell: Tensor | None,
        fused: Backend = False,
        plan: meshplan.Plan | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
    ) -> Tensor:
        """E_LR (scalar): positions [N, 3], alpha [N], cell [3, 3] (rows) or None if finite.

        fused: kernels (first derivatives only). plan: Dualectic.plan of this cell or of one with
        equal reduction and shapes, else NaN. periodic: module docstring.
        """
        k1, k2 = resolve(fused, positions.device, positions.dtype, self.basis.l_max)
        names = extras(fused, positions.device)
        valid = None
        if cell is None:
            if plan is not None:
                raise ValueError("a finite system (cell None) has no plan")
            with record_function("dualectic.pair"):
                e_2 = pair_energy(positions, alpha, self.eta)
        else:  # one plan, at most one copy of the cell to the host, for both meshes
            if plan is None:
                reduced, shapes = self.plan(cell)
            else:
                reduced, shapes, valid = self._replan(plan, cell)
            q_fine = q_pair = None
            if "spread" in names:
                q_fine, q_pair = self._spreads(positions, alpha, reduced, shapes)
            with record_function("dualectic.pair"):
                if periodic is not None and not all(periodic):
                    e_2 = freespace.free_pair_energy(positions, alpha, cell, periodic, self.eta)
                else:
                    e_2 = pair.mesh_pair_energy(
                        positions,
                        alpha,
                        cell,
                        self.eta,
                        plan=(reduced, shapes[-1:]),
                        q=q_pair,
                        kernel="pair" in names,
                    )
        terms = kappa(2) * self.series[0] * e_2
        if self._rings:
            with record_function("dualectic.base"):
                if cell is None:
                    base = cluster_base(positions, alpha, self.basis, self.eta)
                else:
                    plan = (reduced, shapes[:-1])
                    base = mesh.mesh_base(
                        positions, alpha, cell, self.basis, self.eta, fused=k1, plan=plan, q=q_fine
                    )
            pays = "rings" in names and self._generated(base)
            for (n, chans, data), s in zip(self._rings, self.series[1:], strict=True):
                generated = "rings" in names and (pays or n > 5)  # K2 stops at order 5
                with record_function("dualectic.contract"):
                    e_n = ring_energy(base, alpha, chans, data, self.eta, k2, generated)
                terms = terms + kappa(n) * s * e_n
        omega0 = self.omega0 if valid is None else self.omega0.where(valid, torch.nan)
        return omega0 / (-2 * math.pi) * terms  # NaN factor: the gradients are NaN as well

    def _generated(self, base: Tensor) -> bool:
        """Whether the ring orders of this call go to kernels.rings_warp (its worth)."""
        module = warp("rings_warp", base.device)
        orders = [
            (chans, data)
            for _, chans, data in self._rings
            if not isinstance(data[0], Tensor) and module.supports(chans)
        ]
        return module.worth(base, orders)

    def energy(
        self,
        positions: Tensor,
        cell: Tensor | None,
        species: Tensor | None = None,
        alpha: Tensor | None = None,
        fused: Backend = False,
        edges: Edges | None = None,
        plan: meshplan.Plan | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
    ) -> Tensor:
        """Energy (scalar): positions [N, 3], cell [3, 3] or None, species [N] (int labels)
        with an ACE, else alpha [N].

        edges: a neighbour list holding every pair within the cutoff (built if None); plan and
        periodic as in long_range_energy.
        """
        _check_inputs(self.ace is not None, positions, species, alpha)
        e = positions.new_zeros(())
        if self.ace is not None:
            if edges is None:
                edges = neighbour_list(positions, cell, self.ace.cutoff)
            names = extras(fused, positions.device)
            edge_stage = "warp" if "ace" in names else False
            site, log_alpha = self.ace(
                positions,
                species,
                cell,
                edges,
                edge_stage,
                product="product" in names,
                energy_only=not self.long_range,
            )
            if self.long_range:
                alpha = log_alpha.exp()
            if self.short_range:
                e = e + site.sum()
        if self.long_range:
            e = e + self.long_range_energy(positions, alpha, cell, fused, plan, periodic)
        return e

    def forward(
        self,
        positions: Tensor,
        cell: Tensor | None,
        species: Tensor | None = None,
        alpha: Tensor | None = None,
        create_graph: bool = False,
        edges: Edges | None = None,
        plan: meshplan.Plan | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
        stress: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Energy, forces -dE/dr [N, 3] and stress (1/Omega) dE/d epsilon [3, 3] (None if finite
        or stress is False: the same energy and forces without the derivative in the cell).

        epsilon: symmetric strain of positions and cell, Omega = |det cell|. With create_graph
        the results keep their graph (plain path, for training); otherwise they are detached and
        use self.fused. Arguments as in energy.
        """
        x = positions.detach().requires_grad_()
        fused = False if create_graph else self.fused
        if not stress or cell is None:
            with nullcontext() if create_graph else stack.first_order(inputs_only=True):
                e = self.energy(x, cell, species, alpha, fused, edges, plan, periodic)
                (gx,) = torch.autograd.grad(e, x, create_graph=create_graph)
            return (e if create_graph else e.detach()), -gx, None
        strain = x.new_zeros(3, 3, requires_grad=True)
        deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
        strained = cell @ deform.mT
        with nullcontext() if create_graph else stack.first_order(inputs_only=True):
            e = self.energy(x @ deform.mT, strained, species, alpha, fused, edges, plan, periodic)
            gx, gs = torch.autograd.grad(e, (x, strain), create_graph=create_graph)
        if not create_graph:
            e = e.detach()
        return e, -gx, gs / meshplan.volume(cell)

    def plan_batch(
        self,
        segment: Tensor,
        cells: Tensor | None,
        margin: float = batch.MARGIN,
        ratio: float | None = batch.RATIO,
    ) -> batch.Plan:
        """Plan of a batch (longrange.batch.plan): segment [N], cells [B, 3, 3] (zero if
        finite) or None. Valid while eta stays within the factor 1 + margin.
        """
        return batch.plan(segment, cells, self.eta, self._spacings(), margin, ratio)

    def energy_batch(
        self,
        positions: Tensor,
        segment: Tensor,
        cells: Tensor | None,
        species: Tensor | None = None,
        alpha: Tensor | None = None,
        edges: Edges | None = None,
        plan: batch.Plan | None = None,
    ) -> Tensor:
        """Energies [B] of a batch on the plain path.

        positions [N, 3], segment [N] in 0..B-1, cells [B, 3, 3] (zero rows if finite) or None;
        species or alpha as in energy; edges from neighbours.batch_list if None; plan rebuilt if
        None or out of its eta range. NaN for a structure that does not fit the plan.
        """
        if plan is None or not plan.valid(float(self.eta.detach())):
            plan = self.plan_batch(segment, cells)
        if (cells is not None and plan.size != len(cells)) or len(plan.atoms) != len(positions):
            raise ValueError("the plan is not one of this batch (Dualectic.plan_batch)")
        _check_inputs(self.ace is not None, positions, species, alpha)
        e = positions.new_zeros(plan.size)
        if self.ace is not None:
            if edges is None:
                edges = batch_list(positions, segment, cells, self.ace.cutoff)
            edge_cells = None
            if cells is not None:
                edge_cells = cells.index_select(0, segment.index_select(0, edges[0]))
            site, log_alpha = self.ace(positions, species, edge_cells, edges)
            alpha = log_alpha.exp()
            if self.short_range:
                e = e.index_add(0, segment, site)
        if self.long_range:
            e = e + batch.energies(
                positions,
                alpha,
                segment,
                cells,
                plan,
                self.basis,
                self.eta,
                self.omega0,
                self.series,
                self._rings,
                self._spacings(),
            )
        return e

    def forward_batch(
        self,
        positions: Tensor,
        segment: Tensor,
        cells: Tensor | None,
        species: Tensor | None = None,
        alpha: Tensor | None = None,
        create_graph: bool = False,
        edges: Edges | None = None,
        plan: batch.Plan | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Energies [B], forces [N, 3] and stresses [B, 3, 3] (NaN if finite) of a batch.

        Arguments as energy_batch; with create_graph the results keep their graph (training).
        """
        x = positions.detach().requires_grad_()
        size = len(cells) if cells is not None else int(segment.max()) + 1
        strain = x.new_zeros(size, 3, 3, requires_grad=True)
        deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
        y = (x[:, None] @ deform.index_select(0, segment).mT)[:, 0]
        strained = None if cells is None else cells @ deform.mT
        e = self.energy_batch(y, segment, strained, species, alpha, edges, plan)
        gx, gs = torch.autograd.grad(e.sum(), (x, strain), create_graph=create_graph)
        volume = gs.new_zeros(size) if cells is None else meshplan.volume(cells)
        finite = volume == 0
        stress = torch.where(
            finite[:, None, None], torch.nan, gs / volume.where(~finite, 1)[:, None, None]
        )
        if not create_graph:
            e, stress = e.detach(), stress.detach()
        return e, -gx, stress
