"""Frames, the loss, the readout solve, saving and loading. eV and Angstrom.

Energies are fitted as E = sum_j e0[z_j] + E_model, with per-species e0 from linear least
squares (reference_energies). The loss over a batch B (eV and Angstrom) is

    L = (1/|B|) sum_b c_b [ w_E ((E_b - E^_b) / N_b)^2 + (w_F / 3 N_b) |F_b - F^_b|^2
                            + (w_S / 9) |S_b - S^_b|^2 ],

c_b the frame weight, the stress term only for frames with a stress.

Variable projection: the energy readout, in which the site energies are linear, is solved by
least squares (solve_readout) between gradient steps of the other parameters (G. H. Golub,
V. Pereyra, SIAM J. Numer. Anal. 10, 413 (1973)).
"""

import dataclasses
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from dualectic.decomposition.basis import RadialBasis
from dualectic.model import Dualectic
from dualectic.shortrange.ace import ACE
from dualectic.shortrange.neighbours import Edges, neighbour_list


class Frame(NamedTuple):
    """One labelled structure: positions [N, 3], species [N], cell [3, 3] or None, energy, forces
    [N, 3], stress [3, 3] or None, group label and loss weight c_b.
    """

    positions: Tensor
    species: Tensor
    cell: Tensor | None
    energy: Tensor
    forces: Tensor
    stress: Tensor | None
    group: str = ""
    weight: float = 1.0


def reference_energies(frames: Sequence[Frame], n_species: int) -> Tensor:
    """Per-species e0 [n_species] minimising sum_b (E_b - sum_j e0[z_j])^2 (gelsd, least norm)."""
    counts = torch.stack([torch.bincount(f.species, minlength=n_species) for f in frames])
    energies = torch.stack([f.energy for f in frames])
    counts = counts.to(energies.dtype).cpu()
    solution = torch.linalg.lstsq(counts, energies.cpu()[:, None], driver="gelsd").solution
    return solution[:, 0].to(energies.device)


def _lists(model: Dualectic, frames: Sequence[Frame]) -> list[Edges | None]:
    """Neighbour lists of the frames at the ACE cutoff (None without an ACE)."""
    if model.ace is None:
        return [None] * len(frames)
    return [neighbour_list(f.positions, f.cell, model.ace.cutoff) for f in frames]


def loss(
    model: Dualectic,
    frames: Sequence[Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence[Edges | None] | None = None,
) -> Tensor:
    """Loss L with weights (w_E, w_F, w_S), differentiable; edges built if None."""
    total = e0.new_zeros(())
    for f, edge in zip(frames, edges or [None] * len(frames), strict=True):
        total = total + frame_loss(model, f, e0, weights, edge)
    return total / len(frames)


def frame_loss(
    model: Dualectic,
    f: Frame,
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Edges | None = None,
) -> Tensor:
    """One frame's term of L, differentiable in the parameters; edges built if None."""
    w_e, w_f, w_s = weights
    e, forces, stress = model(f.positions, f.cell, f.species, create_graph=True, edges=edges)
    de = (e + e0[f.species].sum() - f.energy) / len(f.species)
    term = w_e * de**2 + w_f * (forces - f.forces).pow(2).mean()
    if f.stress is not None:
        term = term + w_s * (stress - f.stress).pow(2).mean()
    return term if f.weight == 1.0 else f.weight * term


def accumulate(
    model: Dualectic,
    frames: Sequence[Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence[Edges | None],
) -> Tensor:
    """Sum of the frame terms, its gradient added to .grad (one backward per frame); detached."""
    total = e0.new_zeros(())
    for f, edge in zip(frames, edges, strict=True):
        value = frame_loss(model, f, e0, weights, edge)
        value.backward()
        total = total + value.detach()
    return total


def _readout_rows(
    model: Dualectic, f: Frame, e0: Tensor, edge: Edges | None, derivatives: bool
) -> list[tuple[Tensor, Tensor]]:
    """Rows (A, y) with residuals A x - y in the flattened energy readout x [n_species * width].

    Evaluated at readout zero: energy per atom [1, m]; with derivatives the forces [3N, m] and for a
    cell the stress [9, m]. No weights applied.
    """
    ace, n = model.ace, len(f.species)
    shape = ace.readout.shape[:2]
    target = f.energy - e0[f.species].sum()
    if not derivatives:
        with torch.no_grad():
            e_rest = model.energy(f.positions, f.cell, f.species, edges=edge)
            features = ace.features(ace.atomic_base(f.positions, f.species, f.cell, edge))
            g = features.new_zeros(shape).index_add(0, f.species, features).flatten()
        return [(g[None] / n, (target - e_rest)[None] / n)]
    e_rest, f_rest, s_rest = model(f.positions, f.cell, f.species, edges=edge)
    x = f.positions.detach().requires_grad_()
    strain = x.new_zeros(3, 3, requires_grad=True)
    deform = torch.eye(3, dtype=x.dtype, device=x.device) + (strain + strain.mT) / 2
    y, cell = x @ deform.mT, None if f.cell is None else f.cell @ deform.mT
    features = ace.features(ace.atomic_base(y, f.species, cell, edge))
    g = features.new_zeros(shape).index_add(0, f.species, features).flatten()
    eye = torch.eye(len(g), dtype=g.dtype, device=g.device)
    jac, jac_strain = torch.autograd.grad(g, (x, strain), eye, is_grads_batched=True)
    rows = [
        (g.detach()[None] / n, (target - e_rest)[None] / n),
        (-jac.flatten(1).T, (f.forces - f_rest).flatten()),
    ]
    if f.stress is not None:
        volume = torch.linalg.det(f.cell).abs()
        rows.append((jac_strain.flatten(1).T / volume, (f.stress - s_rest).flatten()))
    return rows


def _scales(weights: tuple[float, float, float], f: Frame) -> tuple[float, ...]:
    """Square roots of the loss weights of the rows of _readout_rows (energy, forces, stress)."""
    w_e, w_f, w_s = weights
    n = len(f.species)
    return math.sqrt(w_e), math.sqrt(w_f / (3 * n)), math.sqrt(w_s / 9)


class Folded:
    """Least-squares rows folded into a triangular R and Q^T y (one QR of [R; rows] per m pending
    rows), float64 on device."""

    def __init__(self, m: int, device: torch.device | str = "cpu"):
        self.r = torch.zeros(0, m, dtype=torch.float64, device=device)
        self.z = torch.zeros(0, dtype=torch.float64, device=device)
        self.pending: list[tuple[Tensor, Tensor]] = []

    def add(self, a: Tensor, y: Tensor) -> None:
        """Rows a [k, m] with right-hand side y [k]."""
        self.pending.append((a.detach().to(self.r), y.detach().to(self.z)))
        if sum(len(y) for _, y in self.pending) >= self.r.shape[1]:
            self.fold()

    def fold(self) -> None:
        if self.pending:
            q, self.r = torch.linalg.qr(torch.cat([self.r, *(a for a, _ in self.pending)]))
            self.z = q.T @ torch.cat([self.z, *(y for _, y in self.pending)])
            self.pending = []

    def solution(self, ridge: float = 0.0) -> Tensor:
        """The solution on the CPU. ridge 0: least norm (gelsd). Else, with the columns of R
        scaled to unit norm (S), the minimiser of |R x - z|^2 + ridge sigma_max(R S)^2 |x / S|^2."""
        self.fold()
        r, z = self.r.cpu(), self.z.cpu()
        if ridge == 0:
            return torch.linalg.lstsq(r, z[:, None], driver="gelsd").solution[:, 0]
        norm = torch.linalg.vector_norm(r, dim=0)
        scale = torch.where(norm > 0, 1 / norm, 1.0)
        u, s, vh = torch.linalg.svd(r * scale, full_matrices=False)
        return scale * (vh.T @ (s / (s**2 + ridge * s[0] ** 2) * (u.T @ z)))


def solve_readout(
    model: Dualectic,
    frames: Sequence[Frame],
    e0: Tensor,
    weights: tuple[float, float, float],
    edges: Sequence[Edges],
    force_frames: int,
    ridge: float = 0.0,
) -> None:
    """Set the energy readout to the minimiser of an estimate of the loss, all else fixed.

    Energy rows of every frame; force and stress rows of the first force_frames, weighted by
    len(frames) / force_frames. Rows go through Folded; ridge as in Folded.solution.
    """
    ace = model.ace
    with torch.no_grad():
        ace.readout[..., 0] = 0
    folded = Folded(ace.readout.shape[0] * ace.readout.shape[1])
    k = min(force_frames, len(frames))
    for i, (f, edge) in enumerate(zip(frames, edges, strict=True)):
        rows = _readout_rows(model, f, e0, edge, i < k)
        for j, ((a, y), s) in enumerate(zip(rows, _scales(weights, f), strict=False)):
            c = s * math.sqrt(f.weight * (1.0 if j == 0 else len(frames) / k))
            folded.add(c * a, c * y)
    with torch.no_grad():
        ace.readout[..., 0] = folded.solution(ridge).view(ace.readout.shape[:2]).to(ace.readout)


def frame_errors(
    model: Dualectic | None, f: Frame, e0: Tensor, edges: Edges | None = None
) -> tuple[float, float, int, float]:
    """(energy error per atom, sum of squared force errors, force components, sum of squared stress
    errors or NaN) of one frame; model None is the baseline.
    """
    if model is None:
        e, forces, stress = 0.0, torch.zeros_like(f.forces), torch.zeros(3, 3).to(f.forces)
    else:
        e, forces, stress = model(f.positions, f.cell, f.species, edges=edges)
    de = ((e + e0[f.species].sum() - f.energy) / len(f.species)).item()
    ss = math.nan if f.stress is None else (stress - f.stress).pow(2).sum().item()
    return de, (forces - f.forces).pow(2).sum().item(), forces.numel(), ss


def series_weights(theta: Tensor, delta: float, centre: Tensor | float = 1.0) -> Tensor:
    """s_n = c_n (1 + delta tanh theta_n) / n, n = 2..n_max, c the centre: |n s_n / c_n - 1| <=
    delta."""
    n = torch.arange(2, len(theta) + 2, dtype=theta.dtype, device=theta.device)
    return centre * (1 + delta * torch.tanh(theta)) / n


def series_theta_gradient(
    theta: Tensor, delta: float, grad_series: Tensor, centre: Tensor | float = 1.0
) -> Tensor:
    """Gradient in theta from the gradient in the series weights."""
    n = torch.arange(2, len(theta) + 2, dtype=theta.dtype, device=theta.device)
    return centre * grad_series * delta * (1 - torch.tanh(theta) ** 2) / n


FORMAT = 1  # version of the files of save


def spec(model: Dualectic) -> dict:
    """Hyperparameters that rebuild the architecture of model, as plain Python values."""
    ace = model.ace
    out = {
        "basis": dataclasses.asdict(model.basis),
        "n_max": model.n_max,
        "rank": model.rank,
        "short_range": model.short_range,
        "long_range": model.long_range,
        "ace": None,
    }
    if model.n_max >= 5:
        out["rank_high"] = model.rank_high
    if ace is not None:
        out["ace"] = {
            "n_species": ace.embedding.shape[0],
            "n_channels": ace.embedding.shape[1],
            "n_radial": ace.radial.shape[2],
            "l_max": ace.l_max,
            "nu_max": ace.nu_max,
            "rank": ace.factors[0].shape[-1] if len(ace.factors) else 1,
            "cutoff": float(ace.cutoff),
        }
    return out


def build(spec: dict) -> Dualectic:
    """Model of the architecture spec, float64 on the CPU, parameters from seed 0; keys other than
    those of spec() are ignored."""
    ace = None
    if spec["ace"] is not None:
        a = spec["ace"]
        ace = ACE(
            a["n_species"],
            a["n_channels"],
            a["n_radial"],
            a["l_max"],
            a["nu_max"],
            a["rank"],
            a["cutoff"],
            torch.Generator().manual_seed(0),
        )
    return Dualectic(
        RadialBasis(**spec["basis"]),
        spec["n_max"],
        spec["rank"],
        ace,
        short_range=spec["short_range"],
        long_range=spec["long_range"],
        rank_high=spec.get("rank_high", 12),
    )


def save(
    path: str | Path, model: Dualectic, species: Sequence[str], e0: Tensor, meta: dict
) -> None:
    """Write model (spec, float64 parameters), species, e0 [n_species] (eV) and meta, atomically."""
    payload = {
        "format": "dualectic-model",
        "version": FORMAT,
        "spec": json.dumps(spec(model)),
        "state": {k: v.detach().to("cpu", torch.float64) for k, v in model.state_dict().items()},
        "species": list(species),
        "e0": e0.detach().to("cpu", torch.float64),
        "meta": json.dumps(meta),
    }
    atomic_save(payload, path)


def atomic_save(payload: dict, path: str | Path) -> None:
    """torch.save to a temporary file next to path, flushed, then renamed to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as out:
        torch.save(payload, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(part, path)


def load(
    path: str | Path, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64
) -> tuple[Dualectic, list[str], Tensor, dict]:
    """(model, species, e0, meta) from a file of save, in dtype on device; ValueError for another
    format or version."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "dualectic-model" or payload.get("version") != FORMAT:
        raise ValueError(f"{path}: not a model file of format version {FORMAT}")
    model = build(json.loads(payload["spec"]))
    model.load_state_dict(payload["state"])
    model = model.to(device=device, dtype=dtype)
    e0 = payload["e0"].to(device=device, dtype=dtype)
    return model, list(payload["species"]), e0, json.loads(payload["meta"])
