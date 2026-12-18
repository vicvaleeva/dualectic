"""Captured model steps for calculator.Calculator(capture=True): one call of
model.Dualectic.forward (energy, forces, stress) recorded in a torch.cuda.CUDAGraph and
replayed while the atoms stay fixed and the cell stays within the plan of the recording.

Positions, the cell and the neighbour edges, padded to a capacity, go through static device
buffers. The first recording plans the cell as it is (Dualectic.plan: the meshes of an eager
call); once a cell has left a plan, a plan takes its mesh shapes from the cell lengths times 1 +
MARGIN, so it serves cells up to MARGIN longer. Before a replay a host test on the cell rows
(Step.fits, no device read) checks that the recorded reduction U is still recovered on the
device, U cell is within MARGIN of the lengths of a reduced basis (near-ties, as in hexagonal
cells, keep the recording), every mesh is at least as fine as the cell's own plan, no length has
shrunk by more than SHRINK margins, and the padding edge is long enough; otherwise Replay
records again.
Baked into the capture besides: the atom count, species or polarisabilities, dtype, device,
model.fused and what kernels.resolve and kernels.extras give it, and the short_range and
long_range switches; Replay captures again when these change.

Padding edges (0, 0, s), s = (m, 0, 0), m = ceil(REACH cutoff / |a_0|), have length >= 2 cutoff
at the recorded cell (and >= 2 cutoff / (1 + MARGIN)^SHRINK at a replayed one), so the envelope
torch.where(r < cutoff, ..., 0) makes their terms and all gradients exact zeros.

Parameters are read from their memory, so in-place changes are seen by the next replay, except
eta, whose version counter triggers a new capture (it sets the mesh shapes). Replaced tensors
(assignment, Module.to) also trigger one. A change through Tensor.data is not seen.

Recording runs with the garbage collector off (quiet), since freeing a CUDA graph during another
capture invalidates it; the Step holds every cached table served while recording (memory.kept),
so calls with other mesh shapes cannot free a table the graph reads. A failed recording is
released and retried (ATTEMPTS), then Steps run eagerly with one warning. Off CUDA, Step runs
the same call eagerly on the same buffers.
"""

import gc
import math
import warnings
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager

import numpy as np
import torch
from torch import Tensor

from dualectic.kernels import extras, resolve
from dualectic.longrange import meshplan
from dualectic.memory import kept
from dualectic.model import Dualectic
from dualectic.shortrange.neighbours import Edges

GROWTH = 1.25  # capacity of the edge buffers per edge of the call that sets it
REACH = 2.0  # length of the padding edge in cutoffs
STREAK = 3  # consecutive captures forced by a change of cell (re-plans) that turn the mode off
MARGIN = 0.05  # relative growth of the cell lengths that the plan of a recording covers
SHRINK = 2  # margins of shrinking below the recorded lengths after which Replay records again
DRIFT = 0.25  # largest deviation of U cell_0 cell^-1 from U (rounded on the device) for a replay
ATTEMPTS = 2  # recordings tried for one Step before its calls run eagerly

Outputs = tuple[Tensor, Tensor, Tensor | None]


def capturable(device: torch.device) -> bool:
    """Whether calls on device are recorded in a CUDA graph (CUDA only)."""
    return device.type == "cuda"


def graph(fn: Callable[[], Outputs], device: torch.device) -> tuple:
    """(graph, outputs) of fn captured in a CUDA graph: three warm-up calls and the capture on a
    side stream; the caller's stream is restored also when the capture fails.
    """
    s, current = torch.cuda.Stream(device), torch.cuda.current_stream(device)
    s.wait_stream(current)
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    current.wait_stream(s)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, stream=s):
            out = fn()
    finally:
        torch.cuda.set_stream(current)
    return g, out


@contextmanager
def quiet() -> Iterator[None]:
    """Collect garbage, then hold the collector off for the block; its state is restored."""
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def release(device: torch.device) -> None:
    """Collect garbage and, on CUDA, return the allocator's cached blocks."""
    gc.collect()
    if capturable(device):
        torch.cuda.empty_cache()


def shift(cell: Tensor, cutoff: float) -> Tensor:
    """Shift s = (m, 0, 0) (int64) of the padding edge,
    m = ceil(REACH cutoff / |a_0|); one host read."""
    m = math.ceil(REACH * cutoff / torch.linalg.vector_norm(cell[0].detach().double()).item())
    return torch.tensor([m, 0, 0], dtype=torch.int64, device=cell.device)


def fill(out: Edges, edges: Edges, s: Tensor) -> Edges:
    """Write edges then padding edges (0, 0, s) into the buffers out, on the device; returns out."""
    e = edges[0].shape[0]
    for buffer, t in zip(out, edges, strict=True):
        buffer[:e].copy_(t)
    out[0][e:].fill_(0)
    out[1][e:].fill_(0)
    out[2][e:].copy_(s)
    return out


def pad(edges: Edges, capacity: int, s: Tensor) -> Edges:
    """New buffers of capacity edges: edges, then padding edges (0, 0, s)."""
    i = edges[0].new_empty(capacity)
    return fill((i, torch.empty_like(i), edges[2].new_empty(capacity, 3)), edges, s)


class Step:
    """Static buffers of one model call on fixed atoms, and its CUDA graph.

    Arguments as model.Dualectic.forward takes them; capacity: edge buffer length; margin: of the
    plan (meshplan.plan); record: capture a graph (else run eagerly); stress: whether the call
    gives the stress. graph is None when nothing was recorded. Calling copies positions, cell and
    edges into the buffers, replays, and returns new tensors (energy, forces [N, 3], stress
    [3, 3] or None). fits tests a cell on the host.
    """

    def __init__(
        self,
        model: Dualectic,
        positions: Tensor,
        cell: Tensor,
        species: Tensor | None,
        alpha: Tensor | None,
        edges: Edges | None,
        capacity: int,
        margin: float,
        record: bool,
        stress: bool = True,
    ):
        self.model, self.species, self.alpha, self.margin = model, species, alpha, margin
        self.stress = stress
        self.positions, self.cell = positions.detach().clone(), cell.detach().clone()
        self.capacity = capacity
        self.held = held(model)  # kept alive, so that their ids in key stay theirs
        self.shift = self.edges = self.graph = self.outputs = None
        host = torch.cat([cell.detach().double().flatten(), model.eta.detach().double().view(1)])
        host = host.cpu().numpy()
        self.rows, self.scale = host[:9].reshape(3, 3), float(host[9])
        if edges is not None:
            self.shift = shift(cell, model.ace.cutoff)
            self.edges, self.m = pad(edges, capacity, self.shift), int(self.shift[0])
        self.plan = model.plan(cell, margin)
        self.u = meshplan._reduction(self.rows)
        self.lengths = self.scale * np.linalg.norm(self.u @ self.rows, axis=1)
        self.spacings, self._fitting = model._spacings(), self.rows.tobytes()
        self.tables: list = []  # cached tables the graph reads (memory.kept)
        if record:
            with quiet(), kept() as self.tables:
                self.graph, self.outputs = graph(self.call, positions.device)

    def fits(self, rows: np.ndarray) -> bool:
        """Whether the recorded plan and padding edge serve the cell rows (host only)."""
        if rows.tobytes() == self._fitting:
            return True
        b = self.u @ rows
        if np.abs(self.u @ self.rows @ np.linalg.inv(rows) - self.u).max() >= DRIFT:
            return False  # U would not be recovered on the device (NaN or another plan)
        lengths = self.scale * np.linalg.norm(b, axis=1)
        grow = (1 + self.margin) ** SHRINK
        if (lengths * grow < self.lengths).any():
            return False  # shrunk: meshes needlessly fine
        own = self.scale * np.linalg.norm(meshplan._reduction(rows) @ rows, axis=1)
        if (np.sort(lengths) > (1 + self.margin) * (1 + 1e-9) * np.sort(own)).any():
            return False  # U cell more than the margin longer than a reduced basis (ties pass)
        for s, shape in zip(self.spacings, self.plan[1], strict=True):
            if any(k < n for k, n in zip(shape, meshplan._shape(lengths, s), strict=True)):
                return False
        if self.shift is not None:  # padding edge m |a_0| at least REACH cutoff / grow
            if self.m * np.linalg.norm(rows[0]) * grow < REACH * self.model.ace.cutoff:
                return False
        self._fitting = rows.tobytes()
        return True

    def call(self) -> Outputs:
        """The model call on the buffers."""
        return self.model(
            self.positions,
            self.cell,
            self.species,
            self.alpha,
            edges=self.edges,
            plan=self.plan,
            stress=self.stress,
        )

    def __call__(self, positions: Tensor, cell: Tensor, edges: Edges | None) -> Outputs:
        self.positions.copy_(positions)
        self.cell.copy_(cell)
        if edges is not None:
            fill(self.edges, edges, self.shift)
        if self.graph is None:
            return self.call()
        self.graph.replay()
        return tuple(None if t is None else t.clone() for t in self.outputs)


def held(model: Dualectic) -> list:
    """Tensors (and lists or tuples of them) the modules hold besides parameters and buffers."""
    kinds = list | tuple | Tensor
    return [v for m in model.modules() for v in vars(m).values() if isinstance(v, kinds)]


def key(model: Dualectic, positions: Tensor, inputs: Hashable) -> tuple:
    """What a Step bakes in besides the cell; inputs: host identity of species or alpha."""
    n, device, fused = positions.shape[0], positions.device, model.fused
    tensors = [*model.parameters(), *model.buffers()]
    memory = tuple(t.data_ptr() for t in tensors), tuple(id(v) for v in held(model))
    kernels = (
        resolve(fused, device, positions.dtype, model.basis.l_max),
        extras(fused, device),
    )
    backends = fused, kernels, model.short_range, model.long_range
    return id(model), n, positions.dtype, device, backends, memory, model.eta._version, inputs


class Replay:
    """Capture mode of one calculator: holds the current Step and captures again when the key
    changes, the cell leaves the plan (Step.fits) or the edges exceed its capacity (new capacity
    GROWTH times the edges).

    on: False after STREAK consecutive re-plans (one warning); calls then return None. margin: of
    the plans recorded once moved; moved: a cell has left a plan (before that plans have no
    margin). captures: Steps built. replayed: whether the last call replayed
    a graph. failures: errors of recordings that raised. error: the last one once ATTEMPTS
    recordings of a Step failed.
    """

    def __init__(self, margin: float = MARGIN):
        self.on, self.captures, self.replayed, self.error = True, 0, False, None
        self.margin, self.moved = margin, False
        self.failures: list[str] = []
        self._step: Step | None = None
        self._key: tuple | None = None
        self._streak = 0

    def __call__(
        self,
        model: Dualectic,
        positions: Tensor,
        cell: Tensor,
        rows: np.ndarray,
        species: Tensor | None,
        alpha: Tensor | None,
        edges: Edges | None,
        inputs: Hashable,
    ) -> Outputs | None:
        """(energy, forces, stress) at positions in cell
        (rows: the cell on the host), or None once off."""
        self.replayed = False
        if not self.on:
            return None
        k = key(model, positions, inputs)
        n = 0 if edges is None else len(edges[0])
        step = self._step
        fits = step is not None and step.fits(rows)
        kept = step is not None and k == self._key and n <= step.capacity
        if kept and fits:
            self._streak = 0
            return self._run(step, positions, cell, edges)
        self._streak = self._streak + 1 if step is not None and not fits else 0
        self.moved = self.moved or (step is not None and not fits)
        capacity = step.capacity if kept else math.ceil(GROWTH * n)
        step = self._step = None  # free the buffers and graph before capturing again
        if self._streak >= STREAK:
            self.on = False
            warnings.warn(
                f"capture turned off: the cell left the plan at {STREAK} consecutive calls",
                stacklevel=3,
            )
            return None
        margin = self.margin if self.moved else 0.0
        args = model, positions, cell, species, alpha, edges, capacity, margin
        step = self._build(args, capturable(positions.device) and self.error is None)
        self._step, self._key = step, k
        self.captures += 1
        return self._run(step, positions, cell, edges)

    def _build(self, args: tuple, record: bool) -> Step:
        """Step(*args, record); a failing recording is released
        and retried up to ATTEMPTS, then runs eagerly."""
        if record:
            for _ in range(ATTEMPTS):
                try:
                    return Step(*args, True)
                except Exception as e:
                    self.failures.append(f"{type(e).__name__}: {e}")
                release(args[1].device)  # outside the except clause: its traceback is gone
            self.error = self.failures[-1]
            warnings.warn(
                f"capture failed {ATTEMPTS} times, eager calls from now on: {self.error}",
                stacklevel=4,
            )
        return Step(*args, False)

    def _run(self, step: Step, positions: Tensor, cell: Tensor, edges: Edges | None) -> Outputs:
        out = step(positions, cell, edges)
        self.replayed = step.graph is not None
        return out
