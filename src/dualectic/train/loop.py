"""The training loop: mini-batches, Adam, a plateau schedule, two stages, validation,
checkpoints and restart.

The energy readout is solved by least squares before the first epoch and every resolve_every
epochs (0: never), with the loss weights of the current stage. Each epoch draws batches of at most
batch_size training frames from (seed, epoch), each within one bucket, one Adam step per batch.
Parameter groups: readout (lr_readout), the rest of the ACE (lr), eta and omega0 (relative step
lr_long_range), theta of the series weights (lr_series), with n s_n kept within the factor
1 +- delta of Settings.centre (delta 0: frozen). Learning rates rise linearly over the first
warmup steps of a stage. The validation loss drives ReduceLROnPlateau and the early stop.
best.pt, checkpoint.pt and log.jsonl are written each epoch; a resumed run continues exactly as
the uninterrupted one. Gradients come from this process (workers 0) or a pool.Pool.

Stages (stage2 > 0): loss weights base * stage1_factors, from epoch stage2_epoch (or once stage 1
runs out of patience) base * stage2_factors. Stage 2 starts from best_stage1.pt with a fresh Adam
state and schedule and learning rates times stage2_lr; best.pt is then the best stage-2 state.
stage2 = 0: one stage with the base weights. Non-finite values raise FloatingPointError naming
the frames.
"""

import dataclasses
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dualectic.model import Dualectic
from dualectic.shortrange.neighbours import neighbour_list
from dualectic.train import batches, core, data
from dualectic.train.pool import Pool

CHECKPOINT = 3  # version of checkpoint.pt; version 2 (one stage, no warm-up) is also read


@dataclasses.dataclass
class Settings:
    """Settings of a run (module docstring). weights None: the inverse squares of the baseline
    RMSE on the training frames (energy per atom, force and stress components). stage2: first
    epoch of stage 2, below 1 the fraction of epochs in stage 1, 0 one stage."""

    epochs: int = 100
    batch_size: int = 8
    batch_atoms: int = 0  # batches cut to at most this many atoms; 0: no limit
    lr: float = 1e-4
    lr_readout: float = 1e-4
    lr_long_range: float = 1e-3
    lr_series: float = 1e-2
    delta: float = 0.1
    plateau_factor: float = 0.5
    plateau_patience: int = 10
    patience: int = 30
    seed: int = 0
    solve_frames: int = 256
    solve_atoms: int = 400  # atoms per model call of the force rows of the solve
    ridge: float = 0.0  # of the readout solve, on unit columns (core.Folded.solution)
    resolve_every: int = 1
    batched: bool = True
    bucketed: bool = True
    worker_timeout: float = 3600.0
    weights: tuple[float, float, float] | None = None
    centre: tuple[float, ...] | None = None  # centre of the bound on n s_n; None: 1
    warmup: int = 300  # steps of the linear rise of the learning rates in each stage; 0: none
    stage2: float = 0.75
    stage1_factors: tuple[float, float, float] = (0.1, 10.0, 1.0)
    stage2_factors: tuple[float, float, float] = (3.0, 10.0, 1.0)
    stage2_lr: float = 0.1


def stage2_epoch(s: Settings) -> int:
    """The first epoch of stage 2 (module docstring); 0: one stage."""
    if s.stage2 <= 0:
        return 0
    return int(s.stage2) if s.stage2 >= 1 else math.floor(s.stage2 * s.epochs) + 1


def stage_weights(base: Sequence[float], s: Settings, stage: int) -> tuple[float, float, float]:
    """The loss weights of stage (1 or 2): base times the factors of the stage; stage 0 (one
    stage): base."""
    if not stage:
        return tuple(base)
    factors = s.stage1_factors if stage == 1 else s.stage2_factors
    return tuple(w * f for w, f in zip(base, factors, strict=True))


def baseline_weights(frames: Sequence[core.Frame], e0: Tensor) -> tuple[float, float, float]:
    """(1/e^2, 1/f^2, 1/s^2), e, f, s the RMSE of the trivial baseline (core.frame_errors with
    model None) in energy per atom, force components and stress components (1 without stress)."""
    errors = [core.frame_errors(None, f, e0) for f in frames]
    e = math.sqrt(np.mean([x[0] ** 2 for x in errors]))
    f = math.sqrt(sum(x[1] for x in errors) / sum(x[2] for x in errors))
    stress = [x[3] for x in errors if not math.isnan(x[3])]
    s = math.sqrt(sum(stress) / (9 * len(stress))) if stress else 1.0
    return 1 / e**2, 1 / f**2, 1 / s**2


def summarise(
    errors: Sequence[tuple], frames: Sequence[core.Frame], weights: tuple[float, float, float]
) -> dict[str, float]:
    """Loss (as core.loss), RMSE of the energy per atom, of the force and stress components."""
    w_e, w_f, w_s = weights
    terms = [
        f.weight * (w_e * de**2 + w_f * sf / nf + (0 if math.isnan(ss) else w_s * ss / 9))
        for (de, sf, nf, ss), f in zip(errors, frames, strict=True)
    ]
    stress = [x[3] for x in errors if not math.isnan(x[3])]
    return {
        "loss": float(np.mean(terms)),
        "e_rmse": math.sqrt(np.mean([x[0] ** 2 for x in errors])),
        "f_rmse": math.sqrt(sum(x[1] for x in errors) / sum(x[2] for x in errors)),
        "s_rmse": math.sqrt(sum(stress) / (9 * len(stress))) if stress else math.nan,
    }


class _Gradients:
    """The sum of frame terms and its gradient by parameter name, in this process or by a pool;
    batched: one model call per chunk of at most size frames of one bucket."""

    def __init__(
        self,
        model: Dualectic,
        frames: Sequence[core.Frame],
        e0: Tensor,
        weights,
        pool: Pool | None,
        bucket: Sequence[int],
        batched: bool,
        size: int,
    ):
        self.model, self.frames, self.e0, self.weights, self.pool = model, frames, e0, weights, pool
        self.bucket, self.batched, self.size = bucket, batched, size
        self.atoms = 0  # atoms per chunk of errors; 0: no limit
        self._edges: dict[int, object] = {}

    def edge(self, i: int):
        if self.model.ace is None:
            return None
        if i not in self._edges:
            f = self.frames[i]
            self._edges[i] = neighbour_list(f.positions, f.cell, self.model.ace.cutoff)
        return self._edges[i]

    def gradient(self, indices: Sequence[int]) -> tuple[float, dict[str, Tensor]]:
        if self.pool is not None:
            return self.pool.gradient(self.model.state_dict(), indices, self.weights)
        for p in self.model.parameters():
            p.grad = None
        add = batches.accumulate if self.batched else core.accumulate
        total = add(
            self.model,
            [self.frames[i] for i in indices],
            self.e0,
            self.weights,
            [self.edge(i) for i in indices],
        ).sum()
        grads = {
            n: torch.zeros(p.shape, dtype=torch.float64)
            if p.grad is None
            else p.grad.detach().to("cpu", torch.float64)
            for n, p in self.model.named_parameters()
        }
        return total.item(), grads

    def errors(self, indices: Sequence[int]) -> list[tuple]:
        if self.pool is not None:
            return self.pool.errors(self.model.state_dict(), indices)
        if not self.batched:
            return [
                core.frame_errors(self.model, self.frames[i], self.e0, self.edge(i))
                for i in indices
            ]
        out = {}
        chunks = batches.chunks(indices, self.bucket, self.size)
        if self.atoms:
            chunks = batches.limited(chunks, self.frames, self.atoms)
        for c in chunks:
            frames, edges = [self.frames[i] for i in c], [self.edge(i) for i in c]
            out.update(zip(c, batches.errors(self.model, frames, self.e0, edges), strict=True))
        return [out[i] for i in indices]


def _groups(model: Dualectic, theta: Tensor, s: Settings, scale: float = 1.0) -> list[dict]:
    readout = model.ace.readout if model.ace is not None else None
    ace = [p for p in (model.ace.parameters() if model.ace else []) if p is not readout]
    groups = [{"params": ace, "lr": s.lr * scale}] if ace else []
    if readout is not None:
        groups.append({"params": [readout], "lr": s.lr_readout * scale})
    if not model.long_range:
        return groups
    for p in (model.eta, model.omega0):
        groups.append({"params": [p], "lr": s.lr_long_range * abs(p.item()) * scale})
    if s.delta > 0:
        groups.append({"params": [theta], "lr": s.lr_series * scale})
    return groups


def _centre(model: Dualectic, centre: Sequence[float] | None) -> Tensor:
    """centre [n_max - 1] as float64 on the CPU, ones for None; ValueError for another length."""
    size = len(model.series)
    c = torch.ones(size, dtype=torch.float64)
    if centre is not None:
        if len(centre) != size:
            raise ValueError(f"centre {tuple(centre)}: the series has {size} weights")
        c = torch.tensor(centre, dtype=torch.float64)
    return c


def _theta(model: Dualectic, delta: float, centre: Tensor | float = 1.0) -> Tensor:
    """theta of the series of model (inverse of core.series_weights, zeros at delta 0);
    ValueError if the series is outside the bound |n s_n / c_n - 1| <= delta, c the centre."""
    series = model.series.detach().to("cpu", torch.float64)
    theta = torch.zeros(len(series), dtype=torch.float64)
    if delta > 0:
        x = (torch.arange(2, len(series) + 2, dtype=torch.float64) * series / centre - 1) / delta
        if (x.abs() > 1 + 1e-12).any():  # series_weights at the bound is a few ulp outside
            raise ValueError(
                f"series {series.tolist()} outside the bound delta = {delta} around {centre}"
            )
        theta = torch.atanh(x.clamp(-1, 1)).clamp(-20, 20)
    return theta.requires_grad_()


def run(
    model: Dualectic,
    species: Sequence[str],
    frames: Sequence[core.Frame],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    e0: Tensor,
    settings: Settings,
    directory: str | Path,
    resume: bool = False,
    workers: int = 0,
    devices: Sequence[str] = ("cpu",),
    threads: int = 1,
    meta: dict | None = None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Train model in place (module docstring); returns the log records of all epochs, those
    of the run that was resumed included. frames on the device and in the dtype of model."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    s, path = settings, directory / "checkpoint.pt"
    base = s.weights or baseline_weights([frames[i] for i in train_indices], e0)
    if not all(math.isfinite(w) for w in base):
        labels = [(f.energy, f.forces, f.stress) for f in frames]
        bad = [
            i
            for i in train_indices
            if not all(x.isfinite().all() for x in labels[i] if x is not None)
        ]
        raise FloatingPointError(
            f"non-finite loss weights {base}; labels not finite in training frames by "
            f"index: {_named(frames, bad)}"
        )
    history, epoch, best, bad, stage, steps = [], 0, math.inf, 0, 1, 0
    switch = stage2_epoch(s)
    state = None
    if resume and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] not in (2, CHECKPOINT):
            raise ValueError(f"{path}: checkpoint version {state['version']}")
        if state["version"] == 2:  # one stage, warm-up done
            switch, stage, steps, base = 0, 1, s.warmup, tuple(state["weights"])
        else:
            switch, stage, steps = state["switch"], state["stage"], state["steps"]
            base = tuple(state["base"])
    # a checkpoint keeps its own centre (none stored: 1)
    centre = _centre(model, s.centre if state is None else state.get("centre"))
    if state is not None:
        model.load_state_dict(state["model"])
    theta = _theta(model, s.delta, centre)
    weights = stage_weights(base, s, stage if switch else 0)
    optimiser = torch.optim.Adam(_groups(model, theta, s, s.stage2_lr if stage == 2 else 1.0))
    schedule = _schedule(optimiser, s)
    if state is not None:
        with torch.no_grad():
            theta.copy_(state["theta"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        epoch, best, bad = state["epoch"], state["best"], state["bad"]
        history, bucket = json.loads(state["history"]), state["bucket"]
    else:
        bucket = batches.buckets(model, frames)
    pool = None
    if workers > 0:
        pool = Pool(
            core.spec(model),
            frames,
            e0,
            weights,
            workers,
            devices,
            model.eta.dtype,
            threads,
            timeout=s.worker_timeout,
            batching=(bucket, s.batch_size) if s.batched else None,
        )
    meta = meta or {}
    first = directory / "best_stage1.pt"

    def save_best() -> None:
        core.save(directory / "best.pt", model, species, e0, meta)
        if switch and stage == 1:
            core.save(first, model, species, e0, meta)

    def checkpoint() -> None:
        counters = (epoch, best, bad, history, base, bucket, switch, stage, steps)
        _checkpoint(path, model, theta, centre, optimiser, schedule, *counters)

    try:
        g = _Gradients(model, frames, e0, weights, pool, bucket, s.batched, s.batch_size)
        g.atoms = s.batch_atoms
        if state is None:
            start = time.perf_counter()
            _solve(g, train_indices, s)
            _write_series(model, theta, s.delta, centre)
            record = _validate(g, frames, val_indices, weights, 0, None, start, optimiser)
            record.update(stage=stage, steps=steps, weights=list(weights))
            history.append(record)
            best = record["val"]["loss"]
            save_best()
            checkpoint()
            _emit(record, directory, log)
        while epoch < s.epochs:
            if switch and stage == 1 and (epoch + 1 >= switch or bad >= s.patience):
                model.load_state_dict(torch.load(first, weights_only=True)["state"])
                with torch.no_grad():
                    theta.copy_(_theta(model, s.delta, centre))
                stage, steps, best, bad = 2, 0, math.inf, 0
                weights = g.weights = stage_weights(base, s, 2)
                optimiser = torch.optim.Adam(_groups(model, theta, s, s.stage2_lr))
                schedule = _schedule(optimiser, s)
            if bad >= s.patience:
                break
            epoch += 1
            start = time.perf_counter()
            total = 0.0
            for batch in _draw(train_indices, bucket, s, epoch, frames):
                value, grads = g.gradient(batch)
                _check(value, grads, batch, frames, epoch)
                total += value
                warm = min(1.0, (steps + 1) / s.warmup) if s.warmup > 0 else 1.0
                _step(model, theta, s.delta, optimiser, grads, len(batch), warm, centre)
                steps += 1
            if s.resolve_every and epoch % s.resolve_every == 0:
                _solve(g, train_indices, s)
            record = _validate(
                g, frames, val_indices, weights, epoch, total / len(train_indices), start, optimiser
            )
            schedule.step(record["val"]["loss"])
            if record["val"]["loss"] < best:
                best, bad = record["val"]["loss"], 0
                save_best()
            else:
                bad += 1
            record["best"], record["bad_epochs"] = best, bad
            record.update(stage=stage, steps=steps, weights=list(weights))
            history.append(record)
            checkpoint()
            _emit(record, directory, log)
    finally:
        if pool is not None:
            pool.close()
    return history


def _schedule(optimiser, s: Settings) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, factor=s.plateau_factor, patience=s.plateau_patience
    )


def _draw(indices: Sequence[int], bucket: Sequence[int], s: Settings, epoch: int, frames=None):
    """The batches of an epoch (module docstring), cut to batch_atoms atoms if frames are given."""
    if s.bucketed:
        out = batches.draw(indices, bucket, s.batch_size, s.seed, epoch)
    else:
        order = np.random.default_rng([s.seed, epoch]).permutation(indices)
        out = [
            [int(i) for i in order[b : b + s.batch_size]]
            for b in range(0, len(order), s.batch_size)
        ]
    return batches.limited(out, frames, s.batch_atoms) if s.batch_atoms and frames else out


def _check(value: float, grads: dict[str, Tensor], batch: list[int], frames, epoch: int) -> None:
    """FloatingPointError naming the frames of the batch if the loss or a gradient is not
    finite."""
    bad = [n for n, x in grads.items() if not torch.isfinite(x).all()]
    if math.isfinite(value) and not bad:
        return
    raise FloatingPointError(
        f"epoch {epoch}: loss {value}, non-finite gradient in {bad or 'none'}; "
        f"no step taken; frames of the batch by index: {_named(frames, batch)}"
    )


def _named(frames: Sequence[core.Frame], indices: Sequence[int]) -> str:
    """The frames of indices as "index (group, atom count)", comma-separated."""
    return ", ".join(
        f"{i} ({frames[i].group or 'no group'}, {len(frames[i].species)} atoms)" for i in indices
    )


def _solve(g: _Gradients, train_indices: Sequence[int], s: Settings) -> None:
    """core.solve_readout on the training frames in an order drawn from the seed, force rows
    for the first solve_frames; batched: by chunks of batch_size frames of one bucket."""
    if g.model.short_range and s.solve_frames > 0:
        order = [
            int(i) for i in np.random.default_rng([s.seed, 1 << 20]).permutation(train_indices)
        ]
        frames, edges = [g.frames[i] for i in order], [g.edge(i) for i in order]
        if not s.batched:
            core.solve_readout(g.model, frames, g.e0, g.weights, edges, s.solve_frames, s.ridge)
            return
        k, at = min(s.solve_frames, len(order)), [g.bucket[i] for i in order]
        chunks = batches.limited(batches.chunks(range(k), at, s.batch_size), frames, s.solve_atoms)
        chunks += batches.chunks(range(k, len(order)), at, s.batch_size)
        batches.solve_readout(
            g.model, frames, g.e0, g.weights, edges, s.solve_frames, chunks, order, s.ridge
        )


def _emit(record: dict, directory: Path, log: Callable[[str], None]) -> None:
    """One JSON line to log and appended to log.jsonl."""
    line = json.dumps(record)
    with open(directory / "log.jsonl", "a") as out:
        out.write(line + "\n")
    log(line)


def _write_series(
    model: Dualectic, theta: Tensor, delta: float, centre: Tensor | float = 1.0
) -> None:
    if delta == 0:
        return
    with torch.no_grad():
        model.series.copy_(core.series_weights(theta.detach(), delta, centre))


def _step(
    model,
    theta,
    delta,
    optimiser,
    grads: dict[str, Tensor],
    size: int,
    warm: float = 1.0,
    centre: Tensor | float = 1.0,
) -> None:
    """One Adam step from the summed gradients of a batch of size frames, the learning rates
    times warm for this step."""
    for name, p in model.named_parameters():
        p.grad = (grads[name] / size).to(p)
    theta.grad = core.series_theta_gradient(theta.detach(), delta, grads["series"] / size, centre)
    lrs = [group["lr"] for group in optimiser.param_groups]
    if warm < 1:
        for group, lr in zip(optimiser.param_groups, lrs, strict=True):
            group["lr"] = lr * warm
    optimiser.step()
    for group, lr in zip(optimiser.param_groups, lrs, strict=True):
        group["lr"] = lr
    _write_series(model, theta, delta, centre)


def _validate(
    g: _Gradients,
    frames,
    val_indices,
    weights,
    epoch: int,
    train_loss: float | None,
    start: float,
    optimiser,
) -> dict:
    errors = g.errors(val_indices)
    bad = [
        i
        for i, (de, sf, _, ss) in zip(val_indices, errors, strict=True)
        if not (math.isfinite(de) and math.isfinite(sf))
        or (frames[i].stress is not None and not math.isfinite(ss))
    ]
    if bad:
        raise FloatingPointError(
            f"epoch {epoch}: non-finite validation errors of frames by index: {_named(frames, bad)}"
        )
    val = summarise(errors, [frames[i] for i in val_indices], weights)
    return {
        "epoch": epoch,
        "train_loss": train_loss,
        "val": val,
        "lr": [group["lr"] for group in optimiser.param_groups],
        "eta": g.model.eta.item(),
        "omega0": g.model.omega0.item(),
        "series": g.model.series.tolist(),
        "seconds": time.perf_counter() - start,
        "worker_restarts": 0 if g.pool is None else g.pool.restarts,
    }


def _checkpoint(
    path,
    model,
    theta,
    centre,
    optimiser,
    schedule,
    epoch,
    best,
    bad,
    history,
    base,
    bucket,
    switch,
    stage,
    steps,
):
    """checkpoint.pt; base: the loss weights before the factors of the stages; switch: the first
    epoch of stage 2, fixed at the start of the run (0: one stage)."""
    core.atomic_save(
        {
            "version": CHECKPOINT,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "theta": theta.detach().cpu(),
            "centre": centre.tolist(),
            "optimiser": optimiser.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch,
            "best": best,
            "bad": bad,
            "history": json.dumps(history),
            "base": list(base),
            "bucket": list(bucket),
            "switch": switch,
            "stage": stage,
            "steps": steps,
        },
        path,
    )


def train_model(
    model: Dualectic,
    species: Sequence[str],
    training: Sequence[core.Frame],
    validation: Sequence[core.Frame],
    directory: str | Path,
    settings: Settings | None = None,
    e0: Tensor | None = None,
    resume: bool = False,
    workers: int = 0,
    devices: Sequence[str] = ("cpu",),
    threads: int = 1,
    meta: dict | None = None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Train model in place on the frames with run, model and frames on devices[0] in the dtype of
    model; e0 None: reference_energies of the training frames. Returns the log records."""
    dtype = model.eta.dtype
    if e0 is None:
        e0 = core.reference_energies(training, len(species))
    frames = [data.moved(f, devices[0], dtype) for f in [*training, *validation]]
    n = len(training)
    return run(
        model.to(device=devices[0]),
        species,
        frames,
        range(n),
        range(n, len(frames)),
        e0.to(devices[0], dtype),
        settings or Settings(),
        directory,
        resume,
        workers,
        devices,
        threads,
        meta,
        log,
    )
