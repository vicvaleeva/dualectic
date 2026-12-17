"""Worker processes that evaluate shares of a batch on replicas of the model.

Worker k of W receives the parameters and the share indices[k::W] and returns the sum of the
frame terms of the loss and its gradient, float64 on the CPU; the pool adds the shares in worker
order, so W workers differ from one only by rounding. A worker that dies or times out is
restarted with the same request, at most max_restarts times per call; worker exceptions are
raised in the parent. Processes start by "spawn"; worker k runs on devices[k % len(devices)].
"""

import os
import pickle
import time
import traceback
from collections.abc import Sequence
from multiprocessing import get_context
from multiprocessing.connection import Connection

import torch
from torch import Tensor

from dualectic.shortrange.neighbours import neighbour_list
from dualectic.train import batches, core


def _worker(
    conn: Connection, spec: dict, blob: bytes, device: str, dtype: str, threads: int
) -> None:
    """Loop of one worker: build the replica, say "ready", then answer requests until "stop"."""
    torch.set_num_threads(threads)
    torch_dtype = getattr(torch, dtype)
    frames, e0, weights, batching = pickle.loads(blob)
    model = core.build(spec).to(device=device, dtype=torch_dtype)
    e0 = e0.to(device=device, dtype=torch_dtype)

    def moved(f: core.Frame) -> core.Frame:
        def t(x: Tensor | None) -> Tensor | None:
            if x is None:
                return None
            return x.to(device) if x.dtype == torch.int64 else x.to(device, torch_dtype)

        return f._replace(**{k: t(getattr(f, k)) for k in core.Frame._fields[:6]})

    frames = [moved(f) for f in frames]
    edges: dict[int, object] = {}

    def edge(i: int):
        if model.ace is None:
            return None
        if i not in edges:
            edges[i] = neighbour_list(frames[i].positions, frames[i].cell, model.ace.cutoff)
        return edges[i]

    def errors(indices: list[int]) -> list:
        if batching is None:
            return [core.frame_errors(model, frames[i], e0, edge(i)) for i in indices]
        out = {}
        for c in batches.chunks(indices, *batching):
            values = batches.errors(model, [frames[i] for i in c], e0, [edge(i) for i in c])
            out.update(zip(c, values, strict=True))
        return [out[i] for i in indices]

    conn.send_bytes(pickle.dumps(("ready",)))
    while True:
        kind, *args = pickle.loads(conn.recv_bytes())
        if kind == "stop":
            return
        if kind == "die":  # used by the tests: an abrupt end of the process
            os._exit(1)
        if kind == "sleep":  # used by the tests: a worker that hangs
            time.sleep(args[0])
            continue
        try:
            state, indices, *given = args
            model.load_state_dict(state)
            if kind == "gradient":
                for p in model.parameters():
                    p.grad = None
                add = core.accumulate if batching is None else batches.accumulate
                w = given[0] if given and given[0] is not None else weights
                total = add(
                    model, [frames[i] for i in indices], e0, w, [edge(i) for i in indices]
                ).sum()
                grads = {
                    name: torch.zeros(p.shape, dtype=torch.float64)
                    if p.grad is None
                    else p.grad.detach().to("cpu", torch.float64)
                    for name, p in model.named_parameters()
                }
                reply = ("ok", total.item(), grads)
            else:
                reply = ("ok", errors(indices))
        except Exception:
            reply = ("error", traceback.format_exc())
        conn.send_bytes(pickle.dumps(reply))


class Pool:
    """W worker processes on devices: frames by index, e0 and weights as in core.loss (a call may
    give others), timeout per request in seconds (None: none), batching (bucket per frame, chunk
    size) or None."""

    def __init__(
        self,
        spec: dict,
        frames: Sequence[core.Frame],
        e0: Tensor,
        weights: tuple[float, float, float],
        workers: int,
        devices: Sequence[str] = ("cpu",),
        dtype: torch.dtype = torch.float64,
        threads: int = 1,
        max_restarts: int = 3,
        timeout: float | None = None,
        batching: tuple[list[int], int] | None = None,
    ):
        if workers < 1:
            raise ValueError("a pool has at least one worker")
        cpu = [
            f._replace(**{k: _cpu(getattr(f, k)) for k in core.Frame._fields[:6]}) for f in frames
        ]
        batching = None if batching is None else (list(batching[0]), int(batching[1]))
        self._blob = pickle.dumps((cpu, e0.detach().cpu(), tuple(weights), batching))
        self._spec, self._devices, self._threads = spec, list(devices), threads
        self._dtype = str(dtype).removeprefix("torch.")
        self.max_restarts, self.restarts, self.timeout = max_restarts, 0, timeout
        self._context = get_context("spawn")
        self._procs: list = [None] * workers
        self._conns: list = [None] * workers
        for k in range(workers):
            self._start(k)
        for k in range(workers):
            self._ready(k)

    @property
    def workers(self) -> int:
        return len(self._procs)

    def _start(self, k: int) -> None:
        if self._procs[k] is not None:
            self._procs[k].kill()
            self._procs[k].join()
            self._conns[k].close()
        parent, child = self._context.Pipe()
        device = self._devices[k % len(self._devices)]
        args = (child, self._spec, self._blob, device, self._dtype, self._threads)
        proc = self._context.Process(target=_worker, args=args, daemon=True)
        proc.start()
        child.close()
        self._procs[k], self._conns[k] = proc, parent

    def _ready(self, k: int) -> None:
        """Wait for the "ready" of worker k (no time limit); RuntimeError if it dies first."""
        if self._receive(k, None) is None:
            raise RuntimeError(f"worker {k} died while starting")

    def _send(self, k: int, message: bytes) -> bool:
        try:
            self._conns[k].send_bytes(message)
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _receive(self, k: int, timeout: float | None = -1.0):
        """The reply of worker k, or None if it died or did not answer within timeout seconds
        (-1: self.timeout; None: no limit), in which case it is killed."""
        conn, proc = self._conns[k], self._procs[k]
        timeout = self.timeout if timeout == -1.0 else timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                if conn.poll(1.0 if timeout is None else min(1.0, timeout)):
                    return pickle.loads(conn.recv_bytes())
            except (EOFError, ConnectionResetError, OSError):
                return None
            if not proc.is_alive() and not conn.poll(0):
                return None
            if deadline is not None and time.monotonic() > deadline:
                proc.kill()
                proc.join()
                return None

    def _call(self, messages: list[bytes]) -> list:
        """Send message k to worker k, collect the replies in order; restart dead workers and
        resend their message."""
        sent = [self._send(k, m) for k, m in enumerate(messages)]
        replies, tries = [], 0
        for k, m in enumerate(messages):
            reply = self._receive(k) if sent[k] else None
            while reply is None:
                if tries >= self.max_restarts:
                    raise RuntimeError(
                        f"worker {k} died or gave no answer within {self.timeout} s, {tries} times"
                    )
                tries += 1
                self.restarts += 1
                self._start(k)
                self._ready(k)
                reply = self._receive(k) if self._send(k, m) else None
            if reply[0] == "error":
                raise RuntimeError(f"worker {k} failed:\n{reply[1]}")
            replies.append(reply)
        return replies

    def _shares(self, indices: Sequence[int]) -> list[list[int]]:
        return [list(indices[k :: self.workers]) for k in range(self.workers)]

    def gradient(
        self,
        state: dict[str, Tensor],
        indices: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> tuple[float, dict[str, Tensor]]:
        """Sum of the frame terms over indices and its gradient by parameter name (float64, CPU),
        the parameters given by state (a state dict of the model); weights None: those of the
        pool."""
        state = {k: v.detach().cpu() for k, v in state.items()}
        w = None if weights is None else tuple(float(x) for x in weights)
        messages = [pickle.dumps(("gradient", state, s, w)) for s in self._shares(indices)]
        replies = self._call(messages)
        total, grads = replies[0][1], replies[0][2]
        for _, t, g in replies[1:]:
            total = total + t
            grads = {k: v + g[k] for k, v in grads.items()}
        return total, grads

    def errors(self, state: dict[str, Tensor], indices: Sequence[int]) -> list[tuple]:
        """core.frame_errors of the frames of indices, in their order."""
        state = {k: v.detach().cpu() for k, v in state.items()}
        shares = self._shares(indices)
        replies = self._call([pickle.dumps(("errors", state, s)) for s in shares])
        out: list = [None] * len(indices)
        for k, (_, errors) in enumerate(replies):
            out[k :: self.workers] = errors
        return out

    def kill(self, k: int) -> None:
        """End worker k abruptly (for the tests of the restart)."""
        self._send(k, pickle.dumps(("die",)))
        self._procs[k].join()

    def close(self) -> None:
        for k, proc in enumerate(self._procs):
            if proc is not None and proc.is_alive():
                self._send(k, pickle.dumps(("stop",)))
                proc.join(timeout=10)
                if proc.is_alive():
                    proc.kill()
            self._conns[k].close()

    def __enter__(self) -> "Pool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _cpu(x: Tensor | None) -> Tensor | None:
    return None if x is None else x.detach().cpu()
