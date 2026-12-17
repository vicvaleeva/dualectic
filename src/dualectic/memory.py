"""Bounded caches of constant tensors, and the number of atoms per chunk.

Constant tensors are cached by every host argument they depend on, built outside inference
mode (autograd may save them) and never modified in place. Inside kept() every value served is
also held in a list, so that a CUDA graph recorded there keeps its tables after an eviction.
"""

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_KEPT: ContextVar[list | None] = ContextVar("kept", default=None)

# Per-atom intermediates (float64 numbers) one chunk may hold, by device type; smaller on the
# CPU so that a chunk stays in cache.
BUDGET = {"cpu": 2**24, "cuda": 2**29}


def cached(maxsize: int) -> Callable[[Callable[..., object]], Callable[..., object]]:
    """functools.lru_cache(maxsize) that runs the wrapped builder outside inference mode."""

    def wrap(fn: Callable[..., object]) -> Callable[..., object]:
        @functools.lru_cache(maxsize)
        def build(*args: object) -> object:
            with torch.inference_mode(False):
                return fn(*args)

        @functools.wraps(fn)
        def serve(*args: object) -> object:
            out, held = build(*args), _KEPT.get()
            if held is not None:
                held.append(out)
            return out

        serve.cache_info, serve.cache_clear = build.cache_info, build.cache_clear
        return serve

    return wrap


@contextmanager
def kept() -> Iterator[list]:
    """A list that holds every cached value served inside the block (also after it)."""
    held: list = []
    token = _KEPT.set(held)
    try:
        yield held
    finally:
        _KEPT.reset(token)


def chunk(per_atom: int, device: torch.device) -> int:
    """Atoms per chunk when each atom takes per_atom numbers, read from BUDGET at every call."""
    return max(1, BUDGET.get(device.type, BUDGET["cuda"]) // per_atom)
