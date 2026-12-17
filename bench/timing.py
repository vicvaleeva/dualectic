"""Timing and the record of the environment, shared by the benchmark scripts."""

import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str) -> str | None:
    """Output of a git command in the clone; None outside a git checkout."""
    run = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def environment(device: torch.device | str = "cpu") -> dict:
    """The commit (with a flag if tracked files differ from it), the versions of PyTorch and CUDA,
    the processor or the GPU, the number of torch threads and the load average of the machine."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    return {
        "commit": _git("rev-parse", "--short", "HEAD"),
        "modified": None if (st := _git("status", "--porcelain", "-uno")) is None else bool(st),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "device": torch.cuda.get_device_name(device) if cuda else platform.processor(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "load": os.getloadavg()[0],
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }


def one_thread(module: str) -> None:
    """Run on one CPU thread: torch.set_num_threads(1), after restarting `python -m module` with
    VECLIB_MAXIMUM_THREADS=1 if unset (Accelerate reads it only when loaded)."""
    if os.environ.get("VECLIB_MAXIMUM_THREADS") != "1":
        env = os.environ | {"VECLIB_MAXIMUM_THREADS": "1"}
        os.execve(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]], env)
    torch.set_num_threads(1)


def timed(
    fn: Callable[[], object],
    repeats: int = 20,
    warmup: int = 2,
    device: torch.device | str = "cpu",
) -> dict:
    """Minimum and median wall time in seconds of fn() over repeats calls after warmup calls;
    on CUDA synchronised around each call, with the peak memory in bytes (None on the CPU)."""
    cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return {
        "min": min(times),
        "median": statistics.median(times),
        "repeats": repeats,
        "peak_memory": torch.cuda.max_memory_allocated(device) if cuda else None,
    }
