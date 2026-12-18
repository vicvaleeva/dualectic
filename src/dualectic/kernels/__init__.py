"""Fused kernels: K1, the gather of the fields at the atoms, and K2, the contraction of
Eq. eq:compressed_energy, each with its adjoint and a plain PyTorch twin.

Values of Dualectic.fused: False (plain PyTorch), True (PyTorch kernels), "warp" (Warp kernels,
CPU and CUDA), "auto" (resolve: on CUDA with warp-lang, Warp K2 and Warp K1, PyTorch K1 from
l_max TORCH_K1[dtype], plus AUTO_EXTRAS; PyTorch kernels elsewhere). "<base>+<extra>[+...]"
adds EXTRAS: "ace" (edges_warp.edge_sums), "spread" (spread_warp.meshes), "product"
(product_warp.sites; left out by "auto" if torch lacks torch._C._will_engine_execute_node),
"rings" (K2 by rings_warp.site_sums; an eager CUDA call below rings_warp.SMALL numbers of B
keeps the K2 kernel), "pair" (the spectral sums of the pair term by pair_warp.sums). Single
kernels take a Fused value (False, True, "warp").
"""

import functools
import importlib
from types import ModuleType
from typing import Literal

import torch

Fused = bool | Literal["warp"]
Backend = Fused | str  # the four values, or "warp" or "auto" with EXTRAS: "auto+ace+spread"

TORCH_K1: dict[torch.dtype, int] = {torch.float64: 7}  # "auto" on CUDA: PyTorch K1 from this l_max
# the Warp kernels a value switches on by "+name"
EXTRAS = ("ace", "spread", "product", "rings", "pair")
AUTO_EXTRAS: frozenset[str] = frozenset(EXTRAS)  # what "auto" adds on CUDA


def backend(fused: object, kernel: bool = True) -> Backend:
    """fused if it is a Fused value (kernel=True) or a Backend value (kernel=False); else
    ValueError."""
    values = ("warp",) if kernel else ("warp", "auto")
    if isinstance(fused, bool) or (isinstance(fused, str) and fused in values):
        return fused
    if not kernel and isinstance(fused, str) and "+" in fused:
        base, *names = fused.split("+")
        if base in values and names and all(n in EXTRAS for n in names):
            return fused
    if kernel:
        raise ValueError(f'fused = {fused!r}: the values are False, True and "warp"')
    raise ValueError(
        f'fused = {fused!r}: the values are False, True, "warp" and "auto", the last '
        f'two also with extras {EXTRAS}, as in "auto+ace"'
    )


def extras(fused: Backend, device: torch.device) -> frozenset[str]:
    """Names of EXTRAS that fused runs on device (AUTO_EXTRAS for "auto" on CUDA)."""
    fused = backend(fused, kernel=False)
    if not isinstance(fused, str):
        return frozenset()
    base, *names = fused.split("+")
    if base != "auto":
        return frozenset(names)
    if device.type != "cuda" or not warp_usable():
        return frozenset()
    auto = AUTO_EXTRAS if engine_query() else AUTO_EXTRAS - {"product"}
    return frozenset(names) | auto


def engine_query() -> bool:
    """Whether torch has torch._C._will_engine_execute_node (needed by product_warp)."""
    return hasattr(torch._C, "_will_engine_execute_node")


@functools.cache
def warp_usable() -> bool:
    """Whether both Warp kernel modules import with the installed warp-lang; never raises."""
    try:
        for name in ("gather_warp", "contraction_warp"):
            importlib.import_module(f"dualectic.kernels.{name}")._require()
    except Exception:
        return False
    return True


def resolve(
    fused: Backend, device: torch.device, dtype: torch.dtype, l_max: int
) -> tuple[Fused, Fused]:
    """(k1, k2) for fused on device, dtype, l_max: the value itself for False, True and "warp";
    "auto" as in the module docstring. Extras after "+" do not change them.
    """
    fused = backend(fused, kernel=False)
    if isinstance(fused, str):
        fused = fused.split("+")[0]
    if fused != "auto":
        return fused, fused
    if device.type != "cuda" or not warp_usable():
        return True, True
    torch_k1 = dtype in TORCH_K1 and l_max >= TORCH_K1[dtype]
    return True if torch_k1 else "warp", "warp"


def warp(name: str, device: torch.device) -> ModuleType:
    """Module kernels.<name>; ValueError off CPU and CUDA, ImportError without warp-lang."""
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f'fused="warp" runs on the CPU and on CUDA, not on {device.type}')
    try:
        return importlib.import_module(f"dualectic.kernels.{name}")
    except ModuleNotFoundError as e:
        if e.name != "warp":
            raise
        raise ImportError('fused="warp" needs warp-lang >= 1.14 (pip install warp-lang)') from e
