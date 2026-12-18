"""The reciprocal sums of the pair term (longrange.pair) in NVIDIA Warp, with their first
derivatives from the same launch. Twin: pair._influence with the sums of pair.mesh_pair_energy.

On the rfftn half spectrum of a mesh of shape K, with k_m^2 = sum_c g_c mm_c(m),
mm = (m_1^2, m_2^2, m_3^2, m_1 m_2, m_1 m_3, m_2 m_3), n(m) the number of frequencies m stands
for, R = prod_a R_P(m_a) and R' = prod_a R_2P(m_a) (spectra._euler),

    S_1 = sum_m n psi_2-hat(k_m) |Q-hat(m)|^2 / R^2,
    S_2 = sum_m n psi_2-hat(k_m) (1 - R' / R^2),

psi_2-hat from the quintic Hermite table of pair._table (psi_2-hat(0) at m = 0, zero beyond
the table). One thread per row (m_1, m_2) sums over m_3 in float64 and writes dS_1 / dQ-hat
= 2 n psi_2-hat Q-hat / R^2 of its points; the rows' sums and derivatives in g are added in
PyTorch. First derivatives only.

NVIDIA Warp (https://github.com/NVIDIA/warp, Apache-2.0) used as a library.
"""

import math
import re
from functools import cache

import numpy as np
import torch
import warp as wp
from torch import Tensor

from dualectic.kernels.gather_warp import _launch
from dualectic.longrange import pair
from dualectic.longrange.spectra import _euler, _frequencies
from dualectic.memory import cached

FLOOR = (1, 14)  # oldest supported warp-lang
_OUT = 14  # numbers per row: S_1, S_2, then dS_1 / dg and dS_2 / dg


def _require() -> None:
    """RuntimeError if the installed Warp is older than FLOOR."""
    if tuple(int(x) for x in re.findall(r"\d+", wp.__version__)[:2]) < FLOOR:
        raise RuntimeError(f"kernels.pair_warp needs warp-lang >= 1.14, found {wp.__version__}")


@cache
def _kernel() -> wp.Kernel:
    """Kernel of the module docstring, float64."""
    _require()
    wp.init()
    f64 = wp.float64
    vec6 = wp.types.vector(6, f64)

    def sums(
        q: wp.array4d(dtype=f64),
        g: wp.array(dtype=f64),
        first: wp.array2d(dtype=f64),
        second: wp.array2d(dtype=f64),
        third: wp.array2d(dtype=f64),
        table: wp.array2d(dtype=f64),
        dk: f64,
        want: int,
        q_bar: wp.array4d(dtype=f64),
        out: wp.array3d(dtype=f64),
    ):
        i, j = wp.tid()
        ma, mb = first[i, 0], second[j, 0]
        r = first[i, 1] * second[j, 1]
        alias = first[i, 2] * second[j, 2]
        constant = g[0] * ma * ma + g[1] * mb * mb + g[3] * ma * mb
        linear = g[4] * ma + g[5] * mb
        rows = table.shape[0]
        s1, s2 = f64(0.0), f64(0.0)
        d1, d2 = vec6(), vec6()
        for k in range(q.shape[2]):
            mc = third[k, 0]
            k2 = constant + (linear + g[2] * mc) * mc
            weight = third[k, 3] * r * third[k, 1]  # n / R^2
            self_weight = third[k, 3] - weight * alias * third[k, 2]  # n (1 - R' / R^2)
            psi, slope = f64(0.0), f64(0.0)  # psi_2-hat and its derivative in k^2
            if k2 > f64(0.0):
                norm = wp.sqrt(k2)
                x = norm / dk
                low = wp.floor(x)
                e = int(low)
                if e < rows:
                    t = x - low
                    psi = table[e, 5]
                    for c in range(5):
                        slope = slope * t + psi
                        psi = psi * t + table[e, 4 - c]
                    slope = slope / (f64(2.0) * dk * norm)
            else:
                psi = table[0, 0]
            re, im = q[i, j, k, 0], q[i, j, k, 1]
            f = psi * weight
            s1 += f * (re * re + im * im)
            s2 += psi * self_weight
            if want != 0:
                q_bar[i, j, k, 0] = f64(2.0) * f * re
                q_bar[i, j, k, 1] = f64(2.0) * f * im
                mm = vec6(ma * ma, mb * mb, mc * mc, ma * mb, ma * mc, mb * mc)
                d1 = d1 + (slope * weight * (re * re + im * im)) * mm
                d2 = d2 + (slope * self_weight) * mm
        out[i, j, 0] = s1
        out[i, j, 1] = s2
        if want != 0:
            for c in range(6):
                out[i, j, 2 + c] = d1[c]
                out[i, j, 8 + c] = d2[c]

    sums.__name__ = sums.__qualname__ = "pair_sums"
    return wp.kernel(sums, enable_backward=False, module="unique")


@cached(4)  # the meshes of two cells, as pair._tables
def _axes(shape: tuple[int, int, int], order: int, device: torch.device) -> tuple:
    """Per axis the rows (m, 1 / R_P(m)^2, R_2P(m), n(m)) of the half spectrum, float64; tensors
    and the Warp arrays that share their memory."""
    tensors = []
    for a, k in enumerate(shape):
        m = _frequencies(k, a == 2)
        count = np.ones(len(m))
        if a == 2:
            count[1:] = 2
            if k % 2 == 0:
                count[-1] = 1
        rows = np.stack([m, _euler(order, k, m) ** -2, _euler(2 * order, k, m), count], 1)
        tensors.append(torch.as_tensor(rows, dtype=torch.float64, device=device).contiguous())
    wp.init()
    return tuple(tensors), tuple(wp.from_torch(t, requires_grad=False) for t in tensors)


@cached(4)
def _psi(device: torch.device) -> tuple:
    """pair._table on device, as tensor and Warp array."""
    table = pair._table(device).contiguous()
    wp.init()
    return table, wp.from_torch(table, requires_grad=False)


def _evaluate(q_hat: Tensor, g: Tensor, shape: tuple, order: int, want: bool) -> tuple:
    """(S [2], dS_1 / dQ-hat, dS / dg [2, 6]); the derivatives are None unless want."""
    if tuple(q_hat.shape) != (shape[0], shape[1], shape[2] // 2 + 1, 2):
        raise ValueError(f"kernels.pair_warp: q_hat {tuple(q_hat.shape)} is not of mesh {shape}")
    q_hat, g = q_hat.detach().contiguous(), g.detach().contiguous()
    q_bar = torch.empty_like(q_hat) if want else q_hat
    out = q_hat.new_empty(*q_hat.shape[:2], _OUT)
    arrays = (*_axes(shape, order, q_hat.device)[1], _psi(q_hat.device)[1])
    dim = tuple(q_hat.shape[:2])
    _launch(_kernel(), q_hat.device, dim, q_hat, g, *arrays, pair._DK, int(want), q_bar, out)
    if not want:
        return out[..., :2].sum((0, 1)), None, None
    total = out.sum((0, 1))
    return total[:2], q_bar, total[2:].view(2, 6)


class _Sums(torch.autograd.Function):
    """sums with the derivatives of the same launch; create_graph=True raises."""

    @staticmethod
    def forward(ctx, q_hat: Tensor, g: Tensor, shape: tuple, order: int) -> Tensor:
        s, q_bar, slopes = _evaluate(q_hat, g, shape, order, True)
        ctx.save_for_backward(q_bar, slopes)
        return s

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "kernels.pair_warp has first derivatives only (backward with create_graph=True)"
            )
        q_bar, slopes = ctx.saved_tensors
        need_q, need_g, _, _ = ctx.needs_input_grad
        g_q = grad[0] * q_bar if need_q else None
        return g_q, (grad @ slopes if need_g else None), None, None


def sums(q_hat: Tensor, inverse: Tensor, shape: tuple[int, int, int], order: int) -> Tensor:
    """(S_1, S_2) of the module docstring, [2] float64.

    q_hat [K1, K2, K3 // 2 + 1, 2]: rfftn of the spread weights on the mesh of shape, as real
    pairs, float64; inverse = cell^-1 [3, 3]; order: the spline order P. First derivatives in
    q_hat and inverse.
    """
    m = inverse.mT @ inverse
    g = torch.stack([m[0, 0], m[1, 1], m[2, 2], 2 * m[0, 1], 2 * m[0, 2], 2 * m[1, 2]])
    g = 4 * math.pi**2 * g
    if torch.is_grad_enabled() and (q_hat.requires_grad or g.requires_grad):
        return _Sums.apply(q_hat, g, shape, order)
    return _evaluate(q_hat, g, shape, order, False)[0]
