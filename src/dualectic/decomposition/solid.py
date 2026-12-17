"""Real solid harmonics calY_l^mu(x) = |x|^l Y_l^mu(x^) of Theorem thm:shift, in the convention of
angular (that of sphericart).

Scheme of sphericart (https://github.com/lab-cosmo/sphericart, Apache-2.0 or MIT; J. Chem. Phys.
159, 064802 (2023)), no code taken. solid_harmonics runs the recurrence once in exact arithmetic
and evaluates one product of monomials x^a y^b z^c with the resulting matrix; the monomials cancel
at high degree, so the offline tables (degree up to 2 l_max + 4) use solid_harmonics_recurrence.
"""

import itertools
import math
import operator
from collections.abc import Callable
from fractions import Fraction
from functools import cache

import mpmath
import numpy as np
import torch
from torch import Tensor

from dualectic.memory import cached, chunk


@cache
def _polynomials(l_max: int) -> list[dict[tuple[int, int, int], Fraction]]:
    """Exact P_l^mu at flat index l^2 + l + mu as {(a, b, c): coefficient}; calY = N_l^|mu| P_l^mu.

    P_m^m + i P_m^-m = (x + iy)^m; for l > |mu| = m, P_l^mu = z P_(l-1)^mu -
    r^2 P_(l-2)^mu / a_(l-1)^2, P_(m-1)^mu = 0, a_k^2 = (4k^2 - 1)/(k^2 - m^2).
    """
    out = {}
    for m in range(l_max + 1):
        seed = [{}, {}]  # (x + iy)^m = sum_b C(m, b) x^(m-b) (iy)^b, real and imaginary parts
        for b in range(m + 1):
            seed[b % 2][m - b, b, 0] = Fraction(math.comb(m, b) * (-1) ** (b // 2))
        for part, mu in ((seed[0], m), (seed[1], -m))[: 1 + (m > 0)]:
            low, high = {}, part
            for l in range(m, l_max + 1):
                if l > m:
                    new = {(a, b, c + 1): v for (a, b, c), v in high.items()}
                    for (a, b, c), v in low.items():
                        for e in ((2, 0, 0), (0, 2, 0), (0, 0, 2)):
                            t = (a + e[0], b + e[1], c + e[2])
                            new[t] = new.get(t, 0) - v * Fraction(
                                (l - 1) ** 2 - m * m, 4 * (l - 1) ** 2 - 1
                            )
                    low, high = high, new
                out[l * l + l + mu] = high
    return [out[i] for i in range((l_max + 1) ** 2)]


def _norm(l: int, m: int) -> mpmath.mpf:
    """N_l^m to 40 digits: N^2 = prod_(k=m+1..l) a_k^2 (q_m^m)^2, with
    (q_m^m)^2 4 pi = 3 prod_(j=2..m) (2j + 1)/(2j) for m > 0 and 1 for m = 0.
    """
    n2 = math.prod(
        (Fraction(2 * j + 1, 2 * j) for j in range(2, m + 1)), start=Fraction(3 if m else 1)
    )
    n2 *= math.prod(Fraction(4 * k * k - 1, k * k - m * m) for k in range(m + 1, l + 1))
    with mpmath.workdps(40):
        return mpmath.sqrt(mpmath.mpf(n2.numerator) / n2.denominator / (4 * mpmath.pi))


def _combinations(
    targets: list[dict[tuple[int, int, int], Fraction]],
    basis: list[dict[tuple[int, int, int], Fraction]],
) -> list[list[Fraction]]:
    """Exact c with targets[t] = sum_i c[t][i] basis[i] (Gauss-Jordan on the normal equations)."""
    keys = sorted(set().union(*basis, *targets))
    a, b = ([[p.get(k, Fraction(0)) for k in keys] for p in ps] for ps in (basis, targets))
    n = len(a)
    rows = [[sum(map(operator.mul, u, v)) for v in a + b] for u in a]
    for i in range(n):
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for r in range(n):
            if r != i and rows[r][i]:
                rows[r] = [v - rows[r][i] * w for v, w in zip(rows[r], rows[i], strict=True)]
    return [[rows[i][n + t] for i in range(n)] for t in range(len(b))]


@cache
def _tables(l_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monomial exponents [3, n] (degree <= l_max), T [n, (l_max + 1)^2] with calY = monomials @ T,
    and G [(l_max + 1)^2, 3 l_max^2] with d calY_j / d x_a = sum_i G[j, a l_max^2 + i] calY_i.

    Correctly rounded from exact coefficients and 40-digit normalisations.
    """
    alpha = [
        (a, b, l - a - b)
        for l in range(l_max + 1)
        for a in range(l, -1, -1)
        for b in range(l - a, -1, -1)
    ]
    place = {t: i for i, t in enumerate(alpha)}
    polys = _polynomials(l_max)
    with mpmath.workdps(40):
        norm = [_norm(l, abs(m)) for l in range(l_max + 1) for m in range(-l, l + 1)]
        table = np.zeros((len(alpha), len(polys)))
        for j, poly in enumerate(polys):
            for t, v in poly.items():
                table[place[t], j] = float(norm[j] * v.numerator / v.denominator)
        grad = np.zeros((len(polys), 3, l_max * l_max))
        for l, a in itertools.product(range(1, l_max + 1), range(3)):
            # d/dx_a x^t = t_a x^(t - e_a)
            shift = [
                (t, tuple(c - (k == a) for k, c in enumerate(t))) for t in alpha if sum(t) == l
            ]
            targets = [
                {s: v * t[a] for t, s in shift if t[a] and (v := polys[j].get(t))}
                for j in range(l * l, (l + 1) ** 2)
            ]
            low = range((l - 1) ** 2, l * l)
            for j, c in zip(
                range(l * l, (l + 1) ** 2),
                _combinations(targets, [polys[i] for i in low]),
                strict=True,
            ):
                for i, v in zip(low, c, strict=True):
                    grad[j, a, i] = float(norm[j] / norm[i] * v.numerator / v.denominator)
    return np.array(alpha).T, table, grad.reshape(len(grad), -1)


@cached(32)
def _constants(l_max: int, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, ...]:
    """Monomial rows in the table of powers [3 (l_max + 1)], T and G of _tables, on device."""
    alpha, table, grad = _tables(l_max)
    rows = (alpha + (l_max + 1) * np.arange(3)[:, None]).reshape(-1)
    return (
        torch.as_tensor(rows, device=device),
        torch.as_tensor(table, dtype=dtype, device=device),
        torch.as_tensor(grad, dtype=dtype, device=device),
    )


def _monomial_harmonics(t: Tensor, rows: Tensor, table: Tensor, l_max: int) -> Tensor:
    """calY [n, (l_max + 1)^2] at t [n, 3] by the monomials and T."""
    t = t.mT  # [3, n]: the point axis last, for the elementwise products
    p = torch.cumprod(t[:, None].expand(3, l_max, t.shape[1]), 1)  # x^1..x^l_max (not pow:
    p = torch.nn.functional.pad(p, (0, 0, 1, 0), value=1.0)  # ten times slower on the CPU)
    x, y, z = p.flatten(0, 1).index_select(0, rows).view(3, len(table), t.shape[1]).unbind(0)
    # in place: the gathered powers are a new tensor, and the products would double it
    return x.mul_(y).mul_(z).mT @ table


def _gradient(grad: Tensor, y: Tensor, g: Tensor, l_max: int) -> Tensor:
    """d/dx [..., 3] from the cotangent grad and harmonics y by G, differentiable."""
    l2 = l_max * l_max
    return ((grad @ g).view(*grad.shape[:-1], 3, l2) @ y[..., :l2, None]).squeeze(-1)


def _chunks(f: Callable[..., Tensor], size: int, *xs: Tensor) -> Tensor:
    """f on the rows of xs in chunks of size, concatenated."""
    if len(xs[0]) <= size:
        return f(*xs)
    return torch.cat([f(*parts) for parts in zip(*(x.split(size) for x in xs), strict=True)])


class _Solid(torch.autograd.Function):
    """solid_harmonics as one autograd node; the backward uses G and the saved output, so every
    derivative order is again this function. Chunks of points of memory.chunk.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(xyz: Tensor, l_max: int) -> Tensor:
        rows, table, _ = _constants(l_max, xyz.dtype, xyz.device)
        size = chunk(len(rows) + table.shape[1] + 6 * (l_max + 1), xyz.device)
        y = _chunks(lambda t: _monomial_harmonics(t, rows, table, l_max), size, xyz.reshape(-1, 3))
        return y.view(*xyz.shape[:-1], table.shape[1])

    @staticmethod
    def setup_context(ctx: torch.autograd.function.FunctionCtx, inputs: tuple, output: Tensor):
        ctx.l_max = inputs[1]
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple:
        (y,) = ctx.saved_tensors
        g, l_max = _constants(ctx.l_max, y.dtype, y.device)[2], ctx.l_max
        if y.numel() <= chunk(g.shape[1] + 3, y.device) * y.shape[-1]:
            return _gradient(grad, y, g, l_max), None  # unflattened: cheap under torch.func.vmap
        flat = (t.reshape(-1, y.shape[-1]) for t in (grad, y))
        d = _chunks(lambda a, b: _gradient(a, b, g, l_max), chunk(g.shape[1] + 3, y.device), *flat)
        return d.view(*y.shape[:-1], 3), None


def solid_harmonics(l_max: int, xyz: Tensor) -> Tensor:
    """calY_l^mu(x) for l <= l_max: [..., 3] -> [..., (l_max + 1)^2] in the dtype of xyz.

    One product of monomials with a constant matrix;
    differentiable to every order (autograd and torch.func).
    """
    return _Solid.apply(xyz, l_max)


def solid_harmonics_recurrence(l_max: int, xyz: Tensor) -> Tensor:
    """solid_harmonics by the recurrence of sphericart in floating point, for the offline tables.

    With (x + iy)^m = c_m + i s_m: calY_l^m = q_l^m c_m, calY_l^-m = q_l^m s_m, q_(m-1)^m = 0,
    q_l^m = a_l^m (z q_(l-1)^m - r^2 q_(l-2)^m / a_(l-1)^m), a_l^m = sqrt((4l^2 - 1)/(l^2 - m^2)).
    """
    x, y, z = xyz.unbind(-1)
    r2 = x * x + y * y + z * z
    c, s = torch.ones_like(x), torch.zeros_like(x)
    q_mm = 1 / math.sqrt(4 * math.pi)
    out = {}
    for m in range(l_max + 1):
        if m > 0:
            c, s = x * c - y * s, x * s + y * c
            # sqrt(3) = sqrt(3/2) sqrt(2): the harmonics with mu != 0 carry a factor sqrt(2)
            q_mm *= math.sqrt(3.0 if m == 1 else (2 * m + 1) / (2 * m))
        q0, q1, a0 = 0.0, q_mm, 1.0
        for l in range(m, l_max + 1):
            if l > m:
                a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                q0, q1, a0 = q1, a * (z * q1 - r2 * q0 / a0), a
            out[l * l + l + m] = q1 * c
            if m > 0:
                out[l * l + l - m] = q1 * s
    return torch.stack([out[i] for i in range((l_max + 1) ** 2)], dim=-1)
