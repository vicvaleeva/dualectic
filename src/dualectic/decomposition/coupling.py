"""The damped dipole coupling T_eta, its Fourier transform, the switch and the near and far parts.

Definition def:damped_dipole_coupling, Eqs. eq:dipole_tensor_radial_angular_form and
eq:shifted_coupling, Definition def:near_far. Fourier convention: f-hat(k) = integral of
f(r) exp(-i k.r) dr. eta is a float or a differentiable 0-dim tensor; T_eta(r) = eta^3 T_1(eta r).
"""

import math

import torch
from torch import Tensor

# D(x) = x^5 sum_k _SERIES[k] x^(2k) for x^2 < _Y, where the closed form cancels;
# the closed form beyond.
_Y = 2.0
_SERIES = tuple(
    (-1) ** k * 8 / (3 * math.sqrt(math.pi) * math.factorial(k) * (2 * k + 5)) for k in range(26)
)
_ERFC2 = math.erfc(-2.0) ** 2


def _series(y: Tensor) -> Tensor:
    """D(sqrt(y)) / y^(5/2) by its power series, for y <= _Y."""
    acc = torch.full_like(y, _SERIES[-1])
    for c in _SERIES[-2::-1]:
        acc = acc * y + c
    return acc


def _closed(x: Tensor) -> Tensor:
    """D(x) in closed form, for x^2 >= _Y."""
    return torch.erf(x) - 2 / math.sqrt(math.pi) * x * (1 + 2 / 3 * x * x) * torch.exp(-x * x)


def _g(s: Tensor, eta: float | Tensor) -> Tensor:
    """g(s) = D(eta sqrt(s)) / s^(5/2), analytic in s = r^2.

    Each formula sees only arguments of its own range, so the unselected one has finite derivatives.
    """
    y = eta * eta * s
    small = y < _Y
    large = torch.where(small, 1.0, s)
    r = large.sqrt()
    series = eta**5 * _series(torch.where(small, y, 0.0))
    # dividing by r^5 in one step would make the backward pass form 1 / r^10, which underflows
    return torch.where(small, series, _closed(eta * r) / (large * r) / large)


def _part(f: Tensor, s: Tensor, eta: float | Tensor, part: str) -> Tensor:
    """f, cut f or (1 - cut) f for the full, near or far part at s = r^2 (Definition def:near_far).

    sqrt(s) gets zero derivatives at s = 0; the cut only multiplies functions that vanish to second
    order at r = 0, so first and second derivatives stay exact.
    """
    if part == "full":
        return f
    pos = s > 0
    cut = switch(torch.where(pos, torch.where(pos, s, 1.0).sqrt(), 0.0), eta)
    return {"near": cut, "far": 1 - cut}[part] * f


def _traceless(v: Tensor, s: Tensor, f: Tensor) -> Tensor:
    """f (3 v v^T - s I) for vectors v [..., 3] with s = |v|^2 and scalars f [...]: [..., 3, 3]."""
    eye = torch.eye(3, dtype=v.dtype, device=v.device)
    vv = v[..., :, None] * v[..., None, :]
    return f[..., None, None] * (3 * vv - s[..., None, None] * eye)


def damping(x: Tensor) -> Tensor:
    """D(x) = erf(x) - (2x/sqrt(pi)) (1 + 2x^2/3) exp(-x^2), Eq.
    eq:dipole_tensor_radial_angular_form."""
    small = x * x < _Y
    xs = torch.where(small, x, 0.0)
    y = xs * xs
    return torch.where(small, xs * y * y * _series(y), _closed(x))


def switch(r: Tensor, eta: float | Tensor) -> Tensor:
    """The switch cut(r) of Eq. eq:switch, with r_c = 2/eta and w_c = 1/eta."""
    x = eta * r
    return torch.erfc(x - 2) * torch.erfc(-x - 2) / _ERFC2


def radial(r: Tensor, eta: float | Tensor, part: str = "full") -> Tensor:
    """t(r) = D(eta r) / r^3 (Eq. eq:dipole_tensor_radial_angular_form)
    or its near or far part; t(0) = 0."""
    s = r * r
    return _part(s * _g(s, eta), s, eta, part)


def radial_hat(k: Tensor, eta: float | Tensor) -> Tensor:
    """t-hat(k) = -(4 pi / 3) exp(-k^2 / (4 eta^2)), so that T-hat(k) = t-hat(k) (3 k^ k^T - I)."""
    return -(4 * math.pi / 3) * torch.exp(-k * k / (4 * eta * eta))


def coupling(r: Tensor, eta: float | Tensor, part: str = "full") -> Tensor:
    """T_eta(r) = t(r) (3 r^ r^T - I), [..., 3] -> [..., 3, 3]; T_eta(0) = 0; part as in radial."""
    s = (r * r).sum(-1)
    return _traceless(r, s, _part(_g(s, eta), s, eta, part))


def coupling_hat(k: Tensor, eta: float | Tensor) -> Tensor:
    """T-hat(k) = -4 pi (k^ k^T - I/3) exp(-k^2 / (4 eta^2)), Eq. eq:shifted_coupling; [..., 3, 3].

    At k = 0 (no limit) it returns 0, the mean of the limits over directions.
    """
    s = (k * k).sum(-1)
    safe = torch.where(s > 0, s, 1.0)
    return _traceless(k, s, radial_hat(safe.sqrt(), eta) / safe)
