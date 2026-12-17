"""Patterns, classes and kept patterns of the pivot assignment (Section subsec:pivot_assignment).

A pattern of order n is a tuple of n booleans, entry m for coupling m: True selects the near part
"<", False the far part ">" (Eq. eq:pattern_kernel). Couplings 0 and n-1 meet at the pivot.
"""

from fractions import Fraction
from itertools import product

Pattern = tuple[bool, ...]


def shift(xi: Pattern) -> Pattern:
    """Cyclic shift sh xi = (xi_{n-1}, xi_0, ..., xi_{n-2}) of Lemma lem:cyclic_shift."""
    return xi[-1:] + xi[:-1]


def _class(xi: Pattern) -> tuple[Pattern, ...]:
    """All cyclic shifts of xi, near before far."""
    cls = [xi]
    while (sh := shift(cls[-1])) != xi:
        cls.append(sh)
    return tuple(sorted(cls, reverse=True))


def classes(n: int) -> list[tuple[Pattern, ...]]:
    """Classes of order n in the order of Figure fig:patterns (near before far)."""
    return sorted({_class(xi) for xi in product((True, False), repeat=n)}, reverse=True)


def weights(n: int) -> dict[Pattern, Fraction]:
    """Weights lambda_xi of the kept patterns of order n (Definition def:kept, Eq.
    eq:pattern_weights).

    A pattern is kept if no pattern of its class has more near couplings at the pivot; the kept
    patterns of a class share its size equally. Patterns not kept are absent.
    """
    lam: dict[Pattern, Fraction] = {}
    for cls in classes(n):
        most = max(xi[0] + xi[-1] for xi in cls)
        kept = [xi for xi in cls if xi[0] + xi[-1] == most]
        lam.update(dict.fromkeys(kept, Fraction(len(cls), len(kept))))
    return lam
