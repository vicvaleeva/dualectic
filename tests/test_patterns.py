"""Tests of dualectic.decomposition.patterns against Section subsec:pivot_assignment and Figure
fig:patterns."""

from fractions import Fraction
from itertools import product

import pytest

from dualectic.decomposition.patterns import Pattern, classes, shift, weights

# Figure fig:patterns: the kept patterns of every class and their weight, in the order of the figure
FIGURE = {
    3: [(["<<<"], 1), (["<><"], 3), (["<>>", ">><"], Fraction(3, 2)), ([">>>"], 1)],
    4: [
        (["<<<<"], 1),
        (["<><<", "<<><"], 2),
        (["<>><"], 4),
        (["<><>", "><><"], 1),
        (["<>>>", ">>><"], 2),
        ([">>>>"], 1),
    ],
}


def _pattern(string: str) -> Pattern:
    return tuple(c == "<" for c in string)


def test_shift():
    assert shift(_pattern("<<>>")) == _pattern("><<>")


@pytest.mark.parametrize(
    ("n", "n_classes", "n_kept"),
    [(3, 4, 5), (4, 6, 9), (5, 8, 15), (6, 14, 27), (7, 20, 49), (8, 36, 91)],
)
def test_counts(n: int, n_classes: int, n_kept: int):
    assert len(classes(n)) == n_classes
    assert len(weights(n)) == n_kept


@pytest.mark.parametrize("n", [3, 4])
def test_figure(n: int):
    lam = weights(n)
    assert lam == {_pattern(s): w for kept, w in FIGURE[n] for s in kept}
    kept_by_class = [{xi for xi in cls if xi in lam} for cls in classes(n)]
    assert kept_by_class == [set(map(_pattern, kept)) for kept, _ in FIGURE[n]]


@pytest.mark.parametrize("n", range(2, 9))
def test_classes_and_weights(n: int):
    lam = weights(n)
    every = [xi for cls in classes(n) for xi in cls]
    assert sorted(every) == sorted(product((False, True), repeat=n))
    # the documented order, near before far, is the reverse of the order of the booleans
    assert classes(n) == sorted(classes(n), reverse=True)
    for cls in classes(n):
        assert list(cls) == sorted(cls, reverse=True)
        assert {shift(xi) for xi in cls} == set(cls) == {cls[0][m:] + cls[0][:m] for m in range(n)}
        assert sum(lam.get(xi, 0) for xi in cls) == len(cls)  # condition of Eq. eq:pattern_weights
    assert all(isinstance(w, Fraction) for w in lam.values())
    # a kept pattern with near couplings has one at the pivot (proof of prop:near_at_pivot)
    assert all(xi[0] or xi[-1] for xi in lam if any(xi))
