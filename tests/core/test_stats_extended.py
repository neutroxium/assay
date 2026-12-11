"""Extended unit tests for :mod:`assay.core.stats`."""

from __future__ import annotations

import pytest

from assay.core.stats import (
    TIE_TOL,
    empirical_p_lower,
    empirical_p_two_sided,
    empirical_p_upper,
)


def test_empirical_p_lower_conservative_ties_and_negation_symmetry():
    assert empirical_p_lower(1.0, [1.0]) == (2, 1.0)
    assert empirical_p_lower(1.0, [1.0 + 1e-13]) == (2, 1.0)  # rounding above target still counts as a tie
    assert empirical_p_lower(1.0, [1.0 + 1e-11]) == (1, 0.5)
    assert empirical_p_lower(1.0, [1.0 + 1e-13], tie_tol=0.0) == (1, 0.5)
    assert empirical_p_lower(-5.0, [0.0] * 19) == (1, 0.05)
    assert empirical_p_lower(0.0, []) == (1, 1.0)
    assert empirical_p_lower(0.3, [0.1, 0.5, 0.3, 0.2]) == (4, 0.8)

    # Exact duality with empirical_p_upper under negation
    controls = [-2.5, 0.0, 0.3, 0.3 + 5e-13, 1.2, 4.7]
    for target in (-3.0, 0.0, 0.3, 5.0):
        assert empirical_p_lower(target, controls) == empirical_p_upper(-target, [-c for c in controls])

    for target, ctrls in (
        (float("nan"), [1.0]),
        (1.0, [float("nan")]),
        (float("-inf"), [1.0]),
        (1.0, [float("inf")]),
    ):
        with pytest.raises(FloatingPointError):
            empirical_p_lower(target, ctrls)

    assert empirical_p_lower(float("-inf"), [1.0, float("-inf")], allow_inf=True) == (2, 2 / 3)
    for bad in (-1e-12, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            empirical_p_lower(1.0, [0.0], tie_tol=bad)  # type: ignore[arg-type]


def test_empirical_p_two_sided_equal_tailed_and_symmetric():
    assert TIE_TOL == 1e-12
    assert empirical_p_two_sided(0.0, []) == (1, 1.0)
    assert empirical_p_two_sided(1.0, [1.0]) == (2, 1.0)
    assert empirical_p_two_sided(10.0, [0.0] * 19) == (1, 0.1)
    assert empirical_p_two_sided(-10.0, [0.0] * 19) == (1, 0.1)
    assert empirical_p_two_sided(0.0, [0.0] * 19) == (20, 1.0)
    # Near-tie within TIE_TOL is conservatively treated as a tie in both tails
    assert empirical_p_two_sided(1.0, [1.0 - 1e-13, 1.0 + 1e-13, 2.0, 3.0]) == (3, 1.0)
    assert empirical_p_two_sided(1.0, [1.0 + 1e-13, 2.0, 3.0, 4.0, 5.0]) == (2, pytest.approx(4 / 6))
    assert empirical_p_two_sided(1.0, [1.0 + 1e-13, 2.0, 3.0, 4.0, 5.0], tie_tol=0.0) == (1, pytest.approx(2 / 6))

    controls = [-4.0, -1.0, 0.0, 0.5, 0.5, 2.0, 9.0]
    for target in (-10.0, -1.0, 0.5, 3.0, 20.0):
        assert empirical_p_two_sided(target, controls) == empirical_p_two_sided(-target, [-c for c in controls])
        rank, p = empirical_p_two_sided(target, controls)
        assert 1 <= rank <= len(controls) + 1
        assert 0.0 < p <= 1.0

    with pytest.raises(FloatingPointError):
        empirical_p_two_sided(float("nan"), [1.0, 2.0])
    assert empirical_p_two_sided(float("-inf"), [0.0] * 9, allow_inf=True) == (1, 0.2)
