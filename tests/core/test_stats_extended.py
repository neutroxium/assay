"""Extended unit tests for :mod:`assay.core.stats`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from assay.core.stats import (
    TIE_TOL,
    assess_holm_power,
    auroc,
    benjamini_hochberg,
    bootstrap_ci,
    bootstrap_diff_ci,
    cliffs_delta,
    cohens_d,
    effective_rank,
    empirical_p_lower,
    empirical_p_two_sided,
    empirical_p_upper,
    holm_bonferroni,
    rankdata,
    spearman_rho,
    stable_rank,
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


def test_holm_bonferroni_order_monotonicity_ties_and_validation():
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.04]) == [pytest.approx(0.04)]
    # Classic Holm example in unsorted input order: sorted [0.01, 0.04, 0.03, 0.005] -> [0.005, 0.01, 0.03, 0.04]
    # multipliers 4, 3, 2, 1 -> [0.02, 0.03, 0.06, 0.04] -> cummax -> [0.02, 0.03, 0.06, 0.06]
    got = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert got == pytest.approx([0.03, 0.06, 0.06, 0.02], rel=0, abs=1e-15)
    # Ties get identical adjusted values and clamping caps at 1.0
    assert holm_bonferroni([0.6, 0.01, 0.01, 0.05]) == pytest.approx([0.6, 0.04, 0.04, 0.10], rel=0, abs=1e-15)
    assert holm_bonferroni([0.7, 0.6]) == [1.0, 1.0]
    assert holm_bonferroni([0.0, 1.0]) == [0.0, 1.0]
    for bad in ([float("nan")], [0.1, float("inf")], [float("-inf")]):
        with pytest.raises(FloatingPointError):
            holm_bonferroni(bad)
    for bad in ([-0.01], [0.2, 1.01]):
        with pytest.raises(ValueError):
            holm_bonferroni(bad)


def test_benjamini_hochberg_monotonicity_ties_and_scipy_parity():
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([0.04]) == [pytest.approx(0.04)]
    # Sorted [0.005, 0.01, 0.03, 0.04] with m=4:
    # scaled = [0.02, 0.02, 0.04, 0.04] -> suffix min = [0.02, 0.02, 0.04, 0.04]
    got = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert got == pytest.approx([0.02, 0.04, 0.04, 0.02], rel=0, abs=1e-15)
    # Exact tie handling: [0.01, 0.01, 0.05] -> scaled [0.03, 0.015, 0.05] -> suffix min [0.015, 0.015, 0.05]
    assert benjamini_hochberg([0.05, 0.01, 0.01]) == pytest.approx([0.05, 0.015, 0.015], rel=0, abs=1e-15)
    # Step-up pull-down when a larger rank has smaller m/j * p
    assert benjamini_hochberg([0.04, 0.045, 0.05]) == pytest.approx([0.05, 0.05, 0.05], rel=0, abs=1e-15)
    # BH is always <= Holm
    ps = [0.001, 0.015, 0.02, 0.02, 0.049, 0.12, 0.8]
    bh, hb = benjamini_hochberg(ps), holm_bonferroni(ps)
    assert all(p <= q <= h <= 1.0 for p, q, h in zip(ps, bh, hb))
    # Cross-check against scipy if installed
    scipy_stats = pytest.importorskip("scipy.stats")
    if hasattr(scipy_stats, "false_discovery_control"):
        ref = scipy_stats.false_discovery_control(ps, method="bh")
        assert bh == pytest.approx(ref.tolist(), rel=0, abs=1e-15)
    for bad in ([float("nan")], [float("inf")]):
        with pytest.raises(FloatingPointError):
            benjamini_hochberg(bad)
    for bad in ([-1e-9], [1.0 + 1e-9]):
        with pytest.raises(ValueError):
            benjamini_hochberg(bad)


def test_bootstrap_ci_determinism_coverage_and_edge_cases():
    # Length-1 and constant samples return exact degenerate interval
    assert bootstrap_ci([3.25]) == (3.25, 3.25)
    assert bootstrap_ci([0.3] * 10, stat="mean") == (0.3, 0.3)
    assert bootstrap_ci([0.3] * 10, stat="median") == (0.3, 0.3)
    assert bootstrap_ci([2.0] * 5, stat=lambda v: float(v.sum())) == (10.0, 10.0)

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ci1 = bootstrap_ci(x, n_resamples=1000, seed=7)
    ci2 = bootstrap_ci(x, n_resamples=1000, seed=7)
    ci3 = bootstrap_ci(x, n_resamples=1000, seed=8)
    assert ci1 == ci2
    assert ci1 != ci3
    assert 1.0 <= ci1[0] < float(x.mean()) < ci1[1] <= 8.0
    # 90% CI sits inside 95% CI with the same seed
    lo90, hi90 = bootstrap_ci(x, n_resamples=1000, alpha=0.10, seed=7)
    assert ci1[0] <= lo90 <= hi90 <= ci1[1]
    # Median & custom callable
    med_ci = bootstrap_ci(x, stat="median", n_resamples=1000, seed=0)
    custom_ci = bootstrap_ci(x, stat=lambda v: float(np.median(v)), n_resamples=1000, seed=0)
    assert med_ci == custom_ci

    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(FloatingPointError):
        bootstrap_ci([1.0, float("nan")])
    with pytest.raises(ValueError):
        bootstrap_ci(x, stat="mode")
    with pytest.raises(ValueError):
        bootstrap_ci(x, alpha=0.0)
    with pytest.raises(ValueError):
        bootstrap_ci(x, alpha=1.0)
    with pytest.raises(ValueError):
        bootstrap_ci(x, n_resamples=0)
    with pytest.raises(FloatingPointError, match="overflowed"):
        bootstrap_ci([1e308, 1.7e308, 1.5e308], n_resamples=20, seed=0)


def test_bootstrap_diff_ci_paired_and_unpaired():
    assert bootstrap_diff_ci([5.0, 5.0], [2.0, 2.0, 2.0]) == (3.0, 3.0)
    assert bootstrap_diff_ci([5.0, 6.0], [3.0, 4.0], paired=True) == (2.0, 2.0)

    # Paired eliminates shared noise: much tighter CI than unpaired
    base = np.linspace(0.0, 100.0, 20)
    a = base + np.linspace(0.8, 1.2, 20)
    b = base
    p_lo, p_hi = bootstrap_diff_ci(a, b, paired=True, n_resamples=1000, seed=3)
    u_lo, u_hi = bootstrap_diff_ci(a, b, paired=False, n_resamples=1000, seed=3)
    assert 0.8 <= p_lo <= 1.0 <= p_hi <= 1.2
    assert (p_hi - p_lo) < 0.05 * (u_hi - u_lo)
    # Deterministic and sign-flipping
    p_lo_rev, p_hi_rev = bootstrap_diff_ci(b, a, paired=True, n_resamples=1000, seed=3)
    assert p_lo_rev == pytest.approx(-p_hi, abs=1e-12) and p_hi_rev == pytest.approx(-p_lo, abs=1e-12)

    with pytest.raises(ValueError, match="equal lengths"):
        bootstrap_diff_ci([1.0, 2.0], [1.0], paired=True)
    with pytest.raises(ValueError):
        bootstrap_diff_ci([], [1.0])
    with pytest.raises(FloatingPointError, match="overflowed"):
        bootstrap_diff_ci([1e308, 1.5e308], [-1e308, -1.5e308], paired=True, n_resamples=20)
    with pytest.raises(FloatingPointError, match="overflowed"):
        bootstrap_diff_ci([1e308, 1.7e308], [-1e308, -1.7e308], paired=False, n_resamples=20)


def test_cohens_d_pooled_hedges_and_zero_variance():
    a = np.array([2.0, 4.0, 6.0, 8.0])
    b = np.array([1.0, 3.0, 5.0, 7.0])
    # Both have ddof=1 variance = 20/3, so s_pooled = sqrt(20/3), diff = 1.0
    want = 1.0 / math.sqrt(20.0 / 3.0)
    d = cohens_d(a, b)
    assert d == pytest.approx(want, rel=0, abs=1e-15)
    assert cohens_d(b, a) == pytest.approx(-d, rel=0, abs=1e-15)
    # Scale invariance
    assert cohens_d(3.0 * a + 5.0, 3.0 * b + 5.0) == pytest.approx(d, rel=0, abs=1e-14)
    # Hedges' g shrinks magnitude slightly and equals J(df) * d
    g = cohens_d(a, b, hedges=True)
    assert 0.0 < g < d
    df = 6
    j = math.exp(math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0))
    assert g == pytest.approx(d * j, rel=0, abs=1e-15)
    # Zero variance
    assert cohens_d([2.0, 2.0], [2.0, 2.0]) == 0.0
    assert cohens_d([3.0, 3.0], [2.0, 2.0]) == math.inf
    assert cohens_d([2.0, 2.0], [3.0, 3.0]) == -math.inf
    assert cohens_d([3.0, 3.0], [2.0, 2.0], hedges=True) == math.inf
    # Small-sample validation
    with pytest.raises(ValueError):
        cohens_d([1.0], [2.0])
    with pytest.raises(ValueError):
        cohens_d([1.0], [2.0, 3.0], hedges=True)
    with pytest.raises(FloatingPointError):
        cohens_d([1.0, float("nan")], [2.0, 3.0])


def test_cliffs_delta_exact_ties_and_auroc_identity():
    assert cliffs_delta([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert cliffs_delta([1.0, 2.0], [3.0, 4.0]) == -1.0
    assert cliffs_delta([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert cliffs_delta([5.0], [5.0]) == 0.0
    # Matches 2 * auroc - 1 and brute-force pairwise count across arbitrary ties
    rng = np.random.default_rng(42)
    a = rng.integers(-3, 4, size=17).astype(np.float64)
    b = rng.integers(-3, 4, size=23).astype(np.float64)
    brute = float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (a.size * b.size))
    cd = cliffs_delta(a, b)
    assert cd == pytest.approx(brute, rel=0, abs=1e-15)
    assert cd == pytest.approx(2.0 * auroc(a, b) - 1.0, rel=0, abs=1e-15)
    assert cliffs_delta(b, a) == pytest.approx(-cd, rel=0, abs=1e-15)
    assert -1.0 <= cd <= 1.0
    with pytest.raises(ValueError):
        cliffs_delta([], [1.0])
    with pytest.raises(FloatingPointError):
        cliffs_delta([1.0], [float("inf")])


def test_rankdata_and_spearman_rho_centralized_with_ties():
    from assay.analysis import transplant as T

    assert T.spearman_rho is spearman_rho
    assert rankdata([]).tolist() == []
    assert rankdata([42.0]).tolist() == [1.0]
    assert rankdata([5.0, 2.0, 5.0, 1.0, 2.0]).tolist() == [4.5, 2.5, 4.5, 1.0, 2.5]
    # Exact tie handling matches scipy.stats.spearmanr
    x = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 7.0])
    y = np.array([3.0, 1.0, 4.0, 4.0, 2.0, 9.0, 9.0])
    rho = spearman_rho(x, y)
    assert rho is not None and -1.0 <= rho <= 1.0
    scipy_stats = pytest.importorskip("scipy.stats")
    assert rho == pytest.approx(float(scipy_stats.spearmanr(x, y).statistic), rel=0, abs=1e-14)
    assert rankdata(x).tolist() == pytest.approx(scipy_stats.rankdata(x).tolist(), rel=0, abs=1e-15)
    # Monotone transform invariance and edge cases
    assert spearman_rho(x, np.exp(x)) == pytest.approx(1.0, abs=1e-15)
    assert spearman_rho(x, -np.exp(x)) == pytest.approx(-1.0, abs=1e-15)
    assert spearman_rho([1.0, 2.0], [2.0, 3.0]) is None
    assert spearman_rho([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    with pytest.raises(ValueError, match="equal-length"):
        spearman_rho([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(FloatingPointError):
        rankdata([1.0, float("nan")])
    with pytest.raises(FloatingPointError):
        spearman_rho([1.0, 2.0, float("inf")], [1.0, 2.0, 3.0])


def test_effective_rank_and_stable_rank_identities_and_guards():
    # Zero spectrum -> 0.0
    assert effective_rank([0.0, 0.0, 0.0]) == 0.0
    assert stable_rank([0.0, 0.0, 0.0]) == 0.0
    # Rank-1 and isotropic rank-k spectra
    assert effective_rank([5.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-15)
    assert stable_rank([5.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-15)
    assert effective_rank([3.0, 3.0, 3.0, 3.0]) == pytest.approx(4.0, abs=1e-14)
    assert effective_rank([3.0, 3.0, 3.0, 3.0], power=1.0) == pytest.approx(4.0, abs=1e-14)
    assert stable_rank([3.0, 3.0, 3.0, 3.0]) == pytest.approx(4.0, abs=1e-14)
    # Overflow / underflow safety and scale invariance
    s = np.array([4.0, 2.0, 1.0, 0.5, 0.0])
    assert effective_rank(s) == pytest.approx(effective_rank(s * 1e150), rel=1e-14)
    assert effective_rank(s) == pytest.approx(effective_rank(s * 1e-150), rel=1e-14)
    assert stable_rank(s) == pytest.approx((16 + 4 + 1 + 0.25) / 16.0, rel=0, abs=1e-15)
    assert stable_rank(torch.tensor(s)) == pytest.approx(stable_rank(s), rel=0, abs=1e-15)
    # Fundamental ordering: 1 <= stable_rank <= effective_rank(power=2) <= effective_rank(power=1) <= nnz
    sr = stable_rank(s)
    er2 = effective_rank(s, power=2.0)
    er1 = effective_rank(s, power=1.0)
    assert 1.0 <= sr <= er2 <= er1 <= 4.0
    # Error handling
    for fn in (effective_rank, stable_rank):
        with pytest.raises(ValueError):
            fn([])
        with pytest.raises(ValueError):
            fn([1.0, -1e-6])
        with pytest.raises(FloatingPointError):
            fn([1.0, float("nan")])
        with pytest.raises(FloatingPointError):
            fn([1.0, float("inf")])
    for bad_p in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            effective_rank([1.0, 0.5], power=bad_p)  # type: ignore[arg-type]


def test_public_exports_for_stats_and_engine_divergences():
    import assay
    import assay.core
    from assay.core import engine, stats

    stat_names = (
        "empirical_p_upper",
        "empirical_p_lower",
        "empirical_p_two_sided",
        "holm_bonferroni",
        "assess_holm_power",
        "benjamini_hochberg",
        "bootstrap_ci",
        "bootstrap_diff_ci",
        "cohens_d",
        "cliffs_delta",
        "rankdata",
        "spearman_rho",
        "effective_rank",
        "stable_rank",
    )
    engine_names = (
        "kl_rows",
        "entropy_rows",
        "jensen_shannon_rows",
        "tv_distance_rows",
        "topk_overlap_rows",
        "rank_shift_rows",
        "top1_flip_rows",
    )
    for name in stat_names:
        assert name in assay.__all__ and name in assay.core.__all__
        assert getattr(assay, name) is getattr(assay.core, name) is getattr(stats, name)
    for name in engine_names:
        assert name in assay.__all__ and name in assay.core.__all__
        assert getattr(assay, name) is getattr(assay.core, name) is getattr(engine, name)


def test_assess_holm_power_thresholds_warnings_and_validation():
    # Default 5-test audit family with 19 controls -> min attainable Holm p = 5 / 20 = 0.25 (underpowered)
    p_under = assess_holm_power(5, 19)
    assert p_under["m_tests"] == 5
    assert p_under["min_n_null"] == 19
    assert p_under["alpha"] == 0.05
    assert p_under["min_attainable_p_holm"] == pytest.approx(0.25, abs=1e-12)
    assert p_under["power_sufficient"] is False
    assert p_under["recommended_min_n_null"] == 99
    assert isinstance(p_under["warning"], str) and p_under["warning"].startswith("UNDERPOWERED:")
    assert "99" in p_under["warning"]

    # Boundary: 99 null draws makes 5 / 100 = 0.05 <= alpha -> powered, no warning
    p_ok = assess_holm_power(5, 99)
    assert p_ok["min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert p_ok["power_sufficient"] is True
    assert p_ok["recommended_min_n_null"] == 99
    assert p_ok["warning"] is None

    # 98 null draws -> 5 / 99 > 0.05 -> underpowered
    p_98 = assess_holm_power(5, 98)
    assert p_98["power_sufficient"] is False
    assert p_98["warning"] is not None

    # min_n_null = 0 caps min_attainable_p_holm at 1.0
    p_zero = assess_holm_power(4, 0, alpha=0.05)
    assert p_zero["min_attainable_p_holm"] == 1.0
    assert p_zero["power_sufficient"] is False
    assert p_zero["recommended_min_n_null"] == 79
    assert p_zero["warning"] is not None and p_zero["warning"].startswith("UNDERPOWERED:")

    # Single test with 19 nulls is exactly powered at alpha = 0.05
    p_single = assess_holm_power(1, 19, alpha=0.05)
    assert p_single["min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert p_single["power_sufficient"] is True
    assert p_single["recommended_min_n_null"] == 19
    assert p_single["warning"] is None

    # Custom alpha
    p_custom = assess_holm_power(3, 29, alpha=0.10)
    assert p_custom["min_attainable_p_holm"] == pytest.approx(0.10, abs=1e-12)
    assert p_custom["power_sufficient"] is True
    assert p_custom["recommended_min_n_null"] == 29

    # Unequal per-test null budgets (e.g., 3 tests with 99 controls + 2 tests with 19 mixtures)
    # Exact best raw p = [0.01, 0.01, 0.01, 0.05, 0.05] -> Holm = [0.05, 0.05, 0.05, 0.10, 0.10]
    p_unequal = assess_holm_power(5, 19, alpha=0.05, per_test_n_null=(99, 99, 99, 19, 19))
    assert p_unequal["min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert p_unequal["max_min_attainable_p_holm"] == pytest.approx(0.10, abs=1e-12)
    assert p_unequal["n_reachable"] == 3
    assert p_unequal["per_test_min_attainable_p_holm"] == pytest.approx([0.05, 0.05, 0.05, 0.10, 0.10], abs=1e-12)
    assert p_unequal["power_sufficient"] is False
    assert p_unequal["warning"] is not None
    assert "3/5" in p_unequal["warning"]
    assert "unreachable" not in p_unequal["warning"]

    # Unequal budgets where step-down Holm reaches alpha on all 5 tests: (99, 99, 99, 39, 39)
    p_unequal_all = assess_holm_power(5, 39, alpha=0.05, per_test_n_null=(99, 99, 99, 39, 39))
    assert p_unequal_all["min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert p_unequal_all["max_min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert p_unequal_all["n_reachable"] == 5
    assert p_unequal_all["power_sufficient"] is True
    assert p_unequal_all["warning"] is None

    # Input validation
    for bad_m in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="m_tests"):
            assess_holm_power(bad_m, 19)  # type: ignore[arg-type]
    for bad_n in (-1, True, 1.5):
        with pytest.raises(ValueError, match="min_n_null"):
            assess_holm_power(1, bad_n)  # type: ignore[arg-type]
    for bad_a in (0.0, 1.0, -0.05, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alpha"):
            assess_holm_power(1, 19, alpha=bad_a)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_test_n_null length"):
        assess_holm_power(5, 19, per_test_n_null=(99, 19))
    with pytest.raises(ValueError, match="per_test_n_null"):
        assess_holm_power(2, 19, per_test_n_null=(99, -1))
