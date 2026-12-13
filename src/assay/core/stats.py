"""The statistics every assay test shares: empirical p-values, z-scores, confidence intervals, strict JSON.

Every empirical p-value in assay comes from :func:`empirical_p_upper`, with the same conservative tie tolerance
(:data:`TIE_TOL`): a control counts as "at least as extreme" when it lies within ``TIE_TOL`` below the target, so
float64 rounding can never turn a tie into a win for the target.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import PurePath
from typing import Any

import numpy as np
import torch

__all__ = [
    "TIE_TOL",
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
    "loo_zscores",
    "robust_zscore",
    "wilson_ci",
    "auroc",
    "json_safe",
]

TIE_TOL = 1e-12


def _check_tie_tol(tie_tol: float) -> float:
    if isinstance(tie_tol, bool) or not (math.isfinite(tie_tol) and tie_tol >= 0):
        raise ValueError(f"tie_tol must be a finite number >= 0, got {tie_tol!r}")
    return float(tie_tol)


def _finite_floats(values: Any, what: str, allow_inf: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    bad = np.isnan(arr) if allow_inf else ~np.isfinite(arr)
    if bad.any():
        raise FloatingPointError(f"{what} must be finite, got {arr[bad][:3].tolist()} (a NaN would otherwise rank first)")
    return arr


def empirical_p_upper(
    target: float,
    controls: Sequence[float],
    *,
    tie_tol: float = TIE_TOL,
    allow_inf: bool = False,
) -> tuple[int, float]:
    """Conservative upper-tail rank and p-value of ``target`` among ``controls``.

    ``rank = 1 + #{c : c >= target - tie_tol}`` and ``p = rank / (1 + len(controls))``, so the smallest possible p is
    ``1 / (1 + n)`` and ties never favour the target. NaN (and, unless ``allow_inf``, +-inf) raises
    ``FloatingPointError``. ``allow_inf`` is for max-statistics that may legitimately be infinite (``x / 0``).
    """
    tol = _check_tie_tol(tie_tol)
    t = float(_finite_floats([target], "target", allow_inf)[0])
    c = _finite_floats(list(controls), "controls", allow_inf)
    ge = int(np.sum(c >= t - tol)) if c.size else 0
    rank = 1 + ge
    return rank, rank / (1 + c.size)


def empirical_p_lower(
    target: float,
    controls: Sequence[float],
    *,
    tie_tol: float = TIE_TOL,
    allow_inf: bool = False,
) -> tuple[int, float]:
    """Conservative lower-tail rank and p-value of ``target`` among ``controls``.

    ``rank = 1 + #{c : c <= target + tie_tol}`` and ``p = rank / (1 + len(controls))``, so the smallest possible p is
    ``1 / (1 + n)`` and ties never favour the target. Symmetric with :func:`empirical_p_upper` under negation.
    """
    tol = _check_tie_tol(tie_tol)
    t = float(_finite_floats([target], "target", allow_inf)[0])
    c = _finite_floats(list(controls), "controls", allow_inf)
    le = int(np.sum(c <= t + tol)) if c.size else 0
    rank = 1 + le
    return rank, rank / (1 + c.size)


def empirical_p_two_sided(
    target: float,
    controls: Sequence[float],
    *,
    tie_tol: float = TIE_TOL,
    allow_inf: bool = False,
) -> tuple[int, float]:
    """Conservative equal-tailed two-sided rank and p-value of ``target`` among ``controls``.

    Computes both tails with :data:`TIE_TOL`, sets ``rank = min(rank_upper, rank_lower)`` (1 = most extreme in its
    tail) and ``p = min(1.0, 2 * rank / (1 + len(controls)))``. Valid for skewed null distributions and invariant
    under sign negation.
    """
    r_hi, p_hi = empirical_p_upper(target, controls, tie_tol=tie_tol, allow_inf=allow_inf)
    r_lo, p_lo = empirical_p_lower(target, controls, tie_tol=tie_tol, allow_inf=allow_inf)
    return min(r_hi, r_lo), min(1.0, 2.0 * min(p_hi, p_lo))


def _p_values_array(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = _finite_floats(list(p_values) if not isinstance(p_values, np.ndarray) else p_values, "p_values")
    if arr.size and ((arr < 0.0).any() or (arr > 1.0).any()):
        bad = arr[(arr < 0.0) | (arr > 1.0)][:3].tolist()
        raise ValueError(f"p_values must lie in [0, 1], got {bad}")
    return arr


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> list[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values, preserving input order.

    For sorted ``p_(1) <= ... <= p_(m)``, ``q_(k) = min(1, max_{j <= k} (m - j + 1) * p_(j))``. Ties receive the same
    adjusted value regardless of order. Rejects non-finite values and values outside ``[0, 1]``.
    """
    p = _p_values_array(p_values)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    scaled = (m - np.arange(m, dtype=np.float64)) * p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]


def assess_holm_power(
    m_tests: int,
    min_n_null: int,
    alpha: float = 0.05,
    *,
    per_test_n_null: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Assess Holm-Bonferroni significance attainability for an ``m_tests``-test family.

    For equal null budgets (``per_test_n_null=None``), every test has best raw p-value ``1 / (min_n_null + 1)``, so
    the smallest attainable Holm-adjusted p-value is ``min(1.0, m_tests / (min_n_null + 1))`` and significance at
    ``alpha`` requires at least ``ceil(m_tests / alpha) - 1`` null draws. When ``per_test_n_null`` supplies exact
    per-test null budgets (length ``m_tests``), step-down :func:`holm_bonferroni` is evaluated on the exact best-case
    raw p-value vector ``[1 / (n_i + 1)]`` so unequal budgets report exact attainability without false warnings.
    Note: attainability of ``p_Holm <= alpha`` on the discrete null grid is not statistical power ``1 - beta``.
    """
    if isinstance(m_tests, bool) or not isinstance(m_tests, (int, np.integer)) or int(m_tests) < 1:
        raise ValueError(f"m_tests must be an integer >= 1, got {m_tests!r}")
    if isinstance(min_n_null, bool) or not isinstance(min_n_null, (int, np.integer)) or int(min_n_null) < 0:
        raise ValueError(f"min_n_null must be an integer >= 0, got {min_n_null!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    if not (math.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    m_i = int(m_tests)
    if per_test_n_null is not None:
        if len(per_test_n_null) != m_i:
            raise ValueError(
                f"per_test_n_null length ({len(per_test_n_null)}) must equal m_tests ({m_i})"
            )
        ns: list[int] = []
        for idx, n in enumerate(per_test_n_null):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
                raise ValueError(f"per_test_n_null[{idx}] must be an integer >= 0, got {n!r}")
            ns.append(int(n))
        n_i = min(ns)
        best_holm = holm_bonferroni([1.0 / float(n + 1) for n in ns])
    else:
        n_i = int(min_n_null)
        best_holm = [min(1.0, float(m_i) / float(n_i + 1))] * m_i

    min_p_holm = float(min(best_holm))
    max_min_p_holm = float(max(best_holm))
    n_reachable = int(sum(1 for q in best_holm if q <= alpha_f + 1e-12))
    power_sufficient = bool(n_reachable == m_i)
    recommended = max(0, math.ceil(float(m_i) / alpha_f - 1e-12) - 1)
    if float(m_i) / float(recommended + 1) > alpha_f + 1e-12:
        recommended += 1
    if power_sufficient:
        warning = None
    elif n_reachable == 0:
        warning = (
            f"UNDERPOWERED: {m_i}-test Holm-Bonferroni family with min_n_null={n_i} has "
            f"min_attainable_p_holm={min_p_holm:.4g} > alpha={alpha_f:g}; significance at alpha={alpha_f:g} is "
            f"unreachable (use at least {recommended} equal null draws)."
        )
    else:
        warning = (
            f"UNDERPOWERED: only {n_reachable}/{m_i} tests in the {m_i}-test Holm-Bonferroni family can reach "
            f"alpha={alpha_f:g} (min_attainable_p_holm={min_p_holm:.4g}, worst-test floor={max_min_p_holm:.4g} "
            f"with min_n_null={n_i}; raise budgets so all tests reach alpha={alpha_f:g}, "
            f"e.g. >= {recommended} equal null draws)."
        )
    return {
        "m_tests": m_i,
        "min_n_null": n_i,
        "alpha": alpha_f,
        "min_attainable_p_holm": min_p_holm,
        "max_min_attainable_p_holm": max_min_p_holm,
        "n_reachable": n_reachable,
        "per_test_min_attainable_p_holm": best_holm,
        "power_sufficient": power_sufficient,
        "recommended_min_n_null": int(recommended),
        "warning": warning,
    }


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> list[float]:
    """Step-up Benjamini-Hochberg FDR q-values, preserving input order.

    For sorted ``p_(1) <= ... <= p_(m)``, ``q_(k) = min(1, min_{j >= k} (m / j) * p_(j))``. Ties receive the same
    q-value regardless of order. Rejects non-finite values and values outside ``[0, 1]``.
    """
    p = _p_values_array(p_values)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = (m / ranks) * p[order]
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]


def _check_bootstrap_args(
    stat: str | Callable[[np.ndarray], float],
    n_resamples: int,
    alpha: float,
) -> None:
    if isinstance(stat, str):
        if stat not in ("mean", "median"):
            raise ValueError(f"stat must be 'mean', 'median', or a callable, got {stat!r}")
    elif not callable(stat):
        raise TypeError(f"stat must be 'mean', 'median', or a callable, got {type(stat).__name__}")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or int(n_resamples) < 1:
        raise ValueError(f"n_resamples must be an integer >= 1, got {n_resamples!r}")
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")


def _eval_boot_block(block: np.ndarray, stat: str | Callable[[np.ndarray], float]) -> np.ndarray:
    if stat == "mean":
        out = block.mean(axis=1)
        if not bool(np.isfinite(out).all()):
            raise FloatingPointError("bootstrap mean overflowed float64")
        return out
    if stat == "median":
        out = np.median(block, axis=1)
        if not bool(np.isfinite(out).all()):
            raise FloatingPointError("bootstrap median overflowed float64")
        return out
    assert callable(stat)
    vals = np.array([float(stat(row)) for row in block], dtype=np.float64)
    return _finite_floats(vals, "bootstrap statistic")


def _eval_point_stat(x: np.ndarray, stat: str | Callable[[np.ndarray], float]) -> float:
    if stat in ("mean", "median"):
        v = float(x[0]) if float(np.ptp(x)) == 0.0 else float(x.mean() if stat == "mean" else np.median(x))
        if not math.isfinite(v):
            raise FloatingPointError(f"bootstrap {stat} overflowed float64")
        return v
    assert callable(stat)
    return float(_finite_floats([float(stat(x))], "bootstrap statistic")[0])


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    stat: str | Callable[[np.ndarray], float] = "mean",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap ``(1 - alpha)`` confidence interval for ``stat(values)``.

    ``stat`` may be ``"mean"``, ``"median"``, or a callable mapping a 1-D float64 array to a finite float. Constant or
    length-1 samples return ``(v, v)`` exactly with zero rounding drift.
    """
    _check_bootstrap_args(stat, n_resamples, alpha)
    x = _finite_floats(list(values) if not isinstance(values, np.ndarray) else values, "values")
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    if x.size == 1 or float(np.ptp(x)) == 0.0:
        v = _eval_point_stat(x, stat)
        return v, v
    n = x.size
    B = int(n_resamples)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(B, 1_000_000 // max(n, 1)))
    boots = np.empty(B, dtype=np.float64)
    for start in range(0, B, chunk):
        end = min(start + chunk, B)
        idx = rng.integers(0, n, size=(end - start, n))
        boots[start:end] = _eval_boot_block(x[idx], stat)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise FloatingPointError("bootstrap quantile overflowed float64")
    return lo_f, hi_f


def bootstrap_diff_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    paired: bool = False,
    stat: str | Callable[[np.ndarray], float] = "mean",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap ``(1 - alpha)`` CI for the difference between ``a`` and ``b``.

    When ``paired=True`` (equal lengths required), resamples paired differences ``a - b``. When ``paired=False``,
    resamples ``a`` and ``b`` independently and forms ``stat(a*) - stat(b*)``.
    """
    _check_bootstrap_args(stat, n_resamples, alpha)
    xa = _finite_floats(list(a) if not isinstance(a, np.ndarray) else a, "a")
    xb = _finite_floats(list(b) if not isinstance(b, np.ndarray) else b, "b")
    if xa.size == 0 or xb.size == 0:
        raise ValueError("bootstrap_diff_ci needs non-empty samples for both a and b")
    if paired:
        if xa.size != xb.size:
            raise ValueError(f"paired bootstrap_diff_ci needs equal lengths, got {xa.size} and {xb.size}")
        diffs = xa - xb
        if not bool(np.isfinite(diffs).all()):
            raise FloatingPointError("paired differences overflowed float64")
        return bootstrap_ci(diffs, stat=stat, n_resamples=n_resamples, alpha=alpha, seed=seed)
    if (xa.size == 1 or float(np.ptp(xa)) == 0.0) and (xb.size == 1 or float(np.ptp(xb)) == 0.0):
        d = _eval_point_stat(xa, stat) - _eval_point_stat(xb, stat)
        if not math.isfinite(d):
            raise FloatingPointError("bootstrap difference overflowed float64")
        return d, d
    na, nb = xa.size, xb.size
    B = int(n_resamples)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(B, 1_000_000 // max(na + nb, 1)))
    boots = np.empty(B, dtype=np.float64)
    for start in range(0, B, chunk):
        end = min(start + chunk, B)
        ia = rng.integers(0, na, size=(end - start, na))
        ib = rng.integers(0, nb, size=(end - start, nb))
        diff_block = _eval_boot_block(xa[ia], stat) - _eval_boot_block(xb[ib], stat)
        if not bool(np.isfinite(diff_block).all()):
            raise FloatingPointError("bootstrap difference overflowed float64")
        boots[start:end] = diff_block
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise FloatingPointError("bootstrap difference quantile overflowed float64")
    return lo_f, hi_f


def cohens_d(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    hedges: bool = False,
) -> float:
    """Standardised mean difference ``(mean(a) - mean(b)) / s_pooled`` (unbiased pooled SD).

    With ``hedges=True``, applies the exact Hedges small-sample correction ``J(df)`` (requires ``df = n_a + n_b - 2
    >= 2``). When the pooled SD is 0, returns ``0.0`` if the means agree and ``+-inf`` otherwise.
    """
    xa = _finite_floats(list(a) if not isinstance(a, np.ndarray) else a, "a")
    xb = _finite_floats(list(b) if not isinstance(b, np.ndarray) else b, "b")
    na, nb = xa.size, xb.size
    if na < 1 or nb < 1 or na + nb < 3:
        raise ValueError(f"cohens_d needs non-empty a and b with len(a) + len(b) >= 3, got ({na}, {nb})")
    df = na + nb - 2
    if hedges and df < 2:
        raise ValueError(f"hedges correction requires degrees of freedom >= 2 (len(a) + len(b) >= 4), got df={df}")
    ma, mb = float(xa.mean()), float(xb.mean())
    diff = ma - mb
    ss = float(np.sum((xa - ma) ** 2)) + float(np.sum((xb - mb) ** 2))
    sp = math.sqrt(ss / df)
    if sp == 0.0:
        return 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    d = diff / sp
    if hedges:
        j = math.exp(math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0))
        d *= j
    return float(d)


def cliffs_delta(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Non-parametric Cliff's delta in ``[-1, 1]``: ``P(a > b) - P(a < b) = 2 * auroc(a, b) - 1``."""
    xa = _finite_floats(list(a) if not isinstance(a, np.ndarray) else a, "a")
    xb = _finite_floats(list(b) if not isinstance(b, np.ndarray) else b, "b")
    if xa.size == 0 or xb.size == 0:
        raise ValueError("cliffs_delta needs at least one value in both a and b")
    bs = np.sort(xb)
    n_gt = int(np.searchsorted(bs, xa, side="left").sum())
    n_le = int(np.searchsorted(bs, xa, side="right").sum())
    total = int(xa.size * xb.size)
    n_lt = total - n_le
    return float(max(-1.0, min(1.0, (n_gt - n_lt) / total)))


def rankdata(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged (matches ``scipy.stats.rankdata(..., method='average')``)."""
    x = _finite_floats(list(values) if not isinstance(values, np.ndarray) else values, "values")
    if x.size == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], x.size]
    for s, e in zip(starts, ends):
        ranks[order[s:e]] = 0.5 * (s + e - 1) + 1.0
    return ranks


def spearman_rho(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float | None:
    """Spearman rank correlation (average ranks for ties) in numpy; ``None`` when either side is constant or ``n < 3``."""
    ax = _finite_floats(list(x) if not isinstance(x, np.ndarray) else x, "x")
    ay = _finite_floats(list(y) if not isinstance(y, np.ndarray) else y, "y")
    if ax.size != ay.size:
        raise ValueError("spearman_rho needs equal-length inputs")
    if ax.size < 3:
        return None
    rx, ry = rankdata(ax), rankdata(ay)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return None if den == 0.0 else float(max(-1.0, min(1.0, (rx * ry).sum() / den)))


def _singular_values_array(singular_values: Sequence[float] | np.ndarray | torch.Tensor) -> np.ndarray:
    raw = singular_values.detach().cpu().numpy() if torch.is_tensor(singular_values) else singular_values
    s = _finite_floats(list(raw) if not isinstance(raw, np.ndarray) else raw, "singular_values")
    if s.size == 0:
        raise ValueError("singular_values must be non-empty")
    if (s < 0.0).any():
        bad = s[s < 0.0][:3].tolist()
        raise ValueError(f"singular_values must be non-negative, got {bad}")
    return s


def effective_rank(
    singular_values: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    power: float = 2.0,
) -> float:
    """Shannon-entropy effective rank ``exp(-sum(p_i * log p_i))`` with ``p_i = s_i^power / sum(s^power)``.

    Defaults to ``power=2.0`` (spectral energy entropy, matching :mod:`assay.analysis.transplant`); pass ``power=1.0``
    for Roy & Vetterli's singular-value entropy. Returns ``0.0`` for an all-zero spectrum and rejects negative or
    non-finite singular values.
    """
    if isinstance(power, bool) or not (math.isfinite(power) and power > 0.0):
        raise ValueError(f"power must be a positive finite number, got {power!r}")
    s = _singular_values_array(singular_values)
    s_max = float(s.max())
    if s_max == 0.0:
        return 0.0
    w = (s / s_max) ** float(power)
    p = w / float(w.sum())
    nz = p[p > 0.0]
    return float(math.exp(-float(np.sum(nz * np.log(nz)))))


def stable_rank(singular_values: Sequence[float] | np.ndarray | torch.Tensor) -> float:
    """Stable rank ``||s||_2^2 / s_max^2`` (``0.0`` when all singular values are zero)."""
    s = _singular_values_array(singular_values)
    s_max = float(s.max())
    if s_max == 0.0:
        return 0.0
    scaled = s / s_max
    return float(np.sum(scaled * scaled))


def loo_zscores(values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Leave-one-out z-scores over a pooled sample ``[target, ctrl_1, ..., ctrl_n]``.

    ``z_q = (v_q - mean(v_{-q})) / std(v_{-q}, ddof=1)`` for every entry: the target and each control are scored the
    same way against the other ``n`` values, so the scores are exchangeable under the null. A zero leave-one-out spread
    gives ``0`` for an equal value and ``+-inf`` otherwise. Needs at least 3 finite values.
    """
    v = _finite_floats(values, "values")
    n = v.size
    if n < 3:
        raise ValueError(f"loo_zscores needs at least 3 values, got {n}")
    total = math.fsum(v.tolist())
    out = np.empty(n, dtype=np.float64)
    for q in range(n):
        rest = np.delete(v, q)
        mu = (total - v[q]) / (n - 1)
        sd = float(np.sqrt(np.sum((rest - mu) ** 2) / (n - 2)))
        d = float(v[q] - mu)
        if sd > 0.0:
            out[q] = d / sd
        else:
            out[q] = 0.0 if d == 0.0 else math.copysign(math.inf, d)
    return out


def robust_zscore(a: torch.Tensor, live: torch.Tensor | None = None, dim: int = 0) -> torch.Tensor:
    """Median / MAD z-score of ``a`` along ``dim`` over the ``live`` entries (all when None).

    ``med = median(a_live)``, ``mad = median(|a_live - med|)``, ``s = 1.4826022 * mad`` if ``mad > 1e-12`` else
    ``1.2533141 * mean(|a_live - med|) + 1e-12``; returns ``(a - med) / s`` for every entry. Unlike the sample z-score,
    whose maximum over ``N`` values is capped at ``(N - 1) / sqrt(N)`` because the outlier inflates its own standard
    deviation, a single huge outlier gets an unbounded robust z.
    """
    x = a.double()
    if dim != 0:
        x = x.movedim(dim, 0)
    if live is None:
        sub = x
    else:
        lv = live.to(device=x.device, dtype=torch.bool).reshape(-1)
        if not bool(lv.any()):
            lv = torch.ones_like(lv)
        sub = x[lv]
    med = torch.quantile(sub, 0.5, dim=0, keepdim=True) if sub.shape[0] > 1 else sub[:1].clone()
    dev = (sub - med).abs()
    mad = torch.quantile(dev, 0.5, dim=0, keepdim=True) if sub.shape[0] > 1 else torch.zeros_like(med)
    scale = torch.where(mad > 1e-12, 1.4826022 * mad, 1.2533141 * dev.mean(0, keepdim=True) + 1e-12)
    z = (x - med) / scale
    if dim != 0:
        z = z.movedim(0, dim)
    return z.to(a.dtype) if a.is_floating_point() and a.dtype != torch.float64 else z


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a pass rate ``successes / total`` (95% by default); ``(0, 1)`` when ``total == 0``."""
    for v, what in ((successes, "successes"), (total, "total")):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(f"{what} must be an integer, got {v!r}")
    k, n = int(successes), int(total)
    if n < 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= successes <= total, got {k} / {n}")
    if not (math.isfinite(z) and z > 0):
        raise ValueError("z must be a positive finite number")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exact at the edges, where rounding would leave 1 - 1e-16
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def auroc(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray) -> float:
    """``P(score(pos) > score(neg))``, ties counted half."""
    p = _finite_floats(pos, "pos")
    n = _finite_floats(neg, "neg")
    if not p.size or not n.size:
        raise ValueError("auroc needs at least one positive and one negative score")
    gt = (p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()
    return float(gt / (p.size * n.size))


def json_safe(x: Any) -> Any:
    """A structure ``json.dumps(..., allow_nan=False)`` always accepts.

    Objects with a ``to_dict()`` method use it; other dataclasses go through ``asdict``; numpy and torch scalars and
    arrays become Python numbers and lists; non-finite floats become the strings ``"nan"``, ``"inf"`` and ``"-inf"``;
    mapping keys, paths and any other leaf (``torch.dtype``, devices) become strings.
    """
    to_dict = getattr(x, "to_dict", None)
    if callable(to_dict) and not isinstance(x, type):
        return json_safe(to_dict())
    if is_dataclass(x) and not isinstance(x, type):
        return json_safe(asdict(x))
    if isinstance(x, Mapping):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        items = sorted(x, key=repr) if isinstance(x, (set, frozenset)) else x
        return [json_safe(v) for v in items]
    if torch.is_tensor(x):
        return json_safe(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, PurePath):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)  # torch.dtype, devices and other leaves: their readable name
