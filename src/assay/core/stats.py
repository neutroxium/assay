"""The statistics every assay test shares: empirical p-values, z-scores, confidence intervals, strict JSON.

Every empirical p-value in assay comes from :func:`empirical_p_upper`, with the same conservative tie tolerance
(:data:`TIE_TOL`): a control counts as "at least as extreme" when it lies within ``TIE_TOL`` below the target, so
float64 rounding can never turn a tie into a win for the target.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
    "benjamini_hochberg",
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
