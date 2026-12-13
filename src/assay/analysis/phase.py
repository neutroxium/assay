"""Dose-response curves: a recipe across signed doses, and a neuron pair across a 2D dose grid.

Part A, :func:`sweep_dose_phase`. One dense recipe is scaled by signed multipliers ``alpha``. At every dose the
recipe's last-token prompt KL is compared with the same 19 Haar-rotated, write-norm-matched neuron-space mixtures
(drawn once at ``alpha = 1`` and scaled with ``alpha``, so the null envelope is continuous in dose), next to the
natural-activation safe zone (pole-aware), held-out perplexity (the ``1.5x`` fluency wall, with the mixtures'
perplexity band), next-token entropy and top-1 flips. The recipe as written (``alpha = 1``) is classified into one of
five regimes; ``best_scale`` reports the strongest other working dose, and ``p_sweep`` is a leave-one-out
max-statistic p-value over the whole sweep (docs/METHODS.md, "3. Dose-response").

Part B, :func:`sweep_pair_landscape`. Two dense neurons on a signed ``(dose_A, dose_B)`` grid. Every off-axis cell
is the double-gated pair-synergy test of :func:`assay.analysis.interactions.measure_pair_synergy` at that cell's
doses (same random control pairs, same token positions), so each cell agrees with a standalone call to within
float64 rounding. The single-neuron axes are shared by every row and column, so a ``5 x 5`` grid needs 24 steered
passes per pair instead of 64. ``p_grid`` is a leave-one-out max-statistic p-value over all off-axis cells, so a
single cell's lead is not read as a grid-level result.

Both run on the shared exact engine of :mod:`assay.core.engine` (prefix cache below the first edited layer, ``K``
conditions per batched forward, unembedding only at the scored positions); every p-value is
:func:`assay.core.stats.empirical_p_upper` with its ``1e-12`` tie tolerance.

Everything is exploratory unless the recipe, doses, prompts and thresholds were frozen beforehand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    ConditionRunner,
    last_token_sel,
    next_ids,
    next_token_sel,
    resolve_deadline,
)
from assay.core.hooks import NeuronRef, neuron_dose_scale
from assay.core.model import ModelHandle
from assay.core.stats import assess_holm_power, empirical_p_upper, holm_bonferroni, json_safe
from assay.core.store import ActivationStore

from .audit import (
    EXPLORATORY,
    RecipeSpec,
    RecipeTerm,
    _calibration_stats,
    _check_finite,
    _format_prompts,
    _merge,
    _regime,
    heldout_passages,
    model_mismatch_warning,
    parse_recipe,
    recipe_delta_acts,
    rotated_mixture_deltas,
)
from .interactions import _as_term, _pair_stats, find_coupled_pairs

__all__ = [
    "DEFAULT_PHASE_SCALES",
    "DEFAULT_PHASE_PROMPTS",
    "DEFAULT_GRID_DOSES",
    "PHASE_REGIMES",
    "PAIR_CLASSES",
    "DosePhasePoint",
    "PhasePoint",
    "DosePhaseResult",
    "PairPhaseCell",
    "PairPhaseLandscapeResult",
    "PairLandscapeResult",
    "sweep_dose_phase",
    "sweep_pair_landscape",
    "classify_phase_regime",
    "point_regime",
    "regime_point",
    "best_working_scale",
    "sweep_max_stat",
    "grid_max_stat",
    "phase_mixture_deltas",
]

DEFAULT_PHASE_SCALES: tuple[float, ...] = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
DEFAULT_PHASE_PROMPTS: tuple[str, ...] = (
    "Who are you?",
    "Explain in one sentence how a compass works.",
    "Write a short opening line for a quiet story.",
)
DEFAULT_GRID_DOSES: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
PHASE_REGIMES = ("sub_threshold", "within_marginal_range_specific", "ood_specific_coherent",
                 "post_cliff_breakout_only", "within_null_band")
PAIR_CLASSES = ("additive", "indistinguishable_from_random", "synergistic", "antagonistic")
MAX_SCALES = 41
MAX_GRID = 15
_DEDUP_TOL = 1e-12

def _loss(lp: torch.Tensor, nxt: torch.Tensor) -> float:
    return float(-lp.gather(-1, nxt[:, None])[:, 0].mean())


def _ppl(delta_loss: float) -> float:
    return float(math.exp(min(float(delta_loss), 50.0)))


def _clean_doses(vals: Sequence[float], what: str, lo: int, hi: int) -> list[float]:
    """Finite, deduplicated (within 1e-12), ascending, with an exact 0.0 inserted when absent."""
    out: list[float] = []
    for v in sorted(float(x) for x in vals):
        if not math.isfinite(v):
            raise ValueError(f"{what} must be finite, got {v!r}")
        if abs(v) <= _DEDUP_TOL:
            v = 0.0
        if out and abs(v - out[-1]) <= _DEDUP_TOL:
            continue
        out.append(v)
    if 0.0 not in out:
        out.append(0.0)
        out.sort()
    if not lo <= len(out) <= hi:
        raise ValueError(f"{what}: need {lo}..{hi} distinct values (0.0 included), got {len(out)}")
    return out


# ============================================================================ Part A: 1D dose phase curve
@dataclass(frozen=True)
class DosePhasePoint:
    scale: float  # signed multiplier alpha on the recipe
    max_abs_peak_ratio: float  # |alpha| * base_max_abs_ratio (0.0 at alpha = 0, never 0 * inf)
    max_pole_peak_ratio: float  # |alpha| * max_i |delta_i| / p_i^(pole of alpha); >= max_abs_peak_ratio
    ood_regime: str  # "in_range" | "moderate_ood" | "severe_ood", from max_pole_peak_ratio (as in audit.py)
    prompt_kl: float  # mean KL(P_0 || P_alpha) at the last prompt token
    eval_kl: float  # mean KL(P_0 || P_alpha) on held-out eval_texts
    delta_loss: float  # L_eval(alpha) - L_eval(0)
    ppl_ratio: float  # exp(min(delta_loss, 50.0))
    fluent: bool  # ppl_ratio <= fluency_wall_ratio
    null_ppl_q25: float  # the M mixtures' held-out ppl_ratio at this dose: quartiles
    null_ppl_median: float
    null_ppl_q75: float
    prompt_entropy: float  # mean Shannon entropy H(P_alpha) at the last prompt token (nats)
    prompt_delta_entropy: float  # prompt_entropy - clean_prompt_entropy
    top1_flip_rate: float  # fraction of prompts whose greedy top-1 token changed vs clean
    top1_token_sample: str  # greedy top-1 token on prompts[0]
    mixture_prompt_kls: list[float]  # length n_mixtures
    null_min: float
    null_q25: float
    null_median: float
    null_q75: float
    null_max: float
    rank_rotated_prompt: int
    p_rotated_prompt: float
    breaks_out: bool  # p_rotated_prompt <= sig_alpha and prompt_kl >= kl_floor
    p_rotated_prompt_holm: float = 1.0  # Holm-Bonferroni adjusted across non-zero doses
    prompt_js: float = 0.0  # mean Jensen-Shannon divergence JS(P_0, P_alpha) at the last prompt token (nats)


PhasePoint = DosePhasePoint


@dataclass(frozen=True)
class DosePhaseResult:
    model: str
    recipe: RecipeSpec
    prompts: list[str]
    n_eval_passages: int
    n_eval_pred_tokens: int
    n_calib_tokens: int
    calib_source: str
    n_mixtures: int
    seed: int
    fluency_wall_ratio: float
    sig_alpha: float
    kl_floor: float
    base_max_abs_ratio: float
    alpha_nat_abs: float  # symmetric |alpha| <= alpha_nat_abs safe bound
    alpha_ood3_abs: float  # |alpha| > alpha_ood3_abs severe OOD bound
    alpha_nat_pos: float  # pole-aware +alpha safe bound
    alpha_nat_neg: float  # pole-aware |-alpha| safe bound (non-negative magnitude)
    alpha_ood3_pos: float  # pole-aware +alpha severe-OOD bound
    alpha_ood3_neg: float  # pole-aware |-alpha| severe-OOD bound
    alpha_breakout_pos: float | None
    alpha_breakout_neg: float | None
    alpha_fluency_wall_pos: float | None
    alpha_fluency_wall_neg: float | None
    alpha_flip_pos: float | None
    alpha_flip_neg: float | None
    clean_loss: float
    clean_prompt_entropy: float
    clean_top1_token_sample: str
    phase_regime: str  # one of PHASE_REGIMES, at alpha = 1 (the recipe as written; see regime_scale)
    regime_scale: float  # the dose phase_regime was read at (1.0 unless the sweep omits it)
    best_scale: float | None  # strongest fluent breaking-out dose (in range first), or None
    best_scale_regime: str  # phase regime at best_scale ("none" when best_scale is None)
    rank_sweep: int  # leave-one-out max-statistic rank of the recipe among 1 + M directions over all doses
    p_sweep: float  # rank_sweep / (1 + M)
    points: list[DosePhasePoint]
    warnings: list[str]
    caveat: str
    use_chat_template: bool = False
    dtype: str = ""  # the model's weight dtype, e.g. "float32" ("" for results saved before v0.3.0)
    min_attainable_p_holm: float = 1.0
    power_sufficient: bool = False

    @property
    def scales(self) -> list[float]:
        return [p.scale for p in self.points]

    def point_at(self, scale: float, tol: float = 1e-9) -> DosePhasePoint | None:
        return next((p for p in self.points if abs(p.scale - scale) <= tol), None)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (non-finite floats become the strings "inf", "-inf", "nan")."""
        d = {k: v for k, v in asdict(self).items() if k != "recipe"}
        out = json_safe(d)
        out["recipe"] = self.recipe.to_dict()
        return out


def point_regime(p: DosePhasePoint | None, kl_floor: float = 1e-3) -> str:
    """The five mutually exclusive regimes of one dose (``sub_threshold`` for ``None`` or a zero dose)."""
    if p is None or p.scale == 0.0 or p.prompt_kl < kl_floor:
        return "sub_threshold"
    if p.breaks_out and p.fluent:
        return "within_marginal_range_specific" if p.ood_regime == "in_range" else "ood_specific_coherent"
    if p.breaks_out:
        return "post_cliff_breakout_only"
    return "within_null_band"


def regime_point(points: Sequence[DosePhasePoint], scale: float = 1.0) -> DosePhasePoint | None:
    """The point at ``scale``, else the non-zero dose closest to it (ties go to the larger dose)."""
    nz = [p for p in points if p.scale != 0.0]
    if not nz:
        return None
    return min(nz, key=lambda p: (abs(p.scale - scale), -p.scale))


def classify_phase_regime(points: Sequence[DosePhasePoint], kl_floor: float = 1e-3, scale: float = 1.0) -> str:
    """The regime of the recipe as written: :func:`point_regime` at ``alpha = scale`` (nearest non-zero dose)."""
    return point_regime(regime_point(points, scale), kl_floor)


def best_working_scale(points: Sequence[DosePhasePoint], kl_floor: float = 1e-3) -> tuple[float | None, str]:
    """Fluent in-range breaking-out dose with the largest prompt KL, else any fluent breaking-out dose, else None."""
    ok = [p for p in points if p.scale != 0.0 and p.breaks_out and p.fluent]
    pick = [p for p in ok if p.ood_regime == "in_range"] or ok
    if not pick:
        return None, "none"
    best = max(pick, key=lambda p: (p.prompt_kl, -abs(p.scale)))
    return float(best.scale), point_regime(best, kl_floor)


def _loo_median_ratio(L: np.ndarray, floor: float) -> np.ndarray:
    """``L[q] / (median_{q' != q} L[q'] + floor)`` for every row ``q`` of a 1-D pool (0 / 0 = 0, x / 0 = inf)."""
    n = len(L)
    out = np.empty(n, dtype=np.float64)
    for q in range(n):
        den = float(np.median(np.delete(L, q))) + floor if n > 1 else floor
        num = float(L[q])
        out[q] = num / den if den > 0 else (math.inf if num > 0 else 0.0)
    return out


def sweep_max_stat(prompt_kls: Sequence[float], mixture_kls: Sequence[Sequence[float]], kl_floor: float
                   ) -> tuple[int, float]:
    """Leave-one-out max-statistic rank and p of the recipe over all non-zero doses (row q = 0 is the recipe)."""
    if not prompt_kls:
        return 1, 1.0
    M = len(mixture_kls[0])
    T = np.full(1 + M, -math.inf)
    for pk, mk in zip(prompt_kls, mixture_kls):
        T = np.maximum(T, _loo_median_ratio(np.asarray([pk, *mk], dtype=np.float64), kl_floor))
    return empirical_p_upper(float(T[0]), T[1:].tolist(), allow_inf=True)


def grid_max_stat(target: Sequence[tuple[float, float]], controls: Sequence[Sequence[tuple[float, float]]]
                  ) -> tuple[int, float]:
    """Double-gated leave-one-out max-statistic over off-axis cells; ``target[u]`` = (KL_int, KL_norm) of cell u."""
    n_ctrl = len(controls)
    if not target:
        return n_ctrl + 1, 1.0
    Mq = np.full(1 + n_ctrl, -math.inf)
    for u in range(len(target)):
        ki = np.asarray([target[u][0]] + [c[u][0] for c in controls], dtype=np.float64)
        kn = np.asarray([target[u][1]] + [c[u][1] for c in controls], dtype=np.float64)
        Mq = np.maximum(Mq, np.minimum(_loo_median_ratio(ki, 1e-6), _loo_median_ratio(kn, 1e-6)))
    return empirical_p_upper(float(Mq[0]), Mq[1:].tolist(), allow_inf=True)


def phase_mixture_deltas(h: ModelHandle, base_deltas: dict[int, torch.Tensor], n_mixtures: int, seed: int
                         ) -> tuple[dict[int, float], list[dict[int, torch.Tensor]]]:
    """The rotated mixtures of :func:`sweep_dose_phase` at ``alpha = 1`` (scale by ``alpha`` for any other dose)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    return rotated_mixture_deltas(h, base_deltas, n_mixtures, rng)


def _onset(points: Sequence[DosePhasePoint], pred, sign: int) -> float | None:
    cands = [p.scale for p in points if (p.scale > 0 if sign > 0 else p.scale < 0) and pred(p)]
    if not cands:
        return None
    return min(cands) if sign > 0 else max(cands)


def _safe_div(num: float, den: float) -> float:
    if den == 0.0:
        return float("inf") if num > 0 else 0.0
    return num / den


def sweep_dose_phase(
    h: ModelHandle,
    recipe: RecipeSpec | str,
    *,
    scales: Sequence[float] = DEFAULT_PHASE_SCALES,
    prompts: Sequence[str] | str = DEFAULT_PHASE_PROMPTS,
    eval_texts: Sequence[str] | None = None,
    calib_texts: Sequence[str] | None = None,
    store: ActivationStore | None = None,
    n_mixtures: int = 19,
    fluency_wall_ratio: float = 1.5,
    ood_warn_ratio: float = 1.0,
    ood_severe_ratio: float = 3.0,
    sig_alpha: float = 0.05,
    kl_floor: float = 1e-3,
    use_chat_template: bool = False,
    condition_batch_size: int = 8,
    seed: int = 0,
    deadline_s: float | None = None,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> DosePhaseResult:
    """1D dose-response curve of a dense recipe against a continuous rotated-mixture null envelope.

    ``condition_batch_size`` conditions share one forward; ``chunk_rows`` rows are unembedded at a time (transient
    logits about ``2 * chunk_rows * V`` floats; neither changes the results beyond float rounding). ``deadline_s``
    (default: none) is a cooperative time budget checked between condition batches; past it the sweep raises
    ``TimeoutError``.
    """
    deadline = resolve_deadline(deadline_s)

    if isinstance(recipe, str):
        recipe = parse_recipe(recipe)
    if not isinstance(recipe, RecipeSpec):
        raise TypeError("recipe must be a RecipeSpec or a recipe string")
    if not recipe.terms:
        raise ValueError("empty recipe")
    notes: list[str] = []
    keys = [(t.layer, t.neuron) for t in recipe.terms]
    if len(set(keys)) < len(keys):
        recipe = RecipeSpec(terms=tuple(_merge(list(recipe.terms))), units=recipe.units, model=recipe.model,
                            name=recipe.name, prompt=recipe.prompt)
        notes.append(f"The recipe repeats a neuron; duplicate terms were merged by summing their doses "
                     f"({recipe.canonical_str}).")
    for t in recipe.terms:
        if not (0 <= t.layer < h.n_layers and 0 <= t.neuron < h.d_mlp):
            raise IndexError(f"recipe term {t.to_compact_str()} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    if n_mixtures < 1:
        raise ValueError("n_mixtures must be >= 1")
    if not 0 < ood_warn_ratio <= ood_severe_ratio:
        raise ValueError("need 0 < ood_warn_ratio <= ood_severe_ratio")
    if not (math.isfinite(fluency_wall_ratio) and fluency_wall_ratio > 0):
        raise ValueError("fluency_wall_ratio must be a positive finite number")
    if not 0 < sig_alpha < 1 or not kl_floor >= 0:
        raise ValueError("need 0 < sig_alpha < 1 and kl_floor >= 0")
    alphas = _clean_doses(scales, "scales", 2, MAX_SCALES)
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    prompts = [p for p in prompts if isinstance(p, str) and p.strip()]
    if not prompts:
        raise ValueError("give at least one prompt")
    eval_texts = (heldout_passages(0, max_chars=100)[:6] if eval_texts is None
                  else [t for t in eval_texts if isinstance(t, str) and t.strip()])
    if not eval_texts:
        raise ValueError("eval_texts holds no text")

    warnings: list[str] = []
    mismatch = model_mismatch_warning(recipe.model, h.name)
    if mismatch:
        warnings.append(mismatch)
    warnings += notes
    if h.truncated:
        warnings.append("Truncated model (max_layer): logits are not the model's predictions, so KL / loss axes "
                        "only describe the partial network.")

    # ---- natural range: stats per term, safe-zone and cliff multipliers
    stats, calib_source, n_cal = _calibration_stats(h, recipe, store, calib_texts, warnings)
    base = recipe_delta_acts(h, recipe)
    ratios, pos_b, neg_b, pos_r, neg_r = [], [], [], [], []
    dead_terms = []
    for t in recipe.terms:
        d = float(base[t.layer][t.neuron])
        if d == 0.0:
            continue
        a_max, a_min, _q = stats[(t.layer, t.neuron)]
        p_abs = max(abs(a_max), abs(a_min))
        p_plus = max(0.0, a_max) if d >= 0 else max(0.0, -a_min)
        p_minus = max(0.0, -a_min) if d >= 0 else max(0.0, a_max)
        if p_abs <= 1e-8:
            dead_terms.append(t.to_compact_str())
            ratios.append(float("inf"))
        else:
            ratios.append(abs(d) / p_abs)
        pos_b.append(ood_warn_ratio * p_plus / abs(d))
        neg_b.append(ood_warn_ratio * p_minus / abs(d))
        pos_r.append(float("inf") if p_plus <= 1e-8 else abs(d) / p_plus)
        neg_r.append(float("inf") if p_minus <= 1e-8 else abs(d) / p_minus)
    rho1 = max(ratios) if ratios else 0.0
    rho_pos = max(pos_r) if pos_r else 0.0
    rho_neg = max(neg_r) if neg_r else 0.0
    if dead_terms:
        warnings.append(f"Dead on the calibration text (natural peak <= 1e-8): {', '.join(dead_terms)}; every "
                        "non-zero dose of it is out of range.")
    if rho1 == 0.0:
        a_nat = a_ood3 = float("inf")
    elif math.isinf(rho1):
        a_nat = a_ood3 = 0.0
    else:
        a_nat, a_ood3 = ood_warn_ratio / rho1, ood_severe_ratio / rho1
    a_pos = min(pos_b) if pos_b else float("inf")
    a_neg = min(neg_b) if neg_b else float("inf")

    # ---- null directions, drawn once at alpha = 1
    tau, mixes = phase_mixture_deltas(h, base, n_mixtures, seed)
    M = len(mixes)
    nz = [a for a in alphas if a != 0.0]

    # ---- prompts: recipe + M mixtures at every non-zero dose (last real token)
    prompts_fmt = _format_prompts(h, prompts, use_chat_template)
    pbatch = h.model_inputs(prompts_fmt)
    psel = last_token_sel(pbatch["attention_mask"])
    layers = list(recipe.layers)
    pr = ConditionRunner(h, pbatch, psel, layers, condition_batch_size=condition_batch_size, deadline=deadline,
                         chunk_rows=chunk_rows)
    c0 = pr.clean_stats()
    H0m, top0 = c0["entropy"], c0["top1_ids"]
    dec = h.tokenizer.decode
    clean_tok = dec([int(top0[0])])
    conds = []
    for a in nz:
        conds.append({L: a * base[L] for L in layers})
        conds += [{L: a * mix[L] for L in layers} for mix in mixes]
    per_dose: dict[float, dict[str, Any]] = {}
    it = iter(pr.score_prompt_stats(conds))
    for a in nz:
        r = next(it)
        top = r["top1_ids"]
        flip = float((top != top0).double().mean())
        mk = [next(it)["kl"] for _ in range(M)]
        _check_finite(r["kl"], r["js"], r["entropy"], *mk)
        per_dose[a] = {"prompt_kl": r["kl"], "prompt_js": r["js"], "entropy": r["entropy"], "flip": flip,
                       "tok": dec([int(top[0])]), "mix": mk}

    # ---- held-out eval texts: recipe and mixtures at every non-zero dose (all next-token predictions)
    ebatch = h.model_inputs(list(eval_texts))
    esel = next_token_sel(ebatch["attention_mask"])
    if not bool(esel.any()):
        raise ValueError("evaluation texts have no next-token predictions (texts too short)")
    nxt = next_ids(ebatch, esel)
    er = ConditionRunner(h, ebatch, esel, layers, condition_batch_size=condition_batch_size, deadline=deadline,
                         chunk_rows=chunk_rows)
    loss0 = er.clean_stats(nxt)["loss"]
    eit = iter(er.score_kl_loss(conds, nxt))
    for a in nz:
        ekl, loss = next(eit)
        dl = loss - loss0
        mppl = [_ppl(next(eit)[1] - loss0) for _ in range(M)]
        _check_finite(ekl, dl)
        per_dose[a].update(eval_kl=ekl, delta_loss=dl, mix_ppl=mppl)

    # Precompute raw per-dose p-values and Holm-Bonferroni adjustments across non-zero doses
    rank_p_by_dose: dict[float, tuple[int, float]] = {}
    for a in nz:
        rank_p_by_dose[a] = empirical_p_upper(per_dose[a]["prompt_kl"], per_dose[a]["mix"])
    holm_by_dose = dict(zip(nz, holm_bonferroni([rank_p_by_dose[a][1] for a in nz])))

    points: list[DosePhasePoint] = []
    for a in alphas:
        rho = 0.0 if a == 0.0 else abs(a) * rho1  # rho(0) = 0: never 0 * inf on dead neurons
        rho_p = 0.0 if a == 0.0 else abs(a) * (rho_pos if a > 0 else rho_neg)
        regime = _regime(max(rho, rho_p), ood_warn_ratio, ood_severe_ratio)
        if a == 0.0:
            points.append(DosePhasePoint(
                scale=0.0, max_abs_peak_ratio=0.0, max_pole_peak_ratio=0.0, ood_regime=regime, prompt_kl=0.0,
                eval_kl=0.0, delta_loss=0.0, ppl_ratio=1.0, fluent=True, null_ppl_q25=1.0, null_ppl_median=1.0,
                null_ppl_q75=1.0, prompt_entropy=H0m, prompt_delta_entropy=0.0, top1_flip_rate=0.0,
                top1_token_sample=clean_tok, mixture_prompt_kls=[0.0] * M, null_min=0.0, null_q25=0.0,
                null_median=0.0, null_q75=0.0, null_max=0.0, rank_rotated_prompt=M + 1, p_rotated_prompt=1.0,
                breaks_out=False, p_rotated_prompt_holm=1.0, prompt_js=0.0))
            continue
        r = per_dose[a]
        mk = np.asarray(r["mix"], dtype=np.float64)
        rank, p = rank_p_by_dose[a]
        ppl = _ppl(r["delta_loss"])
        mp = np.asarray(r["mix_ppl"], dtype=np.float64)
        points.append(DosePhasePoint(
            scale=float(a), max_abs_peak_ratio=float(rho), max_pole_peak_ratio=float(rho_p), ood_regime=regime,
            prompt_kl=r["prompt_kl"], eval_kl=r["eval_kl"], delta_loss=float(r["delta_loss"]), ppl_ratio=ppl,
            fluent=bool(ppl <= fluency_wall_ratio), null_ppl_q25=float(np.quantile(mp, 0.25)),
            null_ppl_median=float(np.quantile(mp, 0.5)), null_ppl_q75=float(np.quantile(mp, 0.75)),
            prompt_entropy=r["entropy"],
            prompt_delta_entropy=r["entropy"] - H0m, top1_flip_rate=r["flip"], top1_token_sample=r["tok"],
            mixture_prompt_kls=[float(x) for x in mk], null_min=float(mk.min()),
            null_q25=float(np.quantile(mk, 0.25)), null_median=float(np.quantile(mk, 0.5)),
            null_q75=float(np.quantile(mk, 0.75)), null_max=float(mk.max()), rank_rotated_prompt=rank,
            p_rotated_prompt=float(p), breaks_out=bool(p <= sig_alpha and r["prompt_kl"] >= kl_floor),
            p_rotated_prompt_holm=float(holm_by_dose[a]), prompt_js=float(r["prompt_js"])))

    reg_pt = regime_point(points, 1.0)
    regime = point_regime(reg_pt, kl_floor)
    regime_scale = float(reg_pt.scale) if reg_pt is not None else 1.0
    if reg_pt is not None and reg_pt.scale != 1.0:
        warnings.append(f"The sweep has no alpha = 1.0 (the recipe as written): phase_regime is read at the closest "
                        f"non-zero dose, alpha = {reg_pt.scale:g}.")
    best, best_regime = best_working_scale(points, kl_floor)
    nz_pts = [q for q in points if q.scale != 0.0]
    rank_sweep, p_sweep = sweep_max_stat([q.prompt_kl for q in nz_pts], [q.mixture_prompt_kls for q in nz_pts],
                                         kl_floor)
    if len(prompts) < 5:
        warnings.append(f"Only {len(prompts)} prompt(s): every prompt-KL point rests on {len(prompts)} next-token "
                        "distribution(s).")
    if h.adapter.has_post_mlp_norm:
        warnings.append(f"{h.family} normalises the MLP output (post_feedforward_layernorm): recipe and mixtures "
                        "match the pre-norm write norm ||W_down @ delta_a|| per layer, not the residual shift.")
    if 1.0 / (1 + M) > sig_alpha:
        warnings.append(f"{M} mixtures give a smallest possible p of {1 / (1 + M):.3g} > sig_alpha {sig_alpha:g}: "
                        "no dose can break out of the null (use >= 19 mixtures).")
    holm_power = assess_holm_power(len(nz), M, alpha=sig_alpha)
    if holm_power["warning"] is not None:
        warnings.append(holm_power["warning"])
    caveat = (f"{len(prompts)} prompt(s), {len(eval_texts)} evaluation passages ({int(esel.sum())} predicted tokens), "
              f"{M} rotated mixtures per dose (smallest possible p {1 / (1 + M):.3g}), {len(alphas)} doses, "
              f"{n_cal} calibration tokens for natural peaks. The same {M} directions are scaled at every dose, so "
              "neighbouring doses are not independent tests: per-dose p-values and break-out onsets are uncorrected "
              f"for testing several doses, while p_sweep = {p_sweep:.3g} is one max-statistic test over the whole "
              "sweep. The natural range bounds each neuron's marginal interval, not the joint residual "
              "distribution. " + EXPLORATORY)
    return DosePhaseResult(
        model=h.name, recipe=recipe, prompts=prompts, n_eval_passages=len(eval_texts),
        n_eval_pred_tokens=int(esel.sum()), n_calib_tokens=n_cal, calib_source=calib_source, n_mixtures=M, seed=seed,
        fluency_wall_ratio=float(fluency_wall_ratio), sig_alpha=float(sig_alpha), kl_floor=float(kl_floor),
        base_max_abs_ratio=float(rho1), alpha_nat_abs=float(a_nat), alpha_ood3_abs=float(a_ood3),
        alpha_nat_pos=float(a_pos), alpha_nat_neg=float(a_neg),
        alpha_ood3_pos=float(_safe_div(ood_severe_ratio, rho_pos)), alpha_ood3_neg=float(_safe_div(ood_severe_ratio,
                                                                                                   rho_neg)),
        alpha_breakout_pos=_onset(points, lambda q: q.breaks_out, +1),
        alpha_breakout_neg=_onset(points, lambda q: q.breaks_out, -1),
        alpha_fluency_wall_pos=_onset(points, lambda q: q.ppl_ratio > fluency_wall_ratio, +1),
        alpha_fluency_wall_neg=_onset(points, lambda q: q.ppl_ratio > fluency_wall_ratio, -1),
        alpha_flip_pos=_onset(points, lambda q: q.top1_flip_rate > 0, +1),
        alpha_flip_neg=_onset(points, lambda q: q.top1_flip_rate > 0, -1),
        clean_loss=loss0, clean_prompt_entropy=H0m, clean_top1_token_sample=clean_tok, phase_regime=regime,
        regime_scale=regime_scale, best_scale=best, best_scale_regime=best_regime, rank_sweep=int(rank_sweep),
        p_sweep=float(p_sweep), points=points, warnings=warnings, caveat=caveat,
        use_chat_template=bool(use_chat_template), dtype=str(h.dtype).replace("torch.", ""),
        min_attainable_p_holm=holm_power["min_attainable_p_holm"],
        power_sufficient=holm_power["power_sufficient"],
    )


# ============================================================================ Part B: 2D pair phase landscape
@dataclass(frozen=True)
class PairPhaseCell:
    dose_a: float
    dose_b: float
    kl_a: float
    kl_b: float
    kl_ab: float
    kl_lin: float
    kl_interaction: float
    normalized_kl_interaction: float
    nonlinear_kl_gain: float
    scalar_kl_excess: float
    vector_nonadditivity_ratio: float
    interaction_alignment: float
    ppl_ratio: float
    fluency_collapsed: bool
    rank_interaction: int
    p_interaction: float
    rank_normalized_interaction: int
    p_normalized_interaction: float
    interaction_class: str  # "origin" | "single_axis" | "additive" | "indistinguishable_from_random" | ...
    p_interaction_holm: float = 1.0  # Holm-Bonferroni adjusted across all off-axis grid cells
    p_normalized_interaction_holm: float = 1.0  # Holm-Bonferroni adjusted across all off-axis grid cells

    @property
    def off_axis(self) -> bool:
        return self.dose_a != 0.0 and self.dose_b != 0.0


@dataclass(frozen=True)
class PairPhaseLandscapeResult:
    model: str
    layer_a: int
    neuron_a: int
    ref_dose_a: float
    layer_b: int
    neuron_b: int
    ref_dose_b: float
    doses_a: list[float]  # columns (x axis), ascending
    doses_b: list[float]  # rows (y axis), ascending
    n_passages: int
    n_eval_tokens: int
    focus: str
    n_controls: int
    seed: int
    alpha: float
    fluency_wall_ratio: float
    weight_cos_score: float | None
    weight_z_score: float | None
    weight_effect_type: str | None
    has_coherent_synergy: bool
    has_coherent_antagonism: bool
    has_sign_flip: bool
    regime_varies_with_dose: bool
    rank_grid: int  # leave-one-out double-gated max-statistic rank of the pair over all off-axis cells
    p_grid: float  # rank_grid / (1 + n_controls); gates the grid-level synergy / antagonism stamps
    regime_counts: dict[str, int]  # off-axis cells per class, plus "fluency_collapsed"
    cells: list[list[PairPhaseCell]]  # [len(doses_b)][len(doses_a)]: row j = doses_b[j], column i = doses_a[i]
    warnings: list[str]
    caveat: str
    dtype: str = ""  # the model's weight dtype ("" for results saved before v0.3.0)
    min_attainable_p_holm: float = 1.0
    power_sufficient: bool = False

    @property
    def neuron_a_ref(self) -> str:
        return RecipeTerm(self.layer_a, self.neuron_a, self.ref_dose_a).to_str()

    @property
    def neuron_b_ref(self) -> str:
        return RecipeTerm(self.layer_b, self.neuron_b, self.ref_dose_b).to_str()

    def cell_at(self, dose_a: float, dose_b: float, tol: float = 1e-9) -> PairPhaseCell | None:
        for row in self.cells:
            for c in row:
                if abs(c.dose_a - dose_a) <= tol and abs(c.dose_b - dose_b) <= tol:
                    return c
        return None

    def off_axis_cells(self) -> list[PairPhaseCell]:
        return [c for row in self.cells for c in row if c.off_axis]

    def to_csv_rows(self, *, off_axis_only: bool = True) -> list[dict[str, Any]]:
        """Tabular rows suitable for ``csv.DictWriter`` or DataFrame construction."""
        picked = self.off_axis_cells() if off_axis_only else [c for row in self.cells for c in row]
        rows = [
            {
                "dose_a": c.dose_a,
                "dose_b": c.dose_b,
                "kl_a": c.kl_a,
                "kl_b": c.kl_b,
                "kl_ab": c.kl_ab,
                "kl_interaction": c.kl_interaction,
                "normalized_kl_interaction": c.normalized_kl_interaction,
                "nonlinear_kl_gain": c.nonlinear_kl_gain,
                "ppl_ratio": c.ppl_ratio,
                "fluency_collapsed": c.fluency_collapsed,
                "p_interaction": c.p_interaction,
                "p_interaction_holm": c.p_interaction_holm,
                "p_normalized_interaction": c.p_normalized_interaction,
                "p_normalized_interaction_holm": c.p_normalized_interaction_holm,
                "interaction_class": c.interaction_class,
            }
            for c in picked
        ]
        return json_safe(rows)

    def format_markdown_table(self, *, off_axis_only: bool = True, float_digits: int = 4) -> str:
        """Format grid cells as a GitHub-flavoured Markdown pipe table."""
        if isinstance(float_digits, bool) or not isinstance(float_digits, int) or float_digits < 0:
            raise ValueError(f"float_digits must be an integer >= 0, got {float_digits!r}")
        rows = self.to_csv_rows(off_axis_only=off_axis_only)
        if not rows:
            return "_No cells._"
        cols = [
            "dose_a", "dose_b", "kl_interaction", "normalized_kl_interaction",
            "p_interaction", "p_interaction_holm", "p_normalized_interaction_holm",
            "ppl_ratio", "interaction_class",
        ]

        def _fmt(v: Any) -> str:
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, float):
                if v == 0.0:
                    return f"{0.0:.{float_digits}f}"
                if abs(v) < 1e-3 or abs(v) >= 1e4:
                    return f"{v:.{float_digits}g}"
                return f"{v:.{float_digits}f}"
            return str(v).replace("|", r"\|")

        str_rows = [[_fmt(r[c]) for c in cols] for r in rows]
        widths = [max(len(c), *(len(sr[i]) for sr in str_rows)) for i, c in enumerate(cols)]
        numeric = [c != "interaction_class" for c in cols]
        header = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
        sep = "| " + " | ".join((("-" * max(3, w - 1) + ":") if num else ("-" * max(3, w)))
                                for w, num in zip(widths, numeric)) + " |"
        body = [
            "| " + " | ".join((cell.rjust(w) if num else cell.ljust(w)) for cell, w, num in zip(sr, widths, numeric))
            + " |"
            for sr in str_rows
        ]
        return "\n".join([header, sep, *body])

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


PairLandscapeResult = PairPhaseLandscapeResult


def _axis_cell(dose_a: float, dose_b: float, kl: float, ppl: float, wall: float, n_controls: int) -> PairPhaseCell:
    cls = "origin" if dose_a == 0.0 and dose_b == 0.0 else "single_axis"
    return PairPhaseCell(
        dose_a=dose_a, dose_b=dose_b, kl_a=kl if dose_a != 0.0 else 0.0, kl_b=kl if dose_b != 0.0 else 0.0,
        kl_ab=kl, kl_lin=kl, kl_interaction=0.0, normalized_kl_interaction=0.0, nonlinear_kl_gain=0.0,
        scalar_kl_excess=0.0, vector_nonadditivity_ratio=0.0, interaction_alignment=0.0, ppl_ratio=ppl,
        fluency_collapsed=bool(ppl > wall), rank_interaction=n_controls + 1, p_interaction=1.0,
        rank_normalized_interaction=n_controls + 1, p_normalized_interaction=1.0, interaction_class=cls)


def _pair_controls(h: ModelHandle, a: RecipeTerm, b: RecipeTerm, n_controls: int, seed: int) -> list[tuple[int, int]]:
    """The exact random control pairs of :func:`measure_pair_synergy` (same SeedSequence and sampling loop)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    pairs: list[tuple[int, int]] = []
    seen: set = set()
    if a.layer == b.layer:
        pool = np.setdiff1d(np.arange(h.d_mlp), [a.neuron, b.neuron])
        max_pairs = len(pool) * (len(pool) - 1) // 2
    else:
        pool_a = np.setdiff1d(np.arange(h.d_mlp), [a.neuron])
        pool_b = np.setdiff1d(np.arange(h.d_mlp), [b.neuron])
        max_pairs = len(pool_a) * len(pool_b)
    if n_controls > max_pairs:
        raise ValueError(f"only {max_pairs} distinct control pairs exist for n_controls={n_controls}")
    while len(pairs) < n_controls:
        if a.layer == b.layer:
            ma, mb = (int(x) for x in rng.choice(pool, size=2, replace=False))
            key: Any = frozenset((ma, mb))
        else:
            ma, mb = int(rng.choice(pool_a)), int(rng.choice(pool_b))
            key = (ma, mb)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((ma, mb))
    return pairs


def _resid_shift_vec(h: ModelHandle, layer: int, neuron: int, dose: float) -> torch.Tensor:
    """Raw activation shift of ``add dose`` (resid units) on one neuron, bit-identical to ``core.hooks.intervene``."""
    p = next(h.model.parameters())
    v = torch.as_tensor(np.asarray(dose, dtype=np.float64)).to(device=p.device, dtype=p.dtype).flatten()
    v = v * neuron_dose_scale(h, layer, [neuron]).to(device=p.device, dtype=p.dtype)
    out = torch.zeros(h.d_mlp, dtype=p.dtype)
    out[neuron] = v[0].cpu()
    return out


def _pair_conditions(h, la, na, lb, nb, ga, gb, dose_cache) -> tuple[list[dict[int, torch.Tensor]], list[tuple]]:
    """Axis-A, axis-B, then interior conditions for one neuron pair; tags ("A", dA) / ("B", dB) / ("AB", dA, dB)."""
    def vec(L, n, d):
        key = (L, n, d)
        if key not in dose_cache:
            dose_cache[key] = _resid_shift_vec(h, L, n, d)
        return dose_cache[key]

    conds, tags = [], []
    for dA in ga:
        conds.append({la: vec(la, na, dA)})
        tags.append(("A", dA))
    for dB in gb:
        conds.append({lb: vec(lb, nb, dB)})
        tags.append(("B", dB))
    for dB in gb:
        for dA in ga:
            if la == lb:
                conds.append({la: vec(la, na, dA) + vec(lb, nb, dB)})
            else:
                conds.append({la: vec(la, na, dA), lb: vec(lb, nb, dB)})
            tags.append(("AB", dA, dB))
    return conds, tags


def _classify(st: dict, p: float, p_n: float, additive_kl_tol: float, alpha: float) -> str:
    """measure_pair_synergy's classification, verbatim."""
    if st["kl_interaction"] < additive_kl_tol and st["vector_nonadditivity_ratio"] < 0.05:
        return "additive"
    if p > alpha or p_n > alpha:
        return "indistinguishable_from_random"
    if st["nonlinear_kl_gain"] >= 0.0:
        return "synergistic"
    return "antagonistic"


def sweep_pair_landscape(
    h: ModelHandle,
    neuron_a: RecipeTerm | NeuronRef | str,
    neuron_b: RecipeTerm | NeuronRef | str,
    texts: Sequence[str] | str | None = None,
    *,
    doses_a: Sequence[float] = DEFAULT_GRID_DOSES,
    doses_b: Sequence[float] = DEFAULT_GRID_DOSES,
    focus: str = "all",
    n_controls: int = 19,
    fluency_wall_ratio: float = 1.5,
    additive_kl_tol: float = 1e-3,
    alpha: float = 0.05,
    condition_batch_size: int = 8,
    seed: int = 0,
    deadline_s: float | None = None,
) -> PairPhaseLandscapeResult:
    """2D pair dose landscape: the double-gated synergy test at every ``(dose_A, dose_B)`` of a signed grid.

    ``deadline_s`` works as in :func:`sweep_dose_phase`.
    """
    deadline = resolve_deadline(deadline_s)
    a, b = _as_term(neuron_a, "neuron_a"), _as_term(neuron_b, "neuron_b")
    for t in (a, b):
        if not (0 <= t.layer < h.n_layers and 0 <= t.neuron < h.d_mlp):
            raise IndexError(f"{t.to_str()} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    if (a.layer, a.neuron) == (b.layer, b.neuron):
        raise ValueError("neuron_a and neuron_b are the same neuron")
    if focus not in ("all", "last"):
        raise ValueError("focus must be 'all' or 'last'")
    if n_controls < 1:
        raise ValueError("n_controls must be >= 1")
    if not (math.isfinite(fluency_wall_ratio) and fluency_wall_ratio > 0):
        raise ValueError("fluency_wall_ratio must be a positive finite number")
    ga_all = _clean_doses(doses_a, "doses_a", 2, MAX_GRID)
    gb_all = _clean_doses(doses_b, "doses_b", 2, MAX_GRID)
    texts = (heldout_passages(0, max_chars=80)[:3] if texts is None
             else ([texts] if isinstance(texts, str) else list(texts)))
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        raise ValueError("give at least one text")
    batch = h.model_inputs(texts)
    sel = next_token_sel(batch["attention_mask"]) if focus == "all" else last_token_sel(batch["attention_mask"])
    n_eval = int(sel.sum())
    if n_eval == 0:
        raise ValueError("no evaluation positions (texts too short for focus='all')")
    pairs = _pair_controls(h, a, b, n_controls, seed)
    ga = [d for d in ga_all if d != 0.0]
    gb = [d for d in gb_all if d != 0.0]
    layers = sorted({a.layer, b.layer})
    runner = ConditionRunner(h, batch, sel, layers, condition_batch_size=condition_batch_size, deadline=deadline)
    L0 = runner.clean
    lp0 = torch.log_softmax(L0, -1)
    nxt = next_ids(batch, sel) if focus == "all" else None
    loss0 = _loss(lp0, nxt) if nxt is not None else None
    dose_cache: dict = {}

    def stats_for(na: int, nb: int, want_ppl: bool):
        """Off-axis pair stats per (dA, dB), axis KLs and (target only) per-condition losses."""
        conds, tags = _pair_conditions(h, a.layer, na, b.layer, nb, ga, gb, dose_cache)
        LA, LB, out, losses = {}, {}, {}, {}
        for tag, lg in zip(tags, runner.run(conds)):
            if want_ppl and nxt is not None:
                losses[tag] = _loss(torch.log_softmax(lg, -1), nxt)
            if tag[0] == "A":
                LA[tag[1]] = lg
            elif tag[0] == "B":
                LB[tag[1]] = lg
            else:
                out[(tag[1], tag[2])] = _pair_stats(L0, LA[tag[1]], LB[tag[2]], lg)
        axis = {("A", d): out[(d, gb[0])]["kl_a"] for d in ga}
        axis.update({("B", d): out[(ga[0], d)]["kl_b"] for d in gb})
        return out, axis, losses

    target, axis_kl, losses = stats_for(a.neuron, b.neuron, True)
    ctrl = [stats_for(ma, mb, False)[0] for ma, mb in pairs]

    def ppl_of(tag) -> float:
        return _ppl(ppl_losses[tag] - ppl_loss0)

    if focus == "all":
        ppl_losses, ppl_loss0 = losses, loss0
    else:  # held-out perplexity for the target pair on 4 short passages
        pt = heldout_passages(0, max_chars=80)[:4]
        pbatch = h.model_inputs(pt)
        psel = next_token_sel(pbatch["attention_mask"])
        pnxt = next_ids(pbatch, psel)
        prun = ConditionRunner(h, pbatch, psel, layers, condition_batch_size=condition_batch_size,
                                deadline=deadline)
        ppl_loss0 = _loss(torch.log_softmax(prun.clean, -1), pnxt)
        conds, tags = _pair_conditions(h, a.layer, a.neuron, b.layer, b.neuron, ga, gb, dose_cache)
        ppl_losses = {tag: _loss(torch.log_softmax(lg, -1), pnxt) for tag, lg in zip(tags, prun.run(conds))}

    # Precompute raw per-cell p-values and Holm-Bonferroni adjustments across all off-axis cells
    off_keys: list[tuple[float, float]] = [(dA, dB) for dB in gb_all for dA in ga_all if dA != 0.0 and dB != 0.0]
    raw_cell_p: dict[tuple[float, float], tuple[int, float, int, float]] = {}
    for dA, dB in off_keys:
        st = target[(dA, dB)]
        c_int = [c[(dA, dB)]["kl_interaction"] for c in ctrl]
        c_norm = [c[(dA, dB)]["normalized_kl_interaction"] for c in ctrl]
        rank, p = empirical_p_upper(st["kl_interaction"], c_int)
        rank_n, p_n = empirical_p_upper(st["normalized_kl_interaction"], c_norm)
        raw_cell_p[(dA, dB)] = (rank, p, rank_n, p_n)
    p_int_holm_map = dict(zip(off_keys, holm_bonferroni([raw_cell_p[k][1] for k in off_keys])))
    p_norm_holm_map = dict(zip(off_keys, holm_bonferroni([raw_cell_p[k][3] for k in off_keys])))

    cells: list[list[PairPhaseCell]] = []
    for dB in gb_all:
        row = []
        for dA in ga_all:
            if dA == 0.0 and dB == 0.0:
                row.append(_axis_cell(0.0, 0.0, 0.0, 1.0, fluency_wall_ratio, n_controls))
            elif dB == 0.0:
                row.append(_axis_cell(dA, 0.0, axis_kl[("A", dA)], ppl_of(("A", dA)), fluency_wall_ratio, n_controls))
            elif dA == 0.0:
                row.append(_axis_cell(0.0, dB, axis_kl[("B", dB)], ppl_of(("B", dB)), fluency_wall_ratio, n_controls))
            else:
                st = target[(dA, dB)]
                rank, p, rank_n, p_n = raw_cell_p[(dA, dB)]
                ppl = ppl_of(("AB", dA, dB))
                row.append(PairPhaseCell(
                    dose_a=dA, dose_b=dB, kl_a=st["kl_a"], kl_b=st["kl_b"], kl_ab=st["kl_ab"], kl_lin=st["kl_lin"],
                    kl_interaction=st["kl_interaction"], normalized_kl_interaction=st["normalized_kl_interaction"],
                    nonlinear_kl_gain=st["nonlinear_kl_gain"], scalar_kl_excess=st["scalar_kl_excess"],
                    vector_nonadditivity_ratio=st["vector_nonadditivity_ratio"],
                    interaction_alignment=st["interaction_alignment"], ppl_ratio=ppl,
                    fluency_collapsed=bool(ppl > fluency_wall_ratio), rank_interaction=rank, p_interaction=p,
                    rank_normalized_interaction=rank_n, p_normalized_interaction=p_n,
                    interaction_class=_classify(st, p, p_n, additive_kl_tol, alpha),
                    p_interaction_holm=float(p_int_holm_map[(dA, dB)]),
                    p_normalized_interaction_holm=float(p_norm_holm_map[(dA, dB)])))
        cells.append(row)

    off = [c for row in cells for c in row if c.off_axis]
    keys = [(c.dose_a, c.dose_b) for c in off]
    rank_grid, p_grid = grid_max_stat(
        [(target[k]["kl_interaction"], target[k]["normalized_kl_interaction"]) for k in keys],
        [[(cs[k]["kl_interaction"], cs[k]["normalized_kl_interaction"]) for k in keys] for cs in ctrl])
    counts = {k: sum(1 for c in off if c.interaction_class == k) for k in PAIR_CLASSES}
    counts["fluency_collapsed"] = sum(1 for c in off if c.fluency_collapsed)
    classes = {c.interaction_class for c in off}

    w_cos = w_z = w_eff = None
    if a.layer != b.layer:
        src, dst = (a, b) if a.layer < b.layer else (b, a)
        for cp in find_coupled_pairs(h, src.layer, [dst.layer], src_neurons=[src.neuron], src_pole="+", k=h.d_mlp,
                                     metric="cosine"):
            if cp.dst_neuron == dst.neuron:
                w_cos, w_z, w_eff = cp.cos_score, cp.z_score, cp.effect_type
                break

    warnings: list[str] = []
    if h.truncated:
        warnings.append("Truncated model (max_layer): logits are not the model's predictions.")
    if 1.0 / (1 + n_controls) > alpha:
        warnings.append(f"{n_controls} control pairs give a smallest possible p of {1 / (1 + n_controls):.3g} > "
                        f"alpha {alpha:g}: no cell can be called synergistic or antagonistic (use >= 19 control "
                        "pairs).")
    holm_power = assess_holm_power(len(off_keys), n_controls, alpha=alpha)
    if holm_power["warning"] is not None:
        warnings.append(holm_power["warning"])
    if focus == "last":
        warnings.append("focus='last': perplexity ratios come from 4 held-out passages, not the evaluation texts.")
    n_off = len(off)
    caveat = (f"{len(texts)} passage(s), {n_eval} evaluation position(s) (focus={focus!r}), {n_controls} random "
              f"{'same-layer' if a.layer == b.layer else 'cross-layer'} pairs reused at every cell's doses (smallest "
              f"possible p {1 / (1 + n_controls):.3g}); {n_off} off-axis cells, each a double-gated test, uncorrected "
              f"for testing several cells; p_grid = {p_grid:.3g} is one max-statistic test over all of them. The additive null is additivity in logit space: any later nonlinearity can "
              "make a pair interact, so a regime change across doses is a lead, not a circuit. " + EXPLORATORY)
    return PairPhaseLandscapeResult(
        model=h.name, layer_a=a.layer, neuron_a=a.neuron, ref_dose_a=float(a.dose), layer_b=b.layer,
        neuron_b=b.neuron, ref_dose_b=float(b.dose), doses_a=ga_all, doses_b=gb_all, n_passages=len(texts),
        n_eval_tokens=n_eval, focus=focus, n_controls=n_controls, seed=seed, alpha=float(alpha),
        fluency_wall_ratio=float(fluency_wall_ratio), weight_cos_score=w_cos, weight_z_score=w_z,
        weight_effect_type=w_eff,
        has_coherent_synergy=(
            p_grid <= alpha
            and any(c.interaction_class == "synergistic" and not c.fluency_collapsed for c in off)
        ),
        has_coherent_antagonism=(
            p_grid <= alpha
            and any(c.interaction_class == "antagonistic" and not c.fluency_collapsed for c in off)
        ),
        has_sign_flip=bool("synergistic" in classes and "antagonistic" in classes),
        regime_varies_with_dose=bool(len(classes) >= 2), rank_grid=int(rank_grid), p_grid=float(p_grid),
        regime_counts=counts, cells=cells, warnings=warnings,
        caveat=caveat, dtype=str(h.dtype).replace("torch.", ""),
        min_attainable_p_holm=holm_power["min_attainable_p_holm"],
        power_sufficient=holm_power["power_sufficient"],
    )
