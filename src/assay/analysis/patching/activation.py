"""Null-calibrated counterfactual activation patching over heads, MLPs, and residual layers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch

from assay.core.engine import kl_rows
from assay.core.model import ModelHandle
from assay.core.stats import bootstrap_ci, empirical_p_upper, holm_bonferroni, json_safe

from ..audit import EXPLORATORY, check_finite
from .cache import (
    _build_chunks,
    _CachedRun,
    _call_sample_random_vocab_tuples,
    _capture_cached_run,
    _dedup_observation_pairs,
    _eval_patched_units_with_cols,
    _resolve_patch_layers,
    _subset_resolved,
    _validate_pair_prompts,
)
from .dla import _needs_unpadded_single_batches
from .presets import ResolvedTokenPairs


@dataclass(frozen=True)
class PatchingComponent:
    """Causal effect of patching one attention head, MLP block, or residual stream layer."""

    layer: int
    head: int | None
    ref: str
    patched_logit_diff: float
    delta_logit_diff: float
    logit_diff_recovery: float | None
    kl_to_clean: float
    kl_recovery: float | None
    effect_score: float
    ci_95: tuple[float, float] | None = None
    rank: int | None = None
    p_raw: float | None = None
    p_holm: float | None = None
    p_localization_raw: float | None = None
    p_task_raw: float | None = None
    train_effect: float | None = None
    eval_effect: float | None = None
    significant: bool = False


@dataclass(frozen=True)
class PatchingResult:
    """Null-calibrated counterfactual activation patching result across heads, MLPs, or residual layers."""

    model: str
    family: str
    dtype: str
    patch_mode: str
    granularity: str
    effective_positions: str
    n_prompts: int
    n_layers: int
    n_heads: int
    layers: list[int]
    prompts: list[str]
    corrupt_prompts: list[str]
    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    clean_logit_diff: float
    corrupt_logit_diff: float
    baseline_gap: float
    baseline_kl: float
    scores: list[list[float]] | list[float]
    components: list[PatchingComponent]
    top_components: list[PatchingComponent]
    max_stat_ref: str
    max_stat_score: float
    max_stat_rank: int | None
    max_stat_p: float | None
    max_stat_p_holm: float | None
    null_scope: str
    n_controls: int
    n_controls_requested: int
    seed: int
    warnings: list[str]
    caveat: str
    preset: str = "custom"
    inference_mode: str = "exploratory_no_split"
    train_indices: list[int] = field(default_factory=list)
    eval_indices: list[int] = field(default_factory=list)
    train_effect: float | None = None
    eval_effect: float | None = None
    significant: bool = False
    exploratory: bool = False
    token_null_deltas: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "patch"
        return d


def _score_unit_on_run(
    h: ModelHandle,
    *,
    clean_run: _CachedRun,
    corrupt_run: _CachedRun,
    mode: str,
    granularity: str,
    unit: tuple[int, int] | int,
    effective_positions: str,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    clean_ld: float,
    corrupt_ld: float,
    baseline_gap: float,
    baseline_kl: float,
    gap_valid: bool,
    kl_valid: bool,
    extra_cols: torch.Tensor | None = None,
) -> tuple[PatchingComponent, np.ndarray, np.ndarray | None]:
    dst_run, src_run = (corrupt_run, clean_run) if mode == "denoise" else (clean_run, corrupt_run)
    per_ld, per_kl, sliced_cols = _eval_patched_units_with_cols(
        h,
        dst_run,
        src_run,
        granularity=granularity,
        units=[unit],
        effective_positions=effective_positions,
        target_ids=target_ids,
        foil_ids=foil_ids,
        lp_clean=clean_run.logprobs_last,
        extra_cols=extra_cols,
    )
    patched_ld = float(per_ld.mean())
    kl_to_clean = float(per_kl.mean())
    if mode == "denoise":
        per_delta = per_ld - corrupt_run.per_prompt_ld
        delta_ld = patched_ld - corrupt_ld
        ld_rec = (delta_ld / baseline_gap) if gap_valid else None
        kl_rec = ((baseline_kl - kl_to_clean) / baseline_kl) if kl_valid else None
    else:
        per_delta = clean_run.per_prompt_ld - per_ld
        delta_ld = clean_ld - patched_ld
        ld_rec = (delta_ld / baseline_gap) if gap_valid else None
        kl_rec = (kl_to_clean / baseline_kl) if kl_valid else None

    eff_score = float(ld_rec) if ld_rec is not None else float(delta_ld)
    per_eff = (per_delta / baseline_gap) if gap_valid else per_delta
    check_finite(patched_ld, delta_ld, kl_to_clean, eff_score)

    if granularity == "head":
        assert isinstance(unit, tuple)
        L, hd = unit
        comp = PatchingComponent(
            layer=L,
            head=hd,
            ref=f"L{L} H{hd}",
            patched_logit_diff=patched_ld,
            delta_logit_diff=delta_ld,
            logit_diff_recovery=ld_rec,
            kl_to_clean=kl_to_clean,
            kl_recovery=kl_rec,
            effect_score=eff_score,
        )
    else:
        L = int(unit)  # type: ignore[arg-type]
        comp = PatchingComponent(
            layer=L,
            head=None,
            ref=f"L{L} {'MLP' if granularity == 'mlp' else 'resid'}",
            patched_logit_diff=patched_ld,
            delta_logit_diff=delta_ld,
            logit_diff_recovery=ld_rec,
            kl_to_clean=kl_to_clean,
            kl_recovery=kl_rec,
            effect_score=eff_score,
        )
    return comp, per_eff, sliced_cols


def _validate_activation_patching_args(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    mode: str,
    granularity: str,
    layers: Sequence[int] | int | None,
    positions: str,
    top_k: int,
    n_controls: int,
    seed: int,
    split_inference: bool,
    alpha: float,
    allow_overlap: bool,
) -> tuple[list[str], list[str], ResolvedTokenPairs, str, list[str], list[int], bool]:
    if mode not in ("denoise", "noise"):
        raise ValueError(f"mode must be 'denoise' or 'noise', got {mode!r}")
    if granularity not in ("head", "mlp", "resid"):
        raise ValueError(f"granularity must be 'head', 'mlp', or 'resid', got {granularity!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 0:
        raise ValueError(f"n_controls must be an integer >= 0, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if not isinstance(split_inference, bool):
        raise TypeError(f"split_inference must be a bool, got {type(split_inference).__name__}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    clean, corrupt, resolved, eff_pos, warnings = _validate_pair_prompts(
        h, clean_prompts, corrupt_prompts, target_tokens, foil_tokens, positions=positions
    )
    n_raw = len(clean)
    uniq_idx, n_dups = _dedup_observation_pairs(clean, corrupt, resolved)
    overlap_exploratory = False
    if split_inference and n_raw >= 4:
        if len(uniq_idx) < 4:
            if not allow_overlap:
                raise ValueError(
                    f"activation_patching split_inference=True requires at least 4 unique prompt-pair observations "
                    f"(>= 2 per TRAIN/EVAL split), got {len(uniq_idx)} unique out of {n_raw} pair(s); "
                    "remove duplicate pairs or pass allow_overlap=True for exploratory mode"
                )
            overlap_exploratory = True
            warnings.append(
                f"allow_overlap=True with only {len(uniq_idx)} unique prompt-pair observation(s) out of {n_raw}: "
                "marking exploratory=True and omitting empirical p-values."
            )
        elif n_dups > 0:
            if allow_overlap:
                overlap_exploratory = True
                warnings.append(
                    f"allow_overlap=True with {n_dups} duplicate prompt-pair observation(s): "
                    "marking exploratory=True and omitting empirical p-values."
                )
            else:
                clean = [clean[i] for i in uniq_idx]
                corrupt = [corrupt[i] for i in uniq_idx]
                resolved = _subset_resolved(resolved, uniq_idx)
                warnings.append(
                    f"Deduplicated {n_dups} duplicate prompt pair(s) to {len(uniq_idx)} unique observation pair(s) "
                    "before TRAIN/EVAL splitting."
                )

    layer_list = _resolve_patch_layers(h, granularity, layers)
    if granularity == "head" and not layer_list:
        raise ValueError(f"family {h.family!r} has no standard attention layers for head patching")
    return clean, corrupt, resolved, eff_pos, warnings, layer_list, overlap_exploratory


def _select_matched_controls(
    *,
    top_train: list[PatchingComponent],
    unit_list: list[tuple[int, int] | int],
    selected_units: set[tuple[int, int] | int],
    granularity: str,
    n_ctl_req: int,
    top_k: int,
    rng_null: np.random.Generator,
    warnings: list[str],
) -> tuple[list[list[tuple[int, int] | int]], set[str]]:
    chosen_controls_per_top: list[list[tuple[int, int] | int]] = []
    scopes_used: set[str] = set()
    layer_fallback_warned: set[int] = set()
    zero_unselected_warned = False

    for comp in top_train:
        comp_u: tuple[int, int] | int = (comp.layer, int(comp.head)) if granularity == "head" else comp.layer
        if granularity == "head":
            same_pool = [u for u in unit_list if u not in selected_units and isinstance(u, tuple) and u[0] == comp.layer]
            other_pool = [u for u in unit_list if u not in selected_units and isinstance(u, tuple) and u[0] != comp.layer]
            cross_pool = same_pool + other_pool
        else:
            same_pool = []
            other_pool = [u for u in unit_list if u not in selected_units]
            cross_pool = other_pool

        if granularity == "head" and len(same_pool) >= n_ctl_req:
            pick_idx = rng_null.choice(len(same_pool), size=n_ctl_req, replace=False)
            chosen_u = [same_pool[int(i)] for i in pick_idx]
            scopes_used.add("same_layer")
        elif len(cross_pool) >= n_ctl_req:
            if granularity == "head" and comp.layer not in layer_fallback_warned:
                layer_fallback_warned.add(comp.layer)
                warnings.append(
                    f"Layer {comp.layer} has only {len(same_pool)} unselected same-layer head(s) "
                    f"(< n_controls={n_ctl_req}); falling back to cross-layer unselected controls."
                )
            if granularity == "head" and same_pool:
                need_other = n_ctl_req - len(same_pool)
                pick_idx = rng_null.choice(len(other_pool), size=need_other, replace=False)
                chosen_u = list(same_pool) + [other_pool[int(i)] for i in pick_idx]
            else:
                pick_idx = rng_null.choice(len(cross_pool), size=n_ctl_req, replace=False)
                chosen_u = [cross_pool[int(i)] for i in pick_idx]
            scopes_used.add("cross_layer")
        elif cross_pool:
            if granularity == "head" and comp.layer not in layer_fallback_warned:
                layer_fallback_warned.add(comp.layer)
                warnings.append(
                    f"Layer {comp.layer} has only {len(same_pool)} unselected same-layer head(s) "
                    f"(< n_controls={n_ctl_req}); falling back to all {len(cross_pool)} cross-layer "
                    "unselected controls."
                )
            chosen_u = list(cross_pool)
            scopes_used.add("cross_layer_exhaustive")
        else:
            if not zero_unselected_warned:
                zero_unselected_warned = True
                warnings.append(
                    f"top_k={top_k} selected all {len(unit_list)} available {granularity} unit(s), leaving 0 "
                    "unselected controls; falling back to non-self units on disjoint EVAL."
                )
            fallback_pool = [u for u in unit_list if u != comp_u]
            if len(fallback_pool) >= n_ctl_req:
                pick_idx = rng_null.choice(len(fallback_pool), size=n_ctl_req, replace=False)
                chosen_u = [fallback_pool[int(i)] for i in pick_idx]
            else:
                chosen_u = list(fallback_pool)
            scopes_used.add("cross_layer_exhaustive")
        chosen_controls_per_top.append(chosen_u)
    return chosen_controls_per_top, scopes_used


def _score_null_vocab_train_winners(
    *,
    null_vocab_draws: list[list[int]],
    col_to_pos: dict[int, int],
    tr_tmap: list[int],
    tr_fmap: list[int],
    tr_clean_cols: np.ndarray,
    tr_corrupt_cols: np.ndarray,
    tr_patched_cols: dict[tuple[int, int] | int, np.ndarray],
    unit_list: list[tuple[int, int] | int],
    granularity: str,
    mode: str,
) -> list[tuple[int, int] | int]:
    ar_tr = np.arange(len(tr_tmap), dtype=np.int64)
    null_winner_units: list[tuple[int, int] | int] = []
    for ut in null_vocab_draws:
        tr_tc = [col_to_pos[ut[m]] for m in tr_tmap]
        tr_fc = [col_to_pos[ut[m]] for m in tr_fmap]
        tr_clean_u = float((tr_clean_cols[ar_tr, tr_tc] - tr_clean_cols[ar_tr, tr_fc]).mean())
        tr_corrupt_u = float((tr_corrupt_cols[ar_tr, tr_tc] - tr_corrupt_cols[ar_tr, tr_fc]).mean())
        null_tr_gap = tr_clean_u - tr_corrupt_u
        null_tr_gap_valid = abs(null_tr_gap) >= 1e-9
        tr_base_u = tr_corrupt_u if mode == "denoise" else tr_clean_u
        best_u: tuple[int, int] | int = unit_list[0]
        best_key: tuple[float, int, int] | None = None
        for u in unit_list:
            p_mat = tr_patched_cols[u]
            pld_u = float((p_mat[ar_tr, tr_tc] - p_mat[ar_tr, tr_fc]).mean())
            raw_d_tr = (pld_u - tr_base_u) if mode == "denoise" else (tr_base_u - pld_u)
            eff_tr_u = float(raw_d_tr / null_tr_gap) if null_tr_gap_valid else float(raw_d_tr)
            tb = (int(u[0]), int(u[1])) if granularity == "head" and isinstance(u, tuple) else (int(u), -1)  # type: ignore[arg-type]
            cand_key = (-eff_tr_u, tb[0], tb[1])
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_u = u
        null_winner_units.append(best_u)
    return null_winner_units


def _calibrate_split_eval(
    h: ModelHandle,
    *,
    ev_clean_run: _CachedRun,
    ev_corrupt_run: _CachedRun,
    ev_tids: list[int],
    ev_fids: list[int],
    ev_clean_ld: float,
    ev_corrupt_ld: float,
    ev_gap: float,
    ev_base_kl: float,
    ev_gap_valid: bool,
    ev_kl_valid: bool,
    mode: str,
    granularity: str,
    eff_pos: str,
    cols_t: torch.Tensor,
    col_to_pos: dict[int, int],
    ev_tmap: list[int],
    ev_fmap: list[int],
    top_train: list[PatchingComponent],
    chosen_controls_per_top: list[list[tuple[int, int] | int]],
    null_winner_units: list[tuple[int, int] | int],
    null_vocab_draws: list[list[int]],
    s_boot: np.random.SeedSequence,
    alpha_f: float,
) -> tuple[
    list[PatchingComponent],
    dict[tuple[int, int] | int, tuple[PatchingComponent, np.ndarray]],
    set[tuple[int, int] | int],
    list[float],
    int,
    int,
]:
    def _unit_of(c: PatchingComponent) -> tuple[int, int] | int:
        return (c.layer, int(c.head)) if granularity == "head" else c.layer

    primary_eval_units: set[tuple[int, int] | int] = set(
        [_unit_of(c) for c in top_train] + [u for grp in chosen_controls_per_top for u in grp]
    )
    eval_units_needed: list[tuple[int, int] | int] = list(
        dict.fromkeys(
            [_unit_of(c) for c in top_train]
            + [u for grp in chosen_controls_per_top for u in grp]
            + null_winner_units
        )
    )
    eval_cache: dict[tuple[int, int] | int, tuple[PatchingComponent, np.ndarray]] = {}
    ev_patched_cols: dict[tuple[int, int] | int, np.ndarray] = {}
    for u in eval_units_needed:
        comp_u, per_u, ev_cols_u = _score_unit_on_run(
            h,
            clean_run=ev_clean_run,
            corrupt_run=ev_corrupt_run,
            mode=mode,
            granularity=granularity,
            unit=u,
            effective_positions=eff_pos,
            target_ids=ev_tids,
            foil_ids=ev_fids,
            clean_ld=ev_clean_ld,
            corrupt_ld=ev_corrupt_ld,
            baseline_gap=ev_gap,
            baseline_kl=ev_base_kl,
            gap_valid=ev_gap_valid,
            kl_valid=ev_kl_valid,
            extra_cols=cols_t,
        )
        assert ev_cols_u is not None
        eval_cache[u] = (comp_u, per_u)
        ev_patched_cols[u] = ev_cols_u

    ev_clean_cols = ev_clean_run.logits_last[:, cols_t].numpy()
    ev_corrupt_cols = ev_corrupt_run.logits_last[:, cols_t].numpy()
    ar_ev = np.arange(len(ev_tmap), dtype=np.int64)
    null_eval_raw_deltas: list[float] = []
    for u_b, ut in zip(null_winner_units, null_vocab_draws):
        ev_tc = [col_to_pos[ut[m]] for m in ev_tmap]
        ev_fc = [col_to_pos[ut[m]] for m in ev_fmap]
        ev_base_u = (
            float((ev_corrupt_cols[ar_ev, ev_tc] - ev_corrupt_cols[ar_ev, ev_fc]).mean())
            if mode == "denoise"
            else float((ev_clean_cols[ar_ev, ev_tc] - ev_clean_cols[ar_ev, ev_fc]).mean())
        )
        ev_mat = ev_patched_cols[u_b]
        ev_pld_u = float((ev_mat[ar_ev, ev_tc] - ev_mat[ar_ev, ev_fc]).mean())
        ev_raw_d = (ev_pld_u - ev_base_u) if mode == "denoise" else (ev_base_u - ev_pld_u)
        check_finite(ev_raw_d)
        null_eval_raw_deltas.append(ev_raw_d)

    k_eff = len(top_train)
    boot_seeds = s_boot.spawn(k_eff)
    actual_n_controls_list: list[int] = []
    loc_ps: list[float] = []
    task_ps: list[float] = []
    raw_ps: list[float] = []
    ranks: list[int] = []
    cis: list[tuple[float, float]] = []
    eval_top_comps: list[PatchingComponent] = []

    for idx_t, comp_tr in enumerate(top_train):
        u = _unit_of(comp_tr)
        comp_ev, per_ev = eval_cache[u]
        cis.append(bootstrap_ci(per_ev, seed=int(boot_seeds[idx_t].generate_state(1)[0])))
        ctrl_scores = np.array(
            [eval_cache[cu][0].effect_score for cu in chosen_controls_per_top[idx_t]], dtype=np.float64
        )
        actual_n_controls_list.append(int(ctrl_scores.size))
        r_loc, p_loc = empirical_p_upper(comp_ev.effect_score, ctrl_scores)
        r_task, p_task = empirical_p_upper(comp_ev.delta_logit_diff, null_eval_raw_deltas)
        loc_ps.append(p_loc)
        task_ps.append(p_task)
        ranks.append(max(r_loc, r_task))
        raw_ps.append(max(p_loc, p_task))
        eval_top_comps.append(comp_ev)

    holm_ps = holm_bonferroni(raw_ps) if raw_ps else []
    top_calibrated = [
        replace(
            eval_top_comps[i],
            ci_95=cis[i],
            rank=ranks[i],
            p_raw=raw_ps[i],
            p_holm=holm_ps[i],
            p_localization_raw=loc_ps[i],
            p_task_raw=task_ps[i],
            train_effect=top_train[i].effect_score,
            eval_effect=eval_top_comps[i].effect_score,
            significant=bool(holm_ps[i] <= alpha_f),
        )
        for i in range(k_eff)
    ]
    loc_nc = min(actual_n_controls_list) if actual_n_controls_list else 0
    actual_nc = min(loc_nc, len(null_eval_raw_deltas))
    return top_calibrated, eval_cache, primary_eval_units, null_eval_raw_deltas, loc_nc, actual_nc


def _capture_and_score_train_split(
    h: ModelHandle,
    *,
    tr_clean: list[str],
    tr_corrupt: list[str],
    tr_tids: list[int],
    tr_fids: list[int],
    ev_clean: list[str],
    ev_corrupt: list[str],
    ev_tids: list[int],
    ev_fids: list[int],
    cap_kw: dict[str, Any],
    unit_list: list[tuple[int, int] | int],
    scores_grid: Any,
    mode: str,
    granularity: str,
    eff_pos: str,
    cols_t: torch.Tensor,
    warnings: list[str],
) -> dict[str, Any]:
    tr_single = _needs_unpadded_single_batches(h, tr_clean) or _needs_unpadded_single_batches(h, tr_corrupt)
    tr_clean_run = _capture_cached_run(h, _build_chunks(h, tr_clean, force_single=tr_single), tr_tids, tr_fids, **cap_kw)
    tr_corrupt_run = _capture_cached_run(h, _build_chunks(h, tr_corrupt, force_single=tr_single), tr_tids, tr_fids, **cap_kw)

    ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
    ev_clean_run = _capture_cached_run(h, _build_chunks(h, ev_clean, force_single=ev_single), ev_tids, ev_fids, **cap_kw)
    ev_corrupt_run = _capture_cached_run(h, _build_chunks(h, ev_corrupt, force_single=ev_single), ev_tids, ev_fids, **cap_kw)

    tr_clean_ld = float(tr_clean_run.per_prompt_ld.mean())
    tr_corrupt_ld = float(tr_corrupt_run.per_prompt_ld.mean())
    tr_gap = tr_clean_ld - tr_corrupt_ld
    tr_base_kl = float(kl_rows(tr_clean_run.logprobs_last, tr_corrupt_run.logprobs_last).mean())
    tr_gap_valid, tr_kl_valid = abs(tr_gap) >= 1e-9, tr_base_kl >= 1e-12

    ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
    ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
    ev_gap = ev_clean_ld - ev_corrupt_ld
    ev_base_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
    ev_gap_valid, ev_kl_valid = abs(ev_gap) >= 1e-9, ev_base_kl >= 1e-12

    clean_ld = float(np.concatenate([tr_clean_run.per_prompt_ld, ev_clean_run.per_prompt_ld]).mean())
    corrupt_ld = float(np.concatenate([tr_corrupt_run.per_prompt_ld, ev_corrupt_run.per_prompt_ld]).mean())
    baseline_gap = clean_ld - corrupt_ld
    baseline_kl = float(
        np.concatenate([
            kl_rows(tr_clean_run.logprobs_last, tr_corrupt_run.logprobs_last).numpy(),
            kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).numpy(),
        ]).mean()
    )
    check_finite(
        clean_ld, corrupt_ld, baseline_gap, baseline_kl,
        tr_clean_ld, tr_corrupt_ld, tr_gap, tr_base_kl,
        ev_clean_ld, ev_corrupt_ld, ev_gap, ev_base_kl,
    )
    if not tr_gap_valid or not ev_gap_valid:
        warnings.append(
            f"|baseline_gap| < 1e-9 on TRAIN ({abs(tr_gap):.3e}) or EVAL ({abs(ev_gap):.3e}); "
            "logit_diff_recovery is set to None on affected split(s) and ranking falls back to signed "
            "delta_logit_diff."
        )

    train_components: list[PatchingComponent] = []
    tr_patched_cols: dict[tuple[int, int] | int, np.ndarray] = {}
    for u in unit_list:
        comp_tr, _, tr_cols_u = _score_unit_on_run(
            h,
            clean_run=tr_clean_run,
            corrupt_run=tr_corrupt_run,
            mode=mode,
            granularity=granularity,
            unit=u,
            effective_positions=eff_pos,
            target_ids=tr_tids,
            foil_ids=tr_fids,
            clean_ld=tr_clean_ld,
            corrupt_ld=tr_corrupt_ld,
            baseline_gap=tr_gap,
            baseline_kl=tr_base_kl,
            gap_valid=tr_gap_valid,
            kl_valid=tr_kl_valid,
            extra_cols=cols_t,
        )
        assert tr_cols_u is not None
        tr_patched_cols[u] = tr_cols_u
        comp_tr = replace(comp_tr, train_effect=comp_tr.effect_score)
        train_components.append(comp_tr)
        if granularity == "head":
            assert comp_tr.head is not None
            scores_grid[comp_tr.layer, comp_tr.head] = comp_tr.effect_score
        else:
            scores_grid[comp_tr.layer] = comp_tr.effect_score

    return {
        "tr_clean_run": tr_clean_run,
        "tr_corrupt_run": tr_corrupt_run,
        "ev_clean_run": ev_clean_run,
        "ev_corrupt_run": ev_corrupt_run,
        "ev_clean_ld": ev_clean_ld,
        "ev_corrupt_ld": ev_corrupt_ld,
        "ev_gap": ev_gap,
        "ev_base_kl": ev_base_kl,
        "ev_gap_valid": ev_gap_valid,
        "ev_kl_valid": ev_kl_valid,
        "clean_ld": clean_ld,
        "corrupt_ld": corrupt_ld,
        "baseline_gap": baseline_gap,
        "baseline_kl": baseline_kl,
        "train_components": train_components,
        "tr_patched_cols": tr_patched_cols,
    }


def _run_split_activation_patching(
    h: ModelHandle,
    *,
    clean: list[str],
    corrupt: list[str],
    resolved: ResolvedTokenPairs,
    eff_pos: str,
    warnings: list[str],
    layer_list: list[int],
    unit_list: list[tuple[int, int] | int],
    cap_kw: dict[str, Any],
    scores_grid: Any,
    n_heads: int,
    mode: str,
    granularity: str,
    top_k: int,
    n_ctl_req: int,
    seed_i: int,
    alpha_f: float,
    preset: str,
) -> PatchingResult:
    n_total = len(clean)
    ss = np.random.SeedSequence(seed_i)
    s_split, s_null, s_boot, s_tok = ss.spawn(4)
    rng_split = np.random.default_rng(s_split)
    perm = rng_split.permutation(n_total).tolist()
    n_train = n_total // 2
    train_indices = sorted(perm[:n_train])
    eval_indices = sorted(perm[n_train:])

    uniq_real, t_map_all, f_map_all, null_vocab_draws = _call_sample_random_vocab_tuples(
        h.vocab_size,
        resolved.target_ids,
        resolved.foil_ids,
        n_ctl_req,
        np.random.default_rng(s_tok),
    )
    all_cols = sorted(set(uniq_real) | {tok for u in null_vocab_draws for tok in u})
    col_to_pos = {tok: idx for idx, tok in enumerate(all_cols)}
    cols_t = torch.tensor(all_cols, dtype=torch.long)

    ev_tids = [resolved.target_ids[i] for i in eval_indices]
    ev_fids = [resolved.foil_ids[i] for i in eval_indices]
    st = _capture_and_score_train_split(
        h,
        tr_clean=[clean[i] for i in train_indices],
        tr_corrupt=[corrupt[i] for i in train_indices],
        tr_tids=[resolved.target_ids[i] for i in train_indices],
        tr_fids=[resolved.foil_ids[i] for i in train_indices],
        ev_clean=[clean[i] for i in eval_indices],
        ev_corrupt=[corrupt[i] for i in eval_indices],
        ev_tids=ev_tids,
        ev_fids=ev_fids,
        cap_kw=cap_kw,
        unit_list=unit_list,
        scores_grid=scores_grid,
        mode=mode,
        granularity=granularity,
        eff_pos=eff_pos,
        cols_t=cols_t,
        warnings=warnings,
    )
    train_components: list[PatchingComponent] = st["train_components"]
    ranked_train = sorted(train_components, key=lambda c: (-c.effect_score, c.layer, -1 if c.head is None else c.head))
    top_train = ranked_train[: min(int(top_k), len(ranked_train))]
    selected_units: set[tuple[int, int] | int] = {
        (c.layer, int(c.head)) if granularity == "head" else c.layer for c in top_train
    }

    null_winner_units = _score_null_vocab_train_winners(
        null_vocab_draws=null_vocab_draws,
        col_to_pos=col_to_pos,
        tr_tmap=[t_map_all[i] for i in train_indices],
        tr_fmap=[f_map_all[i] for i in train_indices],
        tr_clean_cols=st["tr_clean_run"].logits_last[:, cols_t].numpy(),
        tr_corrupt_cols=st["tr_corrupt_run"].logits_last[:, cols_t].numpy(),
        tr_patched_cols=st["tr_patched_cols"],
        unit_list=unit_list,
        granularity=granularity,
        mode=mode,
    )
    chosen_controls_per_top, scopes_used = _select_matched_controls(
        top_train=top_train,
        unit_list=unit_list,
        selected_units=selected_units,
        granularity=granularity,
        n_ctl_req=n_ctl_req,
        top_k=int(top_k),
        rng_null=np.random.default_rng(s_null),
        warnings=warnings,
    )
    top_calibrated, eval_cache, primary_eval_units, null_eval_raw_deltas, loc_nc, actual_nc = _calibrate_split_eval(
        h,
        ev_clean_run=st["ev_clean_run"],
        ev_corrupt_run=st["ev_corrupt_run"],
        ev_tids=ev_tids,
        ev_fids=ev_fids,
        ev_clean_ld=st["ev_clean_ld"],
        ev_corrupt_ld=st["ev_corrupt_ld"],
        ev_gap=st["ev_gap"],
        ev_base_kl=st["ev_base_kl"],
        ev_gap_valid=st["ev_gap_valid"],
        ev_kl_valid=st["ev_kl_valid"],
        mode=mode,
        granularity=granularity,
        eff_pos=eff_pos,
        cols_t=cols_t,
        col_to_pos=col_to_pos,
        ev_tmap=[t_map_all[i] for i in eval_indices],
        ev_fmap=[f_map_all[i] for i in eval_indices],
        top_train=top_train,
        chosen_controls_per_top=chosen_controls_per_top,
        null_winner_units=null_winner_units,
        null_vocab_draws=null_vocab_draws,
        s_boot=s_boot,
        alpha_f=alpha_f,
    )

    def _unit_of(c: PatchingComponent) -> tuple[int, int] | int:
        return (c.layer, int(c.head)) if granularity == "head" else c.layer

    components = [
        replace(c, eval_effect=eval_cache[_unit_of(c)][0].effect_score) if _unit_of(c) in primary_eval_units else c
        for c in train_components
    ]
    if loc_nc < n_ctl_req:
        warnings.append(
            f"Only {loc_nc} distinct unselected {granularity} control(s) exist (requested n_controls={n_ctl_req}); "
            f"smallest attainable empirical p is {1.0 / (actual_nc + 1):.3g}."
        )
    if "same_layer" in scopes_used and len(scopes_used) == 1:
        null_scope = "same_layer"
    elif "cross_layer_exhaustive" in scopes_used:
        null_scope = "cross_layer_exhaustive"
    elif "cross_layer" in scopes_used:
        null_scope = "cross_layer"
    else:
        null_scope = "none"

    best = top_calibrated[0]
    caveat = (
        f"Split train/eval activation patching ({mode}, granularity={granularity}, positions={eff_pos}) over "
        f"{n_total} prompt pair(s) ({len(train_indices)} TRAIN / {len(eval_indices)} EVAL) on {h.name} ({h.dtype}). "
        f"TRAIN-top unit {best.ref} achieved train_effect={best.train_effect:+.4g}, eval_effect="
        f"{best.eval_effect:+.4g} on disjoint EVAL (p_loc={best.p_localization_raw:.3g}, "
        f"p_task={best.p_task_raw:.3g}, p_raw={best.p_raw:.3g}, p_holm={best.p_holm:.3g} across "
        f"{len(top_calibrated)} pre-selected unit(s); null_scope={null_scope}). "
        f"Single-component patching can miss redundant backup heads or nonlinear interactions. {EXPLORATORY}"
    )

    return PatchingResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode=mode,
        granularity=granularity,
        effective_positions=eff_pos,
        n_prompts=n_total,
        n_layers=h.n_layers,
        n_heads=n_heads,
        layers=layer_list,
        prompts=list(clean),
        corrupt_prompts=list(corrupt),
        target_ids=resolved.target_ids,
        foil_ids=resolved.foil_ids,
        target_tokens=resolved.target_tokens,
        foil_tokens=resolved.foil_tokens,
        clean_logit_diff=st["clean_ld"],
        corrupt_logit_diff=st["corrupt_ld"],
        baseline_gap=st["baseline_gap"],
        baseline_kl=st["baseline_kl"],
        scores=scores_grid.tolist(),
        components=components,
        top_components=top_calibrated,
        max_stat_ref=best.ref,
        max_stat_score=best.effect_score,
        max_stat_rank=best.rank,
        max_stat_p=best.p_raw,
        max_stat_p_holm=best.p_holm,
        null_scope=null_scope,
        n_controls=actual_nc,
        n_controls_requested=n_ctl_req,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        inference_mode="split_train_eval",
        train_indices=train_indices,
        eval_indices=eval_indices,
        train_effect=best.train_effect,
        eval_effect=best.eval_effect,
        significant=any(c.significant for c in top_calibrated),
        exploratory=False,
        token_null_deltas=null_eval_raw_deltas,
    )


def _run_exploratory_activation_patching(
    h: ModelHandle,
    *,
    clean: list[str],
    corrupt: list[str],
    resolved: ResolvedTokenPairs,
    eff_pos: str,
    warnings: list[str],
    layer_list: list[int],
    unit_list: list[tuple[int, int] | int],
    cap_kw: dict[str, Any],
    scores_grid: Any,
    n_heads: int,
    mode: str,
    granularity: str,
    top_k: int,
    n_ctl_req: int,
    seed_i: int,
    split_inference: bool,
    overlap_exploratory: bool,
    preset: str,
) -> PatchingResult:
    n_total = len(clean)
    if not overlap_exploratory:
        if not split_inference:
            warnings.append(
                "split_inference=False: discovery and evaluation share prompts; empirical p-values are omitted "
                "(p_raw=None, p_holm=None, significant=False) to prevent circular post-selection inference."
            )
        elif n_total < 4:
            warnings.append(
                f"Only {n_total} prompt pair(s) provided (< 4 required for disjoint TRAIN/EVAL split inference); "
                "discovery and evaluation share prompts, so empirical p-values are omitted "
                "(p_raw=None, p_holm=None, significant=False)."
            )
        else:
            warnings.append(
                "n_controls=0: empirical p-values are omitted (p_raw=None, p_holm=None, significant=False)."
            )

    force_single = _needs_unpadded_single_batches(h, clean) or _needs_unpadded_single_batches(h, corrupt)
    clean_chunks = _build_chunks(h, clean, force_single=force_single)
    corrupt_chunks = _build_chunks(h, corrupt, force_single=force_single)
    clean_run = _capture_cached_run(h, clean_chunks, resolved.target_ids, resolved.foil_ids, **cap_kw)
    corrupt_run = _capture_cached_run(h, corrupt_chunks, resolved.target_ids, resolved.foil_ids, **cap_kw)

    clean_ld = float(clean_run.per_prompt_ld.mean())
    corrupt_ld = float(corrupt_run.per_prompt_ld.mean())
    baseline_gap = clean_ld - corrupt_ld
    baseline_kl = float(kl_rows(clean_run.logprobs_last, corrupt_run.logprobs_last).mean())
    check_finite(clean_ld, corrupt_ld, baseline_gap, baseline_kl)

    gap_valid = abs(baseline_gap) >= 1e-9
    kl_valid = baseline_kl >= 1e-12
    if not gap_valid:
        warnings.append(
            f"|baseline_gap| = {abs(baseline_gap):.3e} < 1e-9; logit_diff_recovery is set to None and ranking falls "
            "back to signed delta_logit_diff."
        )

    components: list[PatchingComponent] = []
    per_prompt_scores_map: dict[str, np.ndarray] = {}
    for u in unit_list:
        comp, per_eff, _ = _score_unit_on_run(
            h,
            clean_run=clean_run,
            corrupt_run=corrupt_run,
            mode=mode,
            granularity=granularity,
            unit=u,
            effective_positions=eff_pos,
            target_ids=resolved.target_ids,
            foil_ids=resolved.foil_ids,
            clean_ld=clean_ld,
            corrupt_ld=corrupt_ld,
            baseline_gap=baseline_gap,
            baseline_kl=baseline_kl,
            gap_valid=gap_valid,
            kl_valid=kl_valid,
        )
        components.append(comp)
        per_prompt_scores_map[comp.ref] = per_eff
        if granularity == "head":
            assert comp.head is not None
            scores_grid[comp.layer, comp.head] = comp.effect_score
        else:
            scores_grid[comp.layer] = comp.effect_score

    ranked = sorted(components, key=lambda c: (-c.effect_score, c.layer, -1 if c.head is None else c.head))
    k_eff = min(int(top_k), len(ranked))
    top_base = ranked[:k_eff]

    ss = np.random.SeedSequence(seed_i)
    boot_seeds = ss.spawn(k_eff)
    top_calibrated = [
        replace(
            comp,
            ci_95=bootstrap_ci(per_prompt_scores_map[comp.ref], seed=int(boot_seeds[i].generate_state(1)[0])),
            rank=None,
            p_raw=None,
            p_holm=None,
            p_localization_raw=None,
            p_task_raw=None,
            train_effect=None,
            eval_effect=None,
            significant=False,
        )
        for i, comp in enumerate(top_base)
    ]

    best = top_calibrated[0]
    caveat = (
        f"Exploratory (no-split) activation patching ({mode}, granularity={granularity}, positions={eff_pos}) over "
        f"{n_total} prompt pair(s) on {h.name} ({h.dtype}). Top unit {best.ref} achieved effect_score="
        f"{best.effect_score:+.4g}; empirical p-values are omitted because discovery and evaluation share prompts. "
        f"Single-component patching can miss redundant backup heads or nonlinear interactions. {EXPLORATORY}"
    )

    return PatchingResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode=mode,
        granularity=granularity,
        effective_positions=eff_pos,
        n_prompts=n_total,
        n_layers=h.n_layers,
        n_heads=n_heads,
        layers=layer_list,
        prompts=list(clean),
        corrupt_prompts=list(corrupt),
        target_ids=resolved.target_ids,
        foil_ids=resolved.foil_ids,
        target_tokens=resolved.target_tokens,
        foil_tokens=resolved.foil_tokens,
        clean_logit_diff=clean_ld,
        corrupt_logit_diff=corrupt_ld,
        baseline_gap=baseline_gap,
        baseline_kl=baseline_kl,
        scores=scores_grid.tolist(),
        components=components,
        top_components=top_calibrated,
        max_stat_ref=best.ref,
        max_stat_score=best.effect_score,
        max_stat_rank=None,
        max_stat_p=None,
        max_stat_p_holm=None,
        null_scope="none",
        n_controls=0,
        n_controls_requested=n_ctl_req,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        inference_mode="exploratory_no_split",
        train_indices=[],
        eval_indices=[],
        train_effect=None,
        eval_effect=None,
        significant=False,
        exploratory=True,
    )


def activation_patching(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    mode: str = "denoise",
    granularity: str = "head",
    layers: Sequence[int] | int | None = None,
    positions: str = "auto",
    top_k: int = 8,
    n_controls: int = 19,
    seed: int = 0,
    preset: str = "custom",
    split_inference: bool = True,
    alpha: float = 0.05,
    allow_overlap: bool = False,
) -> PatchingResult:
    """Run counterfactual activation patching (``denoise`` or ``noise``) over heads, MLPs, or resid.

    When ``split_inference=True``, at least 4 unique prompt-pair observations exist, and ``n_controls > 0``,
    deduplicates observation pairs, splits 50/50 deterministically via ``SeedSequence(seed)`` into strictly disjoint
    TRAIN and EVAL sets, and calibrates each selected hypothesis via conservative intersection-union
    ``p_raw = max(p_localization_raw, p_task_raw)`` (combining matched-layer random-unit localization with full-pipeline
    random-vocabulary equivalence-class calibration), followed by Holm-Bonferroni FWER adjustment across ``top_k``.
    """
    clean, corrupt, resolved, eff_pos, warnings, layer_list, overlap_exploratory = _validate_activation_patching_args(
        h,
        clean_prompts,
        corrupt_prompts,
        target_tokens,
        foil_tokens,
        mode=mode,
        granularity=granularity,
        layers=layers,
        positions=positions,
        top_k=top_k,
        n_controls=n_controls,
        seed=seed,
        split_inference=split_inference,
        alpha=alpha,
        allow_overlap=allow_overlap,
    )
    n_ctl_req = int(n_controls)
    seed_i = int(seed)
    alpha_f = float(alpha)

    cap_kw = dict(
        head_layers=layer_list if granularity == "head" else (),
        mlp_layers=layer_list if granularity == "mlp" else (),
        resid_layers=layer_list if granularity == "resid" else (),
    )
    n_heads = h.n_heads if h.adapter.attn_layers() else 0
    unit_list: list[tuple[int, int] | int] = (
        [(L, hd) for L in layer_list for hd in range(h.adapter.n_heads(L))]
        if granularity == "head"
        else list(layer_list)
    )
    scores_grid: Any = (
        np.zeros((h.n_layers, n_heads), dtype=np.float64)
        if granularity == "head"
        else np.zeros(h.n_layers, dtype=np.float64)
    )

    if split_inference and not overlap_exploratory and len(clean) >= 4 and n_ctl_req > 0:
        return _run_split_activation_patching(
            h,
            clean=clean,
            corrupt=corrupt,
            resolved=resolved,
            eff_pos=eff_pos,
            warnings=warnings,
            layer_list=layer_list,
            unit_list=unit_list,
            cap_kw=cap_kw,
            scores_grid=scores_grid,
            n_heads=n_heads,
            mode=mode,
            granularity=granularity,
            top_k=int(top_k),
            n_ctl_req=n_ctl_req,
            seed_i=seed_i,
            alpha_f=alpha_f,
            preset=preset,
        )

    return _run_exploratory_activation_patching(
        h,
        clean=clean,
        corrupt=corrupt,
        resolved=resolved,
        eff_pos=eff_pos,
        warnings=warnings,
        layer_list=layer_list,
        unit_list=unit_list,
        cap_kw=cap_kw,
        scores_grid=scores_grid,
        n_heads=n_heads,
        mode=mode,
        granularity=granularity,
        top_k=int(top_k),
        n_ctl_req=n_ctl_req,
        seed_i=seed_i,
        split_inference=split_inference,
        overlap_exploratory=overlap_exploratory,
        preset=preset,
    )
