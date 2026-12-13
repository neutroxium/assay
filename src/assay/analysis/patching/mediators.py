"""Multiple-mediator AND/OR interaction audit and conditional backup-head amplification."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from assay.core.engine import kl_rows
from assay.core.hooks import HeadRef
from assay.core.model import ModelHandle
from assay.core.stats import bootstrap_ci, empirical_p_upper, json_safe

from ..audit import EXPLORATORY, check_finite
from .atp import _compute_atp_scores
from .cache import (
    _build_chunks,
    _capture_cached_run,
    _dedup_observation_pairs,
    _eval_patched_units,
    _resolve_patch_layers,
    _sample_unique_matched_circuits,
    _subset_resolved,
    _validate_pair_prompts,
)
from .circuit import CircuitHeadEntry, _pair_split_sha
from .dla import _needs_unpadded_single_batches
from .presets import ResolvedTokenPairs


@dataclass(frozen=True)
class MediatorPairEntry:
    """Ordered pairwise conditional mediation and backup-head (Hydra / recanting-witness) interaction entry."""

    layer_a: int
    head_a: int
    ref_a: str
    layer_b: int
    head_b: int
    ref_b: str
    delta_a_marginal: float
    delta_b_marginal: float
    delta_ab_joint: float
    delta_b_given_not_a: float
    delta_b_given_a_clean: float
    pair_surplus: float
    backup_amplification: float
    backup_detected: bool
    joint_std: float
    joint_iqr: float
    sign_consistency: float
    joint_ci_95: tuple[float, float]


@dataclass(frozen=True)
class MediatorAuditResult:
    """Multiple-mediator interaction audit: joint vs sum-of-marginals surplus, backup matrix, and null calibration."""

    model: str
    family: str
    dtype: str
    patch_mode: str
    direction: str
    discovery: str
    heads_prespecified: bool
    k_heads: int
    train_frac: float | None
    n_prompts: int
    n_train: int
    n_eval: int
    effective_positions: str
    train_split_sha256: str | None
    eval_split_sha256: str
    prompts: list[str]
    corrupt_prompts: list[str]
    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    candidate_heads: list[CircuitHeadEntry]
    layer_cardinality: dict[str, int]
    clean_logit_diff: float
    corrupt_logit_diff: float
    baseline_gap: float
    baseline_kl: float
    marginal_effects: dict[str, float]
    sum_of_marginals: float
    joint_effect: float
    interaction_surplus: float
    additivity_ratio: float | None
    interaction_regime: str
    joint_effect_std: float
    joint_effect_iqr: float
    joint_sign_consistency: float
    joint_effect_ci_95: tuple[float, float]
    surplus_ci_95: tuple[float, float]
    pair_matrix: list[MediatorPairEntry]
    n_backup_pairs: int
    backup_heads: list[str]
    control_surpluses: list[float]
    rank_interaction: int | None
    p_interaction: float | None
    n_controls: int
    seed: int
    warnings: list[str]
    caveat: str
    preset: str = "custom"
    n_unique_null_circuits: int = 0
    null_circuit_capacity: int = 0
    exploratory: bool = False
    n_controls_requested: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "patch"
        return d


def _parse_mediator_heads(
    h: ModelHandle,
    heads: Sequence[tuple[int, int] | HeadRef | str],
) -> list[tuple[int, int]]:
    if isinstance(heads, (str, bytes)) or not isinstance(heads, Sequence):
        raise TypeError("heads must be a sequence of (layer, head) tuples, HeadRef objects, or 'L0 H1' strings")
    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for item in heads:
        if isinstance(item, HeadRef):
            coord = (item.layer, item.head)
        elif isinstance(item, str):
            ref = HeadRef.parse(item)
            coord = (ref.layer, ref.head)
        elif (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) == 2
            and not isinstance(item[0], bool)
            and not isinstance(item[1], bool)
            and isinstance(item[0], (int, np.integer))
            and isinstance(item[1], (int, np.integer))
        ):
            coord = (int(item[0]), int(item[1]))
        else:
            raise TypeError(f"invalid head specification {item!r}; expected (layer, head), HeadRef, or 'L0 H1'")
        L, hd = coord
        if not 0 <= L < h.n_layers:
            raise IndexError(f"layer {L} out of range [0, {h.n_layers})")
        h.adapter.o_proj(L)
        nh = h.adapter.n_heads(L)
        if not 0 <= hd < nh:
            raise IndexError(f"head {hd} out of range [0, {nh}) at layer {L}")
        if coord not in seen:
            seen.add(coord)
            parsed.append(coord)
    if len(parsed) < 2:
        raise ValueError(f"mediator_interaction_audit requires at least 2 distinct heads, got {len(parsed)}")
    return parsed


def _prompt_dispersion(values: np.ndarray, mean_val: float) -> tuple[float, float, float]:
    """Return ``(sample_std, iqr, sign_consistency)`` over per-prompt float64 effects."""
    n = int(values.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    q25, q75 = np.percentile(values, [25.0, 75.0])
    iqr = float(q75 - q25)
    if abs(mean_val) <= 1e-12:
        sc = float(np.mean(np.abs(values) <= 1e-12))
    elif mean_val > 0.0:
        sc = float(np.mean(values > 0.0))
    else:
        sc = float(np.mean(values < 0.0))
    return sd, iqr, sc


def _classify_interaction_regime(
    *,
    mode: str,
    joint_effect: float,
    sum_of_marginals: float,
    interaction_surplus: float,
    baseline_gap: float,
) -> str:
    """Classify multi-mediator interaction regime with exact De Morgan duality between ``denoise`` and ``noise``."""
    scale_ref = max(abs(joint_effect), abs(sum_of_marginals), 1e-9)
    rel_surplus = abs(interaction_surplus) / scale_ref
    if rel_surplus < 0.15 or abs(interaction_surplus) < 1e-5:
        return "additive"
    if abs(baseline_gap) >= 1e-9:
        orient = 1.0 if baseline_gap > 0.0 else -1.0
    else:
        orient = 1.0 if joint_effect >= 0.0 else -1.0
    signed_surplus = orient * interaction_surplus
    if mode == "denoise":
        return "conjunctive_AND" if signed_surplus > 0.0 else "redundant_OR"
    return "redundant_OR" if signed_surplus > 0.0 else "conjunctive_AND"


def _prepare_mediator_prespecified(
    h: ModelHandle,
    *,
    heads: Sequence[tuple[int, int] | HeadRef | str],
    clean_val: list[str],
    corrupt_val: list[str],
    full_res: ResolvedTokenPairs,
    eff_pos: str,
    uniq_idx: list[int],
    n_dups: int,
    allow_overlap: bool,
    warnings: list[str],
) -> dict[str, Any]:
    chosen_coords = _parse_mediator_heads(h, heads)
    n_uniq = len(uniq_idx)
    is_exploratory = False
    if n_uniq < 2:
        if not allow_overlap:
            raise ValueError(
                f"mediator_interaction_audit requires at least 2 unique prompt-pair observations "
                f"(got {n_uniq} unique out of {len(clean_val)} pair(s)); "
                "remove duplicate pairs or pass allow_overlap=True for exploratory mode"
            )
        is_exploratory = True
        warnings.append(
            f"allow_overlap=True with only {n_uniq} unique prompt-pair observation(s): "
            "marking exploratory=True and omitting empirical p-values."
        )
        clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res
    elif n_dups > 0:
        if allow_overlap:
            is_exploratory = True
            warnings.append(
                f"allow_overlap=True with {n_dups} duplicate prompt-pair observation(s): "
                "marking exploratory=True and omitting empirical p-values."
            )
            clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res
        else:
            clean_all = [clean_val[i] for i in uniq_idx]
            corrupt_all = [corrupt_val[i] for i in uniq_idx]
            work_res = _subset_resolved(full_res, uniq_idx)
            warnings.append(
                f"Deduplicated {n_dups} duplicate prompt pair(s) to {n_uniq} unique observation pair(s)."
            )
    else:
        clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res

    n_total = len(clean_all)
    return {
        "chosen_coords": chosen_coords,
        "k_eff": len(chosen_coords),
        "is_exploratory": is_exploratory,
        "clean_all": clean_all,
        "corrupt_all": corrupt_all,
        "work_res": work_res,
        "candidate_entries": [
            CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=0.0) for L, hd in chosen_coords
        ],
        "ev_clean": clean_all,
        "ev_corrupt": corrupt_all,
        "ev_res": work_res,
        "ev_pos": eff_pos,
        "train_sha": None,
        "eval_sha": _pair_split_sha(clean_all, corrupt_all, work_res.target_ids, work_res.foil_ids),
        "n_train": 0,
        "eval_idx": list(range(n_total)),
        "eff_train_frac": None,
        "eff_discovery": "prespecified",
        "eval_head_layers": sorted({L for L, _ in chosen_coords}),
    }


def _discover_mediator_heads_on_train(
    h: ModelHandle,
    *,
    clean_val: list[str],
    corrupt_val: list[str],
    full_res: ResolvedTokenPairs,
    eff_pos: str,
    uniq_idx: list[int],
    n_dups: int,
    k_heads: int,
    mode: str,
    train_frac: float,
    discovery: str,
    layers: Sequence[int] | int | None,
    allow_overlap: bool,
    s_split: np.random.SeedSequence,
    warnings: list[str],
) -> dict[str, Any]:
    if isinstance(k_heads, bool) or not isinstance(k_heads, (int, np.integer)) or int(k_heads) < 2:
        raise ValueError(f"k_heads must be an integer >= 2 for mediator_interaction_audit, got {k_heads!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if len(clean_val) < 2:
        raise ValueError(
            f"mediator_interaction_audit requires at least 2 prompt pairs when heads=None (got {len(clean_val)})"
        )
    attn_layers = _resolve_patch_layers(h, "head", layers)
    if not attn_layers:
        raise ValueError(f"family {h.family!r} has no standard attention layers for mediator audit")
    all_heads = [(L, hd) for L in attn_layers for hd in range(h.adapter.n_heads(L))]
    k_eff = int(k_heads)
    if k_eff > len(all_heads):
        raise ValueError(f"k_heads={k_eff} exceeds available attention heads ({len(all_heads)})")

    n_uniq = len(uniq_idx)
    n_tr_u = max(1, min(n_uniq - 1, int(round(n_uniq * float(train_frac))))) if n_uniq >= 2 else 0
    n_ev_u = n_uniq - n_tr_u
    is_exploratory = False
    if n_uniq < 4 or n_tr_u < 2 or n_ev_u < 2:
        if not allow_overlap:
            raise ValueError(
                f"mediator_interaction_audit requires at least 2 unique prompt-pair observations on both TRAIN and "
                f"EVAL when heads=None (got {n_uniq} unique out of {len(clean_val)} pair(s), split {n_tr_u}/{n_ev_u}); "
                "provide at least 4 unique prompt pairs or pass allow_overlap=True for exploratory mode"
            )
        is_exploratory = True
        warnings.append(
            f"allow_overlap=True with insufficient unique prompt-pair observations ({n_uniq} unique across "
            f"{len(clean_val)} pair(s)): marking exploratory=True and omitting empirical p-values."
        )
        clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res
    elif n_dups > 0:
        if allow_overlap:
            is_exploratory = True
            warnings.append(
                f"allow_overlap=True with {n_dups} duplicate prompt-pair observation(s): "
                "marking exploratory=True and omitting empirical p-values."
            )
            clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res
        else:
            clean_all = [clean_val[i] for i in uniq_idx]
            corrupt_all = [corrupt_val[i] for i in uniq_idx]
            work_res = _subset_resolved(full_res, uniq_idx)
            warnings.append(
                f"Deduplicated {n_dups} duplicate prompt pair(s) to {n_uniq} unique observation pair(s) "
                "before TRAIN/EVAL splitting."
            )
    else:
        clean_all, corrupt_all, work_res = clean_val, corrupt_val, full_res

    n_total = len(clean_all)
    perm = np.random.default_rng(s_split).permutation(n_total).tolist()
    n_train = max(1, min(n_total - 1, int(round(n_total * float(train_frac)))))
    train_idx, eval_idx = perm[:n_train], perm[n_train:]

    tr_clean = [clean_all[i] for i in train_idx]
    tr_corrupt = [corrupt_all[i] for i in train_idx]
    tr_res = _subset_resolved(work_res, train_idx)
    ev_clean = [clean_all[i] for i in eval_idx]
    ev_corrupt = [corrupt_all[i] for i in eval_idx]
    ev_res = _subset_resolved(work_res, eval_idx)

    train_sha = _pair_split_sha(tr_clean, tr_corrupt, tr_res.target_ids, tr_res.foil_ids)
    tr_single = _needs_unpadded_single_batches(h, tr_clean) or _needs_unpadded_single_batches(h, tr_corrupt)
    tr_clean_run = _capture_cached_run(
        h, _build_chunks(h, tr_clean, force_single=tr_single), tr_res.target_ids, tr_res.foil_ids, head_layers=attn_layers
    )
    tr_corrupt_run = _capture_cached_run(
        h, _build_chunks(h, tr_corrupt, force_single=tr_single), tr_res.target_ids, tr_res.foil_ids, head_layers=attn_layers
    )
    tr_gap = float(tr_clean_run.per_prompt_ld.mean() - tr_corrupt_run.per_prompt_ld.mean())
    tr_gap_valid = abs(tr_gap) >= 1e-9

    train_head_scores: dict[tuple[int, int], float] = {}
    if discovery == "atp":
        tr_deltas, _ = _compute_atp_scores(
            h, tr_clean_run, tr_corrupt_run,
            attn_layers=attn_layers, mlp_layers=(), mode=mode, effective_positions=eff_pos,
            target_ids=tr_res.target_ids, foil_ids=tr_res.foil_ids,
        )
        for L, hd in all_heads:
            d_val = float(tr_deltas[L, hd])
            train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val
    else:
        tr_dst, tr_src = (tr_corrupt_run, tr_clean_run) if mode == "denoise" else (tr_clean_run, tr_corrupt_run)
        tr_base_ld = float(tr_corrupt_run.per_prompt_ld.mean() if mode == "denoise" else tr_clean_run.per_prompt_ld.mean())
        for L, hd in all_heads:
            per_ld, _ = _eval_patched_units(
                h, tr_dst, tr_src, granularity="head", units=[(L, hd)], effective_positions=eff_pos,
                target_ids=tr_res.target_ids, foil_ids=tr_res.foil_ids, lp_clean=tr_clean_run.logprobs_last,
            )
            d_val = (float(per_ld.mean()) - tr_base_ld) if mode == "denoise" else (tr_base_ld - float(per_ld.mean()))
            train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val

    chosen_coords = sorted(all_heads, key=lambda c: (-train_head_scores[c], c[0], c[1]))[:k_eff]
    return {
        "chosen_coords": chosen_coords,
        "k_eff": k_eff,
        "is_exploratory": is_exploratory,
        "clean_all": clean_all,
        "corrupt_all": corrupt_all,
        "work_res": work_res,
        "candidate_entries": [
            CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=train_head_scores[(L, hd)])
            for L, hd in chosen_coords
        ],
        "ev_clean": ev_clean,
        "ev_corrupt": ev_corrupt,
        "ev_res": ev_res,
        "ev_pos": eff_pos,
        "train_sha": train_sha,
        "eval_sha": _pair_split_sha(ev_clean, ev_corrupt, ev_res.target_ids, ev_res.foil_ids),
        "n_train": n_train,
        "eval_idx": eval_idx,
        "eff_train_frac": float(train_frac),
        "eff_discovery": discovery,
        "eval_head_layers": sorted({L for L, _ in chosen_coords}),
    }


def _compute_pairwise_backup_matrix(
    *,
    chosen_coords: list[tuple[int, int]],
    per_marginal: dict[tuple[int, int], np.ndarray],
    per_joint: np.ndarray,
    mode: str,
    baseline_gap: float,
    joint_effect: float,
    s_boot_pairs: np.random.SeedSequence,
    per_prompt_delta_fn: Callable[[Sequence[tuple[int, int]]], np.ndarray],
) -> list[MediatorPairEntry]:
    k_eff = len(chosen_coords)
    orient = (
        (1.0 if baseline_gap > 0.0 else -1.0)
        if abs(baseline_gap) >= 1e-9
        else (1.0 if joint_effect >= 0.0 else -1.0)
    )
    unordered_cache: dict[tuple[tuple[int, int], tuple[int, int]], np.ndarray] = {}
    pair_seeds = s_boot_pairs.spawn(max(1, k_eff * (k_eff - 1)))
    pair_entries: list[MediatorPairEntry] = []
    pair_seed_idx = 0

    for i_a, c_a in enumerate(chosen_coords):
        for i_b, c_b in enumerate(chosen_coords):
            if i_a == i_b:
                continue
            key_ab = (c_a, c_b) if c_a < c_b else (c_b, c_a)
            if key_ab not in unordered_cache:
                unordered_cache[key_ab] = per_joint if k_eff == 2 else per_prompt_delta_fn([c_a, c_b])
            per_ab = unordered_cache[key_ab]

            da = float(per_marginal[c_a].mean())
            db = float(per_marginal[c_b].mean())
            dab = float(per_ab.mean())
            pair_surplus = float(dab - (da + db))
            if mode == "noise":
                db_given_a_clean = db
                db_given_not_a = float(dab - da)
            else:
                db_given_not_a = db
                db_given_a_clean = float(dab - da)
            backup_amp = float(db_given_not_a - db_given_a_clean)

            amp_floor = max(0.15 * max(abs(dab), abs(db_given_not_a), 1e-9), 0.25 * abs(db_given_a_clean), 1e-5)
            backup_det = bool(
                (orient * backup_amp) > amp_floor and (orient * db_given_not_a) > (orient * db_given_a_clean)
            )
            p_std, p_iqr, p_sc = _prompt_dispersion(per_ab, dab)
            p_ci = bootstrap_ci(per_ab, seed=int(pair_seeds[pair_seed_idx].generate_state(1)[0]))
            pair_seed_idx += 1
            check_finite(da, db, dab, db_given_not_a, db_given_a_clean, pair_surplus, backup_amp, p_std, p_iqr, p_sc)

            pair_entries.append(
                MediatorPairEntry(
                    layer_a=c_a[0],
                    head_a=c_a[1],
                    ref_a=f"L{c_a[0]} H{c_a[1]}",
                    layer_b=c_b[0],
                    head_b=c_b[1],
                    ref_b=f"L{c_b[0]} H{c_b[1]}",
                    delta_a_marginal=da,
                    delta_b_marginal=db,
                    delta_ab_joint=dab,
                    delta_b_given_not_a=db_given_not_a,
                    delta_b_given_a_clean=db_given_a_clean,
                    pair_surplus=pair_surplus,
                    backup_amplification=backup_amp,
                    backup_detected=backup_det,
                    joint_std=p_std,
                    joint_iqr=p_iqr,
                    sign_consistency=p_sc,
                    joint_ci_95=p_ci,
                )
            )
    return pair_entries


def _evaluate_mediator_eval_split(
    h: ModelHandle,
    *,
    prep: dict[str, Any],
    mode: str,
    nc_i: int,
    s_null: np.random.SeedSequence,
    s_boot_joint: np.random.SeedSequence,
    s_boot_surplus: np.random.SeedSequence,
    s_boot_pairs: np.random.SeedSequence,
    warnings: list[str],
) -> dict[str, Any]:
    chosen_coords: list[tuple[int, int]] = prep["chosen_coords"]
    is_exploratory: bool = prep["is_exploratory"]
    ev_clean: list[str] = prep["ev_clean"]
    ev_corrupt: list[str] = prep["ev_corrupt"]
    ev_res: ResolvedTokenPairs = prep["ev_res"]
    ev_pos: str = prep["ev_pos"]

    ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
    ev_clean_run = _capture_cached_run(
        h, _build_chunks(h, ev_clean, force_single=ev_single), ev_res.target_ids, ev_res.foil_ids,
        head_layers=prep["eval_head_layers"],
    )
    ev_corrupt_run = _capture_cached_run(
        h, _build_chunks(h, ev_corrupt, force_single=ev_single), ev_res.target_ids, ev_res.foil_ids,
        head_layers=prep["eval_head_layers"],
    )

    ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
    ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
    baseline_gap = ev_clean_ld - ev_corrupt_ld
    baseline_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
    check_finite(ev_clean_ld, ev_corrupt_ld, baseline_gap, baseline_kl)

    dst_run, src_run = (ev_corrupt_run, ev_clean_run) if mode == "denoise" else (ev_clean_run, ev_corrupt_run)
    single_cache: dict[tuple[int, int], np.ndarray] = {}

    def _per_prompt_delta(units: Sequence[tuple[int, int]]) -> np.ndarray:
        if len(units) == 1 and units[0] in single_cache:
            return single_cache[units[0]]
        per_ld, _ = _eval_patched_units(
            h, dst_run, src_run, granularity="head", units=units, effective_positions=ev_pos,
            target_ids=ev_res.target_ids, foil_ids=ev_res.foil_ids, lp_clean=ev_clean_run.logprobs_last,
        )
        per_d = (per_ld - ev_corrupt_run.per_prompt_ld) if mode == "denoise" else (ev_clean_run.per_prompt_ld - per_ld)
        if not bool(np.isfinite(per_d).all()):
            raise FloatingPointError("mediator_interaction_audit produced non-finite logit-diff deltas")
        if len(units) == 1:
            single_cache[units[0]] = per_d
        return per_d

    per_marginal: dict[tuple[int, int], np.ndarray] = {}
    marginal_effects: dict[str, float] = {}
    for coord in chosen_coords:
        pd = _per_prompt_delta([coord])
        per_marginal[coord] = pd
        marginal_effects[f"L{coord[0]} H{coord[1]}"] = float(pd.mean())

    per_joint = _per_prompt_delta(chosen_coords)
    per_sum_marg = np.sum([per_marginal[c] for c in chosen_coords], axis=0)
    per_surplus = per_joint - per_sum_marg

    joint_effect = float(per_joint.mean())
    sum_of_marginals = float(per_sum_marg.mean())
    interaction_surplus = float(joint_effect - sum_of_marginals)
    additivity_ratio: float | None = (
        float(joint_effect / sum_of_marginals) if abs(sum_of_marginals) >= 1e-9 else None
    )
    check_finite(joint_effect, sum_of_marginals, interaction_surplus)
    if additivity_ratio is not None:
        check_finite(additivity_ratio)

    interaction_regime = _classify_interaction_regime(
        mode=mode, joint_effect=joint_effect, sum_of_marginals=sum_of_marginals,
        interaction_surplus=interaction_surplus, baseline_gap=baseline_gap,
    )
    joint_std, joint_iqr, joint_sc = _prompt_dispersion(per_joint, joint_effect)
    joint_ci = bootstrap_ci(per_joint, seed=int(s_boot_joint.generate_state(1)[0]))
    surplus_ci = bootstrap_ci(per_surplus, seed=int(s_boot_surplus.generate_state(1)[0]))

    pair_entries = _compute_pairwise_backup_matrix(
        chosen_coords=chosen_coords,
        per_marginal=per_marginal,
        per_joint=per_joint,
        mode=mode,
        baseline_gap=baseline_gap,
        joint_effect=joint_effect,
        s_boot_pairs=s_boot_pairs,
        per_prompt_delta_fn=_per_prompt_delta,
    )

    ctrl_surpluses: list[float] = []
    if is_exploratory:
        n_unique_null_circuits = null_circuit_capacity = 0
        rank_int: int | None = None
        p_int: float | None = None
    else:
        sampled_circuits, null_circuit_capacity = _sample_unique_matched_circuits(
            h, chosen_coords, nc_i, np.random.default_rng(s_null), warnings, context_label="candidate set"
        )
        n_unique_null_circuits = len(sampled_circuits)
        for null_coords in sampled_circuits:
            c_marg_sum = sum(float(_per_prompt_delta([c]).mean()) for c in null_coords)
            c_joint = float(_per_prompt_delta(null_coords).mean())
            c_surp = float(c_joint - c_marg_sum)
            check_finite(c_surp)
            ctrl_surpluses.append(c_surp)
        rank_int, p_int = empirical_p_upper(abs(interaction_surplus), [abs(s) for s in ctrl_surpluses])

    return {
        "ev_clean_ld": ev_clean_ld,
        "ev_corrupt_ld": ev_corrupt_ld,
        "baseline_gap": baseline_gap,
        "baseline_kl": baseline_kl,
        "marginal_effects": marginal_effects,
        "sum_of_marginals": sum_of_marginals,
        "joint_effect": joint_effect,
        "interaction_surplus": interaction_surplus,
        "additivity_ratio": additivity_ratio,
        "interaction_regime": interaction_regime,
        "joint_std": joint_std,
        "joint_iqr": joint_iqr,
        "joint_sc": joint_sc,
        "joint_ci": joint_ci,
        "surplus_ci": surplus_ci,
        "pair_entries": pair_entries,
        "ctrl_surpluses": ctrl_surpluses,
        "n_unique_null_circuits": n_unique_null_circuits,
        "null_circuit_capacity": null_circuit_capacity,
        "rank_int": rank_int,
        "p_int": p_int,
    }


def mediator_interaction_audit(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    heads: Sequence[tuple[int, int] | HeadRef | str] | None = None,
    k_heads: int = 4,
    mode: str = "denoise",
    train_frac: float = 0.5,
    discovery: str = "atp",
    layers: Sequence[int] | int | None = None,
    positions: str = "auto",
    n_controls: int = 19,
    seed: int = 0,
    preset: str = "custom",
    allow_overlap: bool = False,
) -> MediatorAuditResult:
    """Audit multiple-mediator AND/OR interactions and conditional backup-head amplification.

    Operationalizes the multiple-mediator identifiability audit:
      1. Resolves ``positions='auto'`` once across the full validated prompt-pair list and deduplicates unique
         prompt-pair observations before splitting. If ``heads`` is ``None``, discovers top ``k_heads`` strictly on a
         disjoint TRAIN split and freezes them before running any EVAL forwards (zero eval leakage). If ``heads`` is
         explicit, evaluates directly on all unique prompt pairs.
      2. Measures individual marginal effects ``Delta_u``, joint effect ``Delta_joint(C)``, interaction surplus
         ``S = Delta_joint(C) - sum(Delta_u)``, additivity ratio ``Delta_joint(C) / sum(Delta_u)``, and classifies
         ``interaction_regime`` (``"conjunctive_AND"`` | ``"redundant_OR"`` | ``"additive"``).
      3. Evaluates every ordered pair ``(A, B)`` (``k*(k-1)`` pairs) to measure conditional effects
         ``Delta(B | not A)`` vs ``Delta(B | A clean)``, exact backup amplification, and per-pair prompt dispersion.
      4. Ranks ``|interaction_surplus|`` against ``n_controls`` without-replacement matched per-layer-cardinality random
         head sets.
    """
    if mode not in ("denoise", "noise"):
        raise ValueError(f"mode must be 'denoise' or 'noise', got {mode!r}")
    if discovery not in ("atp", "exact"):
        raise ValueError(f"discovery must be 'atp' or 'exact', got {discovery!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 0:
        raise ValueError(f"n_controls must be an integer >= 0, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if positions not in ("auto", "all", "last"):
        raise ValueError(f"positions must be 'auto', 'all', or 'last', got {positions!r}")
    if h.adapter.loop_steps > 1:
        raise ValueError(f"mediator_interaction_audit does not support looped models (loop_steps={h.adapter.loop_steps})")
    if isinstance(clean_prompts, (str, bytes)) or isinstance(corrupt_prompts, (str, bytes)):
        raise TypeError("clean_prompts and corrupt_prompts must be sequences of strings, not bare strings")

    clean_raw, corrupt_raw = list(clean_prompts), list(corrupt_prompts)
    if not clean_raw or len(clean_raw) != len(corrupt_raw):
        raise ValueError(
            f"clean_prompts ({len(clean_raw)}) and corrupt_prompts ({len(corrupt_raw)}) must be non-empty and equal length"
        )
    if any(not isinstance(p, str) or not p.strip() for p in clean_raw + corrupt_raw):
        raise ValueError("all clean_prompts and corrupt_prompts must be non-empty strings")
    t_raw, f_raw = list(target_tokens), list(foil_tokens)
    if len(t_raw) != len(clean_raw) or len(f_raw) != len(clean_raw):
        raise ValueError("target_tokens and foil_tokens must match the number of prompt pairs")

    clean_val, corrupt_val, full_res, eff_pos, warnings = _validate_pair_prompts(
        h, clean_raw, corrupt_raw, t_raw, f_raw, positions=positions
    )
    nc_i, seed_i = int(n_controls), int(seed)
    ss = np.random.SeedSequence(seed_i)
    s_split, s_null, s_boot_joint, s_boot_surplus, s_boot_pairs = ss.spawn(5)

    prespecified = heads is not None
    uniq_idx, n_dups = _dedup_observation_pairs(clean_val, corrupt_val, full_res)
    if prespecified:
        assert heads is not None
        prep = _prepare_mediator_prespecified(
            h, heads=heads, clean_val=clean_val, corrupt_val=corrupt_val, full_res=full_res,
            eff_pos=eff_pos, uniq_idx=uniq_idx, n_dups=n_dups, allow_overlap=allow_overlap, warnings=warnings,
        )
    else:
        prep = _discover_mediator_heads_on_train(
            h, clean_val=clean_val, corrupt_val=corrupt_val, full_res=full_res,
            eff_pos=eff_pos, uniq_idx=uniq_idx, n_dups=n_dups, k_heads=k_heads, mode=mode,
            train_frac=train_frac, discovery=discovery, layers=layers,
            allow_overlap=allow_overlap, s_split=s_split, warnings=warnings,
        )

    ev = _evaluate_mediator_eval_split(
        h,
        prep=prep,
        mode=mode,
        nc_i=nc_i,
        s_null=s_null,
        s_boot_joint=s_boot_joint,
        s_boot_surplus=s_boot_surplus,
        s_boot_pairs=s_boot_pairs,
        warnings=warnings,
    )
    chosen_coords: list[tuple[int, int]] = prep["chosen_coords"]
    k_eff: int = prep["k_eff"]
    is_exploratory: bool = prep["is_exploratory"]
    clean_all: list[str] = prep["clean_all"]
    corrupt_all: list[str] = prep["corrupt_all"]
    work_res: ResolvedTokenPairs = prep["work_res"]
    n_total = len(clean_all)

    pair_entries: list[MediatorPairEntry] = ev["pair_entries"]
    n_backup_pairs = sum(1 for p in pair_entries if p.backup_detected)
    backup_heads = list(dict.fromkeys(p.ref_b for p in pair_entries if p.backup_detected))
    layer_counts = Counter(L for L, _ in chosen_coords)
    layer_card_str = {f"L{L}": int(layer_counts[L]) for L in sorted(layer_counts)}
    ratio_str = "n/a" if ev["additivity_ratio"] is None else f"{ev['additivity_ratio']:.3f}"
    split_note = (
        f"pre-specified {k_eff} head(s) on all {n_total} pair(s)"
        if prespecified
        else f"{prep['eff_discovery']}-discovered top {k_eff} head(s) ({prep['n_train']} TRAIN / {len(prep['eval_idx'])} EVAL)"
    )
    if is_exploratory:
        caveat = (
            f"Exploratory multiple-mediator interaction audit ({mode}, {split_note}) on {h.name} ({h.dtype}). "
            f"Joint effect {ev['joint_effect']:+.4g} vs sum of marginals {ev['sum_of_marginals']:+.4g} -> interaction surplus "
            f"{ev['interaction_surplus']:+.4g} (additivity ratio {ratio_str}, regime={ev['interaction_regime']}); "
            f"empirical p-values are omitted due to allow_overlap=True. "
            f"Backup pairs detected: {n_backup_pairs}/{len(pair_entries)}. {EXPLORATORY}"
        )
    else:
        caveat = (
            f"Multiple-mediator interaction audit ({mode}, {split_note}) on {h.name} ({h.dtype}). "
            f"Joint effect {ev['joint_effect']:+.4g} vs sum of marginals {ev['sum_of_marginals']:+.4g} -> interaction surplus "
            f"{ev['interaction_surplus']:+.4g} (additivity ratio {ratio_str}, regime={ev['interaction_regime']}; "
            f"|surplus| rank {ev['rank_int']}/{ev['n_unique_null_circuits'] + 1}, p={ev['p_int']:.3g} vs "
            f"{ev['n_unique_null_circuits']} unique matched random head sets {layer_card_str}). "
            f"Backup pairs detected: {n_backup_pairs}/{len(pair_entries)}. {EXPLORATORY}"
        )

    return MediatorAuditResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode="mediators",
        direction=mode,
        discovery=prep["eff_discovery"],
        heads_prespecified=prespecified,
        k_heads=k_eff,
        train_frac=prep["eff_train_frac"],
        n_prompts=n_total,
        n_train=prep["n_train"],
        n_eval=len(prep["eval_idx"]),
        effective_positions=prep["ev_pos"],
        train_split_sha256=prep["train_sha"],
        eval_split_sha256=prep["eval_sha"],
        prompts=clean_all,
        corrupt_prompts=corrupt_all,
        target_ids=work_res.target_ids,
        foil_ids=work_res.foil_ids,
        target_tokens=work_res.target_tokens,
        foil_tokens=work_res.foil_tokens,
        candidate_heads=prep["candidate_entries"],
        layer_cardinality=layer_card_str,
        clean_logit_diff=ev["ev_clean_ld"],
        corrupt_logit_diff=ev["ev_corrupt_ld"],
        baseline_gap=ev["baseline_gap"],
        baseline_kl=ev["baseline_kl"],
        marginal_effects=ev["marginal_effects"],
        sum_of_marginals=ev["sum_of_marginals"],
        joint_effect=ev["joint_effect"],
        interaction_surplus=ev["interaction_surplus"],
        additivity_ratio=ev["additivity_ratio"],
        interaction_regime=ev["interaction_regime"],
        joint_effect_std=ev["joint_std"],
        joint_effect_iqr=ev["joint_iqr"],
        joint_sign_consistency=ev["joint_sc"],
        joint_effect_ci_95=ev["joint_ci"],
        surplus_ci_95=ev["surplus_ci"],
        pair_matrix=pair_entries,
        n_backup_pairs=n_backup_pairs,
        backup_heads=backup_heads,
        control_surpluses=ev["ctrl_surpluses"],
        rank_interaction=ev["rank_int"],
        p_interaction=ev["p_int"],
        n_controls=0 if is_exploratory else min(nc_i, ev["n_unique_null_circuits"]),
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        n_unique_null_circuits=ev["n_unique_null_circuits"],
        null_circuit_capacity=ev["null_circuit_capacity"],
        exploratory=is_exploratory,
        n_controls_requested=nc_i,
    )
