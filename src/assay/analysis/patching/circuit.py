"""Train/eval-split attention-head circuit discovery, verification, and dual null calibration."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from assay.core.engine import kl_rows
from assay.core.hooks import HeadIntervention, intervene
from assay.core.model import ModelHandle
from assay.core.stats import bootstrap_ci, empirical_p_upper, json_safe

from ..audit import EXPLORATORY, check_finite
from ..transplant import full_weights_sha256
from ..verify import tolerance
from .atp import _compute_atp_head_scores_multi_vocab
from .cache import (
    _build_chunks,
    _call_sample_random_vocab_tuples,
    _capture_cached_run,
    _dedup_observation_pairs,
    _eval_patched_units_with_cols,
    _resolve_patch_layers,
    _sample_unique_matched_circuits,
    _subset_resolved,
    _validate_pair_prompts,
)
from .compile import compile_head_edit
from .dla import _needs_unpadded_single_batches
from .presets import ResolvedTokenPairs


def _pair_split_sha(
    clean: Sequence[str],
    corrupt: Sequence[str],
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
) -> str:
    payload = {
        "clean": list(clean),
        "corrupt": list(corrupt),
        "target_ids": [int(x) for x in target_ids],
        "foil_ids": [int(x) for x in foil_ids],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class CircuitHeadEntry:
    layer: int
    head: int
    ref: str
    train_score: float


@dataclass(frozen=True)
class CircuitCompileCheck:
    layers: list[int]
    heads: list[list[int]]
    dtype: str
    tolerance: float
    max_abs_diff: float
    equal: bool
    edit_effect: float
    restored: bool
    fingerprint_before: str
    fingerprint_after: str
    changed: list[str]


def _circuit_compile_check(
    h: ModelHandle,
    circuit_heads: Sequence[tuple[int, int]],
    texts: Sequence[str],
) -> CircuitCompileCheck:
    """Verify zeroing every circuit head via hooks equals compiling those ``o_proj`` columns across all layers."""
    by_layer: dict[int, list[int]] = {}
    for L, hd in circuit_heads:
        by_layer.setdefault(L, []).append(hd)
    layers = sorted(by_layer)
    by_layer = {L: sorted(set(by_layer[L])) for L in layers}

    before = full_weights_sha256(h)
    force_single = _needs_unpadded_single_batches(h, texts)
    chunks = _build_chunks(h, texts, force_single=force_single)
    ivs = [HeadIntervention(layer=L, head=hd, mode="zero") for L in layers for hd in by_layer[L]]

    base_parts: list[torch.Tensor] = []
    live_parts: list[torch.Tensor] = []
    comp_parts: list[torch.Tensor] = []
    changed: list[str] = []

    with torch.no_grad():
        for c in chunks:
            m = c.mask
            base_parts.append(h.model(**c.batch, use_cache=False).logits.detach().double().cpu()[m])
        with intervene(h, ivs):
            for c in chunks:
                m = c.mask
                live_parts.append(h.model(**c.batch, use_cache=False).logits.detach().double().cpu()[m])
        with ExitStack() as stack:
            for L in layers:
                info = stack.enter_context(compile_head_edit(h, L, by_layer[L], mode="zero"))
                changed.extend(info["changed"])
            for c in chunks:
                m = c.mask
                comp_parts.append(h.model(**c.batch, use_cache=False).logits.detach().double().cpu()[m])

    after = full_weights_sha256(h)
    base_all = torch.cat(base_parts, dim=0)
    live_all = torch.cat(live_parts, dim=0)
    comp_all = torch.cat(comp_parts, dim=0)
    diff = float((live_all - comp_all).abs().max())
    edit_eff = float((live_all - base_all).abs().max())
    check_finite(diff, edit_eff)
    tol = tolerance(h.dtype)
    return CircuitCompileCheck(
        layers=layers,
        heads=[[L, hd] for L in layers for hd in by_layer[L]],
        dtype=str(h.dtype),
        tolerance=tol,
        max_abs_diff=diff,
        equal=bool(diff <= tol),
        edit_effect=edit_eff,
        restored=bool(after == before),
        fingerprint_before=before,
        fingerprint_after=after,
        changed=changed,
    )


@dataclass(frozen=True)
class CircuitResult:
    """Train/eval-split circuit discovery with disjoint EVAL sufficiency, necessity, and dual circuit/token nulls."""

    model: str
    family: str
    dtype: str
    patch_mode: str
    discovery: str
    k_heads: int
    train_frac: float
    n_prompts: int
    n_train: int
    n_eval: int
    train_effective_positions: str
    eval_effective_positions: str
    train_split_sha256: str
    eval_split_sha256: str
    prompts: list[str]
    corrupt_prompts: list[str]
    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    circuit_heads: list[CircuitHeadEntry]
    layer_cardinality: dict[str, int]
    train_baseline_gap: float
    eval_clean_logit_diff: float
    eval_corrupt_logit_diff: float
    eval_baseline_gap: float
    eval_baseline_kl: float
    eval_sufficiency_delta: float
    eval_sufficiency_recovery: float | None
    eval_sufficiency_kl_to_clean: float
    eval_sufficiency_kl_recovery: float | None
    eval_sufficiency_ci_95: tuple[float, float]
    eval_necessity_delta: float
    eval_necessity_drop: float | None
    eval_necessity_kl: float
    eval_necessity_kl_fraction: float | None
    eval_necessity_ci_95: tuple[float, float]
    control_sufficiency_scores: list[float]
    control_necessity_scores: list[float]
    rank_sufficiency: int | None
    p_sufficiency: float | None
    rank_necessity: int | None
    p_necessity: float | None
    compile_check: CircuitCompileCheck | None
    n_controls: int
    seed: int
    warnings: list[str]
    caveat: str
    preset: str = "custom"
    n_unique_null_circuits: int = 0
    null_circuit_capacity: int = 0
    p_sufficiency_vs_random_circuits: float | None = None
    p_necessity_vs_random_circuits: float | None = None
    p_sufficiency_vs_random_tokens: float | None = None
    p_necessity_vs_random_tokens: float | None = None
    token_null_sufficiency_deltas: list[float] = field(default_factory=list)
    token_null_necessity_deltas: list[float] = field(default_factory=list)
    exploratory: bool = False
    n_controls_requested: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "patch"
        return d


def _validate_and_dedup_circuit_inputs(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    k_heads: int,
    train_frac: float,
    discovery: str,
    layers: Sequence[int] | int | None,
    positions: str,
    n_controls: int,
    seed: int,
    allow_overlap: bool,
) -> tuple[list[str], list[str], ResolvedTokenPairs, str, list[str], list[int], list[tuple[int, int]], bool]:
    if discovery not in ("atp", "exact"):
        raise ValueError(f"discovery must be 'atp' or 'exact', got {discovery!r}")
    if isinstance(k_heads, bool) or not isinstance(k_heads, (int, np.integer)) or int(k_heads) < 1:
        raise ValueError(f"k_heads must be an integer >= 1, got {k_heads!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 0:
        raise ValueError(f"n_controls must be an integer >= 0, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if positions not in ("auto", "all", "last"):
        raise ValueError(f"positions must be 'auto', 'all', or 'last', got {positions!r}")
    if h.adapter.loop_steps > 1:
        raise ValueError(f"discover_and_verify_circuit does not support looped models (loop_steps={h.adapter.loop_steps})")
    if isinstance(clean_prompts, (str, bytes)) or isinstance(corrupt_prompts, (str, bytes)):
        raise TypeError("clean_prompts and corrupt_prompts must be sequences of strings, not bare strings")

    clean_raw = list(clean_prompts)
    corrupt_raw = list(corrupt_prompts)
    if len(clean_raw) < 2 or len(clean_raw) != len(corrupt_raw):
        raise ValueError(
            f"discover_and_verify_circuit requires at least 2 equal-length prompt pairs "
            f"(got {len(clean_raw)} clean, {len(corrupt_raw)} corrupt)"
        )
    if any(not isinstance(p, str) or not p.strip() for p in clean_raw + corrupt_raw):
        raise ValueError("all clean_prompts and corrupt_prompts must be non-empty strings")
    t_raw = list(target_tokens)
    f_raw = list(foil_tokens)
    if len(t_raw) != len(clean_raw) or len(f_raw) != len(clean_raw):
        raise ValueError("target_tokens and foil_tokens must match the number of prompt pairs")

    clean_val, corrupt_val, full_res, eff_pos, warnings = _validate_pair_prompts(
        h, clean_raw, corrupt_raw, t_raw, f_raw, positions=positions
    )
    attn_layers = _resolve_patch_layers(h, "head", layers)
    if not attn_layers:
        raise ValueError(f"family {h.family!r} has no standard attention layers for circuit discovery")
    all_heads = [(L, hd) for L in attn_layers for hd in range(h.adapter.n_heads(L))]
    if int(k_heads) > len(all_heads):
        raise ValueError(f"k_heads={int(k_heads)} exceeds available attention heads ({len(all_heads)})")

    uniq_idx, n_dups = _dedup_observation_pairs(clean_val, corrupt_val, full_res)
    n_uniq = len(uniq_idx)
    n_tr_u = max(1, min(n_uniq - 1, int(round(n_uniq * float(train_frac))))) if n_uniq >= 2 else 0
    n_ev_u = n_uniq - n_tr_u
    is_exploratory = False

    if n_uniq < 4 or n_tr_u < 2 or n_ev_u < 2:
        if not allow_overlap:
            raise ValueError(
                f"discover_and_verify_circuit requires at least 2 unique prompt-pair observations on both TRAIN and "
                f"EVAL (got {n_uniq} unique out of {len(clean_val)} pair(s), split {n_tr_u}/{n_ev_u}); "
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

    return clean_all, corrupt_all, work_res, eff_pos, warnings, attn_layers, all_heads, is_exploratory


def _discover_train_circuit(
    h: ModelHandle,
    *,
    tr_clean: list[str],
    tr_corrupt: list[str],
    tr_res: ResolvedTokenPairs,
    tr_pos: str,
    attn_layers: list[int],
    all_heads: list[tuple[int, int]],
    discovery: str,
    k_i: int,
    cols_t: torch.Tensor,
    col_to_pos: dict[int, int],
    tr_tmap: list[int],
    tr_fmap: list[int],
    null_vocab_draws: list[list[int]],
) -> tuple[str, float, list[tuple[int, int]], list[CircuitHeadEntry], list[list[tuple[int, int]]]]:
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
    null_token_circuits: list[list[tuple[int, int]]] = []
    tr_clean_cols = tr_clean_run.logits_last[:, cols_t].numpy()
    tr_corrupt_cols = tr_corrupt_run.logits_last[:, cols_t].numpy()
    ar_tr = np.arange(len(tr_tmap), dtype=np.int64)

    if discovery == "atp":
        tr_tid_lists: list[list[int]] = [list(tr_res.target_ids)] + [
            [ut[m] for m in tr_tmap] for ut in null_vocab_draws
        ]
        tr_fid_lists: list[list[int]] = [list(tr_res.foil_ids)] + [
            [ut[m] for m in tr_fmap] for ut in null_vocab_draws
        ]
        atp_multi = _compute_atp_head_scores_multi_vocab(
            h,
            tr_clean_run,
            tr_corrupt_run,
            attn_layers=attn_layers,
            mode="denoise",
            effective_positions=tr_pos,
            target_id_lists=tr_tid_lists,
            foil_id_lists=tr_fid_lists,
        )
        tr_deltas = atp_multi[0]
        for L, hd in all_heads:
            d_val = float(tr_deltas[L, hd])
            train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val
        for idx_b, ut in enumerate(null_vocab_draws):
            tr_tc = [col_to_pos[ut[m]] for m in tr_tmap]
            tr_fc = [col_to_pos[ut[m]] for m in tr_fmap]
            tr_clean_b = (tr_clean_cols[ar_tr, tr_tc] - tr_clean_cols[ar_tr, tr_fc]).mean()
            tr_corr_b = (tr_corrupt_cols[ar_tr, tr_tc] - tr_corrupt_cols[ar_tr, tr_fc]).mean()
            null_tr_gap = float(tr_clean_b - tr_corr_b)
            null_tr_gap_valid = abs(null_tr_gap) >= 1e-9
            b_row = idx_b + 1
            scores_b: dict[tuple[int, int], float] = {}
            for L, hd in all_heads:
                d_b = float(atp_multi[b_row, L, hd])
                scores_b[(L, hd)] = (d_b / null_tr_gap) if null_tr_gap_valid else d_b
            null_token_circuits.append(sorted(all_heads, key=lambda c: (-scores_b[c], c[0], c[1]))[:k_i])
    else:
        tr_corrupt_ld = float(tr_corrupt_run.per_prompt_ld.mean())
        tr_head_cols: dict[tuple[int, int], np.ndarray] = {}
        for L, hd in all_heads:
            per_ld, _, h_cols = _eval_patched_units_with_cols(
                h,
                tr_corrupt_run,
                tr_clean_run,
                granularity="head",
                units=[(L, hd)],
                effective_positions=tr_pos,
                target_ids=tr_res.target_ids,
                foil_ids=tr_res.foil_ids,
                lp_clean=tr_clean_run.logprobs_last,
                extra_cols=cols_t,
            )
            assert h_cols is not None
            tr_head_cols[(L, hd)] = h_cols
            d_val = float(per_ld.mean()) - tr_corrupt_ld
            train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val

        for ut in null_vocab_draws:
            tr_tc = [col_to_pos[ut[m]] for m in tr_tmap]
            tr_fc = [col_to_pos[ut[m]] for m in tr_fmap]
            tr_clean_arr = tr_clean_cols[ar_tr, tr_tc] - tr_clean_cols[ar_tr, tr_fc]
            tr_corr_arr = tr_corrupt_cols[ar_tr, tr_tc] - tr_corrupt_cols[ar_tr, tr_fc]
            tr_corr_b = float(tr_corr_arr.mean())
            null_tr_gap = float(tr_clean_arr.mean() - tr_corr_arr.mean())
            null_tr_gap_valid = abs(null_tr_gap) >= 1e-9
            scores_b = {}
            for coord in all_heads:
                h_mat = tr_head_cols[coord]
                pld_b = float((h_mat[ar_tr, tr_tc] - h_mat[ar_tr, tr_fc]).mean())
                d_b = pld_b - tr_corr_b
                scores_b[coord] = (d_b / null_tr_gap) if null_tr_gap_valid else d_b
            null_token_circuits.append(sorted(all_heads, key=lambda c: (-scores_b[c], c[0], c[1]))[:k_i])

    chosen_coords = sorted(all_heads, key=lambda c: (-train_head_scores[c], c[0], c[1]))[:k_i]
    circuit_entries = [
        CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=train_head_scores[(L, hd)])
        for L, hd in chosen_coords
    ]
    return train_sha, tr_gap, chosen_coords, circuit_entries, null_token_circuits


def _verify_eval_circuit_and_nulls(
    h: ModelHandle,
    *,
    ev_clean: list[str],
    ev_corrupt: list[str],
    ev_res: ResolvedTokenPairs,
    ev_pos: str,
    attn_layers: list[int],
    chosen_coords: list[tuple[int, int]],
    null_token_circuits: list[list[tuple[int, int]]],
    null_vocab_draws: list[list[int]],
    cols_t: torch.Tensor,
    col_to_pos: dict[int, int],
    ev_tmap: list[int],
    ev_fmap: list[int],
    nc_i: int,
    is_exploratory: bool,
    s_null: np.random.SeedSequence,
    s_boot_suff: np.random.SeedSequence,
    s_boot_nec: np.random.SeedSequence,
    warnings: list[str],
) -> dict[str, Any]:
    eval_sha = _pair_split_sha(ev_clean, ev_corrupt, ev_res.target_ids, ev_res.foil_ids)
    ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
    ev_clean_run = _capture_cached_run(
        h, _build_chunks(h, ev_clean, force_single=ev_single), ev_res.target_ids, ev_res.foil_ids, head_layers=attn_layers
    )
    ev_corrupt_run = _capture_cached_run(
        h, _build_chunks(h, ev_corrupt, force_single=ev_single), ev_res.target_ids, ev_res.foil_ids, head_layers=attn_layers
    )

    ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
    ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
    ev_gap = ev_clean_ld - ev_corrupt_ld
    ev_base_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
    check_finite(ev_clean_ld, ev_corrupt_ld, ev_gap, ev_base_kl)
    ev_gap_valid = abs(ev_gap) >= 1e-9
    ev_kl_valid = ev_base_kl >= 1e-12
    if not ev_gap_valid:
        warnings.append(
            f"EVAL |baseline_gap| = {abs(ev_gap):.3e} < 1e-9; recovery/drop ratios set to None and nulls rank raw deltas."
        )

    eval_circuit_cache: dict[
        tuple[tuple[int, int], ...],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}

    def _eval_pair(coords: Sequence[tuple[int, int]]):
        key = tuple(sorted((int(L), int(hd)) for L, hd in coords))
        if key not in eval_circuit_cache:
            s_ld, s_kl, s_cols = _eval_patched_units_with_cols(
                h, ev_corrupt_run, ev_clean_run,
                granularity="head", units=key, effective_positions=ev_pos,
                target_ids=ev_res.target_ids, foil_ids=ev_res.foil_ids,
                lp_clean=ev_clean_run.logprobs_last, extra_cols=cols_t,
            )
            n_ld, n_kl, n_cols = _eval_patched_units_with_cols(
                h, ev_clean_run, ev_corrupt_run,
                granularity="head", units=key, effective_positions=ev_pos,
                target_ids=ev_res.target_ids, foil_ids=ev_res.foil_ids,
                lp_clean=ev_clean_run.logprobs_last, extra_cols=cols_t,
            )
            assert s_cols is not None and n_cols is not None
            eval_circuit_cache[key] = (s_ld, s_kl, s_cols, n_ld, n_kl, n_cols)
        return eval_circuit_cache[key]

    suff_ld, suff_kl, _, nec_ld, nec_kl, _ = _eval_pair(chosen_coords)
    per_suff_delta = suff_ld - ev_corrupt_run.per_prompt_ld
    per_nec_delta = ev_clean_run.per_prompt_ld - nec_ld

    ev_suff_delta = float(per_suff_delta.mean())
    ev_suff_rec = (ev_suff_delta / ev_gap) if ev_gap_valid else None
    ev_suff_kl = float(suff_kl.mean())
    ev_suff_kl_rec = ((ev_base_kl - ev_suff_kl) / ev_base_kl) if ev_kl_valid else None
    ev_suff_ci = bootstrap_ci(
        (per_suff_delta / ev_gap) if ev_gap_valid else per_suff_delta,
        seed=int(s_boot_suff.generate_state(1)[0]),
    )

    ev_nec_delta = float(per_nec_delta.mean())
    ev_nec_drop = (ev_nec_delta / ev_gap) if ev_gap_valid else None
    ev_nec_kl = float(nec_kl.mean())
    ev_nec_kl_frac = (ev_nec_kl / ev_base_kl) if ev_kl_valid else None
    ev_nec_ci = bootstrap_ci(
        (per_nec_delta / ev_gap) if ev_gap_valid else per_nec_delta,
        seed=int(s_boot_nec.generate_state(1)[0]),
    )

    ctrl_suff_scores: list[float] = []
    ctrl_nec_scores: list[float] = []
    tok_suff_deltas: list[float] = []
    tok_nec_deltas: list[float] = []

    if is_exploratory:
        n_unique_null_circuits = 0
        null_circuit_capacity = 0
        rank_suff = rank_nec = None
        p_suff_circ = p_nec_circ = p_suff_tok = p_nec_tok = p_suff = p_nec = None
    else:
        sampled_circuits, null_circuit_capacity = _sample_unique_matched_circuits(
            h, chosen_coords, nc_i, np.random.default_rng(s_null), warnings, context_label="discovered circuit"
        )
        n_unique_null_circuits = len(sampled_circuits)
        for null_coords in sampled_circuits:
            c_sld, _, _, c_nld, _, _ = _eval_pair(null_coords)
            cs_delta = float((c_sld - ev_corrupt_run.per_prompt_ld).mean())
            cn_delta = float((ev_clean_run.per_prompt_ld - c_nld).mean())
            ctrl_suff_scores.append((cs_delta / ev_gap) if ev_gap_valid else cs_delta)
            ctrl_nec_scores.append((cn_delta / ev_gap) if ev_gap_valid else cn_delta)

        ev_clean_cols = ev_clean_run.logits_last[:, cols_t].numpy()
        ev_corrupt_cols = ev_corrupt_run.logits_last[:, cols_t].numpy()
        ar_ev = np.arange(len(ev_tmap), dtype=np.int64)
        for circ_b, ut in zip(null_token_circuits, null_vocab_draws):
            _, _, s_cols_b, _, _, n_cols_b = _eval_pair(circ_b)
            ev_tc = [col_to_pos[ut[m]] for m in ev_tmap]
            ev_fc = [col_to_pos[ut[m]] for m in ev_fmap]
            ev_cld_b = float((ev_clean_cols[ar_ev, ev_tc] - ev_clean_cols[ar_ev, ev_fc]).mean())
            ev_xld_b = float((ev_corrupt_cols[ar_ev, ev_tc] - ev_corrupt_cols[ar_ev, ev_fc]).mean())
            s_ld_b = float((s_cols_b[ar_ev, ev_tc] - s_cols_b[ar_ev, ev_fc]).mean())
            n_ld_b = float((n_cols_b[ar_ev, ev_tc] - n_cols_b[ar_ev, ev_fc]).mean())
            sd_b, nd_b = s_ld_b - ev_xld_b, ev_cld_b - n_ld_b
            check_finite(sd_b, nd_b)
            tok_suff_deltas.append(sd_b)
            tok_nec_deltas.append(nd_b)

        r_sc, p_suff_circ = empirical_p_upper(ev_suff_rec if ev_suff_rec is not None else ev_suff_delta, ctrl_suff_scores)
        r_nc, p_nec_circ = empirical_p_upper(ev_nec_drop if ev_nec_drop is not None else ev_nec_delta, ctrl_nec_scores)
        r_st, p_suff_tok = empirical_p_upper(ev_suff_delta, tok_suff_deltas)
        r_nt, p_nec_tok = empirical_p_upper(ev_nec_delta, tok_nec_deltas)
        p_suff, p_nec = max(p_suff_circ, p_suff_tok), max(p_nec_circ, p_nec_tok)
        rank_suff, rank_nec = max(r_sc, r_st), max(r_nc, r_nt)

    return {
        "eval_sha": eval_sha,
        "ev_clean_ld": ev_clean_ld,
        "ev_corrupt_ld": ev_corrupt_ld,
        "ev_gap": ev_gap,
        "ev_base_kl": ev_base_kl,
        "ev_suff_delta": ev_suff_delta,
        "ev_suff_rec": ev_suff_rec,
        "ev_suff_kl": ev_suff_kl,
        "ev_suff_kl_rec": ev_suff_kl_rec,
        "ev_suff_ci": ev_suff_ci,
        "ev_nec_delta": ev_nec_delta,
        "ev_nec_drop": ev_nec_drop,
        "ev_nec_kl": ev_nec_kl,
        "ev_nec_kl_frac": ev_nec_kl_frac,
        "ev_nec_ci": ev_nec_ci,
        "ctrl_suff_scores": ctrl_suff_scores,
        "ctrl_nec_scores": ctrl_nec_scores,
        "rank_suff": rank_suff,
        "p_suff": p_suff,
        "rank_nec": rank_nec,
        "p_nec": p_nec,
        "n_unique_null_circuits": n_unique_null_circuits,
        "null_circuit_capacity": null_circuit_capacity,
        "p_suff_circ": p_suff_circ,
        "p_nec_circ": p_nec_circ,
        "p_suff_tok": p_suff_tok,
        "p_nec_tok": p_nec_tok,
        "tok_suff_deltas": tok_suff_deltas,
        "tok_nec_deltas": tok_nec_deltas,
    }


def discover_and_verify_circuit(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    k_heads: int = 4,
    train_frac: float = 0.5,
    discovery: str = "atp",
    layers: Sequence[int] | int | None = None,
    positions: str = "auto",
    n_controls: int = 19,
    seed: int = 0,
    compile_check: bool = False,
    preset: str = "custom",
    allow_overlap: bool = False,
) -> CircuitResult:
    """Discover a top-``k_heads`` attention-head circuit strictly on TRAIN and verify on disjoint EVAL.

    Resolves ``positions='auto'`` once across the full validated prompt-pair list, deduplicates unique prompt-pair
    observations before splitting (raising ``ValueError`` if fewer than 2 unique pairs exist on either split unless
    ``allow_overlap=True``), samples matched per-layer-cardinality random circuits strictly without replacement, and
    calibrates sufficiency and necessity against both matched random circuits and a full-pipeline random-vocabulary
    equivalence-class null (``max(p_vs_random_circuits, p_vs_random_tokens)``).
    """
    clean_all, corrupt_all, work_res, eff_pos, warnings, attn_layers, all_heads, is_exploratory = (
        _validate_and_dedup_circuit_inputs(
            h,
            clean_prompts,
            corrupt_prompts,
            target_tokens,
            foil_tokens,
            k_heads=k_heads,
            train_frac=train_frac,
            discovery=discovery,
            layers=layers,
            positions=positions,
            n_controls=n_controls,
            seed=seed,
            allow_overlap=allow_overlap,
        )
    )
    k_i, nc_i, seed_i = int(k_heads), int(n_controls), int(seed)
    n_total = len(clean_all)

    ss = np.random.SeedSequence(seed_i)
    s_split, s_null, s_boot_suff, s_boot_nec, s_tok = ss.spawn(5)
    perm = np.random.default_rng(s_split).permutation(n_total).tolist()
    n_train = max(1, min(n_total - 1, int(round(n_total * float(train_frac)))))
    train_idx, eval_idx = perm[:n_train], perm[n_train:]

    tr_clean = [clean_all[i] for i in train_idx]
    tr_corrupt = [corrupt_all[i] for i in train_idx]
    tr_res = _subset_resolved(work_res, train_idx)
    ev_clean = [clean_all[i] for i in eval_idx]
    ev_corrupt = [corrupt_all[i] for i in eval_idx]
    ev_res = _subset_resolved(work_res, eval_idx)

    uniq_real, t_map_all, f_map_all, null_vocab_draws = _call_sample_random_vocab_tuples(
        h.vocab_size,
        work_res.target_ids,
        work_res.foil_ids,
        0 if is_exploratory else nc_i,
        np.random.default_rng(s_tok),
    )
    all_cols = sorted(set(uniq_real) | {tok for u in null_vocab_draws for tok in u})
    col_to_pos = {tok: idx for idx, tok in enumerate(all_cols)}
    cols_t = torch.tensor(all_cols, dtype=torch.long)

    train_sha, tr_gap, chosen_coords, circuit_entries, null_token_circuits = _discover_train_circuit(
        h,
        tr_clean=tr_clean,
        tr_corrupt=tr_corrupt,
        tr_res=tr_res,
        tr_pos=eff_pos,
        attn_layers=attn_layers,
        all_heads=all_heads,
        discovery=discovery,
        k_i=k_i,
        cols_t=cols_t,
        col_to_pos=col_to_pos,
        tr_tmap=[t_map_all[i] for i in train_idx],
        tr_fmap=[f_map_all[i] for i in train_idx],
        null_vocab_draws=null_vocab_draws,
    )

    ev = _verify_eval_circuit_and_nulls(
        h,
        ev_clean=ev_clean,
        ev_corrupt=ev_corrupt,
        ev_res=ev_res,
        ev_pos=eff_pos,
        attn_layers=attn_layers,
        chosen_coords=chosen_coords,
        null_token_circuits=null_token_circuits,
        null_vocab_draws=null_vocab_draws,
        cols_t=cols_t,
        col_to_pos=col_to_pos,
        ev_tmap=[t_map_all[i] for i in eval_idx],
        ev_fmap=[f_map_all[i] for i in eval_idx],
        nc_i=nc_i,
        is_exploratory=is_exploratory,
        s_null=s_null,
        s_boot_suff=s_boot_suff,
        s_boot_nec=s_boot_nec,
        warnings=warnings,
    )

    comp_res = _circuit_compile_check(h, chosen_coords, ev_clean) if compile_check else None
    layer_counts = Counter(L for L, _ in chosen_coords)
    layer_card_str = {f"L{L}": int(layer_counts[L]) for L in sorted(layer_counts)}
    suff_str = "n/a" if ev["ev_suff_rec"] is None else f"{ev['ev_suff_rec']:+.3f}"
    nec_str = "n/a" if ev["ev_nec_drop"] is None else f"{ev['ev_nec_drop']:+.3f}"
    if is_exploratory:
        caveat = (
            f"Exploratory circuit discovery ({discovery}, k_heads={k_i}) over {n_total} prompt pair(s) "
            f"({n_train} TRAIN / {len(eval_idx)} EVAL) on {h.name} ({h.dtype}): sufficiency recovery {suff_str}, "
            f"necessity drop {nec_str}; empirical p-values are omitted due to allow_overlap=True. {EXPLORATORY}"
        )
    else:
        caveat = (
            f"Train/eval-split circuit discovery ({discovery}, k_heads={k_i}) over {n_total} prompt pair(s) "
            f"({n_train} TRAIN / {len(eval_idx)} EVAL) on {h.name} ({h.dtype}). On disjoint EVAL: sufficiency recovery "
            f"{suff_str} (p={ev['p_suff']:.3g}; p_circuits={ev['p_suff_circ']:.3g} across "
            f"{ev['n_unique_null_circuits']} unique circuits, p_tokens={ev['p_suff_tok']:.3g}), necessity drop "
            f"{nec_str} (p={ev['p_nec']:.3g}; p_circuits={ev['p_nec_circ']:.3g}, p_tokens={ev['p_nec_tok']:.3g}) "
            f"for cardinality {layer_card_str}. {EXPLORATORY}"
        )

    return CircuitResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode="circuit",
        discovery=discovery,
        k_heads=k_i,
        train_frac=float(train_frac),
        n_prompts=n_total,
        n_train=n_train,
        n_eval=len(eval_idx),
        train_effective_positions=eff_pos,
        eval_effective_positions=eff_pos,
        train_split_sha256=train_sha,
        eval_split_sha256=ev["eval_sha"],
        prompts=clean_all,
        corrupt_prompts=corrupt_all,
        target_ids=work_res.target_ids,
        foil_ids=work_res.foil_ids,
        target_tokens=work_res.target_tokens,
        foil_tokens=work_res.foil_tokens,
        circuit_heads=circuit_entries,
        layer_cardinality=layer_card_str,
        train_baseline_gap=tr_gap,
        eval_clean_logit_diff=ev["ev_clean_ld"],
        eval_corrupt_logit_diff=ev["ev_corrupt_ld"],
        eval_baseline_gap=ev["ev_gap"],
        eval_baseline_kl=ev["ev_base_kl"],
        eval_sufficiency_delta=ev["ev_suff_delta"],
        eval_sufficiency_recovery=ev["ev_suff_rec"],
        eval_sufficiency_kl_to_clean=ev["ev_suff_kl"],
        eval_sufficiency_kl_recovery=ev["ev_suff_kl_rec"],
        eval_sufficiency_ci_95=ev["ev_suff_ci"],
        eval_necessity_delta=ev["ev_nec_delta"],
        eval_necessity_drop=ev["ev_nec_drop"],
        eval_necessity_kl=ev["ev_nec_kl"],
        eval_necessity_kl_fraction=ev["ev_nec_kl_frac"],
        eval_necessity_ci_95=ev["ev_nec_ci"],
        control_sufficiency_scores=ev["ctrl_suff_scores"],
        control_necessity_scores=ev["ctrl_nec_scores"],
        rank_sufficiency=ev["rank_suff"],
        p_sufficiency=ev["p_suff"],
        rank_necessity=ev["rank_nec"],
        p_necessity=ev["p_nec"],
        compile_check=comp_res,
        n_controls=0 if is_exploratory else min(nc_i, ev["n_unique_null_circuits"], len(ev["tok_suff_deltas"])),
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        n_unique_null_circuits=ev["n_unique_null_circuits"],
        null_circuit_capacity=ev["null_circuit_capacity"],
        p_sufficiency_vs_random_circuits=ev["p_suff_circ"],
        p_necessity_vs_random_circuits=ev["p_nec_circ"],
        p_sufficiency_vs_random_tokens=ev["p_suff_tok"],
        p_necessity_vs_random_tokens=ev["p_nec_tok"],
        token_null_sufficiency_deltas=ev["tok_suff_deltas"],
        token_null_necessity_deltas=ev["tok_nec_deltas"],
        exploratory=is_exploratory,
        n_controls_requested=nc_i,
    )
