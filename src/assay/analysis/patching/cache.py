"""Shared counterfactual caching, unit-patching execution, deduplication, and null-sampling helpers."""

from __future__ import annotations

import itertools
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from assay.core.engine import kl_rows
from assay.core.hooks import HeadIntervention, intervene, suspended
from assay.core.model import ModelHandle

from .dla import _needs_unpadded_single_batches
from .presets import ResolvedTokenPairs, resolve_target_foil_ids


@dataclass
class _ChunkBatch:
    indices: list[int]
    batch: dict[str, torch.Tensor]
    mask: torch.Tensor
    last_pos: torch.Tensor


@dataclass
class _CachedRun:
    chunks: list[_ChunkBatch]
    logits_last: torch.Tensor  # [N, vocab] float64 CPU
    logprobs_last: torch.Tensor  # [N, vocab] float64 CPU
    per_prompt_ld: np.ndarray  # [N] float64
    heads: list[dict[int, torch.Tensor]]  # per-chunk {L: [B, T, H, d_h]} native dtype CPU
    mlp: list[dict[int, torch.Tensor]]  # per-chunk {L: [B, T, d_model]} native dtype CPU
    resid: list[dict[int, torch.Tensor]]  # per-chunk {L: [B, T, d_model]} native dtype CPU


def _validate_pair_prompts(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    positions: str = "auto",
) -> tuple[list[str], list[str], ResolvedTokenPairs, str, list[str]]:
    if isinstance(clean_prompts, (str, bytes)) or isinstance(corrupt_prompts, (str, bytes)):
        raise TypeError("clean_prompts and corrupt_prompts must be sequences of strings, not bare strings")
    clean = list(clean_prompts)
    corrupt = list(corrupt_prompts)
    if not clean or len(clean) != len(corrupt):
        raise ValueError(
            f"clean_prompts ({len(clean)}) and corrupt_prompts ({len(corrupt)}) must be non-empty and equal length"
        )
    if any(not isinstance(p, str) or not p.strip() for p in clean + corrupt):
        raise ValueError("all clean_prompts and corrupt_prompts must be non-empty strings")
    if positions not in ("auto", "all", "last"):
        raise ValueError(f"positions must be 'auto', 'all', or 'last', got {positions!r}")
    if h.adapter.loop_steps > 1:
        raise ValueError(f"patching does not support looped models (loop_steps={h.adapter.loop_steps})")

    resolved = resolve_target_foil_ids(h, target_tokens, foil_tokens)
    if len(resolved.target_ids) != len(clean):
        raise ValueError(
            f"prompts ({len(clean)}) and target/foil tokens ({len(resolved.target_ids)}) must have equal length"
        )

    clean_lens = [int(h.model_inputs([p])["attention_mask"].sum()) for p in clean]
    corrupt_lens = [int(h.model_inputs([p])["attention_mask"].sum()) for p in corrupt]
    aligned = clean_lens == corrupt_lens
    warnings = list(resolved.warnings)
    if positions == "all":
        if not aligned:
            raise ValueError(
                "positions='all' requires each clean/corrupt pair to have equal token length; pass positions='last' "
                "or positions='auto' for unequal-length pairs"
            )
        eff_pos = "all"
    elif positions == "last":
        eff_pos = "last"
    else:
        if aligned:
            eff_pos = "all"
        else:
            eff_pos = "last"
            warnings.append(
                "clean and corrupt prompts have unequal token lengths on at least one pair; automatically patching "
                "at the final real token position ('last')."
            )
    return clean, corrupt, resolved, eff_pos, warnings


def _build_chunks(h: ModelHandle, prompts: Sequence[str], *, force_single: bool = False) -> list[_ChunkBatch]:
    n = len(prompts)
    groups = [[i] for i in range(n)] if (force_single or _needs_unpadded_single_batches(h, prompts)) else [list(range(n))]
    out: list[_ChunkBatch] = []
    for idxs in groups:
        sub = [prompts[i] for i in idxs]
        batch = h.model_inputs(sub)
        mask = batch["attention_mask"].bool().cpu()
        last_pos = torch.tensor(
            [int(torch.nonzero(mask[b], as_tuple=False)[-1]) for b in range(len(idxs))],
            dtype=torch.long,
        )
        out.append(_ChunkBatch(indices=idxs, batch=batch, mask=mask, last_pos=last_pos))
    return out


def _capture_cached_run(
    h: ModelHandle,
    chunks: list[_ChunkBatch],
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    *,
    head_layers: Sequence[int] = (),
    mlp_layers: Sequence[int] = (),
    resid_layers: Sequence[int] = (),
) -> _CachedRun:
    n_total = sum(len(c.indices) for c in chunks)
    logits_all = torch.empty((n_total, h.vocab_size), dtype=torch.float64)
    heads_chunks: list[dict[int, torch.Tensor]] = []
    mlp_chunks: list[dict[int, torch.Tensor]] = []
    resid_chunks: list[dict[int, torch.Tensor]] = []
    head_dims = {L: (h.adapter.n_heads(L), h.adapter.head_dim(L)) for L in head_layers}

    for chunk in chunks:
        B = len(chunk.indices)
        ar = torch.arange(B, dtype=torch.long)
        cap_h: dict[int, torch.Tensor] = {}
        cap_m: dict[int, torch.Tensor] = {}
        cap_r: dict[int, torch.Tensor] = {}
        handles = []

        def _mk_h(L: int, nh: int, hd: int, dst: dict[int, torch.Tensor]):
            def fn(module, args):
                if args:
                    x = args[0].detach().cpu()
                    if x.dim() == 2:
                        x = x.unsqueeze(0)
                    dst[L] = x.reshape(x.shape[0], x.shape[1], nh, hd)

            return fn

        def _mk_post(L: int, dst: dict[int, torch.Tensor]):
            def fn(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                t = out.detach().cpu()
                if t.dim() == 2:
                    t = t.unsqueeze(0)
                dst[L] = t

            return fn

        try:
            for L in head_layers:
                nh, hd = head_dims[L]
                handles.append(h.adapter.o_proj(L).register_forward_pre_hook(_mk_h(L, nh, hd, cap_h)))
            for L in mlp_layers:
                handles.append(h.adapter.mlp(L).register_forward_hook(_mk_post(L, cap_m)))
            for L in resid_layers:
                handles.append(h.adapter.layer(L).register_forward_hook(_mk_post(L, cap_r)))
            with suspended(h), torch.no_grad():
                logits = h.model(**chunk.batch, use_cache=False).logits.detach().double().cpu()
        finally:
            for hd_h in handles:
                hd_h.remove()

        lg_last = logits[ar, chunk.last_pos]
        for b_i, orig_i in enumerate(chunk.indices):
            logits_all[orig_i] = lg_last[b_i]
        heads_chunks.append(cap_h)
        mlp_chunks.append(cap_m)
        resid_chunks.append(cap_r)

    lp_all = torch.log_softmax(logits_all, dim=-1)
    ld = np.array(
        [float(logits_all[i, target_ids[i]] - logits_all[i, foil_ids[i]]) for i in range(n_total)],
        dtype=np.float64,
    )
    return _CachedRun(
        chunks=chunks,
        logits_last=logits_all,
        logprobs_last=lp_all,
        per_prompt_ld=ld,
        heads=heads_chunks,
        mlp=mlp_chunks,
        resid=resid_chunks,
    )


def _dedup_observation_pairs(
    clean: Sequence[str],
    corrupt: Sequence[str],
    resolved: ResolvedTokenPairs,
) -> tuple[list[int], int]:
    """Return ``(first_seen_unique_indices, n_duplicates)`` keyed by canonical ``(clean, corrupt, target_id, foil_id)``."""
    seen: set[tuple[str, str, int, int]] = set()
    uniq_idx: list[int] = []
    for idx in range(len(clean)):
        key = (
            clean[idx].strip(),
            corrupt[idx].strip(),
            int(resolved.target_ids[idx]),
            int(resolved.foil_ids[idx]),
        )
        if key not in seen:
            seen.add(key)
            uniq_idx.append(idx)
    return uniq_idx, len(clean) - len(uniq_idx)


def _subset_resolved(resolved: ResolvedTokenPairs, indices: Sequence[int]) -> ResolvedTokenPairs:
    idx_list = [int(i) for i in indices]
    return ResolvedTokenPairs(
        target_ids=[resolved.target_ids[i] for i in idx_list],
        foil_ids=[resolved.foil_ids[i] for i in idx_list],
        target_tokens=[resolved.target_tokens[i] for i in idx_list],
        foil_tokens=[resolved.foil_tokens[i] for i in idx_list],
        n_multi_token_fallbacks=resolved.n_multi_token_fallbacks,
        warnings=list(resolved.warnings),
    )


def _sample_random_vocab_tuples(
    vocab_size: int,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int], list[int], list[list[int]]]:
    """Sample ``n_draws`` random vocabulary tuples preserving exact target/foil token equivalence classes.

    Draws tuples of length ``m = len(uniq_real)`` without replacement from ``{0..V-1} \\ uniq_real`` (falling back to
    ``{0..V-1}`` with ``U^(b) != uniq_real`` only when ``V < 2 * m``).
    """
    uniq_real = list(dict.fromkeys([int(t) for t in target_ids] + [int(f) for f in foil_ids]))
    m_u = len(uniq_real)
    tok_to_cls = {tid: idx for idx, tid in enumerate(uniq_real)}
    t_map = [tok_to_cls[int(tid)] for tid in target_ids]
    f_map = [tok_to_cls[int(fid)] for fid in foil_ids]
    if n_draws <= 0 or m_u == 0:
        return uniq_real, t_map, f_map, []

    real_set = set(uniq_real)
    disjoint_pool = [v for v in range(int(vocab_size)) if v not in real_set]
    use_full_vocab = len(disjoint_pool) < m_u
    pool = list(range(int(vocab_size))) if use_full_vocab else disjoint_pool
    if len(pool) < m_u:
        return uniq_real, t_map, f_map, []

    real_tup = tuple(uniq_real)
    max_ordered = math.perm(len(pool), m_u) - (1 if use_full_vocab else 0)
    b_eff = min(int(n_draws), max_ordered)
    if b_eff <= 0:
        return uniq_real, t_map, f_map, []

    if max_ordered <= max(b_eff * 4, 256):
        all_tups = [t for t in itertools.permutations(pool, m_u) if t != real_tup]
        pick = rng.permutation(len(all_tups))[:b_eff]
        return uniq_real, t_map, f_map, [list(all_tups[int(i)]) for i in pick]

    seen_tups: set[tuple[int, ...]] = {real_tup}
    draws: list[list[int]] = []
    pool_arr = np.asarray(pool, dtype=np.int64)
    while len(draws) < b_eff:
        cand = tuple(int(x) for x in rng.choice(pool_arr, size=m_u, replace=False))
        if cand in seen_tups:
            continue
        seen_tups.add(cand)
        draws.append(list(cand))
    return uniq_real, t_map, f_map, draws


def _call_sample_random_vocab_tuples(
    vocab_size: int,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int], list[int], list[list[int]]]:
    """Dispatch through ``assay.analysis.patching._sample_random_vocab_tuples`` for monkeypatch compatibility."""
    pkg = sys.modules.get("assay.analysis.patching")
    fn = getattr(pkg, "_sample_random_vocab_tuples", _sample_random_vocab_tuples)
    return fn(vocab_size, target_ids, foil_ids, n_draws, rng)


def _sample_unique_matched_circuits(
    h: ModelHandle,
    chosen_coords: Sequence[tuple[int, int]],
    n_controls: int,
    rng_null: np.random.Generator,
    warnings: list[str],
    *,
    context_label: str = "discovered circuit",
) -> tuple[list[list[tuple[int, int]]], int]:
    """Sample up to ``min(n_controls, null_circuit_capacity)`` strictly unique matched-layer circuits."""
    layer_counts = Counter(L for L, _ in chosen_coords)
    chosen_by_layer = {L: {hd for L2, hd in chosen_coords if L2 == L} for L in layer_counts}
    sorted_layers = sorted(layer_counts)
    chosen_sorted = tuple(sorted((int(L), int(hd)) for L, hd in chosen_coords))

    raw_capacity = 1
    self_in_pool = True
    layer_specs: list[tuple[int, int, list[int], list[int], bool]] = []
    for L in sorted_layers:
        cnt = int(layer_counts[L])
        nh = h.adapter.n_heads(L)
        outside = [hd for hd in range(nh) if hd not in chosen_by_layer[L]]
        inside = sorted(chosen_by_layer[L])
        if len(outside) >= cnt:
            raw_capacity *= math.comb(len(outside), cnt)
            self_in_pool = False
            layer_specs.append((L, cnt, outside, inside, False))
        else:
            if n_controls > 0:
                warnings.append(
                    f"Layer {L} has only {len(outside)} head(s) outside the {context_label} (need {cnt}); "
                    "matched-cardinality null circuits partially overlap on that layer."
                )
            need_more = cnt - len(outside)
            raw_capacity *= math.comb(len(inside), need_more)
            if len(outside) > 0:
                self_in_pool = False
            layer_specs.append((L, need_more, outside, inside, True))

    null_circuit_capacity = max(0, raw_capacity - (1 if self_in_pool else 0))
    if n_controls <= 0 or null_circuit_capacity == 0:
        if n_controls > 0 and null_circuit_capacity == 0:
            warnings.append(
                f"Matched-cardinality null circuit pool has 0 distinct non-self circuit(s) "
                f"(requested n_controls={n_controls}); empirical p defaults to 1.0."
            )
        return [], null_circuit_capacity

    target_n = min(int(n_controls), null_circuit_capacity)
    if null_circuit_capacity <= max(target_n * 8, 512):
        per_layer_choices: list[list[list[tuple[int, int]]]] = []
        for L, sub_cnt, outside, inside, partial_overlap in layer_specs:
            if not partial_overlap:
                opts = [[(L, hd) for hd in comb] for comb in itertools.combinations(outside, sub_cnt)]
            else:
                opts = [
                    [(L, hd) for hd in sorted(outside + list(extra))]
                    for extra in itertools.combinations(inside, sub_cnt)
                ]
            per_layer_choices.append(opts)

        all_circuits: list[list[tuple[int, int]]] = []
        for prod in itertools.product(*per_layer_choices):
            flat = [coord for grp in prod for coord in grp]
            if tuple(sorted(flat)) != chosen_sorted:
                all_circuits.append(flat)
        perm_idx = rng_null.permutation(len(all_circuits))[:target_n]
        sampled = [all_circuits[int(i)] for i in perm_idx]
    else:
        seen_circuits: set[tuple[tuple[int, int], ...]] = {chosen_sorted}
        sampled = []
        while len(sampled) < target_n:
            cand_coords: list[tuple[int, int]] = []
            for L, sub_cnt, outside, inside, partial_overlap in layer_specs:
                if not partial_overlap:
                    picked = [int(x) for x in rng_null.choice(outside, size=sub_cnt, replace=False)]
                else:
                    extra = [int(x) for x in rng_null.choice(inside, size=sub_cnt, replace=False)]
                    picked = outside + extra
                cand_coords.extend((L, hd) for hd in sorted(picked))
            key = tuple(sorted(cand_coords))
            if key in seen_circuits:
                continue
            seen_circuits.add(key)
            sampled.append(cand_coords)

    if len(sampled) < n_controls:
        warnings.append(
            f"Matched-cardinality null circuit pool collapsed to {len(sampled)} unique circuit(s) across "
            f"{n_controls} requested draws (combinatorial pool capacity={null_circuit_capacity}); "
            f"sampled strictly without replacement (smallest attainable empirical p={1.0 / (len(sampled) + 1):.3g})."
        )
    return sampled, null_circuit_capacity


def _eval_patched_units_with_cols(
    h: ModelHandle,
    dst_run: _CachedRun,
    src_run: _CachedRun,
    *,
    granularity: str,
    units: Sequence[tuple[int, int] | int],
    effective_positions: str,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    lp_clean: torch.Tensor,
    extra_cols: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run ``dst_run`` while patching ``units`` from ``src_run``; optionally slice ``extra_cols`` from ``logits_last``."""
    n_total = len(target_ids)
    logits_out = torch.empty((n_total, h.vocab_size), dtype=torch.float64)

    for c_idx, (dst_c, src_c) in enumerate(zip(dst_run.chunks, src_run.chunks)):
        B = len(dst_c.indices)
        ar = torch.arange(B, dtype=torch.long)

        if granularity == "head":
            ivs: list[HeadIntervention] = []
            for item in units:
                assert isinstance(item, tuple)
                L, hd = item
                z_src = src_run.heads[c_idx][L]  # [B, T_src, n_heads, head_dim]
                if effective_positions == "all":
                    rep = z_src[:, :, hd, :]
                    pos = None
                else:
                    rep = z_src[ar, src_c.last_pos, hd, :]
                    pos = [-1]
                ivs.append(HeadIntervention(layer=L, head=hd, mode="patch", replacement=rep, positions=pos))
            with intervene(h, ivs), torch.no_grad():
                logits = h.model(**dst_c.batch, use_cache=False).logits.detach().double().cpu()
        else:
            handles = []
            src_map = src_run.mlp[c_idx] if granularity == "mlp" else src_run.resid[c_idx]

            def _mk_replace_hook(src_t: torch.Tensor, src_lp: torch.Tensor, dst_lp: torch.Tensor):
                def fn(module, args, output):
                    is_tup = isinstance(output, tuple)
                    hs = output[0] if is_tup else output
                    rep = src_t.to(device=hs.device, dtype=hs.dtype)
                    if effective_positions == "all":
                        new_hs = rep
                    else:
                        new_hs = hs.clone()
                        b_ar = torch.arange(hs.shape[0], device=hs.device)
                        new_hs[b_ar, dst_lp.to(hs.device)] = rep[b_ar, src_lp.to(hs.device)]
                    return (new_hs,) + tuple(output[1:]) if is_tup else new_hs

                return fn

            try:
                for item in units:
                    L = int(item) if not isinstance(item, tuple) else int(item[0])
                    mod = h.adapter.mlp(L) if granularity == "mlp" else h.adapter.layer(L)
                    handles.append(
                        mod.register_forward_hook(
                            _mk_replace_hook(src_map[L], src_c.last_pos, dst_c.last_pos),
                            prepend=True,
                        )
                    )
                with torch.no_grad():
                    logits = h.model(**dst_c.batch, use_cache=False).logits.detach().double().cpu()
            finally:
                for hd_h in handles:
                    hd_h.remove()

        lg_last = logits[ar, dst_c.last_pos]
        for b_i, orig_i in enumerate(dst_c.indices):
            logits_out[orig_i] = lg_last[b_i]

    lp_patched = torch.log_softmax(logits_out, dim=-1)
    per_kl = kl_rows(lp_clean, lp_patched).numpy().astype(np.float64)
    per_ld = np.array(
        [float(logits_out[i, target_ids[i]] - logits_out[i, foil_ids[i]]) for i in range(n_total)],
        dtype=np.float64,
    )
    sliced = logits_out[:, extra_cols].numpy().copy() if extra_cols is not None else None
    return per_ld, per_kl, sliced


def _eval_patched_units(
    h: ModelHandle,
    dst_run: _CachedRun,
    src_run: _CachedRun,
    *,
    granularity: str,
    units: Sequence[tuple[int, int] | int],
    effective_positions: str,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    lp_clean: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``dst_run`` while patching ``units`` from ``src_run``; return ``(per_prompt_ld, per_prompt_kl_to_clean)``."""
    per_ld, per_kl, _ = _eval_patched_units_with_cols(
        h,
        dst_run,
        src_run,
        granularity=granularity,
        units=units,
        effective_positions=effective_positions,
        target_ids=target_ids,
        foil_ids=foil_ids,
        lp_clean=lp_clean,
        extra_cols=None,
    )
    return per_ld, per_kl


def _resolve_patch_layers(h: ModelHandle, granularity: str, layers: Sequence[int] | int | None) -> list[int]:
    if layers is None:
        return h.adapter.attn_layers() if granularity == "head" else list(range(h.n_layers))
    if isinstance(layers, (int, np.integer)) and not isinstance(layers, bool):
        raw = [int(layers)]
    elif isinstance(layers, Sequence) and not isinstance(layers, (str, bytes)):
        raw = []
        for x in layers:
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                raise TypeError(f"layer index must be an int, got {type(x).__name__}")
            raw.append(int(x))
    else:
        raise TypeError(f"layers must be None, int, or sequence of ints, got {type(layers).__name__}")
    out = list(dict.fromkeys(raw))
    if not out:
        raise ValueError("layers must be non-empty")
    for L in out:
        if not 0 <= L < h.n_layers:
            raise IndexError(f"layer {L} out of range [0, {h.n_layers})")
        if granularity == "head":
            h.adapter.o_proj(L)
    return out
