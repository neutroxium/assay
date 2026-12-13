"""First-order Attribution Patching (AtP) with zero-param-grad autograd and causal faithfulness checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.engine import kl_rows
from assay.core.hooks import suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe, spearman_rho

from ..audit import EXPLORATORY, check_finite
from .cache import (
    _build_chunks,
    _CachedRun,
    _capture_cached_run,
    _eval_patched_units,
    _resolve_patch_layers,
    _validate_pair_prompts,
)
from .dla import _needs_unpadded_single_batches


def _pearson_r(x: Sequence[float], y: Sequence[float]) -> float | None:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ax.size != ay.size:
        return None
    dx = ax - ax.mean()
    dy = ay - ay.mean()
    den = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
    if den <= 0.0 or not math.isfinite(den):
        return None
    return float(max(-1.0, min(1.0, float((dx * dy).sum()) / den)))


def _compute_atp_scores(
    h: ModelHandle,
    clean_run: _CachedRun,
    corrupt_run: _CachedRun,
    *,
    attn_layers: Sequence[int],
    mlp_layers: Sequence[int],
    mode: str,
    effective_positions: str,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute first-order AtP delta-logit-diff scores for all heads and MLPs with zero parameter-grad memory.

    Uses zero-perturbation leaf tensors ``delta_u`` injected via hooks and ``torch.autograd.grad(obj, leaves)``
    while all model parameters have ``requires_grad_(False)`` (restored unconditionally in ``finally:``).
    """
    dst_run, src_run = (corrupt_run, clean_run) if mode == "denoise" else (clean_run, corrupt_run)
    sign = 1.0 if mode == "denoise" else -1.0
    n_total = len(target_ids)
    n_layers = h.n_layers
    n_heads = h.n_heads if attn_layers else 0
    head_deltas = np.zeros((n_layers, n_heads), dtype=np.float64)
    mlp_deltas = np.zeros(n_layers, dtype=np.float64)

    params = list(h.model.parameters())
    saved_rg = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)

        for c_idx, (dst_c, src_c) in enumerate(zip(dst_run.chunks, src_run.chunks)):
            B = len(dst_c.indices)
            ar = torch.arange(B, dtype=torch.long)
            deltas_h: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            deltas_m: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            handles = []

            def _mk_h_leaf(L: int, store_d: dict[int, tuple[torch.Tensor, torch.Tensor]]):
                def fn(module, args):
                    if not args:
                        return None
                    x = args[0]
                    d = torch.zeros_like(x, requires_grad=True)
                    store_d[L] = (x.detach(), d)
                    return (x + d,) + tuple(args[1:])

                return fn

            def _mk_m_leaf(L: int, store_d: dict[int, tuple[torch.Tensor, torch.Tensor]]):
                def fn(module, args, output):
                    is_t = isinstance(output, tuple)
                    x = output[0] if is_t else output
                    d = torch.zeros_like(x, requires_grad=True)
                    store_d[L] = (x.detach(), d)
                    y = x + d
                    return (y,) + tuple(output[1:]) if is_t else y

                return fn

            try:
                for L in attn_layers:
                    handles.append(h.adapter.o_proj(L).register_forward_pre_hook(_mk_h_leaf(L, deltas_h)))
                for L in mlp_layers:
                    handles.append(h.adapter.mlp(L).register_forward_hook(_mk_m_leaf(L, deltas_m)))

                with suspended(h), torch.enable_grad():
                    logits = h.model(**dst_c.batch, use_cache=False).logits
                    lg_last = logits[ar.to(logits.device), dst_c.last_pos.to(logits.device)]
                    terms = [
                        lg_last[b_i, target_ids[orig_i]] - lg_last[b_i, foil_ids[orig_i]]
                        for b_i, orig_i in enumerate(dst_c.indices)
                    ]
                    obj = torch.stack(terms).sum() / float(n_total)
                    h_list = list(attn_layers)
                    m_list = list(mlp_layers)
                    leaves = [deltas_h[L][1] for L in h_list] + [deltas_m[L][1] for L in m_list]
                    grads = torch.autograd.grad(obj, leaves, allow_unused=True)
            finally:
                for hd_h in handles:
                    hd_h.remove()

            n_h_layers = len(attn_layers)
            for idx_l, L in enumerate(attn_layers):
                g_raw = grads[idx_l]
                if g_raw is None:
                    continue
                nh = h.adapter.n_heads(L)
                hd = h.adapter.head_dim(L)
                g_cpu = g_raw.detach().double().cpu()
                x_dst = deltas_h[L][0].double().cpu()
                if g_cpu.dim() == 2:
                    g_cpu = g_cpu.unsqueeze(0)
                    x_dst = x_dst.unsqueeze(0)
                g_4d = g_cpu.reshape(B, -1, nh, hd)
                dst_4d = x_dst.reshape(B, -1, nh, hd)
                src_4d = src_run.heads[c_idx][L].double()
                if effective_positions == "all":
                    diff = src_4d - dst_4d
                    contrib = (g_4d * diff).sum(dim=(0, 1, 3))  # [nh]
                else:
                    g_last = g_4d[ar, dst_c.last_pos]  # [B, nh, hd]
                    diff_last = src_4d[ar, src_c.last_pos] - dst_4d[ar, dst_c.last_pos]
                    contrib = (g_last * diff_last).sum(dim=(0, 2))  # [nh]
                head_deltas[L, :nh] += sign * contrib.numpy()

            for idx_m, L in enumerate(mlp_layers):
                g_raw = grads[n_h_layers + idx_m]
                if g_raw is None:
                    continue
                g_cpu = g_raw.detach().double().cpu()
                x_dst = deltas_m[L][0].double().cpu()
                if g_cpu.dim() == 2:
                    g_cpu = g_cpu.unsqueeze(0)
                    x_dst = x_dst.unsqueeze(0)
                x_src = src_run.mlp[c_idx][L].double()
                if effective_positions == "all":
                    diff = x_src - x_dst
                    val = float((g_cpu * diff).sum())
                else:
                    g_last = g_cpu[ar, dst_c.last_pos]
                    diff_last = x_src[ar, src_c.last_pos] - x_dst[ar, dst_c.last_pos]
                    val = float((g_last * diff_last).sum())
                mlp_deltas[L] += sign * val
    finally:
        for p, rg in zip(params, saved_rg):
            p.requires_grad_(rg)

    return head_deltas, mlp_deltas


def _compute_atp_head_scores_multi_vocab(
    h: ModelHandle,
    clean_run: _CachedRun,
    corrupt_run: _CachedRun,
    *,
    attn_layers: Sequence[int],
    mode: str,
    effective_positions: str,
    target_id_lists: Sequence[Sequence[int]],
    foil_id_lists: Sequence[Sequence[int]],
) -> np.ndarray:
    """Compute first-order AtP head delta scores across ``M`` target/foil vocab contrasts in ONE forward pass per chunk."""
    m_vocab = len(target_id_lists)
    if m_vocab == 0:
        return np.zeros((0, h.n_layers, h.n_heads if attn_layers else 0), dtype=np.float64)
    dst_run, src_run = (corrupt_run, clean_run) if mode == "denoise" else (clean_run, corrupt_run)
    sign = 1.0 if mode == "denoise" else -1.0
    n_total = len(target_id_lists[0])
    n_layers = h.n_layers
    n_heads = h.n_heads if attn_layers else 0
    head_deltas = np.zeros((m_vocab, n_layers, n_heads), dtype=np.float64)

    params = list(h.model.parameters())
    saved_rg = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)

        for c_idx, (dst_c, src_c) in enumerate(zip(dst_run.chunks, src_run.chunks)):
            B = len(dst_c.indices)
            ar = torch.arange(B, dtype=torch.long)
            deltas_h: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            handles = []

            def _mk_h_leaf(L: int, store_d: dict[int, tuple[torch.Tensor, torch.Tensor]]):
                def fn(module, args):
                    if not args:
                        return None
                    x = args[0]
                    d = torch.zeros_like(x, requires_grad=True)
                    store_d[L] = (x.detach(), d)
                    return (x + d,) + tuple(args[1:])

                return fn

            try:
                for L in attn_layers:
                    handles.append(h.adapter.o_proj(L).register_forward_pre_hook(_mk_h_leaf(L, deltas_h)))

                with suspended(h), torch.enable_grad():
                    logits = h.model(**dst_c.batch, use_cache=False).logits
                    lg_last = logits[ar.to(logits.device), dst_c.last_pos.to(logits.device)]
                    h_list = list(attn_layers)
                    leaves = [deltas_h[L][1] for L in h_list]
                    grads_per_vocab: list[tuple[torch.Tensor | None, ...]] = []
                    for m_idx in range(m_vocab):
                        t_ids_m = target_id_lists[m_idx]
                        f_ids_m = foil_id_lists[m_idx]
                        terms = [
                            lg_last[b_i, t_ids_m[orig_i]] - lg_last[b_i, f_ids_m[orig_i]]
                            for b_i, orig_i in enumerate(dst_c.indices)
                        ]
                        obj = torch.stack(terms).sum() / float(n_total)
                        grads = torch.autograd.grad(
                            obj,
                            leaves,
                            retain_graph=(m_idx < m_vocab - 1),
                            allow_unused=True,
                        )
                        grads_per_vocab.append(grads)
            finally:
                for hd_h in handles:
                    hd_h.remove()

            for idx_l, L in enumerate(attn_layers):
                nh = h.adapter.n_heads(L)
                hd = h.adapter.head_dim(L)
                x_dst = deltas_h[L][0].double().cpu()
                if x_dst.dim() == 2:
                    x_dst = x_dst.unsqueeze(0)
                dst_4d = x_dst.reshape(B, -1, nh, hd)
                src_4d = src_run.heads[c_idx][L].double()
                diff_4d = (
                    (src_4d - dst_4d)
                    if effective_positions == "all"
                    else (src_4d[ar, src_c.last_pos] - dst_4d[ar, dst_c.last_pos])
                )
                for m_idx in range(m_vocab):
                    g_raw = grads_per_vocab[m_idx][idx_l]
                    if g_raw is None:
                        continue
                    g_cpu = g_raw.detach().double().cpu()
                    if g_cpu.dim() == 2:
                        g_cpu = g_cpu.unsqueeze(0)
                    g_4d = g_cpu.reshape(B, -1, nh, hd)
                    if effective_positions == "all":
                        contrib = (g_4d * diff_4d).sum(dim=(0, 1, 3))
                    else:
                        g_last = g_4d[ar, dst_c.last_pos]
                        contrib = (g_last * diff_4d).sum(dim=(0, 2))
                    head_deltas[m_idx, L, :nh] += sign * contrib.numpy()
    finally:
        for p, rg in zip(params, saved_rg):
            p.requires_grad_(rg)

    return head_deltas


@dataclass(frozen=True)
class AtPVerificationEntry:
    """Comparison of first-order AtP prediction vs exact causal activation patching for one head."""

    layer: int
    head: int
    ref: str
    is_top: bool
    atp_delta: float
    atp_recovery: float | None
    causal_delta: float
    causal_recovery: float | None
    abs_error: float
    kl_to_clean: float


@dataclass(frozen=True)
class AtPResult:
    """First-order Attribution Patching (AtP) with mandatory empirical causal faithfulness verification."""

    model: str
    family: str
    dtype: str
    patch_mode: str
    direction: str
    effective_positions: str
    n_prompts: int
    n_layers: int
    n_heads: int
    attn_layers: list[int]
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
    head_scores: list[list[float]]
    head_recoveries: list[list[float]] | None
    mlp_scores: list[float]
    mlp_recoveries: list[float] | None
    top_heads: list[AtPVerificationEntry]
    control_heads: list[AtPVerificationEntry]
    faithfulness_spearman_rho: float | None
    faithfulness_pearson_r: float | None
    faithfulness_max_abs_err: float
    faithfulness_passed: bool
    verify_top_k: int
    n_controls: int
    n_controls_requested: int
    seed: int
    warnings: list[str]
    caveat: str
    preset: str = "custom"

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "patch"
        return d


def _verify_atp_heads(
    h: ModelHandle,
    *,
    clean_run: _CachedRun,
    corrupt_run: _CachedRun,
    mode: str,
    eff_pos: str,
    target_ids: Sequence[int],
    foil_ids: Sequence[int],
    clean_ld: float,
    corrupt_ld: float,
    baseline_gap: float,
    gap_valid: bool,
    head_deltas: np.ndarray,
    head_rec: np.ndarray | None,
    top_coords: Sequence[tuple[int, int]],
    ctrl_coords: Sequence[tuple[int, int]],
) -> tuple[list[AtPVerificationEntry], list[AtPVerificationEntry]]:
    dst_run, src_run = (corrupt_run, clean_run) if mode == "denoise" else (clean_run, corrupt_run)
    top_entries: list[AtPVerificationEntry] = []
    ctrl_entries: list[AtPVerificationEntry] = []

    for is_top, coords, bucket in ((True, top_coords, top_entries), (False, ctrl_coords, ctrl_entries)):
        for L, hd in coords:
            per_ld, per_kl = _eval_patched_units(
                h,
                dst_run,
                src_run,
                granularity="head",
                units=[(L, hd)],
                effective_positions=eff_pos,
                target_ids=target_ids,
                foil_ids=foil_ids,
                lp_clean=clean_run.logprobs_last,
            )
            patched_ld = float(per_ld.mean())
            causal_delta = (patched_ld - corrupt_ld) if mode == "denoise" else (clean_ld - patched_ld)
            atp_delta = float(head_deltas[L, hd])
            causal_rec = (causal_delta / baseline_gap) if gap_valid else None
            atp_r = float(head_rec[L, hd]) if head_rec is not None else None
            err = abs(atp_delta - causal_delta)
            kl_c = float(per_kl.mean())
            check_finite(causal_delta, atp_delta, err, kl_c)
            bucket.append(
                AtPVerificationEntry(
                    layer=L,
                    head=hd,
                    ref=f"L{L} H{hd}",
                    is_top=is_top,
                    atp_delta=atp_delta,
                    atp_recovery=atp_r,
                    causal_delta=causal_delta,
                    causal_recovery=causal_rec,
                    abs_error=err,
                    kl_to_clean=kl_c,
                )
            )
    return top_entries, ctrl_entries


def attribution_patching(
    h: ModelHandle,
    clean_prompts: Sequence[str],
    corrupt_prompts: Sequence[str],
    target_tokens: Sequence[str | int],
    foil_tokens: Sequence[str | int],
    *,
    mode: str = "denoise",
    layers: Sequence[int] | int | None = None,
    positions: str = "auto",
    verify_top_k: int = 6,
    n_controls: int = 9,
    seed: int = 0,
    preset: str = "custom",
) -> AtPResult:
    """First-order Attribution Patching (AtP) across all heads and MLPs with exact causal faithfulness checks.

    Computes linearized attributions in O(2) forward + O(1) backward pass with zero parameter-gradient allocation,
    then verifies the top ``verify_top_k`` heads plus ``n_controls`` random heads by exact causal patching and reports
    Spearman rho, Pearson r, and max absolute error (warning whenever ``faithfulness_spearman_rho < 0.7``).
    """
    if mode not in ("denoise", "noise"):
        raise ValueError(f"mode must be 'denoise' or 'noise', got {mode!r}")
    if isinstance(verify_top_k, bool) or not isinstance(verify_top_k, (int, np.integer)) or int(verify_top_k) < 1:
        raise ValueError(f"verify_top_k must be an integer >= 1, got {verify_top_k!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 0:
        raise ValueError(f"n_controls must be an integer >= 0, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    vk_req = int(verify_top_k)
    nc_req = int(n_controls)
    seed_i = int(seed)

    clean, corrupt, resolved, eff_pos, warnings = _validate_pair_prompts(
        h, clean_prompts, corrupt_prompts, target_tokens, foil_tokens, positions=positions
    )
    attn_layers = _resolve_patch_layers(h, "head", layers)
    mlp_layers = _resolve_patch_layers(h, "mlp", layers) if layers is not None else list(range(h.n_layers))
    if not attn_layers:
        raise ValueError(f"family {h.family!r} has no standard attention layers for attribution patching")
    n_heads = h.n_heads

    force_single = _needs_unpadded_single_batches(h, clean) or _needs_unpadded_single_batches(h, corrupt)
    clean_chunks = _build_chunks(h, clean, force_single=force_single)
    corrupt_chunks = _build_chunks(h, corrupt, force_single=force_single)
    clean_run = _capture_cached_run(
        h, clean_chunks, resolved.target_ids, resolved.foil_ids, head_layers=attn_layers, mlp_layers=mlp_layers
    )
    corrupt_run = _capture_cached_run(
        h, corrupt_chunks, resolved.target_ids, resolved.foil_ids, head_layers=attn_layers, mlp_layers=mlp_layers
    )

    clean_ld = float(clean_run.per_prompt_ld.mean())
    corrupt_ld = float(corrupt_run.per_prompt_ld.mean())
    baseline_gap = clean_ld - corrupt_ld
    baseline_kl = float(kl_rows(clean_run.logprobs_last, corrupt_run.logprobs_last).mean())
    check_finite(clean_ld, corrupt_ld, baseline_gap, baseline_kl)
    gap_valid = abs(baseline_gap) >= 1e-9

    head_deltas, mlp_deltas = _compute_atp_scores(
        h,
        clean_run,
        corrupt_run,
        attn_layers=attn_layers,
        mlp_layers=mlp_layers,
        mode=mode,
        effective_positions=eff_pos,
        target_ids=resolved.target_ids,
        foil_ids=resolved.foil_ids,
    )
    if not (np.isfinite(head_deltas).all() and np.isfinite(mlp_deltas).all()):
        raise FloatingPointError("attribution_patching produced non-finite attribution scores")

    head_rec = (head_deltas / baseline_gap) if gap_valid else None
    mlp_rec = (mlp_deltas / baseline_gap) if gap_valid else None

    all_heads = [(L, hd) for L in attn_layers for hd in range(h.adapter.n_heads(L))]
    rank_key = (
        (lambda c: (-float(head_rec[c[0], c[1]]), c[0], c[1]))
        if head_rec is not None
        else (lambda c: (-abs(float(head_deltas[c[0], c[1]])), c[0], c[1]))
    )
    ranked_heads = sorted(all_heads, key=rank_key)
    k_eff = min(vk_req, len(ranked_heads))
    top_coords = ranked_heads[:k_eff]
    remaining = ranked_heads[k_eff:]

    rng = np.random.default_rng(seed_i)
    n_ctl_eff = min(nc_req, len(remaining))
    ctrl_coords = (
        [remaining[int(i)] for i in sorted(rng.choice(len(remaining), size=n_ctl_eff, replace=False))]
        if n_ctl_eff > 0
        else []
    )
    if nc_req > 0 and n_ctl_eff < nc_req:
        warnings.append(
            f"Only {n_ctl_eff} non-top head(s) available for causal faithfulness controls (requested n_controls={nc_req})."
        )

    top_entries, ctrl_entries = _verify_atp_heads(
        h,
        clean_run=clean_run,
        corrupt_run=corrupt_run,
        mode=mode,
        eff_pos=eff_pos,
        target_ids=resolved.target_ids,
        foil_ids=resolved.foil_ids,
        clean_ld=clean_ld,
        corrupt_ld=corrupt_ld,
        baseline_gap=baseline_gap,
        gap_valid=gap_valid,
        head_deltas=head_deltas,
        head_rec=head_rec,
        top_coords=top_coords,
        ctrl_coords=ctrl_coords,
    )

    verified_all = top_entries + ctrl_entries
    atp_vec = [e.atp_delta for e in verified_all]
    causal_vec = [e.causal_delta for e in verified_all]
    rho = spearman_rho(atp_vec, causal_vec)
    pr = _pearson_r(atp_vec, causal_vec)
    max_err = max((e.abs_error for e in verified_all), default=0.0)
    passed = bool(rho is not None and rho >= 0.7)

    if not passed:
        rho_s = "n/a" if rho is None else f"{rho:.3f}"
        warnings.append(
            f"Low AtP causal faithfulness: Spearman rho(AtP, exact causal) = {rho_s} < 0.70 "
            f"(max |AtP - causal| = {max_err:.3e}); first-order linear gradient approximation may be saturated or "
            "nonlinear on this model/task — rely on exact activation_patching."
        )

    rho_txt = "n/a" if rho is None else f"{rho:+.3f}"
    pr_txt = "n/a" if pr is None else f"{pr:+.3f}"
    caveat = (
        f"Attribution Patching ({mode}, positions={eff_pos}) over {len(clean)} prompt pair(s) on {h.name} "
        f"({h.dtype}). Verified {len(top_entries)} top head(s) + {len(ctrl_entries)} random control head(s) against "
        f"exact causal patching: Spearman rho={rho_txt}, Pearson r={pr_txt}, max |err|={max_err:.3e} "
        f"(faithfulness {'PASS' if passed else 'LOW'}). AtP is a first-order Taylor approximation and can miss "
        f"nonlinear saturation or multi-head backup effects. {EXPLORATORY}"
    )

    return AtPResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode="atp",
        direction=mode,
        effective_positions=eff_pos,
        n_prompts=len(clean),
        n_layers=h.n_layers,
        n_heads=n_heads,
        attn_layers=attn_layers,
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
        head_scores=head_deltas.tolist(),
        head_recoveries=None if head_rec is None else head_rec.tolist(),
        mlp_scores=mlp_deltas.tolist(),
        mlp_recoveries=None if mlp_rec is None else mlp_rec.tolist(),
        top_heads=top_entries,
        control_heads=ctrl_entries,
        faithfulness_spearman_rho=rho,
        faithfulness_pearson_r=pr,
        faithfulness_max_abs_err=max_err,
        faithfulness_passed=passed,
        verify_top_k=k_eff,
        n_controls=n_ctl_eff,
        n_controls_requested=nc_req,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
    )
