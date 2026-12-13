"""Exact Direct Logit Attribution (DLA) and frozen-norm linearization utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.hooks import suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe, robust_zscore

from ..audit import EXPLORATORY, check_finite
from ..interactions import is_layernorm
from .presets import _encode_no_special, resolve_target_foil_ids


def _needs_unpadded_single_batches(h: ModelHandle, prompts: Sequence[str]) -> bool:
    """HF Gemma2 eager attention in float64 turns padded rows into NaN; run batch_size=1 when lengths vary."""
    if h.family != "gemma2" or h.dtype != torch.float64 or len(prompts) <= 1:
        return False
    lens = {len(_encode_no_special(h.tokenizer, p)) for p in prompts}
    return len(lens) > 1


def _resolve_norm_eps(norm_mod: Any, config: Any | None = None) -> float:
    """Resolve exact normalization epsilon across RMSNorm/LayerNorm variants (including OLMo v1's OlmoLayerNorm)."""
    for attr in ("variance_epsilon", "eps", "layer_norm_eps", "rms_norm_eps"):
        val = getattr(norm_mod, attr, None)
        if val is not None and not isinstance(val, bool):
            return float(val)
    is_ln = is_layernorm(norm_mod)
    if config is not None:
        cfg_attrs = (
            ("layer_norm_eps", "layer_norm_epsilon", "norm_eps", "eps")
            if is_ln
            else ("rms_norm_eps", "norm_eps", "eps")
        )
        for attr in cfg_attrs:
            val = getattr(config, attr, None)
            if val is not None and not isinstance(val, bool):
                return float(val)
    # PyTorch nn.LayerNorm / F.layer_norm / OlmoLayerNorm default to 1e-5; RMSNorm defaults to 1e-6.
    return 1e-5 if is_ln else 1e-6


def _rmsnorm_effective_weight(
    norm_mod: Any,
    d_model: int,
    eps: float,
    fallback_device: torch.device,
) -> torch.Tensor:
    """Detect 1-centered (``w``) vs 0-centered (``1 + w``, Gemma/Qwen3.5) RMSNorm gain in float64."""
    w = getattr(norm_mod, "weight", None)
    if w is None:
        return torch.ones(d_model, dtype=torch.float64)
    w64 = w.detach().double().cpu()
    p = next(norm_mod.parameters(), None)
    dev = p.device if p is not None else fallback_device
    p_dt = p.dtype if p is not None else torch.float32
    with torch.no_grad():
        probe = norm_mod(torch.ones(1, d_model, dtype=p_dt, device=dev))[0].detach().double().cpu()
    probe_gain = probe * math.sqrt(1.0 + eps)
    err_w = float((probe_gain - w64).abs().max())
    err_1pw = float((probe_gain - (1.0 + w64)).abs().max())
    return (1.0 + w64) if err_1pw < err_w else w64


def _final_norm_linear_operator(
    h: ModelHandle,
    r_final: torch.Tensor,
    u_diff: torch.Tensor,
    *,
    w_eff_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Exact linear read vector ``v_eff`` and bias term at ``r_final`` such that
    ``r_final @ v_eff + bias_term == final_norm(r_final) @ u_diff`` (in float64).

    Handles LayerNorm (centered gain + bias, including OLMo v1's ``OlmoLayerNorm``), standard 1-centered RMSNorm
    (``w``), and Gemma/Qwen3.5 0-centered RMSNorm (``1 + w``).
    """
    fn = h.adapter.final_norm()
    r64 = r_final.detach().double().cpu()
    u64 = u_diff.detach().double().cpu()
    eps = _resolve_norm_eps(fn, h.adapter.text_config)

    if is_layernorm(fn):
        w = getattr(fn, "weight", None)
        b = getattr(fn, "bias", None)
        w64 = w.detach().double().cpu() if w is not None else torch.ones_like(r64)
        b64 = b.detach().double().cpu() if b is not None else torch.zeros_like(r64)
        mean_r = r64.mean()
        var_r = ((r64 - mean_r) ** 2).mean()
        inv_std = 1.0 / math.sqrt(float(var_r) + eps)
        g = (w64 * inv_std) * u64
        v_eff = g - g.mean()
        bias_term = float((b64 * u64).sum())
        return v_eff, bias_term

    w_eff = (
        w_eff_cache
        if w_eff_cache is not None
        else _rmsnorm_effective_weight(fn, h.d_model, eps, h.device)
    )
    inv_rms = 1.0 / math.sqrt(float((r64 * r64).mean()) + eps)
    v_eff = (w_eff * inv_rms) * u64
    return v_eff, 0.0


def _linearize_post_attn_norm(
    norm_mod: Any,
    attn_out: torch.Tensor,
    *,
    d_model: int,
    config: Any | None,
    fallback_device: torch.device,
    actual_out: torch.Tensor | None = None,
    w_eff_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool, torch.Tensor | None]:
    """Freeze a post-attention norm's linear operator at ``attn_out`` so head writes sum to ``norm(attn_out)``.

    Returns ``(scale, is_layernorm, bias_vec)``:
      - RMSNorm: each component ``c`` maps to ``scale * c`` (``bias_vec=None``).
      - LayerNorm: each component ``c`` maps to ``scale * (c - c.mean())``, with ``bias_vec`` added to bias.
    """
    eps = _resolve_norm_eps(norm_mod, config)
    if is_layernorm(norm_mod):
        w = getattr(norm_mod, "weight", None)
        b = getattr(norm_mod, "bias", None)
        w64 = w.detach().double().cpu() if w is not None else torch.ones(d_model, dtype=torch.float64)
        b64 = b.detach().double().cpu() if b is not None else None
        mean_x = attn_out.mean()
        var_x = ((attn_out - mean_x) ** 2).mean()
        inv_std = 1.0 / math.sqrt(float(var_x) + eps)
        scale = w64 * inv_std
        return scale, True, b64

    w_eff = (
        w_eff_cache
        if w_eff_cache is not None
        else _rmsnorm_effective_weight(norm_mod, d_model, eps, fallback_device)
    )
    inv_rms = 1.0 / math.sqrt(float((attn_out * attn_out).mean()) + eps)
    scale = w_eff * inv_rms
    if actual_out is not None:
        pred = scale * attn_out
        ref_mag = max(1.0, float(actual_out.abs().max()))
        if float((actual_out - pred).abs().max()) <= 1e-3 * ref_mag:
            # Match HF's internal float32 RMSNorm cast cleanly on non-tiny coordinates so residual sums to < 1e-12.
            thr = 1e-5 * max(1.0, float(attn_out.abs().max()))
            safe = attn_out.abs() > thr
            scale = torch.where(safe, actual_out / torch.where(safe, attn_out, torch.ones_like(attn_out)), scale)
    return scale, False, None


@dataclass(frozen=True)
class DLAHeadEntry:
    layer: int
    head: int
    ref: str
    attribution: float
    layer_z: float
    global_z: float


@dataclass(frozen=True)
class DLAResult:
    """Direct Logit Attribution decomposing ``logit[target] - logit[foil]`` across heads, MLPs, embed, and biases."""

    model: str
    family: str
    dtype: str
    patch_mode: str
    n_prompts: int
    n_layers: int
    n_heads: int
    attn_layers: list[int]
    prompts: list[str]
    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    head_attributions: list[list[float]]
    mlp_attributions: list[float]
    embed_attribution: float
    bias_attribution: float
    linear_attn_attribution: float
    exact_logit_diff: float
    reconstructed_logit_diff: float
    per_prompt_exact: list[float]
    per_prompt_reconstructed: list[float]
    reconstruction_max_abs_err: float
    residual_reconstruction_max_abs_err: float
    top_positive_heads: list[DLAHeadEntry]
    top_negative_heads: list[DLAHeadEntry]
    has_post_attn_norm: bool
    has_post_mlp_norm: bool
    logit_softcap: float | None
    warnings: list[str]
    caveat: str
    preset: str = "custom"

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "patch"
        return d


def _capture_dla_chunk(
    h: ModelHandle,
    sub_prompts: list[str],
    *,
    n_layers: int,
    attn_layer_set: set[int],
    post_attn_norms: dict[int, Any],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    torch.Tensor,
]:
    batch = h.model_inputs(sub_prompts)
    mask = batch["attention_mask"].bool().cpu()
    B = len(sub_prompts)
    last_pos = torch.tensor([int(torch.nonzero(mask[b], as_tuple=False)[-1]) for b in range(B)], dtype=torch.long)
    ar = torch.arange(B, dtype=torch.long)

    cap_embed: list[torch.Tensor] = []
    cap_z: dict[int, torch.Tensor] = {}
    cap_post_attn: dict[int, torch.Tensor] = {}
    cap_mlp: dict[int, torch.Tensor] = {}
    cap_lin_in: dict[int, torch.Tensor] = {}
    cap_lin_out: dict[int, torch.Tensor] = {}
    cap_r_final: list[torch.Tensor] = []
    handles = []

    def _extract_last(t: torch.Tensor) -> torch.Tensor:
        t_cpu = t.detach().double().cpu()
        if t_cpu.dim() == 2:
            t_cpu = t_cpu.unsqueeze(0)
        return t_cpu[ar, last_pos]

    def _mk_pre(dst_list: list[torch.Tensor]):
        def fn(module, args):
            if args:
                dst_list.append(_extract_last(args[0]))

        return fn

    def _mk_oproj_pre(L: int, nh: int, hd: int):
        def fn(module, args):
            if args:
                cap_z[L] = _extract_last(args[0]).reshape(B, nh, hd)

        return fn

    def _mk_post_map(L: int, dst: dict[int, torch.Tensor]):
        def fn(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            dst[L] = _extract_last(out)

        return fn

    def _mk_pre_map(L: int, dst: dict[int, torch.Tensor]):
        def fn(module, args):
            if args:
                dst[L] = _extract_last(args[0])

        return fn

    try:
        handles.append(h.adapter.layer(0).register_forward_pre_hook(_mk_pre(cap_embed)))
        for L in range(n_layers):
            if L in attn_layer_set:
                nh_L = h.adapter.n_heads(L)
                hd_L = h.adapter.head_dim(L)
                handles.append(h.adapter.o_proj(L).register_forward_pre_hook(_mk_oproj_pre(L, nh_L, hd_L)))
                if L in post_attn_norms:
                    handles.append(post_attn_norms[L].register_forward_hook(_mk_post_map(L, cap_post_attn)))
            else:
                handles.append(h.adapter.layer(L).register_forward_pre_hook(_mk_pre_map(L, cap_lin_in)))
                handles.append(h.adapter.layer(L).register_forward_hook(_mk_post_map(L, cap_lin_out)))
            mlp_out_mod = h.adapter.post_mlp_norm(L) or h.adapter.mlp(L)
            handles.append(mlp_out_mod.register_forward_hook(_mk_post_map(L, cap_mlp)))
        handles.append(h.adapter.final_norm().register_forward_pre_hook(_mk_pre(cap_r_final)))

        with suspended(h), torch.no_grad():
            logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
    finally:
        for hd_h in handles:
            hd_h.remove()

    return (
        cap_embed[0],
        cap_r_final[0],
        cap_z,
        cap_post_attn,
        cap_mlp,
        cap_lin_in,
        cap_lin_out,
        logits[ar, last_pos],
    )


def _decompose_dla_prompt(
    h: ModelHandle,
    *,
    b_i: int,
    r0: torch.Tensor,
    rf: torch.Tensor,
    v_eff: torch.Tensor,
    norm_bias_term: float,
    lm_bias_term: float,
    n_layers: int,
    n_heads: int,
    cap_z: dict[int, torch.Tensor],
    cap_post_attn: dict[int, torch.Tensor],
    cap_mlp: dict[int, torch.Tensor],
    cap_lin_in: dict[int, torch.Tensor],
    cap_lin_out: dict[int, torch.Tensor],
    W_o_heads: dict[int, list[torch.Tensor]],
    b_o_map: dict[int, torch.Tensor | None],
    post_attn_norms: dict[int, Any],
    post_attn_w_eff: dict[int, torch.Tensor | None],
    head_sum: np.ndarray,
    mlp_sum: np.ndarray,
) -> tuple[float, float, float, float, float]:
    r_recon = r0.clone()
    e_attr = float((r0 * v_eff).sum())
    b_attr = norm_bias_term + lm_bias_term
    la_attr = 0.0
    recon_ld = e_attr + b_attr

    for L in range(n_layers):
        if L in cap_z:
            z_L = cap_z[L][b_i]  # [nh, hd]
            raw_heads = [z_L[hd_idx] @ W_o_heads[L][hd_idx].t() for hd_idx in range(n_heads)]
            bo = b_o_map[L]
            if L in post_attn_norms:
                attn_out_L = torch.stack(raw_heads, dim=0).sum(dim=0)
                if bo is not None:
                    attn_out_L = attn_out_L + bo
                scale_L, is_ln_L, pan_bias_L = _linearize_post_attn_norm(
                    post_attn_norms[L],
                    attn_out_L,
                    d_model=h.d_model,
                    config=h.adapter.text_config,
                    fallback_device=h.device,
                    actual_out=cap_post_attn[L][b_i] if L in cap_post_attn else None,
                    w_eff_cache=post_attn_w_eff[L],
                )
                for hd_idx, raw_c in enumerate(raw_heads):
                    c_hd = scale_L * (raw_c - raw_c.mean()) if is_ln_L else scale_L * raw_c
                    r_recon = r_recon + c_hd
                    val = float((c_hd * v_eff).sum())
                    head_sum[L, hd_idx] += val
                    recon_ld += val
                if bo is not None:
                    bo_lin = scale_L * (bo - bo.mean()) if is_ln_L else scale_L * bo
                    r_recon = r_recon + bo_lin
                    bo_val = float((bo_lin * v_eff).sum())
                    b_attr += bo_val
                    recon_ld += bo_val
                if pan_bias_L is not None:
                    r_recon = r_recon + pan_bias_L
                    pb_val = float((pan_bias_L * v_eff).sum())
                    b_attr += pb_val
                    recon_ld += pb_val
            else:
                for hd_idx, c_hd in enumerate(raw_heads):
                    r_recon = r_recon + c_hd
                    val = float((c_hd * v_eff).sum())
                    head_sum[L, hd_idx] += val
                    recon_ld += val
                if bo is not None:
                    r_recon = r_recon + bo
                    bo_val = float((bo * v_eff).sum())
                    b_attr += bo_val
                    recon_ld += bo_val
        else:
            lin_delta = cap_lin_out[L][b_i] - cap_lin_in[L][b_i] - cap_mlp[L][b_i]
            r_recon = r_recon + lin_delta
            la_val = float((lin_delta * v_eff).sum())
            la_attr += la_val
            recon_ld += la_val

        m_vec = cap_mlp[L][b_i]
        r_recon = r_recon + m_vec
        m_val = float((m_vec * v_eff).sum())
        mlp_sum[L] += m_val
        recon_ld += m_val

    resid_err = float((r_recon - rf).abs().max())
    return e_attr, b_attr, la_attr, recon_ld, resid_err


def _rank_dla_heads_and_warnings(
    h: ModelHandle,
    *,
    head_mean: np.ndarray,
    attn_layers: list[int],
    n_layers: int,
    n_heads: int,
    n_prompts: int,
    top_k: int,
    max_logit_err: float,
    max_resid_err: float,
    base_warnings: list[str],
) -> tuple[list[DLAHeadEntry], list[DLAHeadEntry], bool, bool, float | None, list[str], str]:
    flat_coords: list[tuple[int, int]] = [(L, hd) for L in attn_layers for hd in range(n_heads)]
    flat_vals = torch.tensor([head_mean[L, hd] for L, hd in flat_coords], dtype=torch.float64)
    global_zs = robust_zscore(flat_vals).tolist()
    global_z_map = {coord: float(z) for coord, z in zip(flat_coords, global_zs)}
    layer_z_map: dict[tuple[int, int], float] = {}
    for L in attn_layers:
        lz = robust_zscore(torch.tensor(head_mean[L], dtype=torch.float64)).tolist()
        for hd_idx, z in enumerate(lz):
            layer_z_map[(L, hd_idx)] = float(z)

    entries = [
        DLAHeadEntry(
            layer=L,
            head=hd_idx,
            ref=f"L{L} H{hd_idx}",
            attribution=float(head_mean[L, hd_idx]),
            layer_z=layer_z_map[(L, hd_idx)],
            global_z=global_z_map[(L, hd_idx)],
        )
        for L, hd_idx in flat_coords
    ]
    k_eff = min(int(top_k), len(entries))
    top_pos = sorted(entries, key=lambda e: (-e.attribution, e.layer, e.head))[:k_eff]
    top_neg = sorted(entries, key=lambda e: (e.attribution, e.layer, e.head))[:k_eff]

    has_post_attn = bool(h.adapter.has_post_attn_norm())
    has_post_mlp = bool(h.adapter.has_post_mlp_norm)
    softcap = h.adapter.logit_softcap
    warnings = list(base_warnings)
    if has_post_attn or has_post_mlp:
        warnings.append(
            f"{h.family} applies post-block normalization (post_attn_norm={has_post_attn}, "
            f"post_mlp_norm={has_post_mlp}): per-head DLA uses frozen-norm linearization at each layer's observed "
            f"attention output (with post-normed MLP outputs), preserving exact observed residual additivity "
            f"(max |resid err|={max_resid_err:.3e}); counterfactual ablations may still rescale post-block norms."
        )
    if softcap is not None:
        warnings.append(
            f"{h.family} applies final_logit_softcapping={softcap:g} (cap * tanh(z / cap)): linear DLA sums to "
            "pre-softcap logit differences rather than post-softcap logits."
        )
    if len(attn_layers) < n_layers:
        skipped = [L for L in range(n_layers) if L not in set(attn_layers)]
        warnings.append(
            f"{h.family} has hybrid non-standard attention layer(s) {skipped}; their residual contributions are "
            "aggregated in linear_attn_attribution and their head_attributions entries are 0."
        )

    caveat = (
        f"Direct Logit Attribution over {n_prompts} prompt(s) on {h.name} ({h.dtype}): measures direct linear writes "
        f"into W_U[target] - W_U[foil] through final_norm linearized at r_final (max |logit recon err|="
        f"{max_logit_err:.3e}, max |resid recon err|={max_resid_err:.3e}). DLA captures only direct final-layer "
        f"paths and misses indirect multi-layer mediation — confirm leads with causal activation_patching. "
        f"{EXPLORATORY}"
    )
    return top_pos, top_neg, has_post_attn, has_post_mlp, softcap, warnings, caveat


def direct_logit_attribution(
    h: ModelHandle,
    prompts: Sequence[str],
    targets: Sequence[str | int],
    foils: Sequence[str | int],
    *,
    top_k: int = 8,
    preset: str = "custom",
) -> DLAResult:
    """Decompose ``logit[target] - logit[foil]`` at the last real token into embed, per-head, per-MLP, and biases.

    Evaluates the exact linear operator of ``final_norm`` at ``r_final`` (RMSNorm or LayerNorm) and projects every
    additive component onto ``W_U[target] - W_U[foil]``. On pre-norm models without post-attention/post-MLP norms or
    logit softcapping, residual reconstruction holds to float64 precision; on post-norm or softcapped families, emits
    an explicit caveat and reports the exact ``reconstruction_max_abs_err``.
    """
    if isinstance(prompts, (str, bytes)):
        raise TypeError("prompts must be a sequence of strings, not a bare string")
    prompt_list = [p for p in prompts if isinstance(p, str) and p.strip()]
    if not prompt_list or len(prompt_list) != len(list(prompts)):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if h.adapter.loop_steps > 1:
        raise ValueError(f"direct_logit_attribution does not support looped models (loop_steps={h.adapter.loop_steps})")

    resolved = resolve_target_foil_ids(h, targets, foils)
    if len(resolved.target_ids) != len(prompt_list):
        raise ValueError(
            f"prompts ({len(prompt_list)}) and targets/foils ({len(resolved.target_ids)}) must have equal length"
        )

    n_layers = h.n_layers
    attn_layers = h.adapter.attn_layers()
    if not attn_layers:
        raise ValueError(f"family {h.family!r} has no standard attention layers for DLA")
    n_heads = h.n_heads
    n_prompts = len(prompt_list)

    unique_ids = sorted(set(resolved.target_ids) | set(resolved.foil_ids))
    id_to_row = {tid: idx for idx, tid in enumerate(unique_ids)}
    lm_head_mod = h.adapter.lm_head()
    lm_w = lm_head_mod.weight
    idx_t = torch.tensor(unique_ids, dtype=torch.long, device=lm_w.device)
    W_U_sub = lm_w.detach().index_select(0, idx_t).double().cpu()
    b_U_raw = getattr(lm_head_mod, "bias", None)
    b_U_sub = b_U_raw.detach().index_select(0, idx_t).double().cpu() if b_U_raw is not None else None

    fn_mod = h.adapter.final_norm()
    fn_w_eff: torch.Tensor | None = (
        None
        if is_layernorm(fn_mod)
        else _rmsnorm_effective_weight(fn_mod, h.d_model, _resolve_norm_eps(fn_mod, h.adapter.text_config), h.device)
    )

    W_o_heads: dict[int, list[torch.Tensor]] = {}
    b_o_map: dict[int, torch.Tensor | None] = {}
    post_attn_norms: dict[int, Any] = {}
    post_attn_w_eff: dict[int, torch.Tensor | None] = {}
    for L in attn_layers:
        W_o_heads[L] = [h.w_o_head(L, hd).detach().double().cpu() for hd in range(n_heads)]
        bo = h.adapter.b_o(L)
        b_o_map[L] = bo.detach().double().cpu() if bo is not None else None
        pan = h.adapter.post_attn_norm(L)
        if pan is not None:
            post_attn_norms[L] = pan
            post_attn_w_eff[L] = (
                None
                if is_layernorm(pan)
                else _rmsnorm_effective_weight(pan, h.d_model, _resolve_norm_eps(pan, h.adapter.text_config), h.device)
            )

    head_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    mlp_sum = np.zeros(n_layers, dtype=np.float64)
    embed_sum = 0.0
    bias_sum = 0.0
    lin_attn_sum = 0.0
    per_prompt_exact: list[float] = []
    per_prompt_recon: list[float] = []
    max_logit_err = 0.0
    max_resid_err = 0.0

    chunks: list[list[int]] = (
        [[i] for i in range(n_prompts)]
        if _needs_unpadded_single_batches(h, prompt_list)
        else [list(range(n_prompts))]
    )
    attn_layer_set = set(W_o_heads)

    for idxs in chunks:
        sub_prompts = [prompt_list[i] for i in idxs]
        r0_batch, rf_batch, cap_z, cap_post_attn, cap_mlp, cap_lin_in, cap_lin_out, logits_last = _capture_dla_chunk(
            h, sub_prompts, n_layers=n_layers, attn_layer_set=attn_layer_set, post_attn_norms=post_attn_norms
        )

        for b_i, orig_i in enumerate(idxs):
            tid = resolved.target_ids[orig_i]
            fid = resolved.foil_ids[orig_i]
            exact_ld = float(logits_last[b_i, tid] - logits_last[b_i, fid])
            u_diff = W_U_sub[id_to_row[tid]] - W_U_sub[id_to_row[fid]]
            rf = rf_batch[b_i]
            v_eff, norm_bias_term = _final_norm_linear_operator(h, rf, u_diff, w_eff_cache=fn_w_eff)
            lm_bias_term = (
                float(b_U_sub[id_to_row[tid]] - b_U_sub[id_to_row[fid]]) if b_U_sub is not None else 0.0
            )
            e_attr, b_attr, la_attr, recon_ld, resid_err = _decompose_dla_prompt(
                h,
                b_i=b_i,
                r0=r0_batch[b_i],
                rf=rf,
                v_eff=v_eff,
                norm_bias_term=norm_bias_term,
                lm_bias_term=lm_bias_term,
                n_layers=n_layers,
                n_heads=n_heads,
                cap_z=cap_z,
                cap_post_attn=cap_post_attn,
                cap_mlp=cap_mlp,
                cap_lin_in=cap_lin_in,
                cap_lin_out=cap_lin_out,
                W_o_heads=W_o_heads,
                b_o_map=b_o_map,
                post_attn_norms=post_attn_norms,
                post_attn_w_eff=post_attn_w_eff,
                head_sum=head_sum,
                mlp_sum=mlp_sum,
            )
            embed_sum += e_attr
            bias_sum += b_attr
            lin_attn_sum += la_attr
            per_prompt_exact.append(exact_ld)
            per_prompt_recon.append(recon_ld)
            max_logit_err = max(max_logit_err, abs(exact_ld - recon_ld))
            max_resid_err = max(max_resid_err, resid_err)

    head_mean = head_sum / float(n_prompts)
    mlp_mean = mlp_sum / float(n_prompts)
    embed_mean = embed_sum / float(n_prompts)
    bias_mean = bias_sum / float(n_prompts)
    lin_attn_mean = lin_attn_sum / float(n_prompts)
    exact_mean = float(np.mean(per_prompt_exact))
    recon_mean = float(np.mean(per_prompt_recon))
    check_finite(embed_mean, bias_mean, lin_attn_mean, exact_mean, recon_mean, max_logit_err, max_resid_err)

    top_pos, top_neg, has_post_attn, has_post_mlp, softcap, warnings, caveat = _rank_dla_heads_and_warnings(
        h,
        head_mean=head_mean,
        attn_layers=attn_layers,
        n_layers=n_layers,
        n_heads=n_heads,
        n_prompts=n_prompts,
        top_k=int(top_k),
        max_logit_err=max_logit_err,
        max_resid_err=max_resid_err,
        base_warnings=resolved.warnings,
    )

    return DLAResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode="dla",
        n_prompts=n_prompts,
        n_layers=n_layers,
        n_heads=n_heads,
        attn_layers=attn_layers,
        prompts=list(prompt_list),
        target_ids=resolved.target_ids,
        foil_ids=resolved.foil_ids,
        target_tokens=resolved.target_tokens,
        foil_tokens=resolved.foil_tokens,
        head_attributions=head_mean.tolist(),
        mlp_attributions=mlp_mean.tolist(),
        embed_attribution=embed_mean,
        bias_attribution=bias_mean,
        linear_attn_attribution=lin_attn_mean,
        exact_logit_diff=exact_mean,
        reconstructed_logit_diff=recon_mean,
        per_prompt_exact=per_prompt_exact,
        per_prompt_reconstructed=per_prompt_recon,
        reconstruction_max_abs_err=max_logit_err,
        residual_reconstruction_max_abs_err=max_resid_err,
        top_positive_heads=top_pos,
        top_negative_heads=top_neg,
        has_post_attn_norm=has_post_attn,
        has_post_mlp_norm=has_post_mlp,
        logit_softcap=softcap,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
    )
