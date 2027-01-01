"""Routed Mixture-of-Experts (MoE) auditing: routing diagnostics, router logit lens, and causal expert knockout.

Provides two core instruments for top-k routed MoE causal LMs (``tiny_moe_model()`` and Hugging Face Mixtral /
Qwen2-MoE / Qwen3-MoE / OLMoE / DeepSeek-V2 / DeepSeek-V3 across both legacy ``nn.ModuleList`` experts and
``transformers >= 5.2`` packed 3D-tensor ``Experts`` modules):
  1. :func:`audit_moe_routing`: per-layer routing entropy, effective expert count, load-balance Gini/CV, exact
     router logit-lens diagnostics, and pre-RMSNorm residual-norm correlations with router logit norms, margins,
     and entropy.
  2. :func:`audit_moe_experts`: null-calibrated causal expert knockout (hooked zeroing + optional reversible compiled
     ``W_down`` zeroing with SHA-256 weight restoration) ranked against deduplicated exchangeable non-target
     same-layer expert subsets ``C != T`` (disjoint for ``k = 1``; all distinct size-``k`` subsets for ``k >= 2``)
     and genuinely frequency-matched subsets, with honest Holm-Bonferroni correction (no double-counting
     redundant/empty nulls), exact attainability power metadata, and 95% bootstrap CIs.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from assay.analysis.audit import heldout_passages
from assay.analysis.transplant import full_weights_sha256
from assay.core.engine import kl_rows, top1_flip_rows
from assay.core.hooks import count_hooks
from assay.core.model import ModelHandle
from assay.core.stats import (
    assess_holm_power,
    bootstrap_ci,
    empirical_p_upper,
    holm_bonferroni,
    json_safe,
    spearman_rho,
)

__all__ = [
    "MoELayerRoutingEntry",
    "MoERoutingAuditResult",
    "audit_moe_routing",
    "MoECompileCheckResult",
    "MoEExpertKnockoutResult",
    "audit_moe_experts",
]


def _router_module(moe_mod: nn.Module) -> nn.Module | None:
    for attr in ("gate", "router"):
        m = getattr(moe_mod, attr, None)
        if m is not None and hasattr(m, "weight"):
            return m
    return None


def _packed_down_proj_tensor(experts_mod: nn.Module) -> tuple[str, torch.Tensor] | None:
    for attr in ("down_proj", "w2", "c_proj"):
        t = getattr(experts_mod, attr, None)
        if torch.is_tensor(t) and t.ndim == 3 and int(t.shape[0]) >= 2:
            return attr, t
    return None


def _experts_container(moe_mod: nn.Module) -> tuple[str, Any, int] | None:
    """Resolve experts storage as ``('module_list', ModuleList, E)`` or ``('packed_3d', ExpertsModule, E)``."""
    ex = getattr(moe_mod, "experts", None)
    if isinstance(ex, nn.ModuleList) and len(ex) >= 2:
        return "module_list", ex, len(ex)
    if isinstance(ex, nn.Module):
        packed = _packed_down_proj_tensor(ex)
        if packed is not None:
            return "packed_3d", ex, int(packed[1].shape[0])
    return None


def _moe_block(h: ModelHandle, layer: int) -> nn.Module:
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    lay = h.adapter.layer(layer)
    for attr in ("mlp", "block_sparse_moe", "feed_forward"):
        mod = getattr(lay, attr, None)
        if mod is not None and _router_module(mod) is not None and _experts_container(mod) is not None:
            return mod
    raise ValueError(
        f"layer {layer} of {h.name!r} does not expose a routed MoE block "
        "(expected gate/router + experts ModuleList or packed 3D-tensor Experts module)"
    )


def _expert_down_proj(expert: nn.Module) -> nn.Module:
    for attr in ("down_proj", "w2", "c_proj"):
        m = getattr(expert, attr, None)
        if m is not None and hasattr(m, "weight"):
            return m
    raise ValueError(f"MoE expert {type(expert).__name__} has no down_proj/w2 projection")


def _pre_mlp_norm(lay: nn.Module) -> nn.Module | None:
    for attr in ("post_attention_layernorm", "pre_feedforward_layernorm", "ffn_norm", "ln_2"):
        m = getattr(lay, attr, None)
        if m is not None:
            return m
    return None


def _moe_layers(h: ModelHandle, layers: Sequence[int] | None) -> list[int]:
    if layers is None:
        out = []
        for i in range(h.n_layers):
            try:
                _moe_block(h, i)
                out.append(i)
            except ValueError:
                pass
        if not out:
            raise ValueError(
                f"model {h.name!r} has no routed MoE layers (expected gate/router + experts ModuleList or packed Experts)"
            )
        return out
    out = []
    for raw in layers:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"layer index must be an integer, got {raw!r}")
        _moe_block(h, raw)
        if raw not in out:
            out.append(raw)
    if not out:
        raise ValueError("layers must be non-empty")
    return sorted(out)


def _moe_top_k(h: ModelHandle, moe_mod: nn.Module, num_experts: int) -> int:
    router = _router_module(moe_mod)
    for obj in (moe_mod, router, h.adapter.text_config):
        if obj is None:
            continue
        for attr in ("top_k", "num_experts_per_tok", "topk"):
            v = getattr(obj, attr, None)
            if not isinstance(v, bool) and isinstance(v, int) and 1 <= v <= num_experts:
                return int(v)
    return min(2, num_experts)


def _gini(freqs: np.ndarray) -> float:
    total = float(freqs.sum())
    if total <= 0.0 or freqs.size <= 1:
        return 0.0
    diff_sum = float(np.abs(freqs[:, None] - freqs[None, :]).sum())
    return diff_sum / (2.0 * freqs.size * total)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    rho = float(spearman_rho(x, y))
    return rho if math.isfinite(rho) else 0.0


def _reshape_bt(t: torch.Tensor, bsz: int, seq_len: int) -> torch.Tensor:
    if t.ndim == 2 and int(t.shape[0]) == bsz * seq_len:
        return t.reshape(bsz, seq_len, int(t.shape[1]))
    if t.ndim == 3 and int(t.shape[0]) == bsz and int(t.shape[1]) == seq_len:
        return t
    raise ValueError(f"unexpected MoE tensor shape {tuple(t.shape)} for batch ({bsz}, {seq_len})")


def _capture_router_io(
    h: ModelHandle, batch: dict[str, torch.Tensor], layers: Sequence[int]
) -> tuple[dict[int, dict[str, torch.Tensor | None]], torch.Tensor]:
    """Capture per-layer pre-RMSNorm residual stream, router logits, and optional router top-k indices."""
    bsz, seq_len = int(batch["input_ids"].shape[0]), int(batch["input_ids"].shape[1])
    captured: dict[int, dict[str, torch.Tensor | None]] = {
        L: {"pre_norm": None, "router_in": None, "router_logits": None, "router_topk_idx": None}
        for L in layers
    }
    handles = []

    def _make_prenorm_hook(layer_idx: int):
        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if args and torch.is_tensor(args[0]):
                captured[layer_idx]["pre_norm"] = _reshape_bt(args[0].detach().float().cpu(), bsz, seq_len)

        return _hook

    def _make_router_hook(layer_idx: int):
        def _hook(_mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            if args and torch.is_tensor(args[0]):
                captured[layer_idx]["router_in"] = _reshape_bt(args[0].detach().float().cpu(), bsz, seq_len)
            if isinstance(output, tuple):
                z_raw = output[0].detach().float().cpu()
                captured[layer_idx]["router_logits"] = _reshape_bt(z_raw, bsz, seq_len)
                # transformers >= 5.2 TopKRouter returns (router_logits, router_scores, router_indices)
                if (
                    len(output) >= 3
                    and torch.is_tensor(output[2])
                    and not output[2].is_floating_point()
                ):
                    captured[layer_idx]["router_topk_idx"] = _reshape_bt(output[2].detach().long().cpu(), bsz, seq_len)
            else:
                captured[layer_idx]["router_logits"] = _reshape_bt(output.detach().float().cpu(), bsz, seq_len)

        return _hook

    for L in layers:
        lay = h.adapter.layer(L)
        moe_mod = _moe_block(h, L)
        router = _router_module(moe_mod)
        assert router is not None
        pre_norm_mod = _pre_mlp_norm(lay)
        if pre_norm_mod is not None:
            handles.append(pre_norm_mod.register_forward_pre_hook(_make_prenorm_hook(L)))
        else:
            handles.append(moe_mod.register_forward_pre_hook(_make_prenorm_hook(L)))
        handles.append(router.register_forward_hook(_make_router_hook(L)))
    try:
        with torch.no_grad():
            logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
    finally:
        for hd in handles:
            hd.remove()
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("MoE forward pass produced non-finite logits")
    for L in layers:
        if captured[L]["router_logits"] is None:
            raise RuntimeError(f"MoE router at layer {L} was not invoked during forward pass")
        if captured[L]["pre_norm"] is None:
            captured[L]["pre_norm"] = captured[L]["router_in"]
    return captured, logits


def _score_layer_routing(
    h: ModelHandle,
    layer: int,
    cap_layer: dict[str, torch.Tensor | None],
    input_ids_cpu: torch.Tensor,
    mask_cpu: torch.Tensor,
) -> MoELayerRoutingEntry:
    moe_mod = _moe_block(h, layer)
    router = _router_module(moe_mod)
    container = _experts_container(moe_mod)
    assert router is not None and container is not None
    n_exp = container[2]
    top_k = _moe_top_k(h, moe_mod, n_exp)

    h_pre = cap_layer["pre_norm"]
    z_out = cap_layer["router_logits"]
    router_topk = cap_layer["router_topk_idx"]
    assert h_pre is not None and z_out is not None

    x_pre_real = h_pre[mask_cpu].double()
    z_real = z_out[mask_cpu].double()
    tok_ids = input_ids_cpu[mask_cpu].long()
    n_tok = int(z_real.shape[0])

    probs = torch.softmax(z_real, dim=-1)
    log_probs = torch.log_softmax(z_real, dim=-1)
    ent_tok = -(probs * log_probs).sum(dim=-1)
    mean_ent = float(ent_tok.mean().item())
    norm_ent = mean_ent / max(math.log(n_exp), 1e-12)
    eff_exp = float(torch.exp(ent_tok).mean().item())

    if router_topk is not None:
        topk_idx = router_topk[mask_cpu].long()
        top_k = int(topk_idx.shape[-1])
    else:
        _, topk_idx = torch.topk(z_real, k=top_k, dim=-1)
    counts = torch.bincount(topk_idx.reshape(-1), minlength=n_exp).double()
    freqs = (counts / counts.sum().clamp_min(1.0)).numpy()
    active_exp = int((counts > 0).sum().item())
    pos_f = freqs[freqs > 0.0]
    marg_eff = float(math.exp(-float(np.sum(pos_f * np.log(pos_f))))) if pos_f.size else 0.0
    cv = float(np.std(freqs) / max(float(np.mean(freqs)), 1e-12))
    gini = _gini(freqs)

    # Exact router logit lens: project token embedding (after layer's pre-MLP norm if present) through W_router
    emb_w = h.adapter.embed().weight.detach().double().cpu()
    e_tok = emb_w[tok_ids]
    lay = h.adapter.layer(layer)
    pre_norm = _pre_mlp_norm(lay)
    if pre_norm is not None and hasattr(pre_norm, "weight"):
        nw = pre_norm.weight.detach().double().cpu()
        eps = float(getattr(pre_norm, "variance_epsilon", getattr(pre_norm, "eps", 1e-6)))
        e_normed = nw * e_tok * torch.rsqrt((e_tok * e_tok).mean(dim=-1, keepdim=True) + eps)
    else:
        e_normed = e_tok
    w_r = router.weight.detach().double().cpu()
    z_tok = e_normed @ w_r.t()
    b_r = getattr(router, "bias", None)
    if b_r is not None:
        z_tok = z_tok + b_r.detach().double().cpu()

    top1_agree = float((z_tok.argmax(dim=-1) == z_real.argmax(dim=-1)).double().mean().item())
    _, topk_tok = torch.topk(z_tok, k=top_k, dim=-1)
    matches = (topk_tok.unsqueeze(-1) == topk_idx.unsqueeze(-2)).any(dim=-1).double().sum(dim=-1) / float(top_k)
    topk_overlap = float(matches.mean().item())

    zc_tok = z_tok - z_tok.mean(dim=-1, keepdim=True)
    zc_real = z_real - z_real.mean(dim=-1, keepdim=True)
    denom = (torch.linalg.vector_norm(zc_tok, dim=-1) * torch.linalg.vector_norm(zc_real, dim=-1)).clamp_min(1e-12)
    lens_cos = float(((zc_tok * zc_real).sum(dim=-1) / denom).mean().item())

    # Pre-RMSNorm residual norms entering the MoE/MLP sub-block (never post-RMSNorm router inputs)
    resid_norms = torch.linalg.vector_norm(x_pre_real, dim=-1).numpy()
    logit_norms = torch.linalg.vector_norm(z_real, dim=-1).numpy()
    logit_margin = (z_real.max(dim=-1).values - z_real.mean(dim=-1)).numpy()
    ent_np = ent_tok.numpy()
    if n_tok > 0 and n_exp >= 2:
        top2_vals = torch.topk(z_real, k=2, dim=-1).values
        top12_margins = (top2_vals[:, 0] - top2_vals[:, 1]).clamp_min(0.0).numpy()
        margin_mean = float(np.mean(top12_margins))
        margin_std = float(np.std(top12_margins))
        margin_p10 = float(np.percentile(top12_margins, 10.0))
    else:
        margin_mean = margin_std = margin_p10 = 0.0
    return MoELayerRoutingEntry(
        layer=layer, num_experts=n_exp, top_k=top_k, n_tokens=n_tok,
        has_shared_expert=bool(
            getattr(moe_mod, "shared_expert", None) is not None
            or getattr(moe_mod, "shared_experts", None) is not None
        ),
        mean_routing_entropy=mean_ent, normalized_routing_entropy=norm_ent,
        mean_effective_experts=eff_exp, marginal_effective_experts=marg_eff, active_experts=active_exp,
        load_balance_gini=gini, load_balance_cv=cv, expert_frequencies=[float(x) for x in freqs],
        token_lens_top1_agreement=top1_agree, token_lens_topk_overlap=topk_overlap,
        token_lens_logit_cosine=lens_cos,
        resid_norm_router_norm_spearman=_safe_spearman(resid_norms, logit_norms),
        resid_norm_router_margin_spearman=_safe_spearman(resid_norms, logit_margin),
        resid_norm_router_entropy_spearman=_safe_spearman(resid_norms, ent_np),
        pre_norm_resid_norm_mean=float(np.mean(resid_norms)) if resid_norms.size else 0.0,
        pre_norm_resid_norm_std=float(np.std(resid_norms)) if resid_norms.size else 0.0,
        router_margin_mean=margin_mean,
        router_margin_std=margin_std,
        router_margin_p10=margin_p10,
    )


@dataclass
class MoELayerRoutingEntry:
    """Routing entropy, load balance, router logit-lens, confidence margin, and pre-norm residual diagnostics."""

    layer: int
    num_experts: int
    top_k: int
    n_tokens: int
    has_shared_expert: bool
    mean_routing_entropy: float
    normalized_routing_entropy: float
    mean_effective_experts: float
    marginal_effective_experts: float
    active_experts: int
    load_balance_gini: float
    load_balance_cv: float
    expert_frequencies: list[float]
    token_lens_top1_agreement: float
    token_lens_topk_overlap: float
    token_lens_logit_cosine: float
    resid_norm_router_norm_spearman: float
    resid_norm_router_margin_spearman: float
    resid_norm_router_entropy_spearman: float = 0.0
    pre_norm_resid_norm_mean: float = 0.0
    pre_norm_resid_norm_std: float = 0.0
    router_margin_mean: float = 0.0
    router_margin_std: float = 0.0
    router_margin_p10: float = 0.0


@dataclass
class MoERoutingAuditResult:
    """Per-layer routed MoE diagnostics including entropy, load balance, and exact router logit lens."""

    kind: str
    moe_mode: str
    model: str
    family: str
    n_layers: int
    moe_layers: list[int]
    n_prompts: int
    mean_normalized_entropy: float
    mean_load_balance_gini: float
    mean_token_lens_top1_agreement: float
    mean_token_lens_logit_cosine: float
    layer_entries: list[MoELayerRoutingEntry]
    hooks_clean: bool
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def audit_moe_routing(
    h: ModelHandle,
    texts: Sequence[str] | None = None,
    *,
    layers: Sequence[int] | None = None,
) -> MoERoutingAuditResult:
    """Measure per-layer MoE routing entropy, load balance, pre-norm residual correlation, and router logit lens."""
    prompt_list = heldout_passages(0)[:8] if texts is None else ([texts] if isinstance(texts, str) else list(texts))
    if not prompt_list or any(not isinstance(t, str) or not t.strip() for t in prompt_list):
        raise ValueError("texts must be a non-empty sequence of non-empty strings")
    target_layers = _moe_layers(h, layers)
    hooks_before = count_hooks(h)
    batch = h.model_inputs(prompt_list)
    mask_cpu = batch["attention_mask"].bool().cpu()
    ids_cpu = batch["input_ids"].long().cpu()
    captured, _ = _capture_router_io(h, batch, target_layers)

    entries = [
        _score_layer_routing(h, L, captured[L], ids_cpu, mask_cpu)
        for L in target_layers
    ]
    return MoERoutingAuditResult(
        kind="moe", moe_mode="routing", model=h.name, family=h.family, n_layers=h.n_layers,
        moe_layers=target_layers, n_prompts=len(prompt_list),
        mean_normalized_entropy=float(np.mean([e.normalized_routing_entropy for e in entries])),
        mean_load_balance_gini=float(np.mean([e.load_balance_gini for e in entries])),
        mean_token_lens_top1_agreement=float(np.mean([e.token_lens_top1_agreement for e in entries])),
        mean_token_lens_logit_cosine=float(np.mean([e.token_lens_logit_cosine for e in entries])),
        layer_entries=entries, hooks_clean=(count_hooks(h) == hooks_before),
        caveat=(
            "Router logit-lens scores compare raw token-embedding projections through each layer's pre-MLP norm and "
            "router gate against full residual-stream router logits, alongside Spearman correlations between the "
            "pre-RMSNorm residual stream norm entering the MoE block and router logit norm, margin, and entropy."
        ),
    )


@dataclass
class MoECompileCheckResult:
    """Reversible compiled W_down zeroing parity and SHA-256 weight restoration check for expert knockout."""

    equal: bool
    max_abs_diff: float
    tolerance: float
    weights_sha256_before: str
    weights_sha256_after: str
    weights_restored: bool
    clean_after_max_abs_diff: float
    restored: bool


@dataclass
class MoEExpertKnockoutResult:
    """Null-calibrated causal MoE expert knockout result vs deduplicated exchangeable random and frequency-matched controls."""

    kind: str
    moe_mode: str
    model: str
    family: str
    n_layers: int
    layer: int
    num_experts: int
    top_k: int
    target_experts: list[int]
    target_mean_frequency: float
    target_token_coverage: float
    n_prompts: int
    n_controls: int
    n_unique_random_controls: int
    n_unique_freq_controls: int
    alpha: float
    seed: int
    target_kl: float
    target_kl_ci_95: tuple[float, float]
    target_logit_shift: float
    target_logit_shift_ci_95: tuple[float, float]
    target_greedy_flip_rate: float
    control_random_kls: list[float]
    control_random_shifts: list[float]
    control_freq_kls: list[float]
    control_freq_shifts: list[float]
    rank_kl_random: int
    p_kl_random: float
    p_kl_random_holm: float
    rank_shift_random: int
    p_shift_random: float
    p_shift_random_holm: float
    rank_kl_freq_matched: int | None
    p_kl_freq_matched: float | None
    p_kl_freq_matched_holm: float | None
    rank_shift_freq_matched: int | None
    p_shift_freq_matched: float | None
    p_shift_freq_matched_holm: float | None
    holm_p_values: dict[str, float]
    holm_power: dict[str, Any]
    min_attainable_p_holm: float
    power_sufficient: bool
    exploratory: bool
    compile_check: MoECompileCheckResult | None
    clean_after_max_abs_diff: float
    weights_restored: bool
    hooks_clean: bool
    restored: bool
    freq_pool_size: int = 0
    freq_match_tolerance: float = 0.0
    freq_null_redundant_with_random: bool = False
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _eval_expert_knockout(
    h: ModelHandle, moe_mod: nn.Module, expert_ids: Sequence[int], batch: dict[str, torch.Tensor],
    clean_last: torch.Tensor, clean_lp: torch.Tensor, b_idx: torch.Tensor, last_idx: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float, torch.Tensor]:
    container = _experts_container(moe_mod)
    assert container is not None
    kind, experts_obj, _ = container
    handles = []

    if kind == "module_list":
        def _zero_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, tuple):
                return (torch.zeros_like(output[0]),) + tuple(output[1:])
            return torch.zeros_like(output)

        for e in expert_ids:
            handles.append(_expert_down_proj(experts_obj[e]).register_forward_hook(_zero_hook))
    else:
        # Packed 3D-tensor Experts module: forward(hidden_states, top_k_index, top_k_weights)
        target_t = torch.tensor(list(expert_ids), dtype=torch.long)

        def _packed_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            args_list = list(args)
            new_kw = dict(kwargs)
            idx_pos: int | None = None
            w_pos: int | None = None
            idx_key: str | None = None
            w_key: str | None = None

            for k_name in ("top_k_index", "selected_experts", "router_indices"):
                if k_name in new_kw and torch.is_tensor(new_kw[k_name]):
                    idx_key = k_name
                    break
            for k_name in ("top_k_weights", "routing_weights", "router_scores"):
                if k_name in new_kw and torch.is_tensor(new_kw[k_name]):
                    w_key = k_name
                    break
            if idx_key is None and w_key is None and len(args_list) >= 3:
                a1, a2 = args_list[1], args_list[2]
                if torch.is_tensor(a1) and torch.is_tensor(a2):
                    if not a1.is_floating_point() and a2.is_floating_point():
                        idx_pos, w_pos = 1, 2
                    elif a1.is_floating_point() and not a2.is_floating_point():
                        idx_pos, w_pos = 2, 1

            if idx_pos is not None and w_pos is not None:
                top_k_idx = args_list[idx_pos]
                top_k_w = args_list[w_pos]
                kill = torch.isin(top_k_idx, target_t.to(device=top_k_idx.device, dtype=top_k_idx.dtype))
                args_list[w_pos] = top_k_w.masked_fill(kill, 0.0)
                return tuple(args_list), new_kw
            if idx_key is not None and w_key is not None:
                top_k_idx = new_kw[idx_key]
                top_k_w = new_kw[w_key]
                kill = torch.isin(top_k_idx, target_t.to(device=top_k_idx.device, dtype=top_k_idx.dtype))
                new_kw[w_key] = top_k_w.masked_fill(kill, 0.0)
                return tuple(args_list), new_kw
            raise RuntimeError(
                f"unable to locate (top_k_index, top_k_weights) inputs on packed experts module {type(experts_obj).__name__}"
            )

        handles.append(experts_obj.register_forward_pre_hook(_packed_pre_hook, with_kwargs=True))

    try:
        with torch.no_grad():
            logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
    finally:
        for hd in handles:
            hd.remove()
    ko_last = logits[b_idx, last_idx]
    kl_v = kl_rows(clean_lp, torch.log_softmax(ko_last, dim=-1)).numpy()
    sh_v = torch.linalg.vector_norm(ko_last - clean_last, dim=-1).numpy()
    flips = float(top1_flip_rows(clean_last, ko_last).double().mean().item())
    return kl_v, sh_v, flips, ko_last


def _compile_zero_experts_check(
    h: ModelHandle, moe_mod: nn.Module, expert_ids: Sequence[int], batch: dict[str, torch.Tensor],
    hooked_last: torch.Tensor, clean_last: torch.Tensor, b_idx: torch.Tensor, last_idx: torch.Tensor,
) -> MoECompileCheckResult:
    container = _experts_container(moe_mod)
    assert container is not None
    kind, experts_obj, _ = container
    sha_before = full_weights_sha256(h)

    if kind == "module_list":
        backups: list[tuple[nn.Module, torch.Tensor, torch.Tensor | None]] = []
        for e in expert_ids:
            dp = _expert_down_proj(experts_obj[e])
            b_ref = getattr(dp, "bias", None)
            backups.append((dp, dp.weight.detach().clone(), None if b_ref is None else b_ref.detach().clone()))
        try:
            with torch.no_grad():
                for dp, _, _ in backups:
                    dp.weight.zero_()
                    if getattr(dp, "bias", None) is not None:
                        dp.bias.zero_()
                comp_logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
        finally:
            with torch.no_grad():
                for dp, w_orig, b_orig in backups:
                    dp.weight.copy_(w_orig)
                    if b_orig is not None and getattr(dp, "bias", None) is not None:
                        dp.bias.copy_(b_orig)
    else:
        packed = _packed_down_proj_tensor(experts_obj)
        assert packed is not None
        attr_name, down_w = packed
        bias_t = getattr(experts_obj, f"{attr_name}_bias", None)
        orig_slices = {int(e): down_w[int(e)].detach().clone() for e in expert_ids}
        orig_bias = (
            {int(e): bias_t[int(e)].detach().clone() for e in expert_ids}
            if torch.is_tensor(bias_t) and bias_t.ndim >= 2
            else None
        )
        try:
            with torch.no_grad():
                for e in expert_ids:
                    down_w[int(e)].zero_()
                    if orig_bias is not None and bias_t is not None:
                        bias_t[int(e)].zero_()
                comp_logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
        finally:
            with torch.no_grad():
                for e, w_orig in orig_slices.items():
                    down_w[e].copy_(w_orig)
                if orig_bias is not None and bias_t is not None:
                    for e, b_orig in orig_bias.items():
                        bias_t[e].copy_(b_orig)

    with torch.no_grad():
        after_logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
    sha_after = full_weights_sha256(h)
    max_diff = float((comp_logits[b_idx, last_idx] - hooked_last).abs().max().item())
    after_diff = float((after_logits[b_idx, last_idx] - clean_last).abs().max().item())
    tol = 1e-5 if h.dtype == torch.float32 else (1e-10 if h.dtype == torch.float64 else 1e-2)
    w_ok = sha_before == sha_after
    return MoECompileCheckResult(
        equal=bool(max_diff <= tol), max_abs_diff=max_diff, tolerance=tol,
        weights_sha256_before=sha_before, weights_sha256_after=sha_after,
        weights_restored=w_ok, clean_after_max_abs_diff=after_diff,
        restored=bool(w_ok and after_diff == 0.0),
    )


def _sample_control_subsets(
    n_exp: int,
    target: tuple[int, ...],
    freqs: np.ndarray,
    n_controls: int,
    seed: int,
    *,
    freq_match_rtol: float = 0.5,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], int, float]:
    """Sample deduplicated exchangeable random and genuinely frequency-matched size-``k`` control subsets ``C != target``.

    For ``k == 1``, every subset ``C != target`` is automatically disjoint from ``target``. For ``k >= 2``, all other
    size-``k`` subsets ``C != target`` form the valid exchangeable permutation null (excluding partially overlapping
    subsets would inflate false positives whenever one expert dominates). Never repeats any subset, caps sampling at
    the exact combinatorial pool size (no infinite loop), and never pads missing frequency-matched controls.
    """
    k = len(target)
    if k >= n_exp:
        raise ValueError(
            f"cannot form distinct size-{k} control subsets from {n_exp} experts (need k < num_experts)"
        )
    all_experts = list(range(n_exp))
    rng = np.random.default_rng(seed)
    target_freq = float(np.mean([freqs[e] for e in target]))
    freq_tol = float(max(freq_match_rtol * target_freq, 0.25 / max(n_exp, 1)))
    total_other = math.comb(n_exp, k) - 1
    target_n_rand = min(n_controls, total_other)

    def _is_freq_match(c: tuple[int, ...]) -> bool:
        cf = float(np.mean([freqs[e] for e in c]))
        if target_freq > 0.0:
            return cf > 0.0 and abs(cf - target_freq) <= freq_tol + 1e-12
        return cf <= freq_tol + 1e-12

    if total_other <= 4096:
        all_other = [c for c in itertools.combinations(all_experts, k) if c != target]
        perm = rng.permutation(len(all_other))
        rand_sets = [all_other[int(i)] for i in perm[:target_n_rand]]

        matched = [c for c in all_other if _is_freq_match(c)]
        freq_pool_size = len(matched)
        matched.sort(key=lambda c: (abs(float(np.mean([freqs[e] for e in c])) - target_freq), tuple(c)))
        freq_sets = matched[: min(n_controls, freq_pool_size)]
    else:
        # Large combinatorial pool: enumerate when dense & tractable, else bounded rejection-sampling capped at pool size
        if total_other <= 100_000 and target_n_rand > total_other // 2:
            all_other = [c for c in itertools.combinations(all_experts, k) if c != target]
            perm = rng.permutation(len(all_other))
            rand_sets = [all_other[int(i)] for i in perm[:target_n_rand]]
        else:
            seen_r: set[tuple[int, ...]] = {target}
            rand_sets = []
            pool_arr = np.asarray(all_experts, dtype=np.int64)
            max_rand_attempts = max(target_n_rand * 40, 200)
            for _ in range(max_rand_attempts):
                if len(rand_sets) >= target_n_rand:
                    break
                cand = tuple(sorted(int(x) for x in rng.choice(pool_arr, size=k, replace=False)))
                if cand not in seen_r:
                    seen_r.add(cand)
                    rand_sets.append(cand)

        # Frequency-matched sampling strictly within tolerance; never pad with unmatched random experts
        eligible_e = [
            e for e in all_experts
            if (freqs[e] > 0.0 if target_freq > 0.0 else freqs[e] <= freq_tol + 1e-12)
        ]
        order = sorted(eligible_e, key=lambda e: (abs(float(freqs[e]) - target_freq), e))
        band = [e for e in order if abs(float(freqs[e]) - target_freq) <= 2.0 * freq_tol + 1e-12]
        draw_pool = band if len(band) >= k else order
        freq_sets = []
        if len(draw_pool) >= k:
            draw_set = frozenset(draw_pool)
            target_in_draw = all(e in draw_set for e in target)
            max_draw = math.comb(len(draw_pool), k) - (1 if target_in_draw else 0)
            target_n_freq = min(n_controls, max_draw)
            if max_draw <= 10_000:
                matched = [
                    c for c in itertools.combinations(sorted(draw_pool), k)
                    if c != target and _is_freq_match(c)
                ]
                freq_pool_size = len(matched)
                matched.sort(
                    key=lambda c: (abs(float(np.mean([freqs[e] for e in c])) - target_freq), tuple(c))
                )
                freq_sets = matched[: min(n_controls, freq_pool_size)]
            else:
                seen_f: set[tuple[int, ...]] = {target}
                draw_arr = np.asarray(draw_pool, dtype=np.int64)
                max_attempts = max(target_n_freq * 40, 200)
                for _ in range(max_attempts):
                    if len(freq_sets) >= target_n_freq:
                        break
                    cand = tuple(sorted(int(x) for x in rng.choice(draw_arr, size=k, replace=False)))
                    if cand not in seen_f and _is_freq_match(cand):
                        seen_f.add(cand)
                        freq_sets.append(cand)
                freq_pool_size = len(freq_sets)
        else:
            freq_pool_size = 0
    return rand_sets, freq_sets, freq_pool_size, freq_tol


def audit_moe_experts(
    h: ModelHandle,
    layer: int,
    experts: int | Sequence[int],
    prompts: Sequence[str] | None = None,
    *,
    n_controls: int = 19,
    alpha: float = 0.05,
    seed: int = 0,
    compile_check: bool = False,
    freq_match_rtol: float = 0.5,
) -> MoEExpertKnockoutResult:
    """Null-calibrated causal MoE expert knockout vs deduplicated exchangeable random and frequency-matched controls."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(freq_match_rtol, bool) or not isinstance(freq_match_rtol, (int, float)) or not (
        math.isfinite(float(freq_match_rtol)) and float(freq_match_rtol) >= 0.0
    ):
        raise ValueError(f"freq_match_rtol must be a finite float >= 0, got {freq_match_rtol!r}")
    moe_mod = _moe_block(h, layer)
    container = _experts_container(moe_mod)
    assert container is not None
    n_exp = container[2]
    top_k = _moe_top_k(h, moe_mod, n_exp)

    raw_exp = [experts] if isinstance(experts, int) and not isinstance(experts, bool) else list(experts)
    if not raw_exp or any(isinstance(e, bool) or not isinstance(e, int) for e in raw_exp):
        raise ValueError(f"experts must be an integer or non-empty sequence of integers, got {experts!r}")
    for e in raw_exp:
        if not 0 <= e < n_exp:
            raise IndexError(f"expert index {e} out of range [0, {n_exp}) at layer {layer}")
    target = tuple(sorted(set(raw_exp)))
    prompt_list = heldout_passages(0)[:8] if prompts is None else list(prompts)
    if not prompt_list or any(not isinstance(t, str) or not t.strip() for t in prompt_list):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")

    hooks_before, w_before = count_hooks(h), full_weights_sha256(h)
    batch = h.model_inputs(prompt_list)
    mask_cpu = batch["attention_mask"].bool().cpu()
    last_idx, b_idx = batch["attention_mask"].long().sum(dim=1) - 1, torch.arange(len(prompt_list))

    cap, clean_logits = _capture_router_io(h, batch, [layer])
    clean_last = clean_logits[b_idx, last_idx]
    clean_lp = torch.log_softmax(clean_last, dim=-1)
    router_topk = cap[layer]["router_topk_idx"]
    if router_topk is not None:
        topk_idx = router_topk[mask_cpu].long()
        top_k = int(topk_idx.shape[-1])
    else:
        z_out = cap[layer]["router_logits"]
        assert z_out is not None
        _, topk_idx = torch.topk(z_out[mask_cpu].double(), k=top_k, dim=-1)
    counts = torch.bincount(topk_idx.reshape(-1), minlength=n_exp).double()
    freqs = (counts / counts.sum().clamp_min(1.0)).numpy()
    target_cov = float(
        torch.isin(topk_idx, torch.tensor(target, dtype=topk_idx.dtype)).any(dim=-1).double().mean().item()
    )

    t_kl_v, t_sh_v, t_flip, hooked_last = _eval_expert_knockout(
        h, moe_mod, target, batch, clean_last, clean_lp, b_idx, last_idx
    )
    rand_sets, freq_sets, freq_pool_size, freq_tol = _sample_control_subsets(
        n_exp, target, freqs, n_controls, seed, freq_match_rtol=float(freq_match_rtol)
    )
    n_uniq_r = len(rand_sets)
    n_uniq_f = len(freq_sets)

    cache_eval: dict[tuple[int, ...], tuple[float, float]] = {}

    def _cached_ko(cset: tuple[int, ...]) -> tuple[float, float]:
        if cset not in cache_eval:
            ck, cs, _, _ = _eval_expert_knockout(h, moe_mod, cset, batch, clean_last, clean_lp, b_idx, last_idx)
            cache_eval[cset] = (float(ck.mean()), float(cs.mean()))
        return cache_eval[cset]

    r_eval = [_cached_ko(c) for c in rand_sets]
    r_kls = [x[0] for x in r_eval]
    r_shs = [x[1] for x in r_eval]
    f_eval = [_cached_ko(c) for c in freq_sets]
    f_kls = [x[0] for x in f_eval]
    f_shs = [x[1] for x in f_eval]

    t_kl, t_sh = float(t_kl_v.mean()), float(t_sh_v.mean())
    rk_r, pk_r = empirical_p_upper(t_kl, r_kls)
    rs_r, ps_r = empirical_p_upper(t_sh, r_shs)

    freq_redundant = bool(n_uniq_f == 0 or frozenset(freq_sets) == frozenset(rand_sets))
    warns: list[str] = []

    if n_uniq_f == 0:
        rk_f = rs_f = None
        pk_f = ps_f = None
        qk_f = qs_f = None
        qk_r, qs_r = holm_bonferroni([pk_r, ps_r])
        holm_map = {"kl_random": qk_r, "shift_random": qs_r}
        hp = assess_holm_power(2, n_uniq_r, alpha=alpha, per_test_n_null=(n_uniq_r, n_uniq_r))
        warns.append(
            f"Layer {layer} has 0 distinct size-{len(target)} expert subsets matching target mean frequency "
            f"{float(np.mean([freqs[e] for e in target])):.4g} within +/-{freq_tol:.4g}; frequency-matched null "
            "omitted (not padded with unmatched random experts) and excluded from the Holm family (m=2)."
        )
    elif freq_redundant:
        # Identical unique subset pool as random null: compute raw ranks/p-values without double-counting in Holm
        rk_f, pk_f = empirical_p_upper(t_kl, f_kls)
        rs_f, ps_f = empirical_p_upper(t_sh, f_shs)
        qk_r, qs_r = holm_bonferroni([pk_r, ps_r])
        qk_f, qs_f = qk_r, qs_r
        holm_map = {"kl_random": qk_r, "shift_random": qs_r}
        hp = assess_holm_power(2, n_uniq_r, alpha=alpha, per_test_n_null=(n_uniq_r, n_uniq_r))
        warns.append(
            f"Layer {layer} frequency-matched control pool ({n_uniq_f} unique subsets) is identical to "
            "the random control pool; Holm-Bonferroni correction uses the 2 distinct tests (m=2) without "
            "double-counting."
        )
    else:
        rk_f, pk_f = empirical_p_upper(t_kl, f_kls)
        rs_f, ps_f = empirical_p_upper(t_sh, f_shs)
        qk_r, qs_r, qk_f, qs_f = holm_bonferroni([pk_r, ps_r, pk_f, ps_f])
        holm_map = {
            "kl_random": qk_r,
            "shift_random": qs_r,
            "kl_freq_matched": qk_f,
            "shift_freq_matched": qs_f,
        }
        hp = assess_holm_power(
            4,
            min(n_uniq_r, n_uniq_f),
            alpha=alpha,
            per_test_n_null=(n_uniq_r, n_uniq_r, n_uniq_f, n_uniq_f),
        )

    if hp["warning"]:
        warns.append(str(hp["warning"]))
    total_other = math.comb(n_exp, len(target)) - 1
    if n_uniq_r < n_controls or (0 < n_uniq_f < n_controls):
        warns.append(
            f"Layer {layer} has {total_other} distinct non-target size-{len(target)} expert subsets "
            f"(unique random={n_uniq_r}, freq-matched={n_uniq_f}/{freq_pool_size} < requested n_controls={n_controls}); "
            "p-values and Holm power are calibrated strictly to unique non-repeating controls."
        )

    cc = (
        _compile_zero_experts_check(h, moe_mod, target, batch, hooked_last, clean_last, b_idx, last_idx)
        if compile_check
        else None
    )
    with torch.no_grad():
        after_last = h.model(**batch, use_cache=False).logits.detach().double().cpu()[b_idx, last_idx]
    after_diff = float((after_last - clean_last).abs().max().item())
    w_ok, h_ok = full_weights_sha256(h) == w_before, count_hooks(h) == hooks_before
    return MoEExpertKnockoutResult(
        kind="moe", moe_mode="knockout", model=h.name, family=h.family, n_layers=h.n_layers,
        layer=layer, num_experts=n_exp, top_k=top_k, target_experts=list(target),
        target_mean_frequency=float(np.mean([freqs[e] for e in target])), target_token_coverage=target_cov,
        n_prompts=len(prompt_list), n_controls=n_controls, n_unique_random_controls=n_uniq_r,
        n_unique_freq_controls=n_uniq_f, alpha=float(alpha), seed=seed,
        target_kl=t_kl, target_kl_ci_95=bootstrap_ci(t_kl_v, seed=seed),
        target_logit_shift=t_sh, target_logit_shift_ci_95=bootstrap_ci(t_sh_v, seed=seed),
        target_greedy_flip_rate=t_flip,
        control_random_kls=r_kls, control_random_shifts=r_shs,
        control_freq_kls=f_kls, control_freq_shifts=f_shs,
        rank_kl_random=rk_r, p_kl_random=pk_r, p_kl_random_holm=qk_r,
        rank_shift_random=rs_r, p_shift_random=ps_r, p_shift_random_holm=qs_r,
        rank_kl_freq_matched=rk_f, p_kl_freq_matched=pk_f, p_kl_freq_matched_holm=qk_f,
        rank_shift_freq_matched=rs_f, p_shift_freq_matched=ps_f, p_shift_freq_matched_holm=qs_f,
        holm_p_values=holm_map,
        holm_power=hp, min_attainable_p_holm=float(hp["min_attainable_p_holm"]),
        power_sufficient=bool(hp["power_sufficient"]), exploratory=not bool(hp["power_sufficient"]),
        compile_check=cc, clean_after_max_abs_diff=after_diff, weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(after_diff == 0.0 and w_ok and h_ok and (cc is None or cc.restored)),
        freq_pool_size=freq_pool_size,
        freq_match_tolerance=freq_tol,
        freq_null_redundant_with_random=freq_redundant,
        warnings=warns,
        caveat=(
            "Expert knockout zeroes each target expert's output contribution and compares KL / logit shift strictly "
            "against deduplicated exchangeable random and genuinely frequency-matched same-layer expert subsets C != T "
            "of equal cardinality (disjoint for k=1; all distinct non-target size-k subsets for k>=2 to preserve "
            "permutation calibration, with no repeated controls and no double-counted redundant Holm tests)."
        ),
    )
