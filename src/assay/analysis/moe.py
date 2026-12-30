"""Routed Mixture-of-Experts (MoE) auditing: routing diagnostics, router logit lens, and causal expert knockout.

Provides two core instruments for top-k routed MoE causal LMs (``tiny_moe_model()`` and HF Mixtral / Qwen-MoE /
OLMoE / DeepSeek-MoE layouts):
  1. :func:`audit_moe_routing`: per-layer routing entropy, effective expert count, load-balance Gini/CV, and exact
     router logit-lens diagnostics (measuring how strongly token identity and residual norms predict router logits).
  2. :func:`audit_moe_experts`: null-calibrated causal expert knockout (hooked zeroing + optional reversible compiled
     ``W_down`` zeroing with SHA-256 weight restoration) ranked against matched random same-layer experts and
     frequency-matched active experts, with Holm-Bonferroni correction, power metadata, and 95% bootstrap CIs.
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


def _moe_block(h: ModelHandle, layer: int) -> nn.Module:
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    lay = h.adapter.layer(layer)
    for attr in ("mlp", "block_sparse_moe", "feed_forward"):
        mod = getattr(lay, attr, None)
        if mod is not None and _router_module(mod) is not None and _experts_list(mod) is not None:
            return mod
    raise ValueError(f"layer {layer} of {h.name!r} does not expose a routed MoE block (gate + experts)")


def _router_module(moe_mod: nn.Module) -> nn.Module | None:
    for attr in ("gate", "router"):
        m = getattr(moe_mod, attr, None)
        if m is not None and hasattr(m, "weight"):
            return m
    return None


def _experts_list(moe_mod: nn.Module) -> nn.ModuleList | None:
    ex = getattr(moe_mod, "experts", None)
    if isinstance(ex, nn.ModuleList) and len(ex) >= 2:
        return ex
    return None


def _expert_down_proj(expert: nn.Module) -> nn.Module:
    for attr in ("down_proj", "w2", "c_proj"):
        m = getattr(expert, attr, None)
        if m is not None and hasattr(m, "weight"):
            return m
    raise ValueError(f"MoE expert {type(expert).__name__} has no down_proj/w2 projection")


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
            raise ValueError(f"model {h.name!r} has no routed MoE layers (expected gate + experts ModuleList)")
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
    for obj in (moe_mod, h.adapter.text_config):
        for attr in ("top_k", "num_experts_per_tok"):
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


def _capture_router_io(
    h: ModelHandle, batch: dict[str, torch.Tensor], layers: Sequence[int]
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Capture per-layer ``(router_input [B, T, d_model], router_logits [B, T, E])`` and final logits."""
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            x_in = args[0].detach().float().cpu()
            out_t = output[0] if isinstance(output, tuple) else output
            captured[layer_idx] = (x_in, out_t.detach().float().cpu())

        return _hook

    for L in layers:
        router = _router_module(_moe_block(h, L))
        assert router is not None
        handles.append(router.register_forward_hook(_make_hook(L)))
    try:
        with torch.no_grad():
            logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
    finally:
        for hd in handles:
            hd.remove()
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("MoE forward pass produced non-finite logits")
    return captured, logits


def _score_layer_routing(
    h: ModelHandle, layer: int, x_in: torch.Tensor, z_out: torch.Tensor,
    input_ids_cpu: torch.Tensor, mask_cpu: torch.Tensor,
) -> MoELayerRoutingEntry:
    moe_mod = _moe_block(h, layer)
    router = _router_module(moe_mod)
    experts = _experts_list(moe_mod)
    assert router is not None and experts is not None
    n_exp = len(experts)
    top_k = _moe_top_k(h, moe_mod, n_exp)

    x_real = x_in[mask_cpu].double()
    z_real = z_out[mask_cpu].double()
    tok_ids = input_ids_cpu[mask_cpu].long()
    n_tok = int(z_real.shape[0])

    probs = torch.softmax(z_real, dim=-1)
    log_probs = torch.log_softmax(z_real, dim=-1)
    ent_tok = -(probs * log_probs).sum(dim=-1)
    mean_ent = float(ent_tok.mean().item())
    norm_ent = mean_ent / max(math.log(n_exp), 1e-12)
    eff_exp = float(torch.exp(ent_tok).mean().item())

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
    pre_norm = getattr(lay, "post_attention_layernorm", None)
    if pre_norm is not None and hasattr(pre_norm, "weight"):
        nw = pre_norm.weight.detach().double().cpu()
        e_normed = nw * e_tok * torch.rsqrt((e_tok * e_tok).mean(dim=-1, keepdim=True) + 1e-6)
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

    resid_norms = torch.linalg.vector_norm(x_real, dim=-1).numpy()
    logit_norms = torch.linalg.vector_norm(z_real, dim=-1).numpy()
    logit_margin = (z_real.max(dim=-1).values - z_real.mean(dim=-1)).numpy()
    return MoELayerRoutingEntry(
        layer=layer, num_experts=n_exp, top_k=top_k, n_tokens=n_tok,
        has_shared_expert=bool(getattr(moe_mod, "shared_expert", None) is not None or getattr(moe_mod, "shared_experts", None) is not None),
        mean_routing_entropy=mean_ent, normalized_routing_entropy=norm_ent,
        mean_effective_experts=eff_exp, marginal_effective_experts=marg_eff, active_experts=active_exp,
        load_balance_gini=gini, load_balance_cv=cv, expert_frequencies=[float(x) for x in freqs],
        token_lens_top1_agreement=top1_agree, token_lens_topk_overlap=topk_overlap,
        token_lens_logit_cosine=lens_cos,
        resid_norm_router_norm_spearman=_safe_spearman(resid_norms, logit_norms),
        resid_norm_router_margin_spearman=_safe_spearman(resid_norms, logit_margin),
    )


@dataclass
class MoELayerRoutingEntry:
    """Routing entropy, load balance, and router logit-lens diagnostics for one MoE layer."""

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
    """Measure per-layer MoE routing entropy, load balance, and router logit-lens predictability."""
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
        _score_layer_routing(h, L, captured[L][0], captured[L][1], ids_cpu, mask_cpu)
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
            "Router logit-lens scores compare raw token-embedding projections through each layer's router gate "
            "against full residual-stream router logits, alongside residual-norm Spearman correlations."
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
    """Null-calibrated causal MoE expert knockout result vs random and frequency-matched controls."""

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
    rank_kl_freq_matched: int
    p_kl_freq_matched: float
    p_kl_freq_matched_holm: float
    rank_shift_freq_matched: int
    p_shift_freq_matched: float
    p_shift_freq_matched_holm: float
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
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _eval_expert_knockout(
    h: ModelHandle, moe_mod: nn.Module, expert_ids: Sequence[int], batch: dict[str, torch.Tensor],
    clean_last: torch.Tensor, clean_lp: torch.Tensor, b_idx: torch.Tensor, last_idx: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float, torch.Tensor]:
    experts_mod = _experts_list(moe_mod)
    assert experts_mod is not None
    handles = []

    def _zero_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]),) + tuple(output[1:])
        return torch.zeros_like(output)

    for e in expert_ids:
        handles.append(_expert_down_proj(experts_mod[e]).register_forward_hook(_zero_hook))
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
    experts_mod = _experts_list(moe_mod)
    assert experts_mod is not None
    sha_before = full_weights_sha256(h)
    backups: list[tuple[nn.Module, torch.Tensor, torch.Tensor | None]] = []
    for e in expert_ids:
        dp = _expert_down_proj(experts_mod[e])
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
    n_exp: int, target: tuple[int, ...], freqs: np.ndarray, n_controls: int, seed: int,
) -> tuple[list[tuple[int, ...]], int, list[tuple[int, ...]], int]:
    """Sample matched-cardinality random subsets and frequency-matched active-expert subsets."""
    k = len(target)
    rng = np.random.default_rng(seed)
    target_freq = float(np.mean([freqs[e] for e in target]))
    total_other = math.comb(n_exp, k) - 1
    if total_other <= 0:
        raise ValueError(f"cannot form null controls when knocking out all {n_exp} experts at layer")

    if total_other <= 4096:
        all_other = [c for c in itertools.combinations(range(n_exp), k) if c != target]
        perm = rng.permutation(len(all_other))
        if len(all_other) >= n_controls:
            rand_sets = [all_other[int(i)] for i in perm[:n_controls]]
        else:
            extra = rng.integers(0, len(all_other), size=n_controls - len(all_other))
            rand_sets = [all_other[int(i)] for i in perm] + [all_other[int(i)] for i in extra]
        active_other = [c for c in all_other if any(freqs[e] > 0.0 for e in c)] or all_other
        scored = sorted(
            active_other,
            key=lambda c: (abs(float(np.mean([freqs[e] for e in c])) - target_freq), tuple(c)),
        )
        pool = scored[: max(n_controls, min(len(scored), max(3, n_controls)))]
        if len(pool) >= n_controls:
            freq_sets = pool[:n_controls]
        else:
            freq_sets = [pool[i % len(pool)] for i in range(n_controls)]
    else:
        seen_r: set[tuple[int, ...]] = set()
        rand_sets = []
        while len(rand_sets) < n_controls:
            cand = tuple(sorted(int(x) for x in rng.choice(n_exp, size=k, replace=False)))
            if cand != target and cand not in seen_r:
                seen_r.add(cand)
                rand_sets.append(cand)
        # Frequency-matched sampling around target mean frequency from active experts
        active_ids = [e for e in range(n_exp) if freqs[e] > 0.0 and e not in target]
        if len(active_ids) < k:
            active_ids = [e for e in range(n_exp) if e not in target]
        order = sorted(active_ids, key=lambda e: (abs(float(freqs[e]) - target_freq), e))
        top_pool = order[: max(k + 1, min(len(order), 2 * k + 12))]
        seen_f: set[tuple[int, ...]] = set()
        freq_sets = []
        for _ in range(n_controls * 20):
            if len(freq_sets) >= n_controls:
                break
            cand = tuple(sorted(int(x) for x in rng.choice(top_pool, size=k, replace=False)))
            if cand != target and cand not in seen_f:
                seen_f.add(cand)
                freq_sets.append(cand)
        while len(freq_sets) < n_controls:
            freq_sets.append(rand_sets[len(freq_sets) % len(rand_sets)])
    return rand_sets, len(set(rand_sets)), freq_sets, len(set(freq_sets))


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
) -> MoEExpertKnockoutResult:
    """Null-calibrated causal MoE expert knockout vs random and frequency-matched same-layer experts."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    moe_mod = _moe_block(h, layer)
    ex_list = _experts_list(moe_mod)
    assert ex_list is not None
    n_exp = len(ex_list)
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
    z_real = cap[layer][1][mask_cpu].double()
    _, topk_idx = torch.topk(z_real, k=top_k, dim=-1)
    counts = torch.bincount(topk_idx.reshape(-1), minlength=n_exp).double()
    freqs = (counts / counts.sum().clamp_min(1.0)).numpy()
    target_cov = float(
        torch.isin(topk_idx, torch.tensor(target, dtype=topk_idx.dtype)).any(dim=-1).double().mean().item()
    )

    t_kl_v, t_sh_v, t_flip, hooked_last = _eval_expert_knockout(h, moe_mod, target, batch, clean_last, clean_lp, b_idx, last_idx)
    rand_sets, n_uniq_r, freq_sets, n_uniq_f = _sample_control_subsets(n_exp, target, freqs, n_controls, seed)

    cache_eval: dict[tuple[int, ...], tuple[float, float]] = {}

    def _cached_ko(cset: tuple[int, ...]) -> tuple[float, float]:
        if cset not in cache_eval:
            ck, cs, _, _ = _eval_expert_knockout(h, moe_mod, cset, batch, clean_last, clean_lp, b_idx, last_idx)
            cache_eval[cset] = (float(ck.mean()), float(cs.mean()))
        return cache_eval[cset]

    r_kls, r_shs = zip(*[_cached_ko(c) for c in rand_sets])
    f_kls, f_shs = zip(*[_cached_ko(c) for c in freq_sets])
    t_kl, t_sh = float(t_kl_v.mean()), float(t_sh_v.mean())
    rk_r, pk_r = empirical_p_upper(t_kl, list(r_kls))
    rs_r, ps_r = empirical_p_upper(t_sh, list(r_shs))
    rk_f, pk_f = empirical_p_upper(t_kl, list(f_kls))
    rs_f, ps_f = empirical_p_upper(t_sh, list(f_shs))
    qk_r, qs_r, qk_f, qs_f = holm_bonferroni([pk_r, ps_r, pk_f, ps_f])

    eff_null = min(n_controls, n_uniq_r, n_uniq_f)
    hp = assess_holm_power(4, eff_null, alpha=alpha)
    warns: list[str] = []
    if hp["warning"]:
        warns.append(str(hp["warning"]))
    if n_uniq_r < n_controls or n_uniq_f < n_controls:
        warns.append(
            f"Layer {layer} has only {math.comb(n_exp, len(target)) - 1} other size-{len(target)} expert subsets "
            f"(unique random={n_uniq_r}, freq-matched={n_uniq_f} < n_controls={n_controls}); power calibrated to {eff_null}."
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
        control_random_kls=list(r_kls), control_random_shifts=list(r_shs),
        control_freq_kls=list(f_kls), control_freq_shifts=list(f_shs),
        rank_kl_random=rk_r, p_kl_random=pk_r, p_kl_random_holm=qk_r,
        rank_shift_random=rs_r, p_shift_random=ps_r, p_shift_random_holm=qs_r,
        rank_kl_freq_matched=rk_f, p_kl_freq_matched=pk_f, p_kl_freq_matched_holm=qk_f,
        rank_shift_freq_matched=rs_f, p_shift_freq_matched=ps_f, p_shift_freq_matched_holm=qs_f,
        holm_p_values={"kl_random": qk_r, "shift_random": qs_r, "kl_freq_matched": qk_f, "shift_freq_matched": qs_f},
        holm_power=hp, min_attainable_p_holm=float(hp["min_attainable_p_holm"]),
        power_sufficient=bool(hp["power_sufficient"]), exploratory=not bool(hp["power_sufficient"]),
        compile_check=cc, clean_after_max_abs_diff=after_diff, weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(after_diff == 0.0 and w_ok and h_ok and (cc is None or cc.restored)),
        warnings=warns,
        caveat=(
            "Expert knockout zeroes each target expert's down-projection output and compares KL / logit shift against "
            "both uniform random and frequency-matched active same-layer expert subsets of equal cardinality."
        ),
    )
