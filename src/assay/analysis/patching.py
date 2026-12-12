"""Attention-head verification, Direct Logit Attribution (DLA), activation patching, AtP, and circuit discovery.

Falsification-first mechanistic interpretability tools operating on attention heads, MLP blocks, and residual streams:

1. :func:`compile_head_edit` & :func:`head_equality_check`: reversible ``o_proj`` column compilation proving hook-level
   head ablation/scaling matches compiled weight edits to float tolerance with bit-for-bit SHA-256 weight restoration.
2. :data:`PATCHING_PRESETS` & :func:`direct_logit_attribution`: built-in counterfactual prompt suites (``ioi``,
   ``factual``, ``arithmetic``, ``syntax``) and exact Direct Logit Attribution decomposing ``logit[target] - logit[foil]``
   into embedding, per-head, per-MLP, and bias contributions through the exact final-norm linear operator.
3. :func:`activation_patching`: null-calibrated counterfactual denoising and noising across attention heads, MLPs, and
   residual streams with prompt-level 95% bootstrap CIs and Holm-Bonferroni FWER control.
4. :func:`attribution_patching`: O(2)-forward / O(1)-backward linearized Attribution Patching (AtP) using zero-param-grad
   ``torch.autograd.grad`` with mandatory empirical causal faithfulness verification (Spearman rho, Pearson r, max err).
5. :func:`discover_and_verify_circuit`: train/eval-split circuit discovery with disjoint EVAL sufficiency/necessity
   verification, matched per-layer-cardinality random-circuit nulls, and optional multi-layer ``o_proj`` compilation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch

from assay.core.engine import kl_rows
from assay.core.hooks import HeadIntervention, HeadRef, intervene, suspended
from assay.core.model import ModelHandle
from assay.core.stats import (
    bootstrap_ci,
    empirical_p_upper,
    holm_bonferroni,
    json_safe,
    robust_zscore,
    spearman_rho,
)

from .audit import EXPLORATORY, _check_finite
from .interactions import _is_layernorm
from .transplant import full_weights_sha256
from .verify import tolerance

__all__ = [
    "PATCHING_PRESETS",
    "get_patching_preset",
    "ResolvedTokenPairs",
    "resolve_target_foil_ids",
    "HeadEqualityResult",
    "compile_head_edit",
    "head_equality_check",
    "DLAHeadEntry",
    "DLAResult",
    "direct_logit_attribution",
    "PatchingComponent",
    "PatchingResult",
    "activation_patching",
    "AtPVerificationEntry",
    "AtPResult",
    "attribution_patching",
    "CircuitHeadEntry",
    "CircuitCompileCheck",
    "CircuitResult",
    "discover_and_verify_circuit",
    "MediatorPairEntry",
    "MediatorAuditResult",
    "mediator_interaction_audit",
]


def _normalize_heads(h: ModelHandle, layer: int, heads: int | Sequence[int]) -> list[int]:
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    # Raises a clear ValueError on hybrid linear-attention layers lacking o_proj
    h.adapter.o_proj(layer_i)
    nh = h.adapter.n_heads(layer_i)
    if isinstance(heads, bool):
        raise TypeError("heads must be an integer or sequence of integers, not bool")
    if isinstance(heads, (int, np.integer)):
        raw = [int(heads)]
    elif isinstance(heads, Sequence) and not isinstance(heads, (str, bytes)):
        raw = []
        for x in heads:
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                raise TypeError(f"head index must be an integer, got {type(x).__name__}")
            raw.append(int(x))
    else:
        raise TypeError(f"heads must be an integer or sequence of integers, got {type(heads).__name__}")
    if not raw:
        raise ValueError("heads must be non-empty")
    out = sorted(set(raw))
    bad = [x for x in out if not 0 <= x < nh]
    if bad:
        raise IndexError(f"head(s) {bad} out of range [0, {nh}) at layer {layer_i}")
    return out


def _resolve_head_compile_scale(mode: str, scale: float) -> float:
    if mode not in ("zero", "scale"):
        raise ValueError(f"compile_head_edit mode must be 'zero' or 'scale', got {mode!r}")
    if mode == "zero":
        return 0.0
    if isinstance(scale, bool) or not isinstance(scale, (int, float, np.integer, np.floating)):
        raise ValueError(f"scale must be a finite float, got {scale!r}")
    s = float(scale)
    if not math.isfinite(s):
        raise ValueError(f"scale must be finite, got {scale!r}")
    return s


@contextmanager
def compile_head_edit(
    h: ModelHandle,
    layer: int,
    heads: int | Sequence[int],
    *,
    mode: str = "zero",
    scale: float = 0.0,
) -> Iterator[dict[str, Any]]:
    """Temporarily compile a head zero/scale edit into ``o_proj(layer).weight``; restore bit-for-bit in ``finally:``.

    Handles both ``nn.Linear`` (``[d_model, n_heads * head_dim]``) and GPT-2 ``Conv1D``
    (``[n_heads * head_dim, d_model]``) transparently via :meth:`ModelHandle.w_o`.
    """
    layer_i = int(layer) if not isinstance(layer, bool) and isinstance(layer, (int, np.integer)) else layer
    head_list = _normalize_heads(h, layer_i, heads)  # validates layer, o_proj, heads
    layer_i = int(layer_i)
    eff_scale = _resolve_head_compile_scale(mode, scale)

    mod = h.adapter.o_proj(layer_i)
    hd = h.adapter.head_dim(layer_i)
    W = h.w_o(layer_i)  # [d_model, n_heads * head_dim] view (transposed for Conv1D)
    saved_weight = mod.weight.detach().clone()
    try:
        with torch.no_grad():
            for head in head_list:
                sl = slice(head * hd, (head + 1) * hd)
                if eff_scale == 0.0:
                    W[:, sl] = 0.0
                else:
                    W[:, sl] *= eff_scale
            delta_frob = float((mod.weight.detach().double() - saved_weight.double()).norm())
        changed = [
            f"layer {layer_i} {h.adapter.spec.attn_attr}.{h.adapter.spec.o_proj_attr}.weight: "
            f"heads {head_list} scaled by {eff_scale:g} (||dW||_F={delta_frob:.4g})"
        ]
        yield {
            "layer": layer_i,
            "heads": head_list,
            "mode": mode,
            "scale": eff_scale,
            "delta_frob": delta_frob,
            "conv1d": bool(h.adapter.conv1d),
            "has_post_attn_norm": bool(h.adapter.has_post_attn_norm(layer_i)),
            "changed": changed,
        }
    finally:
        with torch.no_grad():
            mod.weight.copy_(saved_weight)


@dataclass(frozen=True)
class HeadEqualityResult:
    """Parity check comparing hooked :class:`HeadIntervention` against compiled ``o_proj`` column scaling."""

    model: str
    family: str
    layer: int
    heads: list[int]
    mode: str
    scale: float
    dtype: str
    tolerance: float
    max_abs_diff: float
    equal: bool
    edit_effect: float
    has_post_attn_norm: bool
    restored: bool
    fingerprint_before: str
    fingerprint_after: str
    changed: list[str]
    warnings: list[str]
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def head_equality_check(
    h: ModelHandle,
    layer: int,
    heads: int | Sequence[int],
    texts: Sequence[str] | str,
    *,
    mode: str = "zero",
    scale: float = 0.0,
) -> HeadEqualityResult:
    """Verify hooked head ablation/scaling matches compiled ``o_proj`` weight editing and restores weights bit-for-bit."""
    head_list = _normalize_heads(h, layer, heads)
    layer_i = int(layer)
    eff_scale = _resolve_head_compile_scale(mode, scale)
    txts = [texts] if isinstance(texts, str) else [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("head_equality_check requires at least one non-empty text")

    before = full_weights_sha256(h)
    batch = h.model_inputs(txts)
    mask = batch["attention_mask"].bool()
    ivs = [
        HeadIntervention(
            layer=layer_i,
            head=head,
            mode="zero" if mode == "zero" else "scale",
            value=None if mode == "zero" else eff_scale,
        )
        for head in head_list
    ]

    with torch.no_grad():
        base = h.model(**batch, use_cache=False).logits[mask].double().cpu()
        with intervene(h, ivs):
            live = h.model(**batch, use_cache=False).logits[mask].double().cpu()
        with compile_head_edit(h, layer_i, head_list, mode=mode, scale=eff_scale) as info:
            compiled = h.model(**batch, use_cache=False).logits[mask].double().cpu()

    after = full_weights_sha256(h)
    diff = float((live - compiled).abs().max())
    edit_eff = float((live - base).abs().max())
    _check_finite(diff, edit_eff)
    tol = tolerance(h.dtype)

    has_post = bool(h.adapter.has_post_attn_norm(layer_i))
    warnings: list[str] = []
    if has_post:
        warnings.append(
            f"{h.family} applies a post-attention norm after o_proj: scaling o_proj columns matches the o_proj "
            "pre-hook exactly before the norm, but the post-attention norm couples head outputs nonlinearly when "
            "entering the residual stream."
        )
    caveat = (
        f"Compared logits on every real token of {len(txts)} passage(s) in {h.dtype}. Hooked head {mode} "
        f"(scale={eff_scale:g}) matches compiled o_proj weight columns within tolerance {tol:g} "
        f"(max |diff|={diff:.3e}, edit_effect={edit_eff:.3e}), with full_weights_sha256 restored bit-for-bit."
    )
    if has_post:
        caveat += f" Post-attention-norm family ({h.family}): parity holds because o_proj precedes the norm."

    return HeadEqualityResult(
        model=h.name,
        family=h.family,
        layer=layer_i,
        heads=head_list,
        mode=mode,
        scale=eff_scale,
        dtype=str(h.dtype),
        tolerance=tol,
        max_abs_diff=diff,
        equal=bool(diff <= tol),
        edit_effect=edit_eff,
        has_post_attn_norm=has_post,
        restored=bool(after == before),
        fingerprint_before=before,
        fingerprint_after=after,
        changed=list(info["changed"]),
        warnings=warnings,
        caveat=caveat,
    )


# ============================================================================ counterfactual presets & tokens
PATCHING_PRESETS: dict[str, dict[str, Any]] = {
    "ioi": {
        "description": "Indirect Object Identification: 12 clean/corrupted subject-swap pairs.",
        "pairs": (
            (
                "When Mary and John went to the store, John gave a drink to",
                "When Mary and John went to the store, Mary gave a drink to",
                " Mary",
                " John",
            ),
            (
                "When Anne and Paul visited the park, Paul handed a book to",
                "When Anne and Paul visited the park, Anne handed a book to",
                " Anne",
                " Paul",
            ),
            (
                "After Sarah and David finished lunch, David passed the salt to",
                "After Sarah and David finished lunch, Sarah passed the salt to",
                " Sarah",
                " David",
            ),
            (
                "While Emily and Lucas walked to school, Lucas lent a coat to",
                "While Emily and Lucas walked to school, Emily lent a coat to",
                " Emily",
                " Lucas",
            ),
            (
                "When Clara and Henry entered the room, Henry offered a seat to",
                "When Clara and Henry entered the room, Clara offered a seat to",
                " Clara",
                " Henry",
            ),
            (
                "After Alice and Brian left the station, Brian gave a ticket to",
                "After Alice and Brian left the station, Alice gave a ticket to",
                " Alice",
                " Brian",
            ),
            (
                "While Grace and Peter waited outside, Peter sent a message to",
                "While Grace and Peter waited outside, Grace sent a message to",
                " Grace",
                " Peter",
            ),
            (
                "When Helen and Oscar met at noon, Oscar brought flowers to",
                "When Helen and Oscar met at noon, Helen brought flowers to",
                " Helen",
                " Oscar",
            ),
            (
                "After Laura and Kevin crossed the bridge, Kevin showed a map to",
                "After Laura and Kevin crossed the bridge, Laura showed a map to",
                " Laura",
                " Kevin",
            ),
            (
                "While Julia and Simon sat by the lake, Simon told a story to",
                "While Julia and Simon sat by the lake, Julia told a story to",
                " Julia",
                " Simon",
            ),
            (
                "When Chloe and Frank reached the gate, Frank tossed the keys to",
                "When Chloe and Frank reached the gate, Chloe tossed the keys to",
                " Chloe",
                " Frank",
            ),
            (
                "After Maria and Jacob arrived at work, Jacob poured coffee for",
                "After Maria and Jacob arrived at work, Maria poured coffee for",
                " Maria",
                " Jacob",
            ),
        ),
    },
    "factual": {
        "description": "Capital/country and landmark recall: 12 paired factual prompts.",
        "pairs": (
            ("The capital of France is", "The capital of Italy is", " Paris", " Rome"),
            ("The capital of Japan is", "The capital of Spain is", " Tokyo", " Madrid"),
            ("The capital of Germany is", "The capital of Greece is", " Berlin", " Athens"),
            ("The capital of Egypt is", "The capital of Peru is", " Cairo", " Lima"),
            ("The capital of Norway is", "The capital of Poland is", " Oslo", " Warsaw"),
            ("The capital of India is", "The capital of Korea is", " Delhi", " Seoul"),
            ("The Eiffel Tower is in", "The Colosseum is in", " Paris", " Rome"),
            ("The Pyramids are in", "The Taj Mahal is in", " Egypt", " India"),
            ("Mount Fuji is in", "Big Ben is in", " Japan", " London"),
            ("The Amazon River flows through", "The Nile River flows through", " Brazil", " Egypt"),
            ("The currency of Japan is the", "The currency of Britain is the", " yen", " pound"),
            ("The language spoken in Spain is", "The language spoken in France is", " Spanish", " French"),
        ),
    },
    "arithmetic": {
        "description": "Single-digit arithmetic and successor recall: 12 paired prompts.",
        "pairs": (
            ("2 + 2 =", "2 + 3 =", " 4", " 5"),
            ("3 + 4 =", "3 + 5 =", " 7", " 8"),
            ("5 + 1 =", "5 + 2 =", " 6", " 7"),
            ("1 + 1 =", "1 + 2 =", " 2", " 3"),
            ("4 + 4 =", "4 + 5 =", " 8", " 9"),
            ("6 - 2 =", "6 - 1 =", " 4", " 5"),
            ("9 - 3 =", "9 - 2 =", " 6", " 7"),
            ("8 - 5 =", "8 - 4 =", " 3", " 4"),
            ("2 * 3 =", "2 * 4 =", " 6", " 8"),
            ("3 * 3 =", "3 * 2 =", " 9", " 6"),
            ("The number after 4 is", "The number after 6 is", " 5", " 7"),
            ("The number after 7 is", "The number after 2 is", " 8", " 3"),
        ),
    },
    "syntax": {
        "description": "Subject-verb singular/plural agreement with distractor phrases: 12 paired prompts.",
        "pairs": (
            ("The dog near the trees", "The dogs near the tree", " is", " are"),
            ("The cat on the chairs", "The cats on the chair", " is", " are"),
            ("The bird above the clouds", "The birds above the cloud", " is", " are"),
            ("The key to the cabinets", "The keys to the cabinet", " is", " are"),
            ("The book on the shelves", "The books on the shelf", " is", " are"),
            ("The ship near the rocks", "The ships near the rock", " is", " are"),
            ("The students in the hall", "The student in the halls", " are", " is"),
            ("The drivers on the road", "The driver on the roads", " are", " is"),
            ("The flowers in the vase", "The flower in the vases", " are", " is"),
            ("The lamps in the room", "The lamp in the rooms", " are", " is"),
            ("The rivers near the town", "The river near the towns", " are", " is"),
            ("The apples in the basket", "The apple in the baskets", " are", " is"),
        ),
    },
}


def get_patching_preset(name: str) -> dict[str, Any]:
    """Return a copy of one built-in counterfactual prompt suite (``ioi``, ``factual``, ``arithmetic``, ``syntax``)."""
    if not isinstance(name, str) or name.strip().lower() not in PATCHING_PRESETS:
        raise ValueError(f"unknown patching preset {name!r}; expected one of {tuple(PATCHING_PRESETS)}")
    key = name.strip().lower()
    entry = PATCHING_PRESETS[key]
    pairs = entry["pairs"]
    return {
        "name": key,
        "description": entry["description"],
        "clean_prompts": [p[0] for p in pairs],
        "corrupt_prompts": [p[1] for p in pairs],
        "targets": [p[2] for p in pairs],
        "foils": [p[3] for p in pairs],
    }


@dataclass(frozen=True)
class ResolvedTokenPairs:
    """Resolved target and foil vocabulary IDs with exact decoded tokens and multi-token fallback accounting."""

    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    n_multi_token_fallbacks: int
    warnings: list[str]


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if torch.is_tensor(ids):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def _decode_one_id(tokenizer: Any, token_id: int) -> str:
    try:
        return str(tokenizer.decode([token_id], skip_special_tokens=False))
    except TypeError:
        return str(tokenizer.decode([token_id]))


def resolve_target_foil_ids(
    h: ModelHandle,
    targets: Sequence[str | int],
    foils: Sequence[str | int],
) -> ResolvedTokenPairs:
    """Resolve target/foil strings (or integer token IDs) to distinct single next-token IDs.

    On BPE tokenizers, single-token strings map 1-to-1. On byte tokenizers or multi-subword words, takes the first
    distinct token (stripping a shared leading whitespace prefix when both targets and foils begin with the same
    leading-space token) and records ``n_multi_token_fallbacks`` plus an explicit warning.
    """
    if isinstance(targets, (str, bytes)) or isinstance(foils, (str, bytes)):
        raise TypeError("targets and foils must be sequences of strings or token IDs, not bare strings")
    t_list = list(targets)
    f_list = list(foils)
    if not t_list or len(t_list) != len(f_list):
        raise ValueError(f"targets ({len(t_list)}) and foils ({len(f_list)}) must be non-empty and equal length")

    vocab = h.vocab_size
    t_ids: list[int] = []
    f_ids: list[int] = []
    t_toks: list[str] = []
    f_toks: list[str] = []
    n_fallback = 0

    for idx, (t_item, f_item) in enumerate(zip(t_list, f_list)):
        if isinstance(t_item, bool) or isinstance(f_item, bool):
            raise TypeError(f"pair {idx}: target/foil cannot be bool")
        if isinstance(t_item, (int, np.integer)) and isinstance(f_item, (int, np.integer)):
            tid, fid = int(t_item), int(f_item)
            if not (0 <= tid < vocab and 0 <= fid < vocab):
                raise IndexError(f"pair {idx}: token id out of range [0, {vocab}) (got {tid}, {fid})")
            if tid == fid:
                raise ValueError(f"pair {idx}: target and foil resolve to identical token id {tid}")
        elif isinstance(t_item, str) and isinstance(f_item, str):
            if not t_item or not f_item:
                raise ValueError(f"pair {idx}: target and foil strings must be non-empty")
            enc_t = _encode_no_special(h.tokenizer, t_item)
            enc_f = _encode_no_special(h.tokenizer, f_item)
            if not enc_t or not enc_f:
                raise ValueError(f"pair {idx}: empty tokenization for target={t_item!r} or foil={f_item!r}")
            multi = len(enc_t) > 1 or len(enc_f) > 1
            if enc_t[0] == enc_f[0] and (t_item[:1].isspace() and f_item[:1].isspace()):
                enc_t2 = _encode_no_special(h.tokenizer, t_item.lstrip())
                enc_f2 = _encode_no_special(h.tokenizer, f_item.lstrip())
                if enc_t2 and enc_f2 and enc_t2[0] != enc_f2[0]:
                    enc_t, enc_f = enc_t2, enc_f2
                    multi = True
            tid, fid = int(enc_t[0]), int(enc_f[0])
            if not (0 <= tid < vocab and 0 <= fid < vocab):
                raise IndexError(f"pair {idx}: resolved token id out of range [0, {vocab}) (got {tid}, {fid})")
            if tid == fid:
                raise ValueError(
                    f"pair {idx}: target {t_item!r} and foil {f_item!r} resolve to the same first token id {tid} "
                    f"({_decode_one_id(h.tokenizer, tid)!r})"
                )
            if multi:
                n_fallback += 1
        else:
            raise TypeError(
                f"pair {idx}: target and foil must both be str or both be int, "
                f"got {type(t_item).__name__} and {type(f_item).__name__}"
            )
        t_ids.append(tid)
        f_ids.append(fid)
        t_toks.append(_decode_one_id(h.tokenizer, tid))
        f_toks.append(_decode_one_id(h.tokenizer, fid))

    warnings: list[str] = []
    if n_fallback > 0:
        warnings.append(
            f"{n_fallback}/{len(t_ids)} target/foil pair(s) tokenized to multiple tokens; used the first distinct "
            "token ID of each pair (see target_ids/foil_ids and target_tokens/foil_tokens)."
        )
    return ResolvedTokenPairs(
        target_ids=t_ids,
        foil_ids=f_ids,
        target_tokens=t_toks,
        foil_tokens=f_toks,
        n_multi_token_fallbacks=n_fallback,
        warnings=warnings,
    )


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
    is_ln = _is_layernorm(norm_mod)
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

    if _is_layernorm(fn):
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
    if _is_layernorm(norm_mod):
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


# ============================================================================ Direct Logit Attribution (DLA)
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

    # Index ONLY the unique target/foil unembedding rows (avoids converting full [vocab, d_model] to float64 on GPU)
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
        if _is_layernorm(fn_mod)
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
                if _is_layernorm(pan)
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

    # Group prompts in one batch unless Gemma2 float64 requires unpadded per-prompt execution
    chunks: list[list[int]] = (
        [[i] for i in range(n_prompts)]
        if _needs_unpadded_single_batches(h, prompt_list)
        else [list(range(n_prompts))]
    )

    def _capture_chunk(sub_prompts: list[str]) -> tuple[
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

        def _mk_embed_pre():
            def fn(module, args):
                if args:
                    cap_embed.append(_extract_last(args[0]))

            return fn

        def _mk_oproj_pre(L: int, nh: int, hd: int):
            def fn(module, args):
                if args:
                    x_last = _extract_last(args[0])  # [B, nh * hd]
                    cap_z[L] = x_last.reshape(B, nh, hd)

            return fn

        def _mk_post_attn(L: int):
            def fn(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                cap_post_attn[L] = _extract_last(out)

            return fn

        def _mk_mlp_post(L: int):
            def fn(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                cap_mlp[L] = _extract_last(out)

            return fn

        def _mk_layer_pre(L: int):
            def fn(module, args):
                if args:
                    cap_lin_in[L] = _extract_last(args[0])

            return fn

        def _mk_layer_post(L: int):
            def fn(module, args, output):
                out = output[0] if isinstance(output, tuple) else output
                cap_lin_out[L] = _extract_last(out)

            return fn

        def _mk_fn_pre():
            def fn(module, args):
                if args:
                    cap_r_final.append(_extract_last(args[0]))

            return fn

        try:
            handles.append(h.adapter.layer(0).register_forward_pre_hook(_mk_embed_pre()))
            for L in range(n_layers):
                if L in W_o_heads:
                    nh_L = h.adapter.n_heads(L)
                    hd_L = h.adapter.head_dim(L)
                    handles.append(h.adapter.o_proj(L).register_forward_pre_hook(_mk_oproj_pre(L, nh_L, hd_L)))
                    if L in post_attn_norms:
                        handles.append(post_attn_norms[L].register_forward_hook(_mk_post_attn(L)))
                else:
                    handles.append(h.adapter.layer(L).register_forward_pre_hook(_mk_layer_pre(L)))
                    handles.append(h.adapter.layer(L).register_forward_hook(_mk_layer_post(L)))
                # Capture post-normed MLP output when post_mlp_norm exists (Gemma2/3, OLMo2/3, Ouro)
                mlp_out_mod = h.adapter.post_mlp_norm(L) or h.adapter.mlp(L)
                handles.append(mlp_out_mod.register_forward_hook(_mk_mlp_post(L)))
            handles.append(h.adapter.final_norm().register_forward_pre_hook(_mk_fn_pre()))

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

    for idxs in chunks:
        sub_prompts = [prompt_list[i] for i in idxs]
        r0_batch, rf_batch, cap_z, cap_post_attn, cap_mlp, cap_lin_in, cap_lin_out, logits_last = _capture_chunk(
            sub_prompts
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

            r_recon = r0_batch[b_i].clone()
            e_attr = float((r0_batch[b_i] * v_eff).sum())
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

            embed_sum += e_attr
            bias_sum += b_attr
            lin_attn_sum += la_attr
            per_prompt_exact.append(exact_ld)
            per_prompt_recon.append(recon_ld)
            max_logit_err = max(max_logit_err, abs(exact_ld - recon_ld))
            max_resid_err = max(max_resid_err, float((r_recon - rf).abs().max()))

    head_mean = head_sum / float(n_prompts)
    mlp_mean = mlp_sum / float(n_prompts)
    embed_mean = embed_sum / float(n_prompts)
    bias_mean = bias_sum / float(n_prompts)
    lin_attn_mean = lin_attn_sum / float(n_prompts)
    exact_mean = float(np.mean(per_prompt_exact))
    recon_mean = float(np.mean(per_prompt_recon))
    _check_finite(embed_mean, bias_mean, lin_attn_mean, exact_mean, recon_mean, max_logit_err, max_resid_err)

    # Compute within-layer and global robust z-scores over standard attention heads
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
    warnings = list(resolved.warnings)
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


# ============================================================================ shared counterfactual helpers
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


# ============================================================================ Activation Patching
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
    _check_finite(patched_ld, delta_ld, kl_to_clean, eff_score)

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

    n_ctl_req = int(n_controls)
    seed_i = int(seed)
    alpha_f = float(alpha)

    # Freeze effective_positions ONCE on the full prompt pair list before any TRAIN/EVAL split.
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

    cap_kw = dict(
        head_layers=layer_list if granularity == "head" else (),
        mlp_layers=layer_list if granularity == "mlp" else (),
        resid_layers=layer_list if granularity == "resid" else (),
    )
    n_total = len(clean)
    n_heads = h.n_heads if h.adapter.attn_layers() else 0
    unit_list: list[tuple[int, int] | int]
    if granularity == "head":
        unit_list = [(L, hd) for L in layer_list for hd in range(h.adapter.n_heads(L))]
    else:
        unit_list = list(layer_list)

    scores_grid: Any = (
        np.zeros((h.n_layers, n_heads), dtype=np.float64)
        if granularity == "head"
        else np.zeros(h.n_layers, dtype=np.float64)
    )

    use_split = bool(split_inference and not overlap_exploratory and n_total >= 4 and n_ctl_req > 0)

    if use_split:
        ss = np.random.SeedSequence(seed_i)
        s_split, s_null, s_boot, s_tok = ss.spawn(4)
        rng_split = np.random.default_rng(s_split)
        perm = rng_split.permutation(n_total).tolist()
        n_train = n_total // 2
        train_indices = sorted(perm[:n_train])
        eval_indices = sorted(perm[n_train:])

        uniq_real, t_map_all, f_map_all, null_vocab_draws = _sample_random_vocab_tuples(
            h.vocab_size,
            resolved.target_ids,
            resolved.foil_ids,
            n_ctl_req,
            np.random.default_rng(s_tok),
        )
        all_cols = sorted(set(uniq_real) | {tok for u in null_vocab_draws for tok in u})
        col_to_pos = {tok: idx for idx, tok in enumerate(all_cols)}
        cols_t = torch.tensor(all_cols, dtype=torch.long)
        tr_tmap = [t_map_all[i] for i in train_indices]
        tr_fmap = [f_map_all[i] for i in train_indices]
        ev_tmap = [t_map_all[i] for i in eval_indices]
        ev_fmap = [f_map_all[i] for i in eval_indices]

        tr_clean = [clean[i] for i in train_indices]
        tr_corrupt = [corrupt[i] for i in train_indices]
        tr_tids = [resolved.target_ids[i] for i in train_indices]
        tr_fids = [resolved.foil_ids[i] for i in train_indices]

        ev_clean = [clean[i] for i in eval_indices]
        ev_corrupt = [corrupt[i] for i in eval_indices]
        ev_tids = [resolved.target_ids[i] for i in eval_indices]
        ev_fids = [resolved.foil_ids[i] for i in eval_indices]

        tr_single = _needs_unpadded_single_batches(h, tr_clean) or _needs_unpadded_single_batches(h, tr_corrupt)
        tr_clean_run = _capture_cached_run(
            h, _build_chunks(h, tr_clean, force_single=tr_single), tr_tids, tr_fids, **cap_kw
        )
        tr_corrupt_run = _capture_cached_run(
            h, _build_chunks(h, tr_corrupt, force_single=tr_single), tr_tids, tr_fids, **cap_kw
        )

        ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
        ev_clean_run = _capture_cached_run(
            h, _build_chunks(h, ev_clean, force_single=ev_single), ev_tids, ev_fids, **cap_kw
        )
        ev_corrupt_run = _capture_cached_run(
            h, _build_chunks(h, ev_corrupt, force_single=ev_single), ev_tids, ev_fids, **cap_kw
        )

        tr_clean_ld = float(tr_clean_run.per_prompt_ld.mean())
        tr_corrupt_ld = float(tr_corrupt_run.per_prompt_ld.mean())
        tr_gap = tr_clean_ld - tr_corrupt_ld
        tr_base_kl = float(kl_rows(tr_clean_run.logprobs_last, tr_corrupt_run.logprobs_last).mean())
        tr_gap_valid = abs(tr_gap) >= 1e-9
        tr_kl_valid = tr_base_kl >= 1e-12

        ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
        ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
        ev_gap = ev_clean_ld - ev_corrupt_ld
        ev_base_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
        ev_gap_valid = abs(ev_gap) >= 1e-9
        ev_kl_valid = ev_base_kl >= 1e-12

        clean_ld = float(np.concatenate([tr_clean_run.per_prompt_ld, ev_clean_run.per_prompt_ld]).mean())
        corrupt_ld = float(np.concatenate([tr_corrupt_run.per_prompt_ld, ev_corrupt_run.per_prompt_ld]).mean())
        baseline_gap = clean_ld - corrupt_ld
        baseline_kl = float(
            np.concatenate([
                kl_rows(tr_clean_run.logprobs_last, tr_corrupt_run.logprobs_last).numpy(),
                kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).numpy(),
            ]).mean()
        )
        _check_finite(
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

        # Stage 1: Discovery strictly on TRAIN (slicing all_cols simultaneously -> zero extra TRAIN forwards)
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

        ranked_train = sorted(
            train_components, key=lambda c: (-c.effect_score, c.layer, -1 if c.head is None else c.head)
        )
        k_eff = min(int(top_k), len(ranked_train))
        top_train = ranked_train[:k_eff]

        def _unit_of(c: PatchingComponent) -> tuple[int, int] | int:
            return (c.layer, int(c.head)) if granularity == "head" else c.layer

        def _unit_tiebreak(u: tuple[int, int] | int) -> tuple[int, int]:
            if granularity == "head":
                assert isinstance(u, tuple)
                return (int(u[0]), int(u[1]))
            return (int(u), -1)  # type: ignore[arg-type]

        selected_units: set[tuple[int, int] | int] = {_unit_of(c) for c in top_train}

        # Stage 1b: TRAIN argmax selection for each random-vocab equivalence-class draw U^(b)
        tr_clean_cols = tr_clean_run.logits_last[:, cols_t].numpy()
        tr_corrupt_cols = tr_corrupt_run.logits_last[:, cols_t].numpy()
        ev_clean_cols = ev_clean_run.logits_last[:, cols_t].numpy()
        ev_corrupt_cols = ev_corrupt_run.logits_last[:, cols_t].numpy()
        ar_tr = np.arange(len(tr_tmap), dtype=np.int64)
        ar_ev = np.arange(len(ev_tmap), dtype=np.int64)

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
                tb = _unit_tiebreak(u)
                cand_key = (-eff_tr_u, tb[0], tb[1])
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_u = u
            null_winner_units.append(best_u)

        # Stage 2: Choose matched-layer unselected controls before running EVAL
        rng_null = np.random.default_rng(s_null)
        chosen_controls_per_top: list[list[tuple[int, int] | int]] = []
        scopes_used: set[str] = set()
        layer_fallback_warned: set[int] = set()
        zero_unselected_warned = False

        for comp in top_train:
            comp_u = _unit_of(comp)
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
                # top_k >= len(unit_list) left 0 unselected units; non-self units on disjoint EVAL remain valid controls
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

        # Stage 3: Evaluate selected top_k + localization controls + null-vocab winners on disjoint EVAL (each once)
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
            _check_finite(ev_raw_d)
            null_eval_raw_deltas.append(ev_raw_d)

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
            ci = bootstrap_ci(per_ev, seed=int(boot_seeds[idx_t].generate_state(1)[0]))
            cis.append(ci)
            ctrl_scores = np.array(
                [eval_cache[cu][0].effect_score for cu in chosen_controls_per_top[idx_t]], dtype=np.float64
            )
            actual_n_controls_list.append(int(ctrl_scores.size))
            r_loc, p_loc = empirical_p_upper(comp_ev.effect_score, ctrl_scores)
            r_task, p_task = empirical_p_upper(comp_ev.delta_logit_diff, null_eval_raw_deltas)
            p_comb = max(p_loc, p_task)
            r_comb = max(r_loc, r_task)
            loc_ps.append(p_loc)
            task_ps.append(p_task)
            ranks.append(r_comb)
            raw_ps.append(p_comb)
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

        # Attach eval_effect onto primary evaluated components
        components = [
            replace(c, eval_effect=eval_cache[_unit_of(c)][0].effect_score) if _unit_of(c) in primary_eval_units else c
            for c in train_components
        ]

        loc_nc = min(actual_n_controls_list) if actual_n_controls_list else 0
        actual_nc = min(loc_nc, len(null_eval_raw_deltas))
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
        any_sig = any(c.significant for c in top_calibrated)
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
            clean_logit_diff=clean_ld,
            corrupt_logit_diff=corrupt_ld,
            baseline_gap=baseline_gap,
            baseline_kl=baseline_kl,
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
            significant=any_sig,
            exploratory=False,
            token_null_deltas=null_eval_raw_deltas,
        )

    # Exploratory no-split path: never emit circular in-sample p-values.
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
    _check_finite(clean_ld, corrupt_ld, baseline_gap, baseline_kl)

    gap_valid = abs(baseline_gap) >= 1e-9
    kl_valid = baseline_kl >= 1e-12
    if not gap_valid:
        warnings.append(
            f"|baseline_gap| = {abs(baseline_gap):.3e} < 1e-9; logit_diff_recovery is set to None and ranking falls "
            "back to signed delta_logit_diff."
        )

    components = []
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


# ============================================================================ Attribution Patching (AtP)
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
                diff_4d = (src_4d - dst_4d) if effective_positions == "all" else (
                    src_4d[ar, src_c.last_pos] - dst_4d[ar, dst_c.last_pos]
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
    _check_finite(clean_ld, corrupt_ld, baseline_gap, baseline_kl)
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
    if n_ctl_eff > 0:
        pick_idx = rng.choice(len(remaining), size=n_ctl_eff, replace=False)
        ctrl_coords = [remaining[int(i)] for i in sorted(pick_idx)]
    else:
        ctrl_coords = []
    if nc_req > 0 and n_ctl_eff < nc_req:
        warnings.append(
            f"Only {n_ctl_eff} non-top head(s) available for causal faithfulness controls (requested n_controls={nc_req})."
        )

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
                target_ids=resolved.target_ids,
                foil_ids=resolved.foil_ids,
                lp_clean=clean_run.logprobs_last,
            )
            patched_ld = float(per_ld.mean())
            causal_delta = (patched_ld - corrupt_ld) if mode == "denoise" else (clean_ld - patched_ld)
            atp_delta = float(head_deltas[L, hd])
            causal_rec = (causal_delta / baseline_gap) if gap_valid else None
            atp_r = float(head_rec[L, hd]) if head_rec is not None else None
            err = abs(atp_delta - causal_delta)
            kl_c = float(per_kl.mean())
            _check_finite(causal_delta, atp_delta, err, kl_c)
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


# ============================================================================ Circuit Discovery & Verification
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
    _check_finite(diff, edit_eff)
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

    # Resolve tokens and freeze effective_positions ONCE across the full dataset before splitting.
    clean_val, corrupt_val, full_res, eff_pos, warnings = _validate_pair_prompts(
        h, clean_raw, corrupt_raw, t_raw, f_raw, positions=positions
    )

    attn_layers = _resolve_patch_layers(h, "head", layers)
    if not attn_layers:
        raise ValueError(f"family {h.family!r} has no standard attention layers for circuit discovery")
    all_heads = [(L, hd) for L in attn_layers for hd in range(h.adapter.n_heads(L))]
    k_i = int(k_heads)
    if k_i > len(all_heads):
        raise ValueError(f"k_heads={k_i} exceeds available attention heads ({len(all_heads)})")
    nc_i = int(n_controls)
    seed_i = int(seed)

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

    n_total = len(clean_all)

    # Disjoint TRAIN / EVAL split using independent RNG streams (split depends ONLY on N and seed -> zero eval leakage)
    ss = np.random.SeedSequence(seed_i)
    s_split, s_null, s_boot_suff, s_boot_nec, s_tok = ss.spawn(5)
    rng_split = np.random.default_rng(s_split)
    perm = rng_split.permutation(n_total).tolist()
    n_train = max(1, min(n_total - 1, int(round(n_total * float(train_frac)))))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    tr_pos = eff_pos
    ev_pos = eff_pos
    tr_clean = [clean_all[i] for i in train_idx]
    tr_corrupt = [corrupt_all[i] for i in train_idx]
    tr_res = _subset_resolved(work_res, train_idx)
    ev_clean = [clean_all[i] for i in eval_idx]
    ev_corrupt = [corrupt_all[i] for i in eval_idx]
    ev_res = _subset_resolved(work_res, eval_idx)

    uniq_real, t_map_all, f_map_all, null_vocab_draws = _sample_random_vocab_tuples(
        h.vocab_size,
        work_res.target_ids,
        work_res.foil_ids,
        0 if is_exploratory else nc_i,
        np.random.default_rng(s_tok),
    )
    all_cols = sorted(set(uniq_real) | {tok for u in null_vocab_draws for tok in u})
    col_to_pos = {tok: idx for idx, tok in enumerate(all_cols)}
    cols_t = torch.tensor(all_cols, dtype=torch.long)
    tr_tmap = [t_map_all[i] for i in train_idx]
    tr_fmap = [f_map_all[i] for i in train_idx]
    ev_tmap = [t_map_all[i] for i in eval_idx]
    ev_fmap = [f_map_all[i] for i in eval_idx]

    # ---- Stage 1: TRAIN discovery (STRICTLY isolated from EVAL forwards)
    train_sha = _pair_split_sha(tr_clean, tr_corrupt, tr_res.target_ids, tr_res.foil_ids)
    tr_single = _needs_unpadded_single_batches(h, tr_clean) or _needs_unpadded_single_batches(h, tr_corrupt)
    tr_clean_chunks = _build_chunks(h, tr_clean, force_single=tr_single)
    tr_corrupt_chunks = _build_chunks(h, tr_corrupt, force_single=tr_single)
    tr_clean_run = _capture_cached_run(
        h, tr_clean_chunks, tr_res.target_ids, tr_res.foil_ids, head_layers=attn_layers
    )
    tr_corrupt_run = _capture_cached_run(
        h, tr_corrupt_chunks, tr_res.target_ids, tr_res.foil_ids, head_layers=attn_layers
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
            ranked_b = sorted(all_heads, key=lambda c: (-scores_b[c], c[0], c[1]))
            null_token_circuits.append(ranked_b[:k_i])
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
            ranked_b = sorted(all_heads, key=lambda c: (-scores_b[c], c[0], c[1]))
            null_token_circuits.append(ranked_b[:k_i])

    ranked_train = sorted(all_heads, key=lambda c: (-train_head_scores[c], c[0], c[1]))
    chosen_coords = ranked_train[:k_i]
    circuit_entries = [
        CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=train_head_scores[(L, hd)])
        for L, hd in chosen_coords
    ]

    # ---- Stage 2: Disjoint EVAL verification (circuit_entries and position policy are frozen)
    eval_sha = _pair_split_sha(ev_clean, ev_corrupt, ev_res.target_ids, ev_res.foil_ids)
    ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
    ev_clean_chunks = _build_chunks(h, ev_clean, force_single=ev_single)
    ev_corrupt_chunks = _build_chunks(h, ev_corrupt, force_single=ev_single)
    ev_clean_run = _capture_cached_run(
        h, ev_clean_chunks, ev_res.target_ids, ev_res.foil_ids, head_layers=attn_layers
    )
    ev_corrupt_run = _capture_cached_run(
        h, ev_corrupt_chunks, ev_res.target_ids, ev_res.foil_ids, head_layers=attn_layers
    )

    ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
    ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
    ev_gap = ev_clean_ld - ev_corrupt_ld
    ev_base_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
    _check_finite(ev_clean_ld, ev_corrupt_ld, ev_gap, ev_base_kl)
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

    def _eval_circuit_pair_cached(
        coords: Sequence[tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = tuple(sorted((int(L), int(hd)) for L, hd in coords))
        if key not in eval_circuit_cache:
            s_ld, s_kl, s_cols = _eval_patched_units_with_cols(
                h,
                ev_corrupt_run,
                ev_clean_run,
                granularity="head",
                units=key,
                effective_positions=ev_pos,
                target_ids=ev_res.target_ids,
                foil_ids=ev_res.foil_ids,
                lp_clean=ev_clean_run.logprobs_last,
                extra_cols=cols_t,
            )
            n_ld, n_kl, n_cols = _eval_patched_units_with_cols(
                h,
                ev_clean_run,
                ev_corrupt_run,
                granularity="head",
                units=key,
                effective_positions=ev_pos,
                target_ids=ev_res.target_ids,
                foil_ids=ev_res.foil_ids,
                lp_clean=ev_clean_run.logprobs_last,
                extra_cols=cols_t,
            )
            assert s_cols is not None and n_cols is not None
            eval_circuit_cache[key] = (s_ld, s_kl, s_cols, n_ld, n_kl, n_cols)
        return eval_circuit_cache[key]

    suff_ld, suff_kl, _, nec_ld, nec_kl, _ = _eval_circuit_pair_cached(chosen_coords)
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

    # ---- Stage 3: Without-replacement matched random-circuit null + full-pipeline random-vocab null on EVAL
    layer_counts = Counter(L for L, _ in chosen_coords)
    ctrl_suff_scores: list[float] = []
    ctrl_nec_scores: list[float] = []
    tok_suff_deltas: list[float] = []
    tok_nec_deltas: list[float] = []

    if is_exploratory:
        n_unique_null_circuits = 0
        null_circuit_capacity = 0
        rank_suff: int | None = None
        rank_nec: int | None = None
        p_suff_circ: float | None = None
        p_nec_circ: float | None = None
        p_suff_tok: float | None = None
        p_nec_tok: float | None = None
        p_suff: float | None = None
        p_nec: float | None = None
    else:
        rng_null = np.random.default_rng(s_null)
        sampled_circuits, null_circuit_capacity = _sample_unique_matched_circuits(
            h,
            chosen_coords,
            nc_i,
            rng_null,
            warnings,
            context_label="discovered circuit",
        )
        n_unique_null_circuits = len(sampled_circuits)
        for null_coords in sampled_circuits:
            c_sld, _, _, c_nld, _, _ = _eval_circuit_pair_cached(null_coords)
            cs_delta = float((c_sld - ev_corrupt_run.per_prompt_ld).mean())
            cn_delta = float((ev_clean_run.per_prompt_ld - c_nld).mean())
            ctrl_suff_scores.append((cs_delta / ev_gap) if ev_gap_valid else cs_delta)
            ctrl_nec_scores.append((cn_delta / ev_gap) if ev_gap_valid else cn_delta)

        ev_clean_cols = ev_clean_run.logits_last[:, cols_t].numpy()
        ev_corrupt_cols = ev_corrupt_run.logits_last[:, cols_t].numpy()
        ar_ev = np.arange(len(ev_tmap), dtype=np.int64)
        for circ_b, ut in zip(null_token_circuits, null_vocab_draws):
            _, _, s_cols_b, _, _, n_cols_b = _eval_circuit_pair_cached(circ_b)
            ev_tc = [col_to_pos[ut[m]] for m in ev_tmap]
            ev_fc = [col_to_pos[ut[m]] for m in ev_fmap]
            ev_cld_b = float((ev_clean_cols[ar_ev, ev_tc] - ev_clean_cols[ar_ev, ev_fc]).mean())
            ev_xld_b = float((ev_corrupt_cols[ar_ev, ev_tc] - ev_corrupt_cols[ar_ev, ev_fc]).mean())
            s_ld_b = float((s_cols_b[ar_ev, ev_tc] - s_cols_b[ar_ev, ev_fc]).mean())
            n_ld_b = float((n_cols_b[ar_ev, ev_tc] - n_cols_b[ar_ev, ev_fc]).mean())
            sd_b = s_ld_b - ev_xld_b
            nd_b = ev_cld_b - n_ld_b
            _check_finite(sd_b, nd_b)
            tok_suff_deltas.append(sd_b)
            tok_nec_deltas.append(nd_b)

        target_suff_stat = ev_suff_rec if ev_suff_rec is not None else ev_suff_delta
        target_nec_stat = ev_nec_drop if ev_nec_drop is not None else ev_nec_delta
        r_sc, p_suff_circ = empirical_p_upper(target_suff_stat, ctrl_suff_scores)
        r_nc, p_nec_circ = empirical_p_upper(target_nec_stat, ctrl_nec_scores)
        r_st, p_suff_tok = empirical_p_upper(ev_suff_delta, tok_suff_deltas)
        r_nt, p_nec_tok = empirical_p_upper(ev_nec_delta, tok_nec_deltas)
        p_suff = max(p_suff_circ, p_suff_tok)
        p_nec = max(p_nec_circ, p_nec_tok)
        rank_suff = max(r_sc, r_st)
        rank_nec = max(r_nc, r_nt)

    comp_res = _circuit_compile_check(h, chosen_coords, ev_clean) if compile_check else None

    layer_card_str = {f"L{L}": int(layer_counts[L]) for L in sorted(layer_counts)}
    suff_str = "n/a" if ev_suff_rec is None else f"{ev_suff_rec:+.3f}"
    nec_str = "n/a" if ev_nec_drop is None else f"{ev_nec_drop:+.3f}"
    if is_exploratory:
        caveat = (
            f"Exploratory circuit discovery ({discovery}, k_heads={k_i}) over {n_total} prompt pair(s) "
            f"({n_train} TRAIN / {len(eval_idx)} EVAL) on {h.name} ({h.dtype}): sufficiency recovery {suff_str}, "
            f"necessity drop {nec_str}; empirical p-values are omitted due to allow_overlap=True. {EXPLORATORY}"
        )
    else:
        assert p_suff is not None and p_nec is not None
        assert p_suff_circ is not None and p_suff_tok is not None
        assert p_nec_circ is not None and p_nec_tok is not None
        caveat = (
            f"Train/eval-split circuit discovery ({discovery}, k_heads={k_i}) over {n_total} prompt pair(s) "
            f"({n_train} TRAIN / {len(eval_idx)} EVAL) on {h.name} ({h.dtype}). On disjoint EVAL: sufficiency recovery "
            f"{suff_str} (p={p_suff:.3g}; p_circuits={p_suff_circ:.3g} across {n_unique_null_circuits} unique circuits, "
            f"p_tokens={p_suff_tok:.3g}), necessity drop {nec_str} (p={p_nec:.3g}; p_circuits={p_nec_circ:.3g}, "
            f"p_tokens={p_nec_tok:.3g}) for cardinality {layer_card_str}. {EXPLORATORY}"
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
        train_effective_positions=tr_pos,
        eval_effective_positions=ev_pos,
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        prompts=clean_all,
        corrupt_prompts=corrupt_all,
        target_ids=work_res.target_ids,
        foil_ids=work_res.foil_ids,
        target_tokens=work_res.target_tokens,
        foil_tokens=work_res.foil_tokens,
        circuit_heads=circuit_entries,
        layer_cardinality=layer_card_str,
        train_baseline_gap=tr_gap,
        eval_clean_logit_diff=ev_clean_ld,
        eval_corrupt_logit_diff=ev_corrupt_ld,
        eval_baseline_gap=ev_gap,
        eval_baseline_kl=ev_base_kl,
        eval_sufficiency_delta=ev_suff_delta,
        eval_sufficiency_recovery=ev_suff_rec,
        eval_sufficiency_kl_to_clean=ev_suff_kl,
        eval_sufficiency_kl_recovery=ev_suff_kl_rec,
        eval_sufficiency_ci_95=ev_suff_ci,
        eval_necessity_delta=ev_nec_delta,
        eval_necessity_drop=ev_nec_drop,
        eval_necessity_kl=ev_nec_kl,
        eval_necessity_kl_fraction=ev_nec_kl_frac,
        eval_necessity_ci_95=ev_nec_ci,
        control_sufficiency_scores=ctrl_suff_scores,
        control_necessity_scores=ctrl_nec_scores,
        rank_sufficiency=rank_suff,
        p_sufficiency=p_suff,
        rank_necessity=rank_nec,
        p_necessity=p_nec,
        compile_check=comp_res,
        n_controls=0 if is_exploratory else min(nc_i, n_unique_null_circuits, len(tok_suff_deltas)),
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        n_unique_null_circuits=n_unique_null_circuits,
        null_circuit_capacity=null_circuit_capacity,
        p_sufficiency_vs_random_circuits=p_suff_circ,
        p_necessity_vs_random_circuits=p_nec_circ,
        p_sufficiency_vs_random_tokens=p_suff_tok,
        p_necessity_vs_random_tokens=p_nec_tok,
        token_null_sufficiency_deltas=tok_suff_deltas,
        token_null_necessity_deltas=tok_nec_deltas,
        exploratory=is_exploratory,
        n_controls_requested=nc_i,
    )


# ============================================================================ Multiple-Mediator & Backup-Head Audit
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

    clean_raw = list(clean_prompts)
    corrupt_raw = list(corrupt_prompts)
    if not clean_raw or len(clean_raw) != len(corrupt_raw):
        raise ValueError(
            f"clean_prompts ({len(clean_raw)}) and corrupt_prompts ({len(corrupt_raw)}) must be non-empty and equal length"
        )
    if any(not isinstance(p, str) or not p.strip() for p in clean_raw + corrupt_raw):
        raise ValueError("all clean_prompts and corrupt_prompts must be non-empty strings")
    t_raw = list(target_tokens)
    f_raw = list(foil_tokens)
    if len(t_raw) != len(clean_raw) or len(f_raw) != len(clean_raw):
        raise ValueError("target_tokens and foil_tokens must match the number of prompt pairs")

    # Resolve tokens and freeze effective_positions ONCE across the full dataset before splitting.
    clean_val, corrupt_val, full_res, eff_pos, warnings = _validate_pair_prompts(
        h, clean_raw, corrupt_raw, t_raw, f_raw, positions=positions
    )

    nc_i = int(n_controls)
    seed_i = int(seed)
    ss = np.random.SeedSequence(seed_i)
    s_split, s_null, s_boot_joint, s_boot_surplus, s_boot_pairs = ss.spawn(5)

    prespecified = heads is not None
    uniq_idx, n_dups = _dedup_observation_pairs(clean_val, corrupt_val, full_res)
    n_uniq = len(uniq_idx)
    is_exploratory = False

    if prespecified:
        assert heads is not None
        chosen_coords = _parse_mediator_heads(h, heads)
        k_eff = len(chosen_coords)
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
        candidate_entries = [
            CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=0.0) for L, hd in chosen_coords
        ]
        ev_clean, ev_corrupt, ev_res, ev_pos = clean_all, corrupt_all, work_res, eff_pos
        train_sha: str | None = None
        eval_sha = _pair_split_sha(ev_clean, ev_corrupt, ev_res.target_ids, ev_res.foil_ids)
        n_train = 0
        eval_idx = list(range(n_total))
        eff_train_frac: float | None = None
        eff_discovery = "prespecified"
        eval_head_layers = sorted({L for L, _ in chosen_coords})
    else:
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

        n_tr_u = max(1, min(n_uniq - 1, int(round(n_uniq * float(train_frac))))) if n_uniq >= 2 else 0
        n_ev_u = n_uniq - n_tr_u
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
        rng_split = np.random.default_rng(s_split)
        perm = rng_split.permutation(n_total).tolist()
        n_train = max(1, min(n_total - 1, int(round(n_total * float(train_frac)))))
        train_idx = perm[:n_train]
        eval_idx = perm[n_train:]

        # Stage 1: TRAIN discovery (strictly isolated from EVAL forwards)
        tr_pos = eff_pos
        ev_pos = eff_pos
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
                h,
                tr_clean_run,
                tr_corrupt_run,
                attn_layers=attn_layers,
                mlp_layers=(),
                mode=mode,
                effective_positions=tr_pos,
                target_ids=tr_res.target_ids,
                foil_ids=tr_res.foil_ids,
            )
            for L, hd in all_heads:
                d_val = float(tr_deltas[L, hd])
                train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val
        else:
            tr_dst, tr_src = (tr_corrupt_run, tr_clean_run) if mode == "denoise" else (tr_clean_run, tr_corrupt_run)
            tr_base_ld = float(tr_corrupt_run.per_prompt_ld.mean() if mode == "denoise" else tr_clean_run.per_prompt_ld.mean())
            for L, hd in all_heads:
                per_ld, _ = _eval_patched_units(
                    h,
                    tr_dst,
                    tr_src,
                    granularity="head",
                    units=[(L, hd)],
                    effective_positions=tr_pos,
                    target_ids=tr_res.target_ids,
                    foil_ids=tr_res.foil_ids,
                    lp_clean=tr_clean_run.logprobs_last,
                )
                d_val = (float(per_ld.mean()) - tr_base_ld) if mode == "denoise" else (tr_base_ld - float(per_ld.mean()))
                train_head_scores[(L, hd)] = (d_val / tr_gap) if tr_gap_valid else d_val

        ranked_train = sorted(all_heads, key=lambda c: (-train_head_scores[c], c[0], c[1]))
        chosen_coords = ranked_train[:k_eff]
        candidate_entries = [
            CircuitHeadEntry(layer=L, head=hd, ref=f"L{L} H{hd}", train_score=train_head_scores[(L, hd)])
            for L, hd in chosen_coords
        ]

        eval_sha = _pair_split_sha(ev_clean, ev_corrupt, ev_res.target_ids, ev_res.foil_ids)
        eff_train_frac = float(train_frac)
        eff_discovery = discovery
        eval_head_layers = sorted({L for L, _ in chosen_coords})

    # Stage 2: Evaluate marginals, joint, pairwise backup matrix, and matched-cardinality null on EVAL
    ev_single = _needs_unpadded_single_batches(h, ev_clean) or _needs_unpadded_single_batches(h, ev_corrupt)
    ev_clean_run = _capture_cached_run(
        h,
        _build_chunks(h, ev_clean, force_single=ev_single),
        ev_res.target_ids,
        ev_res.foil_ids,
        head_layers=eval_head_layers,
    )
    ev_corrupt_run = _capture_cached_run(
        h,
        _build_chunks(h, ev_corrupt, force_single=ev_single),
        ev_res.target_ids,
        ev_res.foil_ids,
        head_layers=eval_head_layers,
    )

    ev_clean_ld = float(ev_clean_run.per_prompt_ld.mean())
    ev_corrupt_ld = float(ev_corrupt_run.per_prompt_ld.mean())
    baseline_gap = ev_clean_ld - ev_corrupt_ld
    baseline_kl = float(kl_rows(ev_clean_run.logprobs_last, ev_corrupt_run.logprobs_last).mean())
    _check_finite(ev_clean_ld, ev_corrupt_ld, baseline_gap, baseline_kl)

    dst_run, src_run = (ev_corrupt_run, ev_clean_run) if mode == "denoise" else (ev_clean_run, ev_corrupt_run)
    single_cache: dict[tuple[int, int], np.ndarray] = {}

    def _per_prompt_delta(units: Sequence[tuple[int, int]]) -> np.ndarray:
        if len(units) == 1 and units[0] in single_cache:
            return single_cache[units[0]]
        per_ld, _ = _eval_patched_units(
            h,
            dst_run,
            src_run,
            granularity="head",
            units=units,
            effective_positions=ev_pos,
            target_ids=ev_res.target_ids,
            foil_ids=ev_res.foil_ids,
            lp_clean=ev_clean_run.logprobs_last,
        )
        per_d = (per_ld - ev_corrupt_run.per_prompt_ld) if mode == "denoise" else (ev_clean_run.per_prompt_ld - per_ld)
        if not bool(np.isfinite(per_d).all()):
            raise FloatingPointError("mediator_interaction_audit produced non-finite logit-diff deltas")
        if len(units) == 1:
            single_cache[units[0]] = per_d
        return per_d

    # Marginals & joint for candidate set C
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
    _check_finite(joint_effect, sum_of_marginals, interaction_surplus)
    if additivity_ratio is not None:
        _check_finite(additivity_ratio)

    interaction_regime = _classify_interaction_regime(
        mode=mode,
        joint_effect=joint_effect,
        sum_of_marginals=sum_of_marginals,
        interaction_surplus=interaction_surplus,
        baseline_gap=baseline_gap,
    )
    joint_std, joint_iqr, joint_sc = _prompt_dispersion(per_joint, joint_effect)
    joint_ci = bootstrap_ci(per_joint, seed=int(s_boot_joint.generate_state(1)[0]))
    surplus_ci = bootstrap_ci(per_surplus, seed=int(s_boot_surplus.generate_state(1)[0]))

    # Pairwise conditional backup matrix over all k*(k-1) ordered pairs (caching unordered {A, B})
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
                unordered_cache[key_ab] = per_joint if k_eff == 2 else _per_prompt_delta([c_a, c_b])
            per_ab = unordered_cache[key_ab]

            da = float(per_marginal[c_a].mean())
            db = float(per_marginal[c_b].mean())
            dab = float(per_ab.mean())
            pair_surplus = float(dab - (da + db))
            # Exact conditional effects:
            # - mode='noise': marginal B corrupts B while A is clean (delta_b_given_a_clean = db);
            #   corrupting B AFTER A is corrupted gives delta_b_given_not_a = dab - da;
            #   backup_amplification = delta_b_given_not_a - delta_b_marginal = dab - da - db.
            # - mode='denoise': marginal B denoises B while A is corrupt (delta_b_given_not_a = db);
            #   denoising B when A is already patched clean gives delta_b_given_a_clean = dab - da;
            #   backup_amplification = delta_b_given_not_a - delta_b_given_a_clean = db - (dab - da).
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
            _check_finite(da, db, dab, db_given_not_a, db_given_a_clean, pair_surplus, backup_amp, p_std, p_iqr, p_sc)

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

    n_backup_pairs = sum(1 for p in pair_entries if p.backup_detected)
    backup_heads = list(dict.fromkeys(p.ref_b for p in pair_entries if p.backup_detected))

    # Stage 3: Without-replacement matched per-layer-cardinality random head-set null for |interaction_surplus|
    layer_counts = Counter(L for L, _ in chosen_coords)
    ctrl_surpluses: list[float] = []
    if is_exploratory:
        n_unique_null_circuits = 0
        null_circuit_capacity = 0
        rank_int: int | None = None
        p_int: float | None = None
    else:
        rng_null = np.random.default_rng(s_null)
        sampled_circuits, null_circuit_capacity = _sample_unique_matched_circuits(
            h,
            chosen_coords,
            nc_i,
            rng_null,
            warnings,
            context_label="candidate set",
        )
        n_unique_null_circuits = len(sampled_circuits)
        for null_coords in sampled_circuits:
            c_marg_sum = sum(float(_per_prompt_delta([c]).mean()) for c in null_coords)
            c_joint = float(_per_prompt_delta(null_coords).mean())
            c_surp = float(c_joint - c_marg_sum)
            _check_finite(c_surp)
            ctrl_surpluses.append(c_surp)

        rank_int, p_int = empirical_p_upper(abs(interaction_surplus), [abs(s) for s in ctrl_surpluses])

    layer_card_str = {f"L{L}": int(layer_counts[L]) for L in sorted(layer_counts)}
    ratio_str = "n/a" if additivity_ratio is None else f"{additivity_ratio:.3f}"
    split_note = (
        f"pre-specified {k_eff} head(s) on all {n_total} pair(s)"
        if prespecified
        else f"{eff_discovery}-discovered top {k_eff} head(s) ({n_train} TRAIN / {len(eval_idx)} EVAL)"
    )
    if is_exploratory:
        caveat = (
            f"Exploratory multiple-mediator interaction audit ({mode}, {split_note}) on {h.name} ({h.dtype}). "
            f"Joint effect {joint_effect:+.4g} vs sum of marginals {sum_of_marginals:+.4g} -> interaction surplus "
            f"{interaction_surplus:+.4g} (additivity ratio {ratio_str}, regime={interaction_regime}); "
            f"empirical p-values are omitted due to allow_overlap=True. "
            f"Backup pairs detected: {n_backup_pairs}/{len(pair_entries)}. {EXPLORATORY}"
        )
    else:
        assert p_int is not None
        caveat = (
            f"Multiple-mediator interaction audit ({mode}, {split_note}) on {h.name} ({h.dtype}). "
            f"Joint effect {joint_effect:+.4g} vs sum of marginals {sum_of_marginals:+.4g} -> interaction surplus "
            f"{interaction_surplus:+.4g} (additivity ratio {ratio_str}, regime={interaction_regime}; "
            f"|surplus| rank {rank_int}/{n_unique_null_circuits + 1}, p={p_int:.3g} vs {n_unique_null_circuits} "
            f"unique matched random head sets {layer_card_str}). "
            f"Backup pairs detected: {n_backup_pairs}/{len(pair_entries)}. {EXPLORATORY}"
        )

    return MediatorAuditResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype),
        patch_mode="mediators",
        direction=mode,
        discovery=eff_discovery,
        heads_prespecified=prespecified,
        k_heads=k_eff,
        train_frac=eff_train_frac,
        n_prompts=n_total,
        n_train=n_train,
        n_eval=len(eval_idx),
        effective_positions=ev_pos,
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        prompts=clean_all,
        corrupt_prompts=corrupt_all,
        target_ids=work_res.target_ids,
        foil_ids=work_res.foil_ids,
        target_tokens=work_res.target_tokens,
        foil_tokens=work_res.foil_tokens,
        candidate_heads=candidate_entries,
        layer_cardinality=layer_card_str,
        clean_logit_diff=ev_clean_ld,
        corrupt_logit_diff=ev_corrupt_ld,
        baseline_gap=baseline_gap,
        baseline_kl=baseline_kl,
        marginal_effects=marginal_effects,
        sum_of_marginals=sum_of_marginals,
        joint_effect=joint_effect,
        interaction_surplus=interaction_surplus,
        additivity_ratio=additivity_ratio,
        interaction_regime=interaction_regime,
        joint_effect_std=joint_std,
        joint_effect_iqr=joint_iqr,
        joint_sign_consistency=joint_sc,
        joint_effect_ci_95=joint_ci,
        surplus_ci_95=surplus_ci,
        pair_matrix=pair_entries,
        n_backup_pairs=n_backup_pairs,
        backup_heads=backup_heads,
        control_surpluses=ctrl_surpluses,
        rank_interaction=rank_int,
        p_interaction=p_int,
        n_controls=0 if is_exploratory else min(nc_i, n_unique_null_circuits),
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        preset=preset,
        n_unique_null_circuits=n_unique_null_circuits,
        null_circuit_capacity=null_circuit_capacity,
        exploratory=is_exploratory,
        n_controls_requested=nc_i,
    )
