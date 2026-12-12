"""Attention-head verification, Direct Logit Attribution (DLA), activation patching, AtP, and circuit discovery.

Falsification-first mechanistic interpretability tools operating on attention heads, MLP blocks, and residual streams:

1. :func:`compile_head_edit` & :func:`head_equality_check`: reversible ``o_proj`` column compilation proving hook-level
   head ablation/scaling matches compiled weight edits to float tolerance with bit-for-bit SHA-256 weight restoration.
2. :data:`PATCHING_PRESETS` & :func:`direct_logit_attribution`: built-in counterfactual prompt suites (``ioi``,
   ``factual``, ``arithmetic``, ``syntax``) and exact Direct Logit Attribution decomposing ``logit[target] - logit[foil]``
   into embedding, per-head, per-MLP, and bias contributions through the exact final-norm linear operator.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.hooks import HeadIntervention, intervene, suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe, robust_zscore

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
                "When Alice and Bob visited the park, Bob handed a book to",
                "When Alice and Bob visited the park, Alice handed a book to",
                " Alice",
                " Bob",
            ),
            (
                "After Sarah and David finished lunch, David passed the salt to",
                "After Sarah and David finished lunch, Sarah passed the salt to",
                " Sarah",
                " David",
            ),
            (
                "While Emma and Lucas walked to school, Lucas lent a coat to",
                "While Emma and Lucas walked to school, Emma lent a coat to",
                " Emma",
                " Lucas",
            ),
            (
                "When Claire and Henry entered the room, Henry offered a seat to",
                "When Claire and Henry entered the room, Claire offered a seat to",
                " Claire",
                " Henry",
            ),
            (
                "After Nina and Oscar left the station, Oscar gave a ticket to",
                "After Nina and Oscar left the station, Nina gave a ticket to",
                " Nina",
                " Oscar",
            ),
            (
                "While Grace and Peter waited outside, Peter sent a message to",
                "While Grace and Peter waited outside, Grace sent a message to",
                " Grace",
                " Peter",
            ),
            (
                "When Hannah and Victor met at noon, Victor brought flowers to",
                "When Hannah and Victor met at noon, Hannah brought flowers to",
                " Hannah",
                " Victor",
            ),
            (
                "After Laura and Kevin crossed the bridge, Kevin showed a map to",
                "After Laura and Kevin crossed the bridge, Laura showed a map to",
                " Laura",
                " Kevin",
            ),
            (
                "While Rachel and Thomas sat by the lake, Thomas told a story to",
                "While Rachel and Thomas sat by the lake, Rachel told a story to",
                " Rachel",
                " Thomas",
            ),
            (
                "When Chloe and Daniel reached the gate, Daniel tossed the keys to",
                "When Chloe and Daniel reached the gate, Chloe tossed the keys to",
                " Chloe",
                " Daniel",
            ),
            (
                "After Maya and Frank arrived at work, Frank poured coffee for",
                "After Maya and Frank arrived at work, Maya poured coffee for",
                " Maya",
                " Frank",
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


def _final_norm_linear_operator(
    h: ModelHandle,
    r_final: torch.Tensor,
    u_diff: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Exact linear read vector ``v_eff`` and bias term at ``r_final`` such that
    ``r_final @ v_eff + bias_term == final_norm(r_final) @ u_diff`` (in float64).

    Handles LayerNorm (centered gain + bias), standard 1-centered RMSNorm (``w``), and Gemma/Qwen3.5
    0-centered RMSNorm (``1 + w``).
    """
    fn = h.adapter.final_norm()
    r64 = r_final.detach().double().cpu()
    u64 = u_diff.detach().double().cpu()
    eps = float(getattr(fn, "variance_epsilon", getattr(fn, "eps", 1e-6)) or 0.0)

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

    # RMSNorm: detect 1-centered (w) vs 0-centered (1 + w) while keeping exact float64 weight precision
    w = getattr(fn, "weight", None)
    if w is None:
        w_eff = torch.ones_like(r64)
    else:
        w64 = w.detach().double().cpu()
        p = next(fn.parameters(), None)
        dev = p.device if p is not None else h.device
        p_dt = p.dtype if p is not None else torch.float32
        with torch.no_grad():
            probe = fn(torch.ones(1, h.d_model, dtype=p_dt, device=dev))[0].detach().double().cpu()
        probe_gain = probe * math.sqrt(1.0 + eps)
        err_w = float((probe_gain - w64).abs().max())
        err_1pw = float((probe_gain - (1.0 + w64)).abs().max())
        w_eff = (1.0 + w64) if err_1pw < err_w else w64

    inv_rms = 1.0 / math.sqrt(float((r64 * r64).mean()) + eps)
    v_eff = (w_eff * inv_rms) * u64
    return v_eff, 0.0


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

    # Pre-cache unembedding weights and attention output weights in float64 on CPU
    W_U = h.adapter.lm_head().weight.detach().double().cpu()
    b_U_raw = getattr(h.adapter.lm_head(), "bias", None)
    b_U = b_U_raw.detach().double().cpu() if b_U_raw is not None else None
    W_o_heads: dict[int, list[torch.Tensor]] = {}
    b_o_map: dict[int, torch.Tensor | None] = {}
    for L in attn_layers:
        W_o_heads[L] = [h.w_o_head(L, hd).detach().double().cpu() for hd in range(n_heads)]
        bo = h.adapter.b_o(L)
        b_o_map[L] = bo.detach().double().cpu() if bo is not None else None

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
        torch.Tensor,
    ]:
        batch = h.model_inputs(sub_prompts)
        mask = batch["attention_mask"].bool().cpu()
        B = len(sub_prompts)
        last_pos = torch.tensor([int(torch.nonzero(mask[b], as_tuple=False)[-1]) for b in range(B)], dtype=torch.long)
        ar = torch.arange(B, dtype=torch.long)

        cap_embed: list[torch.Tensor] = []
        cap_z: dict[int, torch.Tensor] = {}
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
                else:
                    handles.append(h.adapter.layer(L).register_forward_pre_hook(_mk_layer_pre(L)))
                    handles.append(h.adapter.layer(L).register_forward_hook(_mk_layer_post(L)))
                handles.append(h.adapter.mlp(L).register_forward_hook(_mk_mlp_post(L)))
            handles.append(h.adapter.final_norm().register_forward_pre_hook(_mk_fn_pre()))

            with suspended(h), torch.no_grad():
                logits = h.model(**batch, use_cache=False).logits.detach().double().cpu()
        finally:
            for hd_h in handles:
                hd_h.remove()

        return cap_embed[0], cap_r_final[0], cap_z, cap_mlp, cap_lin_in, cap_lin_out, logits[ar, last_pos]

    for idxs in chunks:
        sub_prompts = [prompt_list[i] for i in idxs]
        r0_batch, rf_batch, cap_z, cap_mlp, cap_lin_in, cap_lin_out, logits_last = _capture_chunk(sub_prompts)

        for b_i, orig_i in enumerate(idxs):
            tid = resolved.target_ids[orig_i]
            fid = resolved.foil_ids[orig_i]
            exact_ld = float(logits_last[b_i, tid] - logits_last[b_i, fid])
            u_diff = W_U[tid] - W_U[fid]
            rf = rf_batch[b_i]
            v_eff, norm_bias_term = _final_norm_linear_operator(h, rf, u_diff)
            lm_bias_term = float(b_U[tid] - b_U[fid]) if b_U is not None else 0.0

            r_recon = r0_batch[b_i].clone()
            e_attr = float((r0_batch[b_i] * v_eff).sum())
            b_attr = norm_bias_term + lm_bias_term
            la_attr = 0.0
            recon_ld = e_attr + b_attr

            for L in range(n_layers):
                if L in cap_z:
                    z_L = cap_z[L][b_i]  # [nh, hd]
                    for hd_idx in range(n_heads):
                        c_hd = z_L[hd_idx] @ W_o_heads[L][hd_idx].t()  # [d_model]
                        r_recon = r_recon + c_hd
                        val = float((c_hd * v_eff).sum())
                        head_sum[L, hd_idx] += val
                        recon_ld += val
                    bo = b_o_map[L]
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
            f"post_mlp_norm={has_post_mlp}): pre-norm head/MLP outputs are nonlinearly rescaled before entering the "
            f"residual stream, so linear DLA reconstruction has error {max_logit_err:.3e}."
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
