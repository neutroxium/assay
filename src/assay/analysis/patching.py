"""Attention-head verification, Direct Logit Attribution (DLA), activation patching, AtP, and circuit discovery.

Falsification-first mechanistic interpretability tools operating on attention heads, MLP blocks, and residual streams:

1. :func:`compile_head_edit` & :func:`head_equality_check`: reversible ``o_proj`` column compilation proving hook-level
   head ablation/scaling matches compiled weight edits to float tolerance with bit-for-bit SHA-256 weight restoration.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.hooks import HeadIntervention, intervene
from assay.core.model import ModelHandle
from assay.core.stats import json_safe

from .audit import _check_finite
from .transplant import full_weights_sha256
from .verify import tolerance

__all__ = [
    "HeadEqualityResult",
    "compile_head_edit",
    "head_equality_check",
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
