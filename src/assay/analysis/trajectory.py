"""Layerwise logit-lens trajectory profiler: clean, steered (with causality barrier), and per-token grids.

Captures decoder-layer residual outputs across ``0..n_layers-1`` in a single forward pass without materializing full
``[B, T, V]`` logits, then streams final norm + ``lm_head`` ``chunk_rows`` rows at a time via
:func:`assay.core.engine.unembed_rows`. Peak transient logit memory stays near ``2 * chunk_rows * V`` floats.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    _check_chunk_rows,
    entropy_rows,
    jensen_shannon_rows,
    kl_rows,
    next_ids,
    next_token_sel,
    top1_flip_rows,
    unembed_rows,
)
from assay.core.hooks import intervene, suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe

from .audit import EXPLORATORY, RecipeSpec, _check_finite, heldout_passages, parse_recipe

__all__ = [
    "MAX_GRID_TOKENS",
    "LayerTrajectoryPoint",
    "LogitTrajectoryResult",
    "SteeredLayerPoint",
    "SteeredTrajectoryResult",
    "TokenLensCell",
    "TokenLogitLensGridResult",
    "trace_logit_trajectory",
    "compare_steered_trajectory",
    "token_logit_lens_grid",
    "trace_tuned_lens_trajectory",
]

MAX_GRID_TOKENS = 256


class _StopAtLastLayer(Exception):
    pass


def _capture_layer_residuals(
    h: ModelHandle,
    inputs: dict[str, torch.Tensor],
    sel: torch.Tensor,
    *,
    ivs: Sequence[Any] | None = None,
) -> list[torch.Tensor]:
    """Capture ``[N_sel, d_model]`` residuals at every decoder layer ``0..n_layers-1`` in model dtype."""
    if h.adapter.loop_steps > 1:
        raise ValueError(f"trajectory profiling does not support looped models (loop_steps={h.adapter.loop_steps})")
    sel_d = sel.to(inputs["input_ids"].device)
    captured: dict[int, torch.Tensor] = {}
    last_layer = h.n_layers - 1

    def mk_hook(layer_idx: int):
        def fn(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured[layer_idx] = hs[sel_d].detach().clone()
            if layer_idx == last_layer:
                raise _StopAtLastLayer

        return fn

    handles = []
    ctx = suspended(h) if ivs is None else intervene(h, list(ivs))
    with ctx, torch.no_grad():
        try:
            for L in range(h.n_layers):
                handles.append(h.adapter.layer(L).register_forward_hook(mk_hook(L)))
            try:
                h.model(**inputs, use_cache=False)
            except _StopAtLastLayer:
                pass
        finally:
            for hd in handles:
                hd.remove()

    return [captured[L] for L in range(h.n_layers)]


@dataclass(frozen=True)
class LayerTrajectoryPoint:
    layer: int
    nll: float  # mean next-token cross-entropy of logit-lens P_L
    entropy: float  # mean Shannon entropy H(P_L) (nats)
    kl_to_final: float  # mean KL(P_final || P_L)
    js_to_final: float  # mean JS(P_final, P_L)
    top1_agreement_with_final: float  # fraction of positions where argmax P_L == argmax P_final
    median_resid_norm: float  # median ||r^(L)||_2 across selected positions


@dataclass(frozen=True)
class LogitTrajectoryResult:
    model: str
    family: str
    trajectory_mode: str  # "clean"
    n_layers: int
    n_passages: int
    n_positions: int
    chunk_rows: int
    layer_stats: list[LayerTrajectoryPoint]
    caveat: str
    dtype: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "trajectory"
        return d


def trace_logit_trajectory(
    h: ModelHandle,
    texts: Sequence[str] | str | None = None,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> LogitTrajectoryResult:
    """Chunked layerwise logit-lens profile across layers ``0..n_layers-1`` on next-token positions.

    Applies ``h.adapter.unembed`` (final norm + ``lm_head`` + softcap if present) to every layer's residual output,
    streaming ``chunk_rows`` positions at a time to measure next-token NLL, entropy, ``KL(P_final || P_L)``,
    ``JS(P_final, P_L)``, top-1 agreement with the final layer, and median residual L2 norm.
    """
    cr = _check_chunk_rows(chunk_rows)
    if texts is None:
        txts = heldout_passages(0, max_chars=100)[:6]
    elif isinstance(texts, str):
        txts = [texts] if texts.strip() else []
    else:
        txts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("give at least one non-empty text")

    inputs = h.model_inputs(txts)
    sel = next_token_sel(inputs["attention_mask"])
    n_pos = int(sel.sum())
    if n_pos == 0:
        raise ValueError("texts have no next-token predictions (texts too short)")
    nxt = next_ids(inputs, sel)

    resids = _capture_layer_residuals(h, inputs, sel, ivs=None)
    final_hs = resids[-1]
    n_layers = h.n_layers

    # Allocate per-layer [n_pos] accumulators so the final average is independent of chunk_rows.
    nll_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    ent_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    kl_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    js_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    agree_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]

    for r0 in range(0, n_pos, cr):
        r1 = min(r0 + cr, n_pos)
        nxt_c = nxt[r0:r1]
        lp_final = torch.log_softmax(unembed_rows(h, final_hs[r0:r1]), dim=-1)
        top_final = lp_final.argmax(dim=-1)
        for L in range(n_layers):
            if L == n_layers - 1:
                lp = lp_final
                kl_v = torch.zeros(r1 - r0, dtype=torch.float64)
                js_v = torch.zeros(r1 - r0, dtype=torch.float64)
                agree_v = torch.ones(r1 - r0, dtype=torch.float64)
            else:
                lp = torch.log_softmax(unembed_rows(h, resids[L][r0:r1]), dim=-1)
                kl_v = kl_rows(lp_final, lp).double()
                js_v = jensen_shannon_rows(lp_final, lp).double()
                agree_v = (lp.argmax(dim=-1) == top_final).double()
            nll_acc[L][r0:r1] = (-lp.gather(-1, nxt_c[:, None])[:, 0]).double()
            ent_acc[L][r0:r1] = entropy_rows(lp).double()
            kl_acc[L][r0:r1] = kl_v
            js_acc[L][r0:r1] = js_v
            agree_acc[L][r0:r1] = agree_v

    points: list[LayerTrajectoryPoint] = []
    for L in range(n_layers):
        rn = torch.linalg.vector_norm(resids[L].detach().double().cpu(), dim=-1)
        med_norm = float(torch.median(rn))
        nll_m = float(nll_acc[L].mean())
        ent_m = float(ent_acc[L].mean())
        kl_m = float(kl_acc[L].mean())
        js_m = float(js_acc[L].mean())
        ag_m = float(agree_acc[L].mean())
        _check_finite(nll_m, ent_m, kl_m, js_m, ag_m, med_norm)
        points.append(
            LayerTrajectoryPoint(
                layer=L,
                nll=nll_m,
                entropy=ent_m,
                kl_to_final=kl_m,
                js_to_final=js_m,
                top1_agreement_with_final=ag_m,
                median_resid_norm=med_norm,
            )
        )

    caveat = (
        f"Logit-lens trajectory over {n_layers} layer(s), {len(txts)} passage(s) ({n_pos} next-token positions). "
        "Applying the final norm and unembedding to intermediate residuals assumes intermediate layers share the "
        "final basis (uncalibrated projection; treat early-layer NLL/KL as descriptive). " + EXPLORATORY
    )
    return LogitTrajectoryResult(
        model=h.name,
        family=h.family,
        trajectory_mode="clean",
        n_layers=n_layers,
        n_passages=len(txts),
        n_positions=n_pos,
        chunk_rows=cr,
        layer_stats=points,
        caveat=caveat,
        dtype=str(h.dtype).replace("torch.", ""),
    )


# ============================================================================ steered trajectory comparison
@dataclass(frozen=True)
class SteeredLayerPoint:
    layer: int
    kl_clean_to_steered: float  # mean KL(P_clean^(L) || P_steered^(L))
    js_clean_to_steered: float  # mean JS(P_clean^(L), P_steered^(L))
    entropy_clean: float
    entropy_steered: float
    delta_entropy: float  # entropy_steered - entropy_clean
    nll_clean: float
    nll_steered: float
    delta_nll: float  # nll_steered - nll_clean
    top1_flip_rate: float  # fraction of positions where argmax P_steered^(L) != argmax P_clean^(L)
    resid_l2_diff: float  # mean ||r_steered^(L) - r_clean^(L)||_2


@dataclass(frozen=True)
class SteeredTrajectoryResult:
    model: str
    family: str
    trajectory_mode: str  # "steered"
    recipe: RecipeSpec
    min_edited_layer: int
    n_layers: int
    n_passages: int
    n_positions: int
    chunk_rows: int
    causality_barrier_ok: bool  # True iff KL == 0 and resid diff == 0 at all L < min_edited_layer
    max_pre_edit_kl: float
    max_pre_edit_resid_diff: float
    layer_stats: list[SteeredLayerPoint]
    caveat: str
    dtype: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k != "recipe"}
        out = json_safe(d)
        out["kind"] = "trajectory"
        out["recipe"] = self.recipe.to_dict()
        return out


def _resolve_recipe(h: ModelHandle, recipe: RecipeSpec | str) -> RecipeSpec:
    spec = parse_recipe(recipe) if isinstance(recipe, str) else recipe
    if not isinstance(spec, RecipeSpec):
        raise TypeError("recipe must be a RecipeSpec or a recipe string")
    if not spec.terms:
        raise ValueError("empty recipe")
    for t in spec.terms:
        if not (0 <= t.layer < h.n_layers and 0 <= t.neuron < h.d_mlp):
            raise IndexError(f"recipe term {t.to_compact_str()} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    return spec


def compare_steered_trajectory(
    h: ModelHandle,
    texts: Sequence[str] | str | None,
    recipe: RecipeSpec | str,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> SteeredTrajectoryResult:
    """Compare clean vs steered layerwise logit-lens distributions and verify the pre-edit causality barrier.

    Computes per-layer ``KL(P_clean^(L) || P_steered^(L))``, ``JS``, entropy delta, NLL delta, top-1 flip rate, and
    mean residual L2 shift. Explicitly checks that every layer ``L < min(recipe.layers)`` exhibits zero KL and zero
    residual change (``causality_barrier_ok``).
    """
    cr = _check_chunk_rows(chunk_rows)
    spec = _resolve_recipe(h, recipe)
    if texts is None:
        txts = heldout_passages(0, max_chars=100)[:6]
    elif isinstance(texts, str):
        txts = [texts] if texts.strip() else []
    else:
        txts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("give at least one non-empty text")

    inputs = h.model_inputs(txts)
    sel = next_token_sel(inputs["attention_mask"])
    n_pos = int(sel.sum())
    if n_pos == 0:
        raise ValueError("texts have no next-token predictions (texts too short)")
    nxt = next_ids(inputs, sel)

    clean_res = _capture_layer_residuals(h, inputs, sel, ivs=None)
    steered_res = _capture_layer_residuals(h, inputs, sel, ivs=spec.to_interventions())
    n_layers = h.n_layers
    min_layer = min(spec.layers)

    kl_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    js_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    ent0_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    ent1_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    nll0_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    nll1_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]
    flip_acc = [torch.empty(n_pos, dtype=torch.float64) for _ in range(n_layers)]

    for r0 in range(0, n_pos, cr):
        r1 = min(r0 + cr, n_pos)
        nxt_c = nxt[r0:r1]
        for L in range(n_layers):
            c_chunk = clean_res[L][r0:r1]
            s_chunk = steered_res[L][r0:r1]
            lp0 = torch.log_softmax(unembed_rows(h, c_chunk), dim=-1)
            if torch.equal(c_chunk, s_chunk):
                lp1 = lp0
                kl_v = torch.zeros(r1 - r0, dtype=torch.float64)
                js_v = torch.zeros(r1 - r0, dtype=torch.float64)
                fl_v = torch.zeros(r1 - r0, dtype=torch.float64)
            else:
                lp1 = torch.log_softmax(unembed_rows(h, s_chunk), dim=-1)
                kl_v = kl_rows(lp0, lp1).double()
                js_v = jensen_shannon_rows(lp0, lp1).double()
                fl_v = top1_flip_rows(lp0, lp1).double()
            kl_acc[L][r0:r1] = kl_v
            js_acc[L][r0:r1] = js_v
            ent0_acc[L][r0:r1] = entropy_rows(lp0).double()
            ent1_acc[L][r0:r1] = entropy_rows(lp1).double()
            nll0_acc[L][r0:r1] = (-lp0.gather(-1, nxt_c[:, None])[:, 0]).double()
            nll1_acc[L][r0:r1] = (-lp1.gather(-1, nxt_c[:, None])[:, 0]).double()
            flip_acc[L][r0:r1] = fl_v

    points: list[SteeredLayerPoint] = []
    for L in range(n_layers):
        rdiff = float(
            torch.linalg.vector_norm(
                (steered_res[L].detach().double() - clean_res[L].detach().double()).cpu(), dim=-1
            ).mean()
        )
        kl_m = float(kl_acc[L].mean())
        js_m = float(js_acc[L].mean())
        e0 = float(ent0_acc[L].mean())
        e1 = float(ent1_acc[L].mean())
        l0 = float(nll0_acc[L].mean())
        l1 = float(nll1_acc[L].mean())
        fl = float(flip_acc[L].mean())
        _check_finite(kl_m, js_m, e0, e1, l0, l1, fl, rdiff)
        points.append(
            SteeredLayerPoint(
                layer=L,
                kl_clean_to_steered=kl_m,
                js_clean_to_steered=js_m,
                entropy_clean=e0,
                entropy_steered=e1,
                delta_entropy=e1 - e0,
                nll_clean=l0,
                nll_steered=l1,
                delta_nll=l1 - l0,
                top1_flip_rate=fl,
                resid_l2_diff=rdiff,
            )
        )

    pre = [p for p in points if p.layer < min_layer]
    max_pre_kl = max((p.kl_clean_to_steered for p in pre), default=0.0)
    max_pre_rd = max((p.resid_l2_diff for p in pre), default=0.0)
    barrier_ok = bool(max_pre_kl <= 1e-12 and max_pre_rd <= 1e-12)

    caveat = (
        f"Steered logit-lens comparison for {spec.canonical_str} over {n_layers} layer(s), {len(txts)} passage(s) "
        f"({n_pos} next-token positions). Causality barrier before L{min_layer}: "
        f"{'PASS' if barrier_ok else 'FAIL'} (max pre-edit KL {max_pre_kl:.3e}, max resid diff {max_pre_rd:.3e}). "
        "Intermediate logit-lens divergences describe projection through the final unembedding, not downstream "
        "causal mediation. " + EXPLORATORY
    )
    return SteeredTrajectoryResult(
        model=h.name,
        family=h.family,
        trajectory_mode="steered",
        recipe=spec,
        min_edited_layer=min_layer,
        n_layers=n_layers,
        n_passages=len(txts),
        n_positions=n_pos,
        chunk_rows=cr,
        causality_barrier_ok=barrier_ok,
        max_pre_edit_kl=max_pre_kl,
        max_pre_edit_resid_diff=max_pre_rd,
        layer_stats=points,
        caveat=caveat,
        dtype=str(h.dtype).replace("torch.", ""),
    )


# ============================================================================ per-token logit-lens grid
@dataclass(frozen=True)
class TokenLensCell:
    layer: int
    token_idx: int
    input_token: str
    top1_token: str
    top1_id: int
    top1_prob: float
    entropy: float
    actual_next_token: str | None = None
    actual_next_prob: float | None = None


@dataclass(frozen=True)
class TokenLogitLensGridResult:
    model: str
    family: str
    trajectory_mode: str  # "token_grid"
    text: str
    recipe: RecipeSpec | None
    max_tokens: int
    n_layers: int
    n_tokens: int
    tokens: list[str]
    layers: list[int]
    grid: list[list[TokenLensCell]]  # [n_layers][n_tokens]
    caveat: str
    dtype: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k != "recipe"}
        out = json_safe(d)
        out["kind"] = "trajectory"
        out["recipe"] = None if self.recipe is None else self.recipe.to_dict()
        return out


def token_logit_lens_grid(
    h: ModelHandle,
    text: str,
    *,
    max_tokens: int = 32,
    recipe: RecipeSpec | str | None = None,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> TokenLogitLensGridResult:
    """Per-token layerwise logit-lens grid (top-1 token, probability, and entropy at every ``(layer, token)``).

    Bounded by ``max_tokens`` (``1..MAX_GRID_TOKENS``). Optionally applies ``recipe`` to inspect a steered prompt.
    """
    cr = _check_chunk_rows(chunk_rows)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("give a non-empty text")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_GRID_TOKENS:
        raise ValueError(f"max_tokens must be an integer in [1, {MAX_GRID_TOKENS}], got {max_tokens!r}")
    spec = _resolve_recipe(h, recipe) if recipe is not None else None

    enc = h.tokenize([text], max_length=max_tokens)
    inputs = h.model_inputs({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    sel = inputs["attention_mask"].bool().cpu()
    real_idx = sel[0].nonzero().flatten()
    ids = inputs["input_ids"][0, real_idx].cpu().tolist()
    n_tok = len(ids)
    if n_tok == 0:
        raise ValueError("tokenized text is empty")
    dec = h.tokenizer.decode
    tokens = [dec([int(i)]) for i in ids]

    ivs = None if spec is None else spec.to_interventions()
    resids = _capture_layer_residuals(h, inputs, sel, ivs=ivs)
    n_layers = h.n_layers
    grid: list[list[TokenLensCell]] = [[] for _ in range(n_layers)]

    for r0 in range(0, n_tok, cr):
        r1 = min(r0 + cr, n_tok)
        for L in range(n_layers):
            lp = torch.log_softmax(unembed_rows(h, resids[L][r0:r1]), dim=-1)
            probs = lp.exp()
            top1_vals, top1_ids = probs.max(dim=-1)
            ent = entropy_rows(lp)
            for j in range(r1 - r0):
                t_idx = r0 + j
                t1_id = int(top1_ids[j])
                t1_p = float(top1_vals[j])
                e_val = float(ent[j])
                if t_idx + 1 < n_tok:
                    nxt_tok = tokens[t_idx + 1]
                    nxt_p = float(probs[j, ids[t_idx + 1]])
                else:
                    nxt_tok = None
                    nxt_p = None
                _check_finite(t1_p, e_val, 0.0 if nxt_p is None else nxt_p)
                grid[L].append(
                    TokenLensCell(
                        layer=L,
                        token_idx=t_idx,
                        input_token=tokens[t_idx],
                        top1_token=dec([t1_id]),
                        top1_id=t1_id,
                        top1_prob=t1_p,
                        entropy=e_val,
                        actual_next_token=nxt_tok,
                        actual_next_prob=nxt_p,
                    )
                )

    caveat = (
        f"Per-token logit-lens grid on one prompt ({n_tok} token(s), capped at {max_tokens}) across {n_layers} "
        f"layer(s){f' under {spec.canonical_str}' if spec is not None else ''}. Descriptive single-prompt "
        "inspection through the final unembedding. " + EXPLORATORY
    )
    return TokenLogitLensGridResult(
        model=h.name,
        family=h.family,
        trajectory_mode="token_grid",
        text=text,
        recipe=spec,
        max_tokens=max_tokens,
        n_layers=n_layers,
        n_tokens=n_tok,
        tokens=tokens,
        layers=list(range(n_layers)),
        grid=grid,
        caveat=caveat,
        dtype=str(h.dtype).replace("torch.", ""),
    )


def trace_tuned_lens_trajectory(
    h: ModelHandle,
    texts: Sequence[str] | str | None = None,
    *,
    train_texts: Sequence[str] | None = None,
    ridge_alpha: float = 1.0,
    n_perm: int = 19,
    seed: int = 0,
    skip_bos: bool = True,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
):
    """Fit a closed-form ridge Tuned Lens on TRAIN and compare against raw logit-lens trajectory on disjoint EVAL.

    Delegates directly to :func:`assay.analysis.geometry.evaluate_tuned_lens`.
    """
    from .geometry import evaluate_tuned_lens

    eval_txts: list[str] | None
    if texts is None:
        eval_txts = None
    elif isinstance(texts, str):
        eval_txts = [texts] if texts.strip() else []
    else:
        eval_txts = [t for t in texts if isinstance(t, str) and t.strip()]
    return evaluate_tuned_lens(
        h,
        train_texts=train_texts,
        eval_texts=eval_txts,
        ridge_alpha=ridge_alpha,
        n_perm=n_perm,
        seed=seed,
        skip_bos=skip_bos,
        chunk_rows=chunk_rows,
    )


