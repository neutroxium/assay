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
    unembed_rows,
)
from assay.core.hooks import intervene, suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe

from .audit import EXPLORATORY, _check_finite, heldout_passages

__all__ = [
    "LayerTrajectoryPoint",
    "LogitTrajectoryResult",
    "trace_logit_trajectory",
]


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
