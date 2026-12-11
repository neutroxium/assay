"""Tests for layerwise logit-lens trajectory profiler (assay.analysis.trajectory)."""

from __future__ import annotations

import json

import pytest
import torch

from assay.analysis.trajectory import LogitTrajectoryResult, trace_logit_trajectory
from assay.core.engine import entropy_rows, next_ids, next_token_sel
from assay.core.hooks import count_hooks
from assay.core.testing import tiny_model

# Equal-length strings so Gemma2 eager float64 has no padding rows
TEXTS = [
    "The river rose over its banks today.",
    "A small creek feeds the lake below..",
    "def f(x): return x * x + 1  # square",
]


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2"])
def test_trace_logit_trajectory_float64_parity_and_chunk_invariance(family):
    h = tiny_model(family, dtype="float64", n_layers=4, d_model=32, d_mlp=64)
    hooks_before = count_hooks(h)
    r64 = trace_logit_trajectory(h, TEXTS, chunk_rows=64)
    r5 = trace_logit_trajectory(h, TEXTS, chunk_rows=5)
    assert count_hooks(h) == hooks_before
    assert isinstance(r64, LogitTrajectoryResult)
    assert r64.n_layers == 4 and len(r64.layer_stats) == 4

    # Exact chunk independence
    for a, b in zip(r64.layer_stats, r5.layer_stats):
        for field in ("nll", "entropy", "kl_to_final", "js_to_final", "top1_agreement_with_final", "median_resid_norm"):
            assert abs(getattr(a, field) - getattr(b, field)) < 1e-12, (family, a.layer, field)

    # Final layer matches full model forward NLL & entropy to float64 precision, and has 0 KL/JS and 1.0 agreement
    last = r64.layer_stats[-1]
    assert last.kl_to_final == 0.0 and last.js_to_final == 0.0 and last.top1_agreement_with_final == 1.0

    batch = h.model_inputs(TEXTS)
    sel = next_token_sel(batch["attention_mask"])
    nxt = next_ids(batch, sel)
    with torch.no_grad():
        logits = h.model(**batch, use_cache=False).logits[sel].double().cpu()
    lp_ref = torch.log_softmax(logits, dim=-1)
    nll_ref = float((-lp_ref.gather(-1, nxt[:, None])[:, 0]).mean())
    ent_ref = float(entropy_rows(lp_ref).mean())
    assert abs(last.nll - nll_ref) < 1e-11, (family, last.nll, nll_ref)
    assert abs(last.entropy - ent_ref) < 1e-11, (family, last.entropy, ent_ref)

    # All intermediate layers have finite non-negative KL/JS and valid agreement in [0, 1]
    for pt in r64.layer_stats:
        assert pt.kl_to_final >= 0.0 and 0.0 <= pt.js_to_final <= 0.6932
        assert 0.0 <= pt.top1_agreement_with_final <= 1.0 and pt.median_resid_norm > 0.0

    payload = r64.to_dict()
    assert payload["kind"] == "trajectory"
    json.dumps(payload, allow_nan=False)
