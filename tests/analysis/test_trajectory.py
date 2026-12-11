"""Tests for layerwise logit-lens trajectory profiler (assay.analysis.trajectory)."""

from __future__ import annotations

import json

import pytest
import torch

from assay.analysis.trajectory import (
    LogitTrajectoryResult,
    SteeredTrajectoryResult,
    TokenLogitLensGridResult,
    compare_steered_trajectory,
    token_logit_lens_grid,
    trace_logit_trajectory,
)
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


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2"])
def test_compare_steered_trajectory_causality_barrier_and_final_layer_parity(family):
    h = tiny_model(family, dtype="float64", n_layers=4, d_model=32, d_mlp=64)
    rec = "L2 N5 +1.5 L3 N9 -0.8"
    hooks_before = count_hooks(h)
    r = compare_steered_trajectory(h, TEXTS, rec, chunk_rows=7)
    assert count_hooks(h) == hooks_before
    assert isinstance(r, SteeredTrajectoryResult)
    assert r.min_edited_layer == 2
    assert r.causality_barrier_ok is True
    assert r.max_pre_edit_kl == 0.0 and r.max_pre_edit_resid_diff == 0.0

    # Strict causality barrier: layers 0 and 1 are untouched; layers 2 and 3 move
    for pt in r.layer_stats[:2]:
        assert pt.kl_clean_to_steered == 0.0
        assert pt.js_clean_to_steered == 0.0
        assert pt.delta_entropy == 0.0
        assert pt.top1_flip_rate == 0.0
        assert pt.resid_l2_diff == 0.0
    for pt in r.layer_stats[2:]:
        assert pt.kl_clean_to_steered > 1e-6 and pt.resid_l2_diff > 1e-6

    # Final layer KL matches naive intervene() full-model KL to float64 precision
    from assay.analysis.audit import parse_recipe
    from assay.core.engine import kl_rows
    from assay.core.hooks import intervene

    batch = h.model_inputs(TEXTS)
    sel = next_token_sel(batch["attention_mask"])
    with torch.no_grad():
        lp0 = torch.log_softmax(h.model(**batch, use_cache=False).logits[sel].double().cpu(), dim=-1)
    with intervene(h, parse_recipe(rec).to_interventions()), torch.no_grad():
        lp1 = torch.log_softmax(h.model(**batch, use_cache=False).logits[sel].double().cpu(), dim=-1)
    ref_kl = float(kl_rows(lp0, lp1).mean())
    assert abs(r.layer_stats[-1].kl_clean_to_steered - ref_kl) < 1e-11, (family, r.layer_stats[-1].kl_clean_to_steered, ref_kl)

    payload = r.to_dict()
    assert payload["kind"] == "trajectory" and payload["causality_barrier_ok"] is True
    json.dumps(payload, allow_nan=False)


def test_token_logit_lens_grid_bounds_and_final_layer_parity():
    h = tiny_model("qwen3", dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    text = "The quick brown fox jumps over the lazy dog in the quiet meadow."
    g = token_logit_lens_grid(h, text, max_tokens=12, chunk_rows=4)
    assert isinstance(g, TokenLogitLensGridResult)
    assert g.n_layers == 3 and g.n_tokens == 12
    assert len(g.grid) == 3 and all(len(row) == 12 for row in g.grid)
    assert g.grid[-1][-1].actual_next_prob is None
    assert g.grid[-1][0].actual_next_prob is not None

    # Final layer matches full model softmax probabilities
    enc = h.tokenize([text], max_length=12)
    with torch.no_grad():
        probs = torch.softmax(h.model(**enc, use_cache=False).logits[0].double().cpu(), dim=-1)
    for t_idx in range(12):
        cell = g.grid[-1][t_idx]
        ref_id = int(probs[t_idx].argmax())
        ref_p = float(probs[t_idx, ref_id])
        assert cell.top1_id == ref_id
        assert cell.top1_prob == pytest.approx(ref_p, abs=1e-11)

    # Steered grid works and rejects out-of-range max_tokens
    gs = token_logit_lens_grid(h, text, max_tokens=8, recipe="L1 N3 +1.0")
    assert gs.recipe is not None and gs.n_tokens == 8
    json.dumps(gs.to_dict(), allow_nan=False)
    with pytest.raises(ValueError, match="max_tokens"):
        token_logit_lens_grid(h, text, max_tokens=0)
    with pytest.raises(ValueError, match="max_tokens"):
        token_logit_lens_grid(h, text, max_tokens=999)


def test_trajectory_public_exports():
    import assay

    for name in ("trace_logit_trajectory", "compare_steered_trajectory", "token_logit_lens_grid"):
        assert name in assay.__all__ and getattr(assay, name) is not None



