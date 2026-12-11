"""Tests for neuron discovery scanner (assay.analysis.scan)."""

from __future__ import annotations

import json
import math

import pytest
import torch

from assay.analysis.audit import RecipeSpec, audit_recipe
from assay.analysis.oscilloscope import unembedding_meter
from assay.analysis.scan import (
    SCAN_PRESETS,
    ContrastiveScanResult,
    OutlierScanResult,
    WeightScanResult,
    get_scan_preset,
    scan_activation_outliers,
    scan_contrastive_neurons,
    scan_weight_neurons,
)
from assay.core.stats import holm_bonferroni
from assay.core.testing import tiny_model


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2"])
def test_scan_weight_neurons_zero_forward_passes_and_meter_parity(family):
    h = tiny_model(family, dtype="float64", n_layers=3, d_model=32, d_mlp=64)

    # Guard that zero forward passes execute during weight scan
    def _forbid(*args, **kwargs):
        raise AssertionError("scan_weight_neurons must not run any model forward passes")

    hd = h.model.register_forward_pre_hook(_forbid)
    try:
        res = scan_weight_neurons(h, layers=[0, 2], k=8)
    finally:
        hd.remove()

    assert isinstance(res, WeightScanResult)
    assert res.scan_mode == "weight" and res.layers == [0, 2]
    assert len(res.entropy_null_candidates) == 8
    assert len(res.high_kurtosis_writers) == 8
    assert len(res.top_write_norm) == 8
    assert len(res.layer_summaries) == 2

    # Verify exact float64 parity against oscilloscope.unembedding_meter (unprojected, r_pre=None)
    for cand in (res.entropy_null_candidates[0], res.high_kurtosis_writers[0], res.top_write_norm[0]):
        meter = unembedding_meter(h, cand.layer, cand.neuron, pole="+", r_pre=None)
        assert cand.write_norm == pytest.approx(meter.write_norm, rel=1e-11, abs=1e-12)
        assert cand.eta_u == pytest.approx(meter.eta_u_unprojected, rel=1e-11, abs=1e-12)
        assert cand.vocab_kurtosis == pytest.approx(meter.vocab_kurtosis, rel=1e-10, abs=1e-10)
        assert cand.vocab_skew == pytest.approx(meter.vocab_skew, rel=1e-10, abs=1e-10)
        assert math.isfinite(cand.write_norm_z) and math.isfinite(cand.vocab_kurtosis_z)

    # Strict RFC 8259 JSON serialization
    payload = res.to_dict()
    assert payload["kind"] == "scan"
    json.dumps(payload, allow_nan=False)


def test_scan_weight_neurons_recovers_planted_high_norm_and_null_space_neuron():
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_model=32, d_mlp=64)
    # Plant a massive write-norm neuron at L1 N17
    with torch.no_grad():
        h.w_out(1)[:, 17] *= 50.0
    # Plant a near-null-space neuron at L0 N9 along the smallest eigenvector of Sigma_U
    from assay.analysis.oscilloscope import unembedding_gram

    S = unembedding_gram(h).double()
    evals, evecs = torch.linalg.eigh(S)
    v_min = evecs[:, 0]
    with torch.no_grad():
        h.w_out(0)[:, 9] = v_min

    res = scan_weight_neurons(h, k=5)
    assert (res.top_write_norm[0].layer, res.top_write_norm[0].neuron) == (1, 17)
    assert res.top_write_norm[0].write_norm_z > 10.0
    assert (res.entropy_null_candidates[0].layer, res.entropy_null_candidates[0].neuron) == (0, 9)
    assert res.entropy_null_candidates[0].eta_u <= res.entropy_null_candidates[1].eta_u + 1e-12

    # Input validation
    with pytest.raises(IndexError):
        scan_weight_neurons(h, layers=[99])
    with pytest.raises(ValueError):
        scan_weight_neurons(h, k=0)


def test_scan_contrastive_neurons_recovers_planted_signal_and_prevents_leakage():
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_model=32, d_mlp=64)
    # Construct 12 distinct positive texts ending with 'Z' and 12 negative texts ending with 'a'
    pos = [f"Positive prompt {i:02d} signal token Z" for i in range(12)]
    neg = [f"Negative prompt {i:02d} normal token a" for i in range(12)]

    # Plant a crisp discriminative neuron at L0 N13 using a pre-hook that activates strongly when last token is 'Z'
    z_id = h.tokenizer("Z", add_special_tokens=False)["input_ids"][-1]
    last_ids_box: dict[str, torch.Tensor] = {}

    def cap_ids(module, args, kwargs):
        ids = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else args[0]
        mask = kwargs.get("attention_mask")
        if mask is None:
            last_ids_box["last"] = ids[:, -1]
        else:
            idx = mask.long().sum(1) - 1
            last_ids_box["last"] = ids[torch.arange(ids.shape[0]), idx]

    def plant_pre(module, args):
        x = args[0].clone()
        is_z = (last_ids_box["last"] == z_id).to(dtype=x.dtype, device=x.device)
        x[:, :, 13] = x[:, :, 13] + 25.0 * is_z[:, None]
        return (x,) + tuple(args[1:])

    hd0 = h.model.register_forward_pre_hook(cap_ids, with_kwargs=True)
    hd1 = h.adapter.down_proj(0).register_forward_pre_hook(plant_pre)
    try:
        res = scan_contrastive_neurons(h, pos, neg, layers=[0, 1], k=6, train_frac=0.5, n_perm=49, seed=3)
    finally:
        hd0.remove()
        hd1.remove()

    assert isinstance(res, ContrastiveScanResult)
    assert res.scan_mode == "contrastive"
    assert res.n_pos_train == 6 and res.n_pos_eval == 6 and res.n_neg_train == 6 and res.n_neg_eval == 6
    assert res.train_split_sha256 != res.eval_split_sha256
    assert len(res.candidates) == 6
    top = res.candidates[0]
    assert (top.layer, top.neuron, top.pole) == (0, 13, "+")
    assert top.eval_auroc == pytest.approx(1.0)
    assert top.p_perm <= 0.05
    # Holm-Bonferroni matches canonical stats.holm_bonferroni
    expected_holm = holm_bonferroni([c.p_perm for c in res.candidates])
    assert [c.p_perm_holm for c in res.candidates] == pytest.approx(expected_holm, abs=1e-12)
    json.dumps(res.to_dict(), allow_nan=False)

    # Zero-leakage test: corrupt ONLY the eval-split texts for the same seed -> train ranking & train stats are IDENTICAL
    import numpy as np

    ss = np.random.SeedSequence(3)
    s_split, _ = ss.spawn(2)
    rng_s = np.random.default_rng(s_split)
    pos_ord = rng_s.permutation(len(pos)).tolist()
    neg_ord = rng_s.permutation(len(neg)).tolist()
    pos_mut = list(pos)
    neg_mut = list(neg)
    for idx in pos_ord[6:]:
        pos_mut[idx] = "Completely different held-out eval sentence " + str(idx)
    for idx in neg_ord[6:]:
        neg_mut[idx] = "Another unrelated held-out eval sentence " + str(idx)

    r_base = scan_contrastive_neurons(h, pos, neg, layers=[0], k=5, train_frac=0.5, n_perm=9, seed=3)
    r_mut = scan_contrastive_neurons(h, pos_mut, neg_mut, layers=[0], k=5, train_frac=0.5, n_perm=9, seed=3)
    assert r_base.train_split_sha256 == r_mut.train_split_sha256
    assert r_base.eval_split_sha256 != r_mut.eval_split_sha256
    assert [(c.layer, c.neuron, c.pole) for c in r_base.candidates] == [
        (c.layer, c.neuron, c.pole) for c in r_mut.candidates
    ]
    for a, b in zip(r_base.candidates, r_mut.candidates):
        assert a.train_mean_diff == pytest.approx(b.train_mean_diff, abs=1e-12)
        assert a.train_cohens_d == pytest.approx(b.train_cohens_d, abs=1e-12)


@pytest.mark.parametrize("preset", ["injection", "factual_vs_math", "formal_vs_casual"])
def test_scan_presets_and_to_recipe_feeds_audit_recipe(preset):
    assert preset in SCAN_PRESETS
    pos, neg = get_scan_preset(preset)
    assert len(pos) >= 8 and len(neg) >= 8 and len(set(pos)) == len(pos) and len(set(neg)) == len(neg)
    assert not (set(pos) & set(neg))

    h = tiny_model("qwen3", dtype="float32", n_layers=2, d_model=32, d_mlp=64)
    res = scan_contrastive_neurons(h, preset=preset, layers=[0, 1], k=5, n_perm=5, seed=0)
    assert res.preset == preset and len(res.candidates) == 5

    rec = res.to_recipe(k=3, dose=0.5)
    assert isinstance(rec, RecipeSpec) and len(rec.terms) == 3 and rec.model == h.name
    # Emitted recipe runs directly through audit_recipe
    aud = audit_recipe(h, rec, prompts=("Who are you?",), n_controls=2, n_mixtures=2, run_position_split=False, seed=0)
    assert aud.recipe.sha256 == rec.sha256

    # Weight scan to_recipe also emits a canonical RecipeSpec
    wres = scan_weight_neurons(h, layers=[0, 1], k=5)
    wrec = wres.to_recipe(k=3, dose=0.25, category="high_kurtosis")
    assert isinstance(wrec, RecipeSpec) and len(wrec.terms) == 3

    with pytest.raises(ValueError, match="unknown scan preset"):
        get_scan_preset("nonexistent")


def test_scan_activation_outliers_detects_sink_heavy_tail_and_dead_neurons():
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_model=32, d_mlp=64)
    # Plant dead neuron at L0 N7 (zero input projections)
    with torch.no_grad():
        Wg, Wu = h.w_in(0)
        Wu[7].zero_()
        if Wg is not None:
            Wg[7].zero_()

    # Plant pos-0 sink at L0 N11 and heavy-tail spike on one body token at L1 N22
    def plant_l0(module, args):
        x = args[0].clone()
        x[:, 0, 11] = 200.0
        x[:, 1:, 11] = 0.05
        return (x,) + tuple(args[1:])

    def plant_l1(module, args):
        x = args[0].clone()
        x[:, :, 22] = 0.01
        x[0, 3, 22] = 80.0
        return (x,) + tuple(args[1:])

    hd0 = h.adapter.down_proj(0).register_forward_pre_hook(plant_l0)
    hd1 = h.adapter.down_proj(1).register_forward_pre_hook(plant_l1)
    texts = [
        "The river rose over its banks and the bridge held firm.",
        "A small creek feeds the lake below the hills at dawn.",
        "Numbers like 12 and 34 appear in the ledger today.",
    ]
    try:
        res = scan_activation_outliers(h, texts=texts, layers=[0, 1], k=10)
    finally:
        hd0.remove()
        hd1.remove()

    assert isinstance(res, OutlierScanResult)
    assert res.scan_mode == "outliers" and res.n_texts == 3 and res.n_body_tokens > 0
    assert (res.pos0_sinks[0].layer, res.pos0_sinks[0].neuron) == (0, 11)
    assert res.pos0_sinks[0].is_pos0_sink and res.pos0_sinks[0].pos0_to_body_peak_ratio > 100.0
    assert (res.heavy_tail[0].layer, res.heavy_tail[0].neuron) == (1, 22)
    assert res.heavy_tail[0].body_kurtosis > 20.0
    assert {"layer": 0, "neuron": 7} in res.dead_neurons
    assert 7 in res.layer_summaries[0].dead_indices
    assert res.layer_summaries[0].n_dead >= 1

    rec = res.to_recipe(k=2, dose=0.5, category="heavy_tail")
    assert len(rec.terms) == 2
    json.dumps(res.to_dict(), allow_nan=False)


def test_scan_public_exports():
    import assay

    for name in ("scan_weight_neurons", "scan_contrastive_neurons", "scan_activation_outliers"):
        assert name in assay.__all__ and getattr(assay, name) is not None




