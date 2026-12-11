"""Tests for neuron discovery scanner (assay.analysis.scan)."""

from __future__ import annotations

import json
import math

import pytest
import torch

from assay.analysis.oscilloscope import unembedding_meter
from assay.analysis.scan import WeightScanResult, scan_weight_neurons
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
