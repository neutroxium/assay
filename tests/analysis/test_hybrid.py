"""Offline tests for hybrid recurrent-state splicing, delta isolation, state transfer, and multi-lane auditing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

import assay
from assay import cli
from assay.analysis.compare import compare_runs
from assay.analysis.hybrid import (
    ResidualLanesAuditResult,
    StateDeltaResult,
    StateTransferAuditResult,
    audit_residual_lanes,
    audit_state_transfer,
    cache_state_sha256,
    clone_recurrent_cache,
    isolate_state_delta,
    splice_recurrent_state,
)
from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
from assay.core.hooks import count_hooks
from assay.core.prereg import PreregSpec, infer_result_kind, verify_result_against_prereg
from assay.core.testing import HybridRecurrentCache, tiny_hybrid_model, tiny_model


def test_tiny_hybrid_model_determinism_cache_and_validation():
    h1 = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4, top_k_attn=4, dtype="float32")
    h2 = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4, top_k_attn=4, dtype="float32")
    assert h1.family == "hybrid" and h1.n_layers == 4 and h1.config.hc_count == 4
    assert h1.config.layer_types == ["linear_recurrent", "sparse_attention", "linear_recurrent", "sparse_attention"]

    out1 = h1.forward(["alpha beta gamma"])
    out2 = h2.forward(["alpha beta gamma"])
    torch.testing.assert_close(out1, out2, atol=0.0, rtol=0.0)

    # Prefill + continuation with cache matches full forward exactly on recurrent & sparse-attention layers
    full_ids = h1.model_inputs(["abcdef1234"])["input_ids"]
    pref_ids, suff_ids = full_ids[:, :5], full_ids[:, 5:]
    with torch.no_grad():
        full_logits = h1.model(input_ids=full_ids, use_cache=False).logits
        pref_out = h1.model(input_ids=pref_ids, use_cache=True)
        cache = pref_out.past_key_values
        assert isinstance(cache, HybridRecurrentCache)
        assert sorted(cache.recurrent_states) == [0, 2]
        assert all(v.dtype == torch.float32 for v in cache.recurrent_states.values())
        cont_logits = h1.model(input_ids=suff_ids, past_key_values=cache, use_cache=False).logits
    torch.testing.assert_close(cont_logits, full_logits[:, 5:], atol=1e-5, rtol=1e-5)

    for bad_kw in ({"n_layers": 0}, {"d_model": 30, "n_heads": 4}, {"hc_count": 0}, {"top_k_attn": 0}):
        with pytest.raises(ValueError):
            tiny_hybrid_model(**bad_kw)


def test_clone_and_splice_recurrent_state_restoration_and_isolation():
    h = tiny_hybrid_model(seed=1, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    with torch.no_grad():
        c_clean = h.model(**h.model_inputs(["clean context alpha"]), use_cache=True).past_key_values
        c_donor = h.model(**h.model_inputs(["donor context omega"]), use_cache=True).past_key_values

    sha_clean_0 = cache_state_sha256(c_clean)
    sha_donor_0 = cache_state_sha256(c_donor)
    assert sha_clean_0 != sha_donor_0

    # Deep clone never aliases source
    cloned = clone_recurrent_cache(c_clean)
    assert cache_state_sha256(cloned) == sha_clean_0
    cloned.recurrent_states[0].zero_()
    assert cache_state_sha256(c_clean) == sha_clean_0
    assert cache_state_sha256(cloned) != sha_clean_0

    # Reversible splice restores exact SHA-256 on normal exit
    ctx = splice_recurrent_state(c_clean, c_donor, layers=[0, 2])
    with ctx as spliced:
        assert spliced is c_clean
        assert cache_state_sha256(spliced) == sha_donor_0
        assert ctx.sha256_spliced == sha_donor_0
    assert ctx.restored is True
    assert ctx.sha256_before == ctx.sha256_after == sha_clean_0
    assert cache_state_sha256(c_clean) == sha_clean_0
    assert cache_state_sha256(c_donor) == sha_donor_0

    # Reversible splice restores exact SHA-256 even when an exception occurs inside the block
    ctx_err = splice_recurrent_state(c_clean, c_donor, layers=[0], scale=1.5)
    with pytest.raises(RuntimeError, match="boom"):
        with ctx_err:
            assert cache_state_sha256(c_clean) != sha_clean_0
            raise RuntimeError("boom")
    assert ctx_err.restored is True
    assert cache_state_sha256(c_clean) == sha_clean_0

    # Plain dict cache works too; shape mismatch and non-finite scale rejected
    d_clean = {0: torch.ones(1, 2, 4, 4, dtype=torch.float32)}
    d_donor = {0: torch.full((1, 2, 4, 4), 3.0, dtype=torch.float32)}
    ctx_d = splice_recurrent_state(d_clean, d_donor)
    with ctx_d:
        assert float(d_clean[0].mean()) == pytest.approx(3.0)
    assert ctx_d.restored is True and float(d_clean[0].mean()) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="shape mismatch"):
        splice_recurrent_state(d_clean, {0: torch.zeros(1, 2, 3, 4)})
    with pytest.raises(ValueError, match="finite"):
        splice_recurrent_state(d_clean, d_donor, scale=float("nan"))


def test_isolate_state_delta_exact_recurrence_and_fp64_parity():
    # 1. Exact synthetic identity: S_after = exp(sum(g_t)) * S_before + delta_true
    gen = torch.Generator().manual_seed(7)
    s0 = torch.randn(2, 4, 8, 8, generator=gen, dtype=torch.float64)
    g_steps = -torch.rand(2, 5, 4, generator=gen, dtype=torch.float64) * 0.4
    g_sum = g_steps.sum(dim=1)  # [B, H]
    delta_true = torch.randn(2, 4, 8, 8, generator=gen, dtype=torch.float64) * 0.5
    s1 = torch.exp(g_sum)[:, :, None, None] * s0 + delta_true

    res = isolate_state_delta(s0.float(), s1.float(), g_sum.float())
    assert isinstance(res, StateDeltaResult)
    assert res.f64_parity_ok is True
    assert res.max_abs_f64_diff < 1e-5
    torch.testing.assert_close(res.delta.double(), delta_true, atol=1e-5, rtol=1e-5)
    assert 0.0 < res.decay_factor_min <= res.decay_factor_mean <= res.decay_factor_max <= 1.0
    json.dumps(res.to_dict(), allow_nan=False)

    # 2. Live multi-step recurrence check on tiny_hybrid_model
    h = tiny_hybrid_model(seed=2, n_layers=2, d_model=16, d_mlp=32, n_heads=2, state_dim=4, dtype="float32")
    with torch.no_grad():
        c1 = h.model(**h.model_inputs(["prefix one"]), use_cache=True).past_key_values
        c2 = h.model(**h.model_inputs(["span two"]), past_key_values=c1, use_cache=True).past_key_values
        # Zero-initial run on span two alone yields the exact write delta (since state_0 == 0)
        c_zero = HybridRecurrentCache(
            recurrent_states={0: torch.zeros_like(c1.recurrent_states[0])},
            kv_cache=c1.clone().kv_cache,
            seq_len=c1.seq_len,
        )
        c_only_write = h.model(**h.model_inputs(["span two"]), past_key_values=c_zero, use_cache=True).past_key_values
    g_sum_live = c2.log_decays[0].sum(dim=1)
    live_delta = isolate_state_delta(c1.recurrent_states[0], c2.recurrent_states[0], g_sum_live)
    assert live_delta.f64_parity_ok is True
    assert live_delta.delta_frobenius_norm > 1e-5
    # Verify isolated delta is finite and matches zero-init span write at layer 0 (same layer-0 input x)
    torch.testing.assert_close(live_delta.delta, c_only_write.recurrent_states[0], atol=1e-5, rtol=1e-5)

    # Validation guards
    with pytest.raises(ValueError, match="shape"):
        isolate_state_delta(torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 5), 0.0)
    with pytest.raises(FloatingPointError):
        isolate_state_delta(torch.tensor([float("nan")]), torch.tensor([1.0]), 0.0)


def test_audit_state_transfer_nulls_placebos_holm_power_and_restoration():
    h = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    hooks0 = count_hooks(h)

    # Underpowered budget (m=3, n_controls=5 -> min attainable p_Holm = 3/6 = 0.5 > 0.05)
    r_low = audit_state_transfer(h, n_controls=5, placebo_scales=(1.0, 1.25, 1.5), seed=0)
    assert isinstance(r_low, StateTransferAuditResult)
    assert r_low.kind == "hybrid" and r_low.hybrid_mode == "state_transfer"
    assert r_low.layers == [0, 2] and r_low.n_prompts == 6
    assert r_low.power_sufficient is False and r_low.exploratory is True
    assert r_low.min_attainable_p_holm == pytest.approx(3.0 / 6.0)
    assert any("UNDERPOWERED" in w for w in r_low.warnings)
    assert r_low.restored is True and r_low.caches_restored is True and r_low.weights_restored is True
    assert r_low.hooks_clean is True and count_hooks(h) == hooks0

    # Norm-matched scaled neutral placebos match exact Frobenius ratios (1.0, 1.25, 1.5)
    assert [e.scale for e in r_low.placebo_results] == [1.0, 1.25, 1.5]
    for e in r_low.placebo_results:
        assert e.norm_ratio_mean == pytest.approx(e.scale, rel=1e-4)
        assert math.isfinite(e.logit_gap_recovery) and e.kl_from_clean >= 0.0

    # Bootstrap CIs are well-ordered and finite
    for ci in (
        r_low.donor_logit_gap_recovery_ci_95,
        r_low.donor_kl_from_clean_ci_95,
        r_low.donor_greedy_flip_rate_ci_95,
    ):
        assert len(ci) == 2 and ci[0] <= ci[1] and math.isfinite(ci[0]) and math.isfinite(ci[1])

    # Powered budget (m=3, n_controls=59 -> 3/60 = 0.05 <= 0.05) on 2 prompts for speed
    r_pow = audit_state_transfer(
        h,
        donor_prefixes=["Alpha donor key 1. ", "Beta donor key 2. "],
        clean_prefixes=["Alpha clean key 9. ", "Beta clean key 8. "],
        suffixes=["Key:", "Key:"],
        n_controls=59,
        seed=3,
    )
    assert r_pow.power_sufficient is True and r_pow.exploratory is False
    assert r_pow.min_attainable_p_holm == pytest.approx(0.05)
    assert r_pow.restored is True

    # Determinism & strict JSON
    r_rep = audit_state_transfer(h, n_controls=5, placebo_scales=(1.0, 1.25, 1.5), seed=0)
    assert r_rep.to_dict() == r_low.to_dict()
    json.dumps(r_low.to_dict(), allow_nan=False)


def test_audit_residual_lanes_sufficiency_necessity_nulls_and_restoration():
    h = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    hooks0 = count_hooks(h)

    r = audit_residual_lanes(h, target_lanes=[0], n_controls=7, seed=4)
    assert isinstance(r, ResidualLanesAuditResult)
    assert r.kind == "hybrid" and r.hybrid_mode == "lanes"
    assert r.hc_count == 4 and r.target_lanes == [0] and len(r.lane_entries) == 4
    assert r.discrete_subset_count == 4
    assert len(r.null_necessity_kls) == 7 and len(r.null_sufficiency_retentions) == 7
    assert r.target_necessity_kl > 0.0 and r.zero_all_kl > 0.0
    assert r.restored is True and r.clean_after_max_abs_diff == 0.0
    assert r.weights_restored is True and r.hooks_clean is True and count_hooks(h) == hooks0
    assert r.holm_power["m_tests"] == 2 and r.power_sufficient is False
    json.dumps(r.to_dict(), allow_nan=False)

    # Multi-lane subset (k=2 -> C(4, 2) = 6 discrete subsets)
    r2 = audit_residual_lanes(h, prompts=["One short prompt."], target_lanes=[0, 2], n_controls=39, seed=1)
    assert r2.discrete_subset_count == 6 and r2.power_sufficient is True and r2.restored is True

    # Rejects single-lane dense models cleanly
    h_dense = tiny_model("qwen3", n_layers=2, d_model=32, d_mlp=64)
    with pytest.raises(ValueError, match="hc_count"):
        audit_residual_lanes(h_dense)
    with pytest.raises(ValueError, match="proper subset"):
        audit_residual_lanes(h, target_lanes=[0, 1, 2, 3])


def test_hybrid_cli_prereg_report_compare_and_exports(capsys, tmp_path: Path):
    for name in (
        "tiny_hybrid_model",
        "HybridRecurrentCache",
        "clone_recurrent_cache",
        "splice_recurrent_state",
        "isolate_state_delta",
        "audit_state_transfer",
        "audit_residual_lanes",
    ):
        assert name in assay.__all__
        assert getattr(assay, name) is not None

    for mode, extra in (
        ("state-transfer", ["--placebo-scales", "1.0,1.25,1.5", "--n-controls", "3"]),
        ("lanes", ["--lanes", "0", "--n-controls", "3"]),
    ):
        out_p = tmp_path / f"hybrid_{mode}.json"
        rc = cli.main(["hybrid", "--mode", mode, "--tiny", *extra, "--seed", "0", "--json", "--out", str(out_p)])
        cap = capsys.readouterr()
        assert rc == 0, (mode, cap.err)
        assert "Traceback" not in cap.err
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        assert payload["kind"] == "hybrid" and payload["restored"] is True
        assert infer_result_kind(payload) == "hybrid"
        assert detect_report_kind(payload) == "hybrid"

        spec = PreregSpec(verb="hybrid", mode=mode.replace("-", "_"), model=payload["model"], n_controls=3, seed=0)
        ver = verify_result_against_prereg(payload, spec)
        assert ver.passed is True, (mode, ver.deviations)

        md = render_markdown_report(out_p)
        html_doc = render_html_report(out_p)
        assert md.startswith("# Assay Report: hybrid") and "| " in md
        assert html_doc.startswith("<!DOCTYPE html>") and "<script" not in html_doc.lower()

        cmp_same = compare_runs(payload, payload)
        assert cmp_same.exact_match is True

        # Human-readable text output
        assert cli.main(["hybrid", "--mode", mode, "--tiny", *extra, "--seed", "0"]) == 0
        assert capsys.readouterr().out.strip()

    # Clean exit code 2 on conflicting flags
    for bad in (
        ["hybrid", "--mode", "state-transfer", "--lanes", "0", "--tiny"],
        ["hybrid", "--mode", "lanes", "--placebo-scales", "1.0,1.5", "--tiny"],
        ["hybrid", "--mode", "state-transfer", "--placebo-scales", "-1.0", "--tiny"],
        ["hybrid", "--mode", "lanes", "--lanes", "abc", "--tiny"],
    ):
        rc = cli.main(bad)
        err = capsys.readouterr().err
        assert rc == 2 and "Traceback" not in err, (bad, rc, err)
