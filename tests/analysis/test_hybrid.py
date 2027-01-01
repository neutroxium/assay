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


def test_hybrid_hf_real_caches_and_unsupported_architecture_error():
    """M1: Real HF Qwen3_5, Jamba, and FalconH1 DynamicCaches work cleanly; dense models raise UnsupportedArchitectureError."""
    import transformers as tf

    from assay.analysis.hybrid import (
        UnsupportedArchitectureError,
        _cache_forward_kwarg,
        _get_state_mapping,
        _prefill_cache,
        _score_suffix_last,
        cache_full_sha256,
    )
    from assay.core.model import wrap_model
    from assay.core.testing import ByteTokenizer

    # 1. Real HF Qwen3_5 (linear_attention + full_attention DynamicCache) + full-forward parity & N5 partial splice

    h_q35 = tiny_model("qwen3_5", seed=0, n_layers=4, d_model=32, d_mlp=64)
    prefix, suffix = "Alpha donor 1. ", "Code:"
    with torch.no_grad():
        full_lg = h_q35.model(**h_q35.model_inputs([prefix + suffix]), use_cache=False).logits[0, -1].double().cpu()
    c_q35 = _prefill_cache(h_q35, prefix)
    cached_lg, _ = _score_suffix_last(h_q35, suffix, c_q35)
    assert float((cached_lg - full_lg).abs().max().item()) < 1e-4

    # N5: direct splice_recurrent_state(layers=[0]) on real Qwen3_5 cache restores ALL layers after in-context forward
    c_q35_donor = _prefill_cache(h_q35, "Beta clean 9. ")
    sha_before = cache_full_sha256(c_q35)
    ctx_q35 = splice_recurrent_state(c_q35, c_q35_donor, layers=[0])
    with ctx_q35 as sp_q35:
        _ = _score_suffix_last(h_q35, suffix, sp_q35)
        # Also run direct forward that mutates other recurrent layers in place on sp_q35
        with torch.no_grad():
            enc_s = h_q35.model_inputs(["x"])
            h_q35.model(input_ids=enc_s["input_ids"], **{_cache_forward_kwarg(h_q35.model): sp_q35}, use_cache=True)
    assert ctx_q35.restored is True and cache_full_sha256(c_q35) == sha_before

    r_q35 = audit_state_transfer(
        h_q35,
        donor_prefixes=["Alpha donor 1. ", "Beta donor 2. "],
        clean_prefixes=["Alpha clean 9. ", "Beta clean 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=2,
        seed=0,
    )
    assert len(r_q35.layers) >= 1 and r_q35.caches_restored is True and r_q35.restored is True
    assert r_q35.donor_kl_from_clean > 0.0
    assert math.isfinite(r_q35.min_placebo_gap_margin)

    # 1b. TinyHybridModel full-forward parity
    h_tiny = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    with torch.no_grad():
        full_tiny = h_tiny.model(**h_tiny.model_inputs([prefix + suffix]), use_cache=False).logits[0, -1].double().cpu()
    cached_tiny, _ = _score_suffix_last(h_tiny, suffix, _prefill_cache(h_tiny, prefix))
    assert float((cached_tiny - full_tiny).abs().max().item()) < 1e-4

    # 2. Real HF Jamba & FalconH1 auto-detected as hybrid, match full forward pass (<1e-4), and show non-zero donor KL
    for name, cfg, exp_layers in (
        (
            "jamba",
            tf.JambaConfig(
                vocab_size=260, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, attn_layer_period=2, attn_layer_offset=1,
                expert_layer_period=2, expert_layer_offset=1, num_experts=2, num_experts_per_tok=1,
                mamba_d_state=8, mamba_d_conv=4, mamba_expand=2, eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            [0],
        ),
        (
            "falcon_h1",
            tf.FalconH1Config(
                vocab_size=260, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, mamba_d_ssm=32, mamba_n_heads=2,
                mamba_d_head=16, mamba_d_state=8, mamba_d_conv=4, mamba_n_groups=1,
                eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            [0, 1],
        ),
    ):
        torch.manual_seed(0)
        m = tf.AutoModelForCausalLM.from_config(cfg).eval()
        # Scale up tiny 0.02-std HF random init so recurrent state diffs stay well above float32 rounding noise
        with torch.no_grad():
            for p in m.parameters():
                if p.dim() >= 2:
                    p.mul_(10.0)
        hm = wrap_model(m, ByteTokenizer(), name=f"hf-{name}", dtype="float32")
        assert hm.family == "hybrid"
        with torch.no_grad():
            full_m = hm.model(**hm.model_inputs([prefix + suffix]), use_cache=False).logits[0, -1].double().cpu()
        c_m = _prefill_cache(hm, prefix)
        cached_m, _ = _score_suffix_last(hm, suffix, c_m)
        assert float((cached_m - full_m).abs().max().item()) < 1e-4, name
        # Verify spliced recurrent state genuinely affects multi-token suffix logits (catches N1 state-ignoring bug!)
        s_map = {L: torch.ones_like(t) * 10.0 for L, t in _get_state_mapping(c_m).items()}
        with splice_recurrent_state(c_m, None, state_override=s_map) as sp_m:
            pert_m, _ = _score_suffix_last(hm, suffix, sp_m)
        assert float((pert_m - cached_m).abs().max().item()) > 1e-6, f"{name} ignored spliced recurrent state!"
        rm = audit_state_transfer(
            hm,
            donor_prefixes=["Alpha donor 1. ", "Beta donor 2. "],
            clean_prefixes=["Alpha clean 9. ", "Beta clean 8. "],
            suffixes=[":", ":"],
            n_controls=2,
            seed=0,
        )
        assert rm.layers == exp_layers and rm.caches_restored is True and rm.restored is True
        assert rm.donor_kl_from_clean > 1e-6, f"{name} donor KL too small ({rm.donor_kl_from_clean})"

    # 3. Dense attention-only model raises explicit UnsupportedArchitectureError (ValueError subclass, never TypeError)
    h_dense = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64)
    with pytest.raises(UnsupportedArchitectureError):
        audit_state_transfer(h_dense, n_controls=1)
    with pytest.raises(UnsupportedArchitectureError):
        audit_residual_lanes(h_dense, n_controls=1)


def test_hybrid_inplace_growing_kv_cache_isolation_and_hashing():
    """M5: Deep-clone & SHA-256 hash BOTH recurrent AND KV caches so in-place KV growth never corrupts clean cache."""
    from assay.analysis.hybrid import cache_full_sha256, cache_kv_sha256

    h_clean_ref = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    r_ref = audit_state_transfer(
        h_clean_ref,
        donor_prefixes=["Donor alpha 1. ", "Donor beta 2. "],
        clean_prefixes=["Clean alpha 9. ", "Clean beta 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=3,
        seed=0,
    )

    # Wrap h.model.forward so passing past_key_values MUTATES its kv_cache in-place (appending extra tokens!)
    h_mut = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    orig_forward = h_mut.model.forward

    def _mutating_forward(*args, **kwargs):
        pkv = kwargs.get("past_key_values")
        out = orig_forward(*args, **kwargs)
        if pkv is not None and isinstance(pkv, HybridRecurrentCache):
            for L, (k_t, v_t) in list(pkv.kv_cache.items()):
                pkv.kv_cache[L] = (torch.cat([k_t, torch.ones_like(k_t[:, :, :2])], dim=2),
                                   torch.cat([v_t, torch.ones_like(v_t[:, :, :2])], dim=2))
            pkv.seq_len += 2
        return out

    h_mut.model.forward = _mutating_forward
    r_mut = audit_state_transfer(
        h_mut,
        donor_prefixes=["Donor alpha 1. ", "Donor beta 2. "],
        clean_prefixes=["Clean alpha 9. ", "Clean beta 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=3,
        seed=0,
    )
    assert r_mut.caches_restored is True and r_mut.restored is True
    # Because clean cache was deep-cloned before every suffix forward, gap recovery is bit-identical to non-mutating ref
    assert r_mut.donor_logit_gap_recovery == pytest.approx(r_ref.donor_logit_gap_recovery, abs=1e-12)
    assert r_mut.haar_gap_recoveries == pytest.approx(r_ref.haar_gap_recoveries, abs=1e-12)

    # Direct splice_recurrent_state also snapshots & restores mutated KV caches
    with torch.no_grad():
        c1 = orig_forward(**h_mut.model_inputs(["clean prefix"]), use_cache=True).past_key_values
        c2 = orig_forward(**h_mut.model_inputs(["donor prefix"]), use_cache=True).past_key_values
    kv_before = cache_kv_sha256(c1)
    full_before = cache_full_sha256(c1)
    ctx = splice_recurrent_state(c1, c2, layers=[0])
    with ctx as sp:
        # Simulate in-place KV growth inside the splice context
        for L, (k_t, v_t) in list(sp.kv_cache.items()):
            sp.kv_cache[L] = (torch.cat([k_t, torch.zeros_like(k_t[:, :, :1])], dim=2),
                              torch.cat([v_t, torch.zeros_like(v_t[:, :, :1])], dim=2))
        assert cache_kv_sha256(sp) != kv_before
    assert ctx.kv_restored is True and ctx.restored is True
    assert cache_kv_sha256(c1) == kv_before and cache_full_sha256(c1) == full_before


def test_audit_residual_lanes_layers_filter_no_readout_contamination():
    """M6: Explicit layers=[0], layers=[3], and layers=None produce distinct zero_all_kl values."""
    h = tiny_hybrid_model(seed=0, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    prompts = ["Alpha beta gamma delta."]
    r0 = audit_residual_lanes(h, prompts=prompts, layers=[0], n_controls=2, seed=0)
    r3 = audit_residual_lanes(h, prompts=prompts, layers=[3], n_controls=2, seed=0)
    r_all = audit_residual_lanes(h, prompts=prompts, layers=None, n_controls=2, seed=0)
    assert r0.include_readout is False and r3.include_readout is False and r_all.include_readout is True
    assert len({round(r0.zero_all_kl, 6), round(r3.zero_all_kl, 6), round(r_all.zero_all_kl, 6)}) == 3
    assert r0.target_necessity_kl != pytest.approx(r3.target_necessity_kl, abs=1e-4)


def test_isolate_state_delta_1d_per_head_decay_when_n_heads_equals_state_dim():
    """Minor 5: 1-D per-head decay broadcasts strictly along head_axis=1 even when B == H == D_k == D_v."""
    gen = torch.Generator().manual_seed(11)
    # Deliberately set B == H == D_k == D_v == 4 so axis inference by shape matching would be ambiguous/wrong
    s0 = torch.randn(4, 4, 4, 4, generator=gen, dtype=torch.float64)
    decay_1d = torch.tensor([-0.1, -0.5, -1.2, -2.5], dtype=torch.float64)
    delta_true = torch.randn(4, 4, 4, 4, generator=gen, dtype=torch.float64)
    s1 = torch.exp(decay_1d).reshape(1, 4, 1, 1) * s0 + delta_true

    res = isolate_state_delta(s0.float(), s1.float(), decay_1d.float())
    assert res.f64_parity_ok is True
    torch.testing.assert_close(res.delta.double(), delta_true, atol=1e-5, rtol=1e-5)

    # Explicit head_axis=0 for unbatched [H, D_k, D_v] tensor works too
    s0_3d = s0[0]
    delta_3d = delta_true[0]
    s1_3d = torch.exp(decay_1d).reshape(4, 1, 1) * s0_3d + delta_3d
    res_3d = isolate_state_delta(s0_3d.float(), s1_3d.float(), decay_1d.float(), head_axis=0)
    torch.testing.assert_close(res_3d.delta.double(), delta_3d, atol=1e-5, rtol=1e-5)

    # Mismatched 1-D length against head_axis raises ValueError (never silently right-aligns to D_v)
    with pytest.raises(ValueError, match="head_axis"):
        isolate_state_delta(torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4), torch.zeros(4))


def test_recurrent_state_splice_restores_extra_cache_and_layer_dict_attrs():
    """Regression for transformers >= 5.25 extra counters/tensors on cache and cache.layers[i]."""
    from assay.analysis.hybrid import _prefill_cache, cache_full_sha256, cache_kv_sha256

    h_q35 = tiny_model("qwen3_5", seed=0, n_layers=4, d_model=32, d_mlp=64)
    c_clean = _prefill_cache(h_q35, "Alpha clean 1. ")
    c_donor = _prefill_cache(h_q35, "Beta donor 2. ")

    # Seed realistic transformers >= 5.25 / 5.27 counters and 0-D / empty tensors before entering the splice context
    c_clean._seen_tokens = 15
    c_clean.extra_cache_buf = torch.tensor([1.0, 2.0, 3.0])
    c_clean.empty_cache_buf = torch.empty((0, 4), dtype=torch.float32)
    for idx, layer_obj in enumerate(c_clean.layers):
        layer_obj.cumulative_length = 15 + idx
        layer_obj.cumulative_length_linear = torch.tensor(15 + idx, dtype=torch.long)
        layer_obj.extra_layer_buf = torch.full((2,), float(idx + 1))

    kv_before = cache_kv_sha256(c_clean)
    full_before = cache_full_sha256(c_clean)
    orig_layer_count = len(c_clean.layers)

    ctx = splice_recurrent_state(c_clean, c_donor, layers=[0])
    with ctx as sp:
        # Mutate pre-existing extra counters/tensors AND add new dynamic attributes inside the block
        sp._seen_tokens = 99
        sp.extra_cache_buf.add_(10.0)
        sp.dynamic_cache_flag = True
        sp.dynamic_cache_tensor = torch.ones(4)
        for layer_obj in sp.layers:
            layer_obj.cumulative_length += 7
            layer_obj.cumulative_length_linear.add_(7)
            layer_obj.extra_layer_buf.mul_(3.0)
            layer_obj.dynamic_layer_counter = 42
            layer_obj.dynamic_layer_tensor = torch.arange(3, dtype=torch.float32)
        sp.layers.append(object())
        assert cache_kv_sha256(sp) != kv_before

    assert ctx.kv_restored is True and ctx.restored is True
    assert cache_kv_sha256(c_clean) == kv_before
    assert cache_full_sha256(c_clean) == full_before
    assert len(c_clean.layers) == orig_layer_count
    assert c_clean._seen_tokens == 15
    torch.testing.assert_close(c_clean.extra_cache_buf, torch.tensor([1.0, 2.0, 3.0]))
    assert not hasattr(c_clean, "dynamic_cache_flag")
    assert not hasattr(c_clean, "dynamic_cache_tensor")
    for idx, layer_obj in enumerate(c_clean.layers):
        assert layer_obj.cumulative_length == 15 + idx
        assert int(layer_obj.cumulative_length_linear.item()) == 15 + idx
        torch.testing.assert_close(layer_obj.extra_layer_buf, torch.full((2,), float(idx + 1)))
        assert not hasattr(layer_obj, "dynamic_layer_counter")
        assert not hasattr(layer_obj, "dynamic_layer_tensor")


def test_cache_forward_kwarg_prefers_cache_without_deprecation_warnings():
    """Prefer cache= over deprecated past_key_values= on transformers >= 5.24."""
    import warnings

    from assay.analysis.hybrid import _cache_forward_kwarg, _prefill_cache, _score_suffix_last

    class _BothArgs:
        def forward(self, input_ids, cache=None, past_key_values=None, use_cache=False):
            return None

    class _LegacyPkv:
        def forward(self, input_ids, past_key_values=None, use_cache=False):
            return None

    class _LegacyCacheParams:
        def forward(self, input_ids, cache_params=None, use_cache=False):
            return None

    assert _cache_forward_kwarg(_BothArgs()) == "cache"
    assert _cache_forward_kwarg(_LegacyPkv()) == "past_key_values"
    assert _cache_forward_kwarg(_LegacyCacheParams()) == "cache_params"

    h_q3 = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64)
    h_q35 = tiny_model("qwen3_5", seed=0, n_layers=2, d_model=32, d_mlp=64)
    assert _cache_forward_kwarg(h_q3.model) == "cache"
    assert _cache_forward_kwarg(h_q35.model) == "cache"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c_q35 = _prefill_cache(h_q35, "Alpha prefix ")
        _score_suffix_last(h_q35, "end", c_q35)
        with torch.no_grad():
            enc = h_q3.model_inputs(["Hello"])
            out_q3 = h_q3.model(**enc, use_cache=True)
            cache_q3 = getattr(out_q3, "cache", None) or getattr(out_q3, "past_key_values", None)
            h_q3.model(input_ids=enc["input_ids"][:, :1], **{_cache_forward_kwarg(h_q3.model): cache_q3}, use_cache=True)
    dep_warns = [w for w in caught if "past_key_values" in str(w.message)]
    assert dep_warns == [], [str(w.message) for w in dep_warns]


def test_audit_state_transfer_warns_zero_state_effect_on_cache_ignoring_model():
    """Warn explicitly when donor, placebo, and Haar splices all yield 0.0 KL (cache ignored)."""
    h_normal = tiny_hybrid_model(seed=0, n_layers=2, d_model=16, d_mlp=32, hc_count=2)
    r_normal = audit_state_transfer(
        h_normal,
        donor_prefixes=["Alpha donor 1. ", "Beta donor 2. "],
        clean_prefixes=["Alpha clean 9. ", "Beta clean 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=2,
        seed=0,
    )
    assert r_normal.donor_kl_from_clean > 0.0
    assert not any("ZERO_STATE_EFFECT" in w for w in r_normal.warnings)

    h_ign = tiny_hybrid_model(seed=0, n_layers=2, d_model=16, d_mlp=32, hc_count=2)
    orig_forward = h_ign.model.forward

    def _ignore_cache_forward(*args, **kwargs):
        if kwargs.get("past_key_values") is not None:
            kw2 = dict(kwargs)
            kw2["past_key_values"] = None
            return orig_forward(*args, **kw2)
        return orig_forward(*args, **kwargs)

    h_ign.model.forward = _ignore_cache_forward
    r_ign = audit_state_transfer(
        h_ign,
        donor_prefixes=["Alpha donor 1. ", "Beta donor 2. "],
        clean_prefixes=["Alpha clean 9. ", "Beta clean 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=2,
        seed=0,
    )
    assert r_ign.donor_kl_from_clean == 0.0
    assert any("ZERO_STATE_EFFECT:" in w for w in r_ign.warnings)


@pytest.mark.parametrize(
    "arch_name,cfg_factory",
    [
        (
            "mamba",
            lambda tf: tf.MambaConfig(
                vocab_size=260, hidden_size=32, state_size=8, num_hidden_layers=2,
                conv_kernel=4, expand=2, eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
        ),
        (
            "mamba2",
            lambda tf: tf.Mamba2Config(
                vocab_size=260, hidden_size=32, state_size=8, num_hidden_layers=2,
                num_heads=4, head_dim=16, n_groups=1, conv_kernel=4, expand=2,
                eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
        ),
    ],
)
def test_standalone_mamba_and_mamba2_hybrid_support(arch_name, cfg_factory):
    """Standalone HF Mamba and Mamba2 wrap cleanly into hybrid family with full-forward parity and state transfer."""
    import transformers as tf

    from assay.analysis.audit import audit_recipe
    from assay.analysis.hybrid import (
        UnsupportedArchitectureError,
        _cache_forward_kwarg,
        _get_state_mapping,
        _prefill_cache,
        _score_suffix_last,
        cache_full_sha256,
    )
    from assay.core.model import wrap_model
    from assay.core.testing import ByteTokenizer

    torch.manual_seed(0)
    model = tf.AutoModelForCausalLM.from_config(cfg_factory(tf)).eval()
    # Scale tiny random HF weights so SSM state diffs stay well above float32 rounding noise
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.mul_(5.0)

    h = wrap_model(model, ByteTokenizer(), name=f"hf-{arch_name}", dtype="float32")
    assert h.family == "hybrid" and h.n_layers == 2 and h.d_model == 32
    summary = h.summary()
    assert summary["family"] == "hybrid" and summary["n_layers"] == 2 and summary["d_model"] == 32
    assert summary["n_heads"] is None

    # Dense MLP recipes and multi-lane audits fail cleanly with ValueError / UnsupportedArchitectureError
    with pytest.raises(ValueError, match="dense MLP"):
        audit_recipe(h, "L0 N0 +1.0")
    with pytest.raises(UnsupportedArchitectureError):
        audit_residual_lanes(h, n_controls=1)

    prefix, suffix = "Alpha donor 1. ", "Code:"
    with torch.no_grad():
        full_lg = h.model(**h.model_inputs([prefix + suffix]), use_cache=False).logits[0, -1].double().cpu()
    c_clean = _prefill_cache(h, prefix)
    c_donor = _prefill_cache(h, "Beta clean 9. ")
    cached_lg, _ = _score_suffix_last(h, suffix, c_clean)
    assert float((cached_lg - full_lg).abs().max().item()) < 1e-4, arch_name

    # Emulate transformers >= 5.27 LinearAttentionLayer.get_seq_length() returning a non-zero 0-D Long tensor:
    # pure-SSM caches still must not prepend past_len ones to the single-token attention_mask.
    orig_get_seq_len = getattr(c_clean, "get_seq_length", None)
    try:
        c_clean.get_seq_length = lambda layer_idx=0: torch.tensor(len(prefix), dtype=torch.long)
        cached_lg_527, _ = _score_suffix_last(h, suffix, c_clean)
        assert float((cached_lg_527 - full_lg).abs().max().item()) < 1e-4, arch_name
    finally:
        if orig_get_seq_len is not None:
            del c_clean.get_seq_length

    # Reversible splice restores exact cache_full_sha256 even after in-context forward mutation
    sha_before = cache_full_sha256(c_clean)
    ctx = splice_recurrent_state(c_clean, c_donor, layers=[0])
    with ctx as sp:
        pert_lg, _ = _score_suffix_last(h, suffix, sp)
        assert float((pert_lg - cached_lg).abs().max().item()) > 1e-5
        with torch.no_grad():
            enc_s = h.model_inputs(["x"])
            h.model(input_ids=enc_s["input_ids"], **{_cache_forward_kwarg(h.model): sp}, use_cache=True)
    assert ctx.restored is True and cache_full_sha256(c_clean) == sha_before

    # Full state-transfer audit runs cleanly with non-zero donor KL and zero ZERO_STATE_EFFECT warning
    res = audit_state_transfer(
        h,
        donor_prefixes=["Alpha donor 1. ", "Beta donor 2. "],
        clean_prefixes=["Alpha clean 9. ", "Beta clean 8. "],
        suffixes=["Code:", "Code:"],
        n_controls=2,
        seed=0,
    )
    assert res.layers == sorted(_get_state_mapping(c_clean)) == [0, 1]
    assert res.caches_restored is True and res.weights_restored is True and res.restored is True
    assert res.donor_kl_from_clean > 1e-6
    assert not any("ZERO_STATE_EFFECT" in w for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)
