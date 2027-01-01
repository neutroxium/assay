"""Offline unit tests for routed MoE auditing (assay.analysis.moe + tiny_moe_model + assay moe CLI)."""

from __future__ import annotations

import json
import math

import pytest

import assay
from assay import cli
from assay.analysis import moe as MO
from assay.analysis.compare import compare_runs
from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
from assay.analysis.transplant import full_weights_sha256
from assay.core.hooks import count_hooks
from assay.core.prereg import PreregSpec, verify_result_against_prereg
from assay.core.testing import tiny_moe_model


def test_tiny_moe_model_with_and_without_shared_expert():
    h_sh = tiny_moe_model(seed=0, n_layers=2, num_experts=8, top_k=2, use_shared_expert=True)
    assert h_sh.family == "moe"
    assert h_sh.n_layers == 2 and h_sh.d_model == 32 and h_sh.d_mlp == 64
    assert h_sh.adapter.layer(0).mlp.shared_expert is not None

    h_no = tiny_moe_model(seed=1, n_layers=2, num_experts=8, top_k=2, use_shared_expert=False)
    assert h_no.family == "moe" and h_no.d_model == 32 and h_no.d_mlp == 64
    assert h_no.adapter.layer(0).mlp.shared_expert is None
    batch = h_no.model_inputs(["The quick brown fox."])
    logits = h_no.model(**batch, use_cache=False).logits
    assert logits.shape[0] == 1 and logits.shape[-1] == h_no.vocab_size


def test_audit_moe_routing_entropy_load_balance_and_router_lens():
    h = tiny_moe_model(seed=0, n_layers=2, num_experts=8, top_k=2, use_shared_expert=True)
    hooks_before = count_hooks(h)
    res = MO.audit_moe_routing(h, ["The cat sat on the mat.", "Two plus two equals four.", "Winter brings snow."])
    assert count_hooks(h) == hooks_before
    assert res.kind == "moe" and res.moe_mode == "routing" and res.hooks_clean is True
    assert res.moe_layers == [0, 1] and len(res.layer_entries) == 2
    for le in res.layer_entries:
        assert le.num_experts == 8 and le.top_k == 2 and le.has_shared_expert is True
        assert 0.0 <= le.normalized_routing_entropy <= 1.0
        assert 1.0 <= le.mean_effective_experts <= 8.0 + 1e-6
        assert 0.0 <= le.load_balance_gini <= 1.0
        assert le.load_balance_cv >= 0.0
        assert sum(le.expert_frequencies) == pytest.approx(1.0, abs=1e-6)
        assert 0.0 <= le.token_lens_top1_agreement <= 1.0
        assert 0.0 <= le.token_lens_topk_overlap <= 1.0
        assert -1.0 <= le.token_lens_logit_cosine <= 1.0
        assert -1.0 <= le.resid_norm_router_norm_spearman <= 1.0
    # Strict JSON
    blob = json.dumps(res.to_dict(), allow_nan=False)
    assert json.loads(blob)["moe_mode"] == "routing"


def test_audit_moe_experts_knockout_nulls_and_compiled_w_down_parity():
    h = tiny_moe_model(seed=2, n_layers=2, num_experts=8, top_k=2, use_shared_expert=True)
    sha_before = full_weights_sha256(h)
    # Two-expert subset on E=8 has C(8,2)-1 = 27 distinct other subsets -> 6 unique controls cleanly
    res = MO.audit_moe_experts(
        h,
        layer=0,
        experts=[0, 1],
        prompts=["Alpha beta gamma.", "Delta epsilon zeta.", "One two three four.", "Five six seven eight."],
        n_controls=6,
        seed=0,
        compile_check=True,
    )
    assert res.kind == "moe" and res.moe_mode == "knockout"
    assert res.target_experts == [0, 1] and res.n_unique_random_controls == 6
    assert res.restored is True and res.weights_restored is True and res.hooks_clean is True
    assert full_weights_sha256(h) == sha_before
    assert res.compile_check is not None
    assert res.compile_check.equal is True
    assert res.compile_check.max_abs_diff <= res.compile_check.tolerance
    assert res.compile_check.weights_restored is True and res.compile_check.restored is True
    assert len(res.control_random_kls) == 6 and len(res.control_freq_kls) == 6
    assert 0.0 < res.p_kl_random <= 1.0 and 0.0 < res.p_kl_freq_matched <= 1.0
    # Underpowered with 4 Holm tests and 6 controls: min_attainable_p_holm = 4 / 7 > 0.05
    assert res.power_sufficient is False and res.exploratory is True

    # Single-expert knockout when n_controls > E-1 warns about finite unique pool cleanly
    res_1 = MO.audit_moe_experts(h, layer=1, experts=3, prompts=["Alpha beta.", "Gamma delta."], n_controls=10, seed=0)
    assert res_1.n_unique_random_controls == 7 and res_1.restored is True
    assert len(res_1.control_random_kls) == 7
    assert any("distinct non-target size-1 expert subsets" in w for w in res_1.warnings)
    assert res_1.p_kl_random >= 1.0 / (7 + 1) - 1e-12
    assert res_1.p_kl_random_holm >= res_1.min_attainable_p_holm - 1e-12

    # Works identically without shared expert too
    h_nosh = tiny_moe_model(seed=3, n_layers=2, num_experts=8, top_k=2, use_shared_expert=False)
    res_nosh = MO.audit_moe_experts(h_nosh, layer=0, experts=0, n_controls=3, seed=0, compile_check=True)
    assert res_nosh.compile_check is not None and res_nosh.compile_check.equal is True and res_nosh.restored is True


def test_moe_cli_prereg_report_and_compare(capsys):
    rc1 = cli.main(["moe", "--mode", "routing", "--tiny", "--json"])
    assert rc1 == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["kind"] == "moe" and d1["moe_mode"] == "routing" and d1["hooks_clean"] is True

    rc2 = cli.main([
        "moe", "--mode", "knockout", "--tiny", "--layer", "0", "--experts", "0,2",
        "--n-controls", "4", "--seed", "0", "--compile-check", "--json",
    ])
    assert rc2 == 0
    d2 = json.loads(capsys.readouterr().out)
    assert d2["kind"] == "moe" and d2["moe_mode"] == "knockout" and d2["restored"] is True
    assert d2["compile_check"]["equal"] is True and d2["compile_check"]["weights_restored"] is True

    # Prereg check for both deterministic routing and stochastic knockout
    ver_r = verify_result_against_prereg(d1, PreregSpec(verb="moe", mode="routing", model=d1["model"], n_controls=0, seed=None))
    assert ver_r.passed is True and ver_r.deviations == []
    ver_k = verify_result_against_prereg(d2, PreregSpec(verb="moe", mode="knockout", model=d2["model"], n_controls=4, seed=0))
    assert ver_k.passed is True and ver_k.deviations == []

    # Report rendering (MD + HTML)
    for payload in (d1, d2):
        assert detect_report_kind(payload) == "moe"
        md = render_markdown_report(payload)
        assert "# Assay Report: moe" in md
        html_doc = render_html_report(payload)
        assert "<!DOCTYPE html>" in html_doc and "<script" not in html_doc.lower()

    # Compare reproducibility
    cmp = compare_runs(d2, d2)
    assert cmp.exact_match is True and cmp.compared_kind == "moe"

    # Bad arguments return exit code 2
    assert cli.main(["moe", "--mode", "routing", "--experts", "0", "--tiny"]) == 2
    capsys.readouterr()
    assert cli.main(["moe", "--mode", "routing", "--compile-check", "--tiny"]) == 2
    capsys.readouterr()
    assert cli.main(["moe", "--mode", "knockout", "--experts", "99", "--tiny"]) == 2
    capsys.readouterr()
    assert math.isfinite(d2["target_kl"])


def test_moe_exports_visible_on_top_level_assay():
    for sym in (
        "tiny_moe_model", "audit_moe_routing", "audit_moe_experts",
        "MoELayerRoutingEntry", "MoERoutingAuditResult", "MoECompileCheckResult", "MoEExpertKnockoutResult",
    ):
        assert hasattr(assay, sym)


@pytest.mark.parametrize(
    "arch_name,cfg_factory,expected_d_mlp",
    [
        (
            "mixtral",
            lambda tf: tf.MixtralConfig(
                vocab_size=260, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2,
                eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            48,
        ),
        (
            "qwen2_moe",
            lambda tf: tf.Qwen2MoeConfig(
                vocab_size=260, hidden_size=32, intermediate_size=48, moe_intermediate_size=24,
                shared_expert_intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
                eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            24,
        ),
        (
            "qwen3_moe",
            lambda tf: tf.Qwen3MoeConfig(
                vocab_size=260, hidden_size=32, intermediate_size=48, moe_intermediate_size=24,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, num_experts=4,
                num_experts_per_tok=2, decoder_sparse_step=1, eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            24,
        ),
        (
            "olmoe",
            lambda tf: tf.OlmoeConfig(
                vocab_size=260, hidden_size=32, intermediate_size=24, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            24,
        ),
        (
            "deepseek_v2",
            lambda tf: tf.DeepseekV2Config(
                vocab_size=260, hidden_size=32, intermediate_size=48, moe_intermediate_size=24,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, n_routed_experts=4,
                num_experts_per_tok=2, first_k_dense_replace=0, kv_lora_rank=16, qk_rope_head_dim=8,
                qk_nope_head_dim=8, v_head_dim=8, n_shared_experts=1, eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            24,
        ),
        (
            "deepseek_v3",
            lambda tf: tf.DeepseekV3Config(
                vocab_size=260, hidden_size=32, intermediate_size=48, moe_intermediate_size=24,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, n_routed_experts=4,
                num_experts_per_tok=2, first_k_dense_replace=0, kv_lora_rank=16, q_lora_rank=16,
                qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, n_shared_experts=1, n_group=2,
                topk_group=1, eos_token_id=2, bos_token_id=1, pad_token_id=0,
            ),
            24,
        ),
    ],
)
def test_hf_packed_moe_architectures_end_to_end(arch_name, cfg_factory, expected_d_mlp):
    """B1: All six transformers >= 5.2 packed 3D-tensor HF MoE architectures work cleanly offline."""
    import torch
    import transformers as tf

    from assay.analysis.audit import audit_recipe
    from assay.core.model import wrap_model
    from assay.core.testing import ByteTokenizer

    torch.manual_seed(0)
    cfg = cfg_factory(tf)
    model = tf.AutoModelForCausalLM.from_config(cfg).eval()
    h = wrap_model(model, ByteTokenizer(), name=f"hf-{arch_name}", dtype="float32")
    assert h.family == "moe"
    assert h.d_mlp == expected_d_mlp
    assert h.d_model == 32
    summary = h.summary()
    assert summary["d_mlp"] == expected_d_mlp and summary["family"] == "moe"

    # Dense recipe audit fails cleanly with ValueError mentioning MoE (never TypeError on packed Experts)
    with pytest.raises(ValueError, match="MoE"):
        audit_recipe(h, "L0 N0 +1.0")

    rt = MO.audit_moe_routing(h, ["The quick brown fox jumps.", "Alpha beta gamma delta."])
    assert rt.hooks_clean is True and rt.moe_layers == [0, 1]
    assert all(le.num_experts == 4 and le.top_k == 2 for le in rt.layer_entries)
    assert all(le.pre_norm_resid_norm_std > 1e-4 for le in rt.layer_entries)

    ko = MO.audit_moe_experts(
        h, layer=0, experts=0, prompts=["Alpha beta.", "Gamma delta."], n_controls=3, seed=0, compile_check=True
    )
    assert ko.restored is True and ko.weights_restored is True and ko.hooks_clean is True
    assert ko.compile_check is not None
    assert ko.compile_check.equal is True and ko.compile_check.max_abs_diff <= ko.compile_check.tolerance
    assert ko.compile_check.weights_restored is True and ko.compile_check.restored is True
    assert ko.p_kl_random_holm >= ko.min_attainable_p_holm - 1e-12


def test_moe_knockout_deduplication_disjointness_and_honest_freq_null(capsys):
    """B2 + M3 + M4: Never repeat controls, never overlap targets, never pad freq null or double-count Holm."""
    import numpy as np

    # 1. CLI B2 regression + C1 prereg check at default n_controls=19 (finite/data-dependent freq pool must pass prereg!)
    from assay.core.prereg import PreregSpec, verify_result_against_prereg

    rc_def = cli.main(["moe", "--mode", "knockout", "--tiny", "--seed", "0", "--json"])
    assert rc_def == 0
    d_def = json.loads(capsys.readouterr().out)
    spec_def = PreregSpec(verb="moe", mode="knockout", model=d_def["model"], n_controls=19, seed=0)
    ver_def = verify_result_against_prereg(d_def, spec_def)
    assert ver_def.passed is True, ver_def.deviations
    # Spoofed/truncated control_random_kls below min(req, C(E, k)-1) still fails prereg closed!
    d_spoof = dict(d_def)
    d_spoof["control_random_kls"] = list(d_def["control_random_kls"])[:2]
    ver_spoof = verify_result_against_prereg(d_spoof, spec_def)
    assert ver_spoof.passed is False

    rc = cli.main(["moe", "--mode", "knockout", "--tiny", "--experts", "1", "--n-controls", "199", "--seed", "0", "--json"])
    assert rc == 0
    d = json.loads(capsys.readouterr().out)
    assert d["n_unique_random_controls"] == 7
    assert len(d["control_random_kls"]) == 7
    assert d["p_kl_random"] >= 1.0 / 8.0 - 1e-12
    assert d["p_kl_random_holm"] >= d["min_attainable_p_holm"] - 1e-12
    assert d["p_kl_random_holm"] >= 0.25 - 1e-12

    # 2. N2: Exchangeable deduplicated controls C != target (disjoint for k=1; all distinct size-k subsets for k>=2)
    freqs = np.array([0.12, 0.14, 0.11, 0.13, 0.12, 0.13, 0.12, 0.13], dtype=np.float64)
    for target in ((0,), (0, 1), (1, 3, 5)):
        r_sets, f_sets, f_pool, _ = MO._sample_control_subsets(8, target, freqs, 50, seed=0)
        assert len(r_sets) == len(set(r_sets))
        assert len(f_sets) == len(set(f_sets))
        assert f_pool >= len(f_sets)
        assert target not in r_sets and target not in f_sets
        if len(target) == 1:
            tset = set(target)
            assert all(set(c).isdisjoint(tset) for c in r_sets)
            assert all(set(c).isdisjoint(tset) for c in f_sets)

    # 3. N4: Large pool (96 experts, k=2 -> C(96,2)-1=4559) with n_controls=5000 caps cleanly without infinite loop
    freqs_96 = np.full(96, 1.0 / 96.0, dtype=np.float64)
    r_big, f_big, _, _ = MO._sample_control_subsets(96, (0, 1), freqs_96, 5000, seed=0)
    assert len(r_big) == 4559 and len(set(r_big)) == 4559 and (0, 1) not in r_big
    assert len(f_big) <= 4559 and len(set(f_big)) == len(f_big) and (0, 1) not in f_big

    # 3b. Error when k >= num_experts (no distinct size-k subset possible)
    with pytest.raises(ValueError, match="distinct"):
        MO._sample_control_subsets(8, tuple(range(8)), freqs, 5, seed=0)

    # 4. M4: Empty freq pool (outlier heavy expert) omits freq null without padding random experts (Holm m=2)
    h = tiny_moe_model(seed=0, n_layers=2, num_experts=8, top_k=2)
    res_outlier = MO.audit_moe_experts(h, layer=0, experts=4, n_controls=10, seed=0, freq_match_rtol=0.1)
    assert res_outlier.freq_pool_size == 0 and res_outlier.n_unique_freq_controls == 0
    assert res_outlier.control_freq_kls == [] and res_outlier.p_kl_freq_matched is None
    assert res_outlier.freq_null_redundant_with_random is True
    assert len(res_outlier.holm_p_values) == 2 and res_outlier.holm_power["m_tests"] == 2
    assert res_outlier.p_kl_random_holm >= res_outlier.min_attainable_p_holm - 1e-12

    # 5. M4: Identical random & freq pools (all 7 disjoint experts match on balanced layer 1) -> no Holm double-count
    res_red = MO.audit_moe_experts(h, layer=1, experts=0, n_controls=20, seed=0, freq_match_rtol=0.5)
    assert res_red.n_unique_random_controls == 7 and res_red.n_unique_freq_controls == 7
    assert res_red.freq_null_redundant_with_random is True
    assert len(res_red.holm_p_values) == 2 and res_red.holm_power["m_tests"] == 2
    assert res_red.min_attainable_p_holm == pytest.approx(2.0 / 8.0, abs=1e-12)
    assert res_red.p_kl_random_holm >= res_red.min_attainable_p_holm - 1e-12

    # 6. B2 + N2 null calibration across random seeds (both k=1 and k=2 on 16 experts): calibrated hit rate!
    rank1_hits = 0
    n_seeds = 16
    for s in range(n_seeds):
        hs = tiny_moe_model(seed=s, n_layers=1, num_experts=8, top_k=2)
        rs = MO.audit_moe_experts(hs, layer=0, experts=0, prompts=["Alpha beta.", "Gamma delta."], n_controls=19, seed=s)
        assert rs.n_unique_random_controls == 7
        assert rs.p_kl_random >= 1.0 / 8.0 - 1e-12
        assert rs.p_kl_random_holm >= rs.min_attainable_p_holm - 1e-12
        assert rs.p_shift_random_holm >= rs.min_attainable_p_holm - 1e-12
        if rs.rank_kl_random == 1:
            rank1_hits += 1
    assert rank1_hits <= 7

    # N2: k=2 calibration on 16-expert random-weight models (all C(16,2)=120 pairs exchangeable)
    # Even when 1 expert dominates strongly, exchangeable C != target null keeps FP rate <= 5%
    sig_k2 = 0
    n_trials_k2 = 20
    for s in range(n_trials_k2):
        h16 = tiny_moe_model(seed=100 + s, n_layers=1, d_model=16, d_expert=32, num_experts=16, top_k=2)
        r16 = MO.audit_moe_experts(
            h16, layer=0, experts=[0, 1], prompts=["Alpha beta."], n_controls=39, seed=s, freq_match_rtol=0.5
        )
        assert r16.n_unique_random_controls == 39
        assert r16.p_kl_random_holm >= r16.min_attainable_p_holm - 1e-12
        if r16.p_kl_random_holm <= 0.05:
            sig_k2 += 1
    assert sig_k2 <= 3, f"k=2 random-weight Holm FP rate inflated: {sig_k2}/{n_trials_k2}"


def test_moe_routing_hooks_pre_rmsnorm_residual_norms():
    """M7: Router residual-norm correlation uses pre-RMSNorm residual stream, not constant post-RMSNorm router input."""
    import torch

    h = tiny_moe_model(seed=0, n_layers=2, num_experts=8, top_k=2)
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Numerical precision matters when auditing residual norms across tokens.",
        "Short text.",
        "Another longer passage discussing routing entropy and logit margins in sparse models.",
    ]
    rt = MO.audit_moe_routing(h, texts)
    for le in rt.layer_entries:
        # Post-RMSNorm vectors with weight=1 have constant L2 norm sqrt(d_model) +/- 5e-7;
        # pre-RMSNorm residual vectors vary naturally by O(0.1+) across tokens.
        assert le.pre_norm_resid_norm_std > 1e-2, (le.layer, le.pre_norm_resid_norm_std)
        assert -1.0 <= le.resid_norm_router_entropy_spearman <= 1.0

    # Verify _capture_router_io's pre_norm matches input to post_attention_layernorm bit-for-bit
    batch = h.model_inputs(texts[:2])
    expected_pre = {}
    hd = h.adapter.layer(0).post_attention_layernorm.register_forward_pre_hook(
        lambda _m, args: expected_pre.__setitem__(0, args[0].detach().float().cpu())
    )
    try:
        cap, _ = MO._capture_router_io(h, batch, [0])
    finally:
        hd.remove()
    torch.testing.assert_close(cap[0]["pre_norm"], expected_pre[0], atol=0.0, rtol=0.0)
    # Confirm post-RMSNorm router input had near-constant norm while pre_norm varies substantially
    mask = batch["attention_mask"].bool().cpu()
    post_std = float(torch.linalg.vector_norm(cap[0]["router_in"][mask].double(), dim=-1).std().item())
    pre_std = float(torch.linalg.vector_norm(cap[0]["pre_norm"][mask].double(), dim=-1).std().item())
    assert post_std < 1e-5 and pre_std > 1e-2


def test_moe_routing_top1_top2_margin_stats_and_report_rendering(capsys):
    import numpy as np
    import torch

    h = tiny_moe_model(seed=0, n_layers=2, num_experts=8, top_k=2)
    texts = ["The quick brown fox jumps over the lazy dog.", "Alpha beta gamma delta."]
    rt = MO.audit_moe_routing(h, texts)

    batch = h.model_inputs(texts)
    mask = batch["attention_mask"].bool().cpu()
    cap, _ = MO._capture_router_io(h, batch, [0, 1])

    for le in rt.layer_entries:
        assert math.isfinite(le.router_margin_mean) and le.router_margin_mean >= 0.0
        assert math.isfinite(le.router_margin_std) and le.router_margin_std >= 0.0
        assert math.isfinite(le.router_margin_p10) and le.router_margin_p10 >= 0.0
        z_real = cap[le.layer]["router_logits"][mask].double()
        top2 = torch.topk(z_real, k=2, dim=-1).values
        diffs = (top2[:, 0] - top2[:, 1]).numpy()
        assert le.router_margin_mean == pytest.approx(float(np.mean(diffs)), abs=1e-12)
        assert le.router_margin_std == pytest.approx(float(np.std(diffs)), abs=1e-12)
        assert le.router_margin_p10 == pytest.approx(float(np.percentile(diffs, 10.0)), abs=1e-12)

    # Strict JSON, CLI human-readable output, and Markdown/HTML report rendering
    payload = json.loads(json.dumps(rt.to_dict(), allow_nan=False))
    assert {"router_margin_mean", "router_margin_std", "router_margin_p10"} <= set(payload["layer_entries"][0])

    assert cli.main(["moe", "--mode", "routing", "--tiny"]) == 0
    cli_text = capsys.readouterr().out
    assert "margin=" in cli_text and "p10=" in cli_text

    md = render_markdown_report(payload)
    html_doc = render_html_report(payload)
    assert "Margin mean" in md and "Margin p10" in md
    assert "Margin mean" in html_doc and "Margin p10" in html_doc and "<script" not in html_doc.lower()

    # Backward compat: legacy payload missing margin fields still renders cleanly
    legacy = json.loads(json.dumps(payload))
    for le_d in legacy["layer_entries"]:
        for k in ("router_margin_mean", "router_margin_std", "router_margin_p10"):
            le_d.pop(k, None)
    assert "Margin mean" in render_markdown_report(legacy)
