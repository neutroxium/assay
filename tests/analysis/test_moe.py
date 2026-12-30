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
    assert any("other size-1 expert subsets" in w for w in res_1.warnings)
    assert res_1.min_attainable_p_holm == pytest.approx(min(1.0, 4.0 / (7 + 1)), abs=1e-9)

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
