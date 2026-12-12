"""Tests for compiled o_proj verification, DLA, activation patching, AtP, and circuit discovery."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from assay.analysis.patching import (
    PATCHING_PRESETS,
    AtPResult,
    CircuitResult,
    DLAResult,
    HeadEqualityResult,
    PatchingResult,
    activation_patching,
    attribution_patching,
    compile_head_edit,
    direct_logit_attribution,
    discover_and_verify_circuit,
    get_patching_preset,
    head_equality_check,
    resolve_target_foil_ids,
)
from assay.analysis.transplant import full_weights_sha256
from assay.core.hooks import count_hooks
from assay.core.testing import tiny_model

TEXTS_EQ = [
    "The river rose over its banks.",
    "A bright comet crossed the sky",
]
assert len(TEXTS_EQ[0]) == len(TEXTS_EQ[1])


@pytest.mark.parametrize("family", ("qwen3", "llama", "gpt2", "gpt_neox", "gemma2"))
@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_compile_head_edit_and_equality_check_multi_family(family: str, dtype: str):
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype=dtype)
    hooks_before = count_hooks(h)

    res_zero = head_equality_check(h, layer=0, heads=[1, 3], texts=TEXTS_EQ, mode="zero")
    assert isinstance(res_zero, HeadEqualityResult)
    assert res_zero.equal is True
    assert res_zero.restored is True
    assert res_zero.fingerprint_before == res_zero.fingerprint_after
    assert res_zero.edit_effect > 1e-4
    if dtype == "float64":
        assert res_zero.max_abs_diff < 1e-11, (family, res_zero.max_abs_diff)
    assert res_zero.has_post_attn_norm is (family == "gemma2")
    if family == "gemma2":
        assert any("post-attention norm" in w for w in res_zero.warnings)
    else:
        assert res_zero.warnings == []
    json.dumps(res_zero.to_dict(), allow_nan=False)

    res_scale = head_equality_check(h, layer=1, heads=2, texts=TEXTS_EQ, mode="scale", scale=-0.5)
    assert res_scale.equal is True
    assert res_scale.restored is True
    assert res_scale.edit_effect > 1e-4
    if dtype == "float64":
        assert res_scale.max_abs_diff < 1e-11, (family, res_scale.max_abs_diff)
    assert count_hooks(h) == hooks_before


def test_compile_head_edit_restores_weights_on_exception_and_nonstandard_head_dim():
    h = tiny_model("qwen3", n_layers=2, d_model=64, d_mlp=128, dtype="float64", head_dim=24)
    sha_before = full_weights_sha256(h)
    with pytest.raises(RuntimeError, match="abort"):
        with compile_head_edit(h, layer=0, heads=[0, 2], mode="zero") as info:
            assert info["delta_frob"] > 0.0
            assert full_weights_sha256(h) != sha_before
            raise RuntimeError("abort")
    assert full_weights_sha256(h) == sha_before

    eq = head_equality_check(h, layer=0, heads=[0, 2], texts=TEXTS_EQ, mode="zero")
    assert eq.equal is True and eq.restored is True and eq.max_abs_diff < 1e-11


def test_patching_presets_and_token_resolution():
    h = tiny_model("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    assert set(PATCHING_PRESETS) == {"ioi", "factual", "arithmetic", "syntax"}
    for name in ("ioi", "factual", "arithmetic", "syntax"):
        p = get_patching_preset(name)
        assert p["name"] == name
        assert len(p["clean_prompts"]) == 12
        assert len(p["corrupt_prompts"]) == 12
        assert len(p["targets"]) == 12
        assert len(p["foils"]) == 12
        resolved = resolve_target_foil_ids(h, p["targets"], p["foils"])
        assert len(resolved.target_ids) == 12
        assert all(t != f for t, f in zip(resolved.target_ids, resolved.foil_ids))

    # Direct integer token IDs work with zero multi-token fallbacks
    res_ids = resolve_target_foil_ids(h, [20, 21], [30, 31])
    assert res_ids.target_ids == [20, 21] and res_ids.foil_ids == [30, 31]
    assert res_ids.n_multi_token_fallbacks == 0 and res_ids.warnings == []

    with pytest.raises(ValueError, match="unknown patching preset"):
        get_patching_preset("nonexistent")
    with pytest.raises(ValueError, match="identical token id"):
        resolve_target_foil_ids(h, [20], [20])


@pytest.mark.parametrize("family", ("gpt2", "gpt_neox"))
def test_dla_exact_reconstruction_below_1e10_float64(family: str):
    """Pre-norm LayerNorm families reconstruct exact logit diff to < 1e-10 in float64."""
    h = tiny_model(family, n_layers=3, d_model=64, d_mlp=128, dtype="float64")
    preset = get_patching_preset("arithmetic")
    hooks_before = count_hooks(h)
    res = direct_logit_attribution(
        h,
        preset["clean_prompts"][:4],
        preset["targets"][:4],
        preset["foils"][:4],
        preset="arithmetic",
    )
    assert isinstance(res, DLAResult)
    assert count_hooks(h) == hooks_before
    assert res.patch_mode == "dla"
    assert res.reconstruction_max_abs_err < 1e-10, (family, res.reconstruction_max_abs_err)
    assert res.residual_reconstruction_max_abs_err < 1e-12, (family, res.residual_reconstruction_max_abs_err)
    assert abs(res.exact_logit_diff - res.reconstructed_logit_diff) < 1e-10
    assert len(res.head_attributions) == 3 and len(res.head_attributions[0]) == 4
    assert len(res.mlp_attributions) == 3
    assert len(res.top_positive_heads) == 8 and len(res.top_negative_heads) == 8
    assert res.top_positive_heads[0].attribution >= res.top_positive_heads[-1].attribution
    assert res.top_negative_heads[0].attribution <= res.top_negative_heads[-1].attribution
    d = res.to_dict()
    assert d["kind"] == "patch"
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("family", ("qwen3", "llama", "gemma"))
def test_dla_prenorm_rmsnorm_exact_residual_and_tight_logit_reconstruction(family: str):
    """Pre-norm RMSNorm families reconstruct residual stream to < 1e-12 (logit err bounded by HF RMSNorm fp32 cast)."""
    extra = {"head_dim": 24} if family == "qwen3" else {}
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype="float64", **extra)
    preset = get_patching_preset("factual")
    res = direct_logit_attribution(
        h,
        preset["clean_prompts"][:4],
        preset["targets"][:4],
        preset["foils"][:4],
        preset="factual",
    )
    assert res.residual_reconstruction_max_abs_err < 1e-12, (family, res.residual_reconstruction_max_abs_err)
    assert res.reconstruction_max_abs_err < 1e-5, (family, res.reconstruction_max_abs_err)
    assert res.has_post_attn_norm is False and res.has_post_mlp_norm is False


def test_dla_warns_on_gemma2_post_norm_softcap_and_qwen35_hybrid():
    hg = tiny_model("gemma2", n_layers=2, d_model=64, d_mlp=128, dtype="float64")
    preset = get_patching_preset("ioi")
    rg = direct_logit_attribution(hg, preset["clean_prompts"][:3], preset["targets"][:3], preset["foils"][:3])
    assert rg.has_post_attn_norm is True and rg.has_post_mlp_norm is True and rg.logit_softcap == 30.0
    assert any("post-block normalization" in w for w in rg.warnings)
    assert any("final_logit_softcapping" in w for w in rg.warnings)
    json.dumps(rg.to_dict(), allow_nan=False)

    hq = tiny_model("qwen3_5", n_layers=2, d_model=64, d_mlp=128, dtype="float64")
    rq = direct_logit_attribution(hq, preset["clean_prompts"][:3], preset["targets"][:3], preset["foils"][:3])
    assert rq.attn_layers == [1]
    assert rq.head_attributions[0] == [0.0, 0.0, 0.0, 0.0]
    assert rq.residual_reconstruction_max_abs_err < 1e-12
    assert any("hybrid non-standard attention" in w for w in rq.warnings)
    json.dumps(rq.to_dict(), allow_nan=False)


@pytest.mark.parametrize("mode", ("denoise", "noise"))
@pytest.mark.parametrize("granularity", ("head", "mlp", "resid"))
def test_activation_patching_modes_granularities_and_invariants(mode: str, granularity: str):
    h = tiny_model("qwen3", n_layers=3, d_model=48, d_mlp=96, dtype="float64")
    preset = get_patching_preset("ioi")
    hooks_before = count_hooks(h)

    res = activation_patching(
        h,
        preset["clean_prompts"][:4],
        preset["corrupt_prompts"][:4],
        preset["targets"][:4],
        preset["foils"][:4],
        mode=mode,
        granularity=granularity,
        n_controls=5,
        seed=3,
        preset="ioi",
    )
    assert isinstance(res, PatchingResult)
    assert count_hooks(h) == hooks_before
    assert res.patch_mode == mode
    assert res.granularity == granularity
    assert res.effective_positions == "all"
    assert res.baseline_kl > 0.0
    assert len(res.top_components) >= 1
    for c in res.top_components:
        assert c.ci_95 is not None and c.ci_95[0] <= c.ci_95[1]
        assert c.p_raw is not None and c.p_holm is not None
        assert 0.0 < c.p_raw <= c.p_holm <= 1.0

    # Exact mathematical boundary invariant: patching the final residual stream restores/destroys 100% of the signal
    if granularity == "resid":
        last_comp = [c for c in res.components if c.layer == h.n_layers - 1][0]
        assert last_comp.logit_diff_recovery is not None
        assert abs(last_comp.logit_diff_recovery - 1.0) < 1e-10
        assert last_comp.kl_recovery is not None
        assert abs(last_comp.kl_recovery - 1.0) < 1e-10

    d = res.to_dict()
    assert d["kind"] == "patch"
    json.dumps(d, allow_nan=False)


def test_activation_patching_near_zero_gap_and_unequal_length_prompts():
    h = tiny_model("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    # Near-zero baseline_gap (clean == corrupt): logit_diff_recovery must be None, never NaN/Inf
    p = ["2 + 2 =", "3 + 4 ="]
    r_zero = activation_patching(h, p, p, [" 4", " 7"], [" 5", " 8"], granularity="head", n_controls=3, seed=0)
    assert abs(r_zero.baseline_gap) < 1e-9
    assert all(c.logit_diff_recovery is None for c in r_zero.components)
    assert any("baseline_gap" in w for w in r_zero.warnings)
    json.dumps(r_zero.to_dict(), allow_nan=False)

    # Unequal-length pairs (factual preset) auto-switch to effective_positions='last'
    fac = get_patching_preset("factual")
    r_fac = activation_patching(
        h,
        fac["clean_prompts"][:4],
        fac["corrupt_prompts"][:4],
        fac["targets"][:4],
        fac["foils"][:4],
        granularity="head",
        n_controls=3,
        seed=0,
    )
    assert r_fac.effective_positions == "last"
    assert any("unequal token lengths" in w for w in r_fac.warnings)
    json.dumps(r_fac.to_dict(), allow_nan=False)


@pytest.mark.parametrize("mode", ("denoise", "noise"))
def test_attribution_patching_faithfulness_and_zero_param_grads(mode: str):
    # Smooth moderate init keeps first-order AtP strongly correlated with exact causal patching
    h = tiny_model("gpt2", n_layers=3, d_model=48, d_mlp=96, dtype="float64", init_std=0.08)
    preset = get_patching_preset("arithmetic")
    hooks_before = count_hooks(h)
    rg_before = [p.requires_grad for p in h.model.parameters()]

    res = attribution_patching(
        h,
        preset["clean_prompts"][:4],
        preset["corrupt_prompts"][:4],
        preset["targets"][:4],
        preset["foils"][:4],
        mode=mode,
        verify_top_k=4,
        n_controls=6,
        seed=0,
        preset="arithmetic",
    )
    assert isinstance(res, AtPResult)
    assert count_hooks(h) == hooks_before
    # Zero parameter gradients allocated and requires_grad flags untouched
    assert all(p.grad is None for p in h.model.parameters())
    assert [p.requires_grad for p in h.model.parameters()] == rg_before

    assert res.patch_mode == "atp" and res.direction == mode
    assert len(res.top_heads) == 4 and len(res.control_heads) == 6
    assert res.faithfulness_spearman_rho is not None and res.faithfulness_spearman_rho >= 0.8
    assert res.faithfulness_pearson_r is not None and res.faithfulness_pearson_r >= 0.8
    assert res.faithfulness_passed is True
    assert not any("Low AtP causal faithfulness" in w for w in res.warnings)
    d = res.to_dict()
    assert d["kind"] == "patch"
    json.dumps(d, allow_nan=False)


def test_attribution_patching_exact_final_layer_and_low_faithfulness_warning():
    # On unequal-length prompts (factual) and qwen3, AtP matches causal patching with zero param grad allocation
    h = tiny_model("qwen3", n_layers=2, d_model=48, d_mlp=96, dtype="float64", init_std=0.08)
    fac = get_patching_preset("factual")
    res = attribution_patching(
        h,
        fac["clean_prompts"][:4],
        fac["corrupt_prompts"][:4],
        fac["targets"][:4],
        fac["foils"][:4],
        mode="denoise",
        verify_top_k=3,
        n_controls=4,
        seed=1,
    )
    assert res.effective_positions == "last"
    assert all(p.grad is None for p in h.model.parameters())
    assert res.faithfulness_spearman_rho is not None and res.faithfulness_spearman_rho >= 0.7

    # Degenerate clean == corrupt produces constant 0 deltas -> faithfulness_spearman_rho is None -> warning emitted!
    p = ["2 + 2 =", "3 + 4 ="]
    res_deg = attribution_patching(h, p, p, [" 4", " 7"], [" 5", " 8"], verify_top_k=2, n_controls=2, seed=0)
    assert res_deg.faithfulness_passed is False
    assert any("Low AtP causal faithfulness" in w for w in res_deg.warnings)
    json.dumps(res_deg.to_dict(), allow_nan=False)


def _make_planted_head_model(target_layer: int = 1, target_head: int = 2):
    """Construct a tiny qwen3 model where only ``(target_layer, target_head)`` carries the clean/corrupt signal."""
    h = tiny_model("qwen3", seed=7, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    with torch.no_grad():
        for L in range(h.n_layers):
            h.adapter.down_proj(L).weight.zero_()
            wo = h.w_o(L)
            if L != target_layer:
                wo.zero_()
            else:
                hd = h.head_dim
                saved_head = wo[:, target_head * hd : (target_head + 1) * hd].clone()
                wo.zero_()
                # Plant strong, clean signal exclusively in target_head
                wo[:, target_head * hd : (target_head + 1) * hd].copy_(saved_head * 2.0)
    return h


@pytest.mark.parametrize("discovery", ("atp", "exact"))
def test_discover_and_verify_circuit_planted_head_recovery_and_zero_eval_leakage(discovery: str):
    h = _make_planted_head_model(target_layer=1, target_head=2)
    clean = [f"item {i} X ->" for i in range(8)]
    corrupt = [f"item {i} Y ->" for i in range(8)]
    targets = ["A"] * 8
    foils = ["B"] * 8

    hooks_before = count_hooks(h)
    sha_before = full_weights_sha256(h)
    res = discover_and_verify_circuit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        k_heads=1,
        train_frac=0.5,
        discovery=discovery,
        n_controls=19,
        seed=0,
        compile_check=True,
    )
    assert isinstance(res, CircuitResult)
    assert count_hooks(h) == hooks_before
    assert full_weights_sha256(h) == sha_before
    assert res.patch_mode == "circuit" and res.discovery == discovery
    assert res.n_train == 4 and res.n_eval == 4
    assert len(res.circuit_heads) == 1
    assert (res.circuit_heads[0].layer, res.circuit_heads[0].head) == (1, 2)
    assert res.circuit_heads[0].ref == "L1 H2"
    assert res.layer_cardinality == {"L1": 1}

    # Exact planted-circuit sufficiency, necessity, and matched-null significance
    assert res.eval_sufficiency_recovery is not None and res.eval_sufficiency_recovery > 0.9
    assert res.eval_necessity_drop is not None and res.eval_necessity_drop > 0.9
    assert res.rank_sufficiency == 1
    assert res.p_sufficiency == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.rank_necessity == 1
    assert res.p_necessity == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.eval_sufficiency_ci_95[0] <= res.eval_sufficiency_ci_95[1]
    assert res.eval_necessity_ci_95[0] <= res.eval_necessity_ci_95[1]

    # Compiled o_proj zero-ablation check matches hooks bit-for-bit
    assert res.compile_check is not None
    assert res.compile_check.equal is True
    assert res.compile_check.restored is True
    assert res.compile_check.max_abs_diff < 1e-11
    json.dumps(res.to_dict(), allow_nan=False)

    # Zero eval leakage proof: mutating ONLY EVAL prompts leaves discovered circuit & TRAIN split bit-identical
    perm = np.random.default_rng(np.random.SeedSequence(0).spawn(4)[0]).permutation(8).tolist()
    eval_idx = set(perm[4:])
    clean_mut = [f"completely different eval text {i} ZZZ ->" if i in eval_idx else clean[i] for i in range(8)]
    corrupt_mut = [f"short {i} Q" if i in eval_idx else corrupt[i] for i in range(8)]
    targets_mut = ["C" if i in eval_idx else targets[i] for i in range(8)]
    foils_mut = ["D" if i in eval_idx else foils[i] for i in range(8)]

    res_mut = discover_and_verify_circuit(
        h,
        clean_mut,
        corrupt_mut,
        targets_mut,
        foils_mut,
        k_heads=1,
        train_frac=0.5,
        discovery=discovery,
        n_controls=5,
        seed=0,
    )
    assert res_mut.train_split_sha256 == res.train_split_sha256
    assert res_mut.eval_split_sha256 != res.eval_split_sha256
    assert res_mut.circuit_heads == res.circuit_heads
    assert res_mut.train_baseline_gap == res.train_baseline_gap


def test_discover_and_verify_circuit_multilayer_compile_check_on_preset():
    h = tiny_model("qwen3", n_layers=3, d_model=48, d_mlp=96, dtype="float64")
    ioi = get_patching_preset("ioi")
    hooks_before = count_hooks(h)
    res = discover_and_verify_circuit(
        h,
        ioi["clean_prompts"][:6],
        ioi["corrupt_prompts"][:6],
        ioi["targets"][:6],
        ioi["foils"][:6],
        k_heads=3,
        train_frac=0.5,
        discovery="atp",
        n_controls=5,
        seed=2,
        compile_check=True,
        preset="ioi",
    )
    assert count_hooks(h) == hooks_before
    assert sum(res.layer_cardinality.values()) == 3
    assert len(res.control_sufficiency_scores) == 5
    assert len(res.control_necessity_scores) == 5
    assert res.compile_check is not None
    assert res.compile_check.equal is True and res.compile_check.restored is True
    assert res.compile_check.max_abs_diff < 1e-11
    d = res.to_dict()
    assert d["kind"] == "patch"
    json.dumps(d, allow_nan=False)


def test_patch_cli_all_modes_prompts_json_prereg_report_compare_and_exports(capsys, tmp_path):
    import assay
    import assay.analysis
    import assay.core
    from assay import cli
    from assay.analysis.compare import compare_runs
    from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
    from assay.core.prereg import PreregSpec, infer_result_kind, verify_result_against_prereg

    # 1. Public lazy exports across assay, assay.core, assay.analysis
    core_names = ("HeadRef", "HeadIntervention", "record_heads", "intervene_heads")
    patch_names = (
        "PATCHING_PRESETS",
        "get_patching_preset",
        "ResolvedTokenPairs",
        "resolve_target_foil_ids",
        "HeadEqualityResult",
        "compile_head_edit",
        "head_equality_check",
        "DLAHeadEntry",
        "DLAResult",
        "direct_logit_attribution",
        "PatchingComponent",
        "PatchingResult",
        "activation_patching",
        "AtPVerificationEntry",
        "AtPResult",
        "attribution_patching",
        "CircuitHeadEntry",
        "CircuitCompileCheck",
        "CircuitResult",
        "discover_and_verify_circuit",
    )
    for name in core_names:
        assert name in assay.__all__ and name in assay.core.__all__
        assert getattr(assay, name) is getattr(assay.core, name)
    for name in patch_names:
        assert name in assay.__all__ and name in assay.analysis.__all__
        assert getattr(assay, name) is getattr(assay.analysis, name)

    # 2. Custom --prompts-json (both flat-lists and pairs formats)
    pj_flat = tmp_path / "prompts_flat.json"
    pj_flat.write_text(
        json.dumps(
            {
                "clean_prompts": ["2 + 2 =", "3 + 4 =", "5 + 1 =", "1 + 1 ="],
                "corrupt_prompts": ["2 + 3 =", "3 + 5 =", "5 + 2 =", "1 + 2 ="],
                "targets": [" 4", " 7", " 6", " 2"],
                "foils": [" 5", " 8", " 7", " 3"],
            }
        ),
        encoding="utf-8",
    )
    pj_pairs = tmp_path / "prompts_pairs.json"
    pj_pairs.write_text(
        json.dumps(
            {
                "pairs": [
                    {"clean": "2 + 2 =", "corrupt": "2 + 3 =", "target": " 4", "foil": " 5"},
                    {"clean": "3 + 4 =", "corrupt": "3 + 5 =", "target": " 7", "foil": " 8"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # 3. CLI execution across all 5 modes + report MD/HTML + prereg check
    mode_runs = [
        ("dla", ["patch", "--tiny", "--mode", "dla", "--prompts-json", str(pj_pairs)]),
        ("denoise", ["patch", "--tiny", "--mode", "denoise", "--granularity", "head", "--prompts-json", str(pj_pairs),
                     "--n-controls", "2", "--seed", "0"]),
        ("noise", ["patch", "--tiny", "--mode", "noise", "--granularity", "mlp", "--prompts-json", str(pj_pairs),
                   "--n-controls", "1", "--seed", "0"]),
        ("atp", ["patch", "--tiny", "--mode", "atp", "--prompts-json", str(pj_pairs), "--verify-top-k", "3",
                 "--n-controls", "2", "--seed", "0"]),
        ("circuit", ["patch", "--tiny", "--mode", "circuit", "--prompts-json", str(pj_flat), "--k-heads", "2",
                     "--n-controls", "2", "--seed", "0", "--compile-check"]),
    ]
    saved_payloads: dict[str, dict] = {}
    for tag, argv in mode_runs:
        out_p = tmp_path / f"{tag}.json"
        rc = cli.main([*argv, "--json", "--out", str(out_p)])
        captured = capsys.readouterr()
        assert rc == 0, (tag, captured.err)
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        saved_payloads[tag] = payload
        assert payload["kind"] == "patch"
        assert infer_result_kind(payload) == "patch"
        assert detect_report_kind(payload) == "patch"

        # Markdown and standalone HTML report rendering
        md = render_markdown_report(out_p)
        html_doc = render_html_report(out_p)
        assert md.startswith("# Assay Report: patch") and "| " in md, tag
        assert html_doc.startswith("<!DOCTYPE html>") and "<script" not in html_doc.lower(), tag

        # Prereg check passes for every mode (and dla works with n_controls=0, fails with n_controls=3)
        req_nc = 0 if tag == "dla" else (1 if tag == "noise" else 2)
        spec = PreregSpec(verb="patch", model=payload["model"], n_controls=req_nc, seed=0)
        v = verify_result_against_prereg(payload, spec)
        assert v.passed is True, (tag, v.deviations)

    # Demanding controls on deterministic dla fails prereg cleanly
    dla_fail = verify_result_against_prereg(
        saved_payloads["dla"],
        PreregSpec(verb="patch", model=saved_payloads["dla"]["model"], n_controls=3, seed=0),
    )
    assert dla_fail.passed is False

    # 4. compare_runs on identical, mutated matrix, verdict flip, and different patch_mode
    c_same = compare_runs(saved_payloads["circuit"], saved_payloads["circuit"])
    assert c_same.exact_match is True and c_same.numeric_match is True and c_same.n_metrics_compared > 5

    dla_mut = json.loads(json.dumps(saved_payloads["dla"]))
    dla_mut["head_attributions"][0][0] += 0.5
    c_dla = compare_runs(saved_payloads["dla"], dla_mut)
    assert c_dla.numeric_match is False and c_dla.exact_match is False

    circ_mut = json.loads(json.dumps(saved_payloads["circuit"]))
    circ_mut["compile_check"]["equal"] = False
    c_verdict = compare_runs(saved_payloads["circuit"], circ_mut)
    assert c_verdict.exact_match is False and c_verdict.n_verdict_changes >= 1

    c_mode = compare_runs(saved_payloads["dla"], saved_payloads["circuit"])
    assert c_mode.exact_match is False and any(s.field == "patch_mode" for s in c_mode.setting_diffs)

    # 5. CLI error handling -> clean exit code 2 without tracebacks
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"clean_prompts": "not-a-list"}', encoding="utf-8")
    for bad_argv in (
        ["patch", "--tiny", "--preset", "ioi", "--prompts-json", str(pj_flat)],
        ["patch", "--tiny", "--mode", "circuit", "--train-frac", "1.0"],
        ["patch", "--tiny", "--mode", "dla", "--compile-check"],
        ["patch", "--tiny", "--prompts-json", str(bad_json)],
        ["patch", "--tiny", "--prompts-json", str(tmp_path / "missing.json")],
    ):
        rc = cli.main(bad_argv)
        err = capsys.readouterr().err
        assert rc == 2 and "Traceback" not in err, (bad_argv, rc, err)





