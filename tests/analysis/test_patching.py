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
    MediatorAuditResult,
    MediatorPairEntry,
    PatchingResult,
    activation_patching,
    attribution_patching,
    compile_head_edit,
    direct_logit_attribution,
    discover_and_verify_circuit,
    get_patching_preset,
    head_equality_check,
    mediator_interaction_audit,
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


def _make_planted_head_model(
    target_layer: int = 1,
    target_head: int = 2,
    *,
    n_heads: int = 4,
    target_tok: str = "A",
    foil_tok: str = "B",
):
    """Construct a tiny qwen3 model where only ``(target_layer, target_head)`` carries the task-specific signal."""
    hd = 8
    d_model = n_heads * hd
    n_kv = min(4, n_heads)
    h = tiny_model(
        "qwen3",
        seed=7,
        n_layers=2,
        d_model=d_model,
        d_mlp=2 * d_model,
        dtype="float64",
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=hd,
    )
    tid = h.tokenizer.encode(target_tok, add_special_tokens=False)[0]
    fid = h.tokenizer.encode(foil_tok, add_special_tokens=False)[0]
    x_id = h.tokenizer.encode("X", add_special_tokens=False)[0]
    y_id = h.tokenizer.encode("Y", add_special_tokens=False)[0]

    with torch.no_grad():
        emb = h.adapter.embed().weight
        lm = h.adapter.lm_head()
        if lm.weight.data_ptr() == emb.data_ptr():
            lm.weight = torch.nn.Parameter(lm.weight.detach().clone())

        # Embed clean/corrupt cue tokens orthogonally along e_1 so target_head reads them cleanly
        emb[:, 1] = 0.0
        emb[x_id, 1] = 3.0
        emb[y_id, 1] = -3.0

        for L in range(h.n_layers):
            h.adapter.down_proj(L).weight.zero_()
            wo = h.w_o(L)
            wo.zero_()
            if L == target_layer:
                attn_l = h.adapter.attn(L)
                v_w = attn_l.v_proj.weight
                v_w.zero_()
                for kv in range(n_kv):
                    v_w[kv * hd, 1] = 1.0
                # Plant strong write exclusively in target_head along e_0
                wo[0, target_head * hd] = 6.0

        # Align target/foil unembedding contrast with target_head's write channel e_0
        lm.weight.mul_(0.02)
        lm.weight[tid].zero_()
        lm.weight[fid].zero_()
        lm.weight[tid, 0] = 6.0
        lm.weight[fid, 0] = -6.0
    return h


@pytest.mark.parametrize("discovery", ("atp", "exact"))
def test_discover_and_verify_circuit_planted_head_recovery_and_zero_eval_leakage(discovery: str):
    # 20 heads on layer 1 -> 19 outside heads so without-replacement null capacity == 19
    h = _make_planted_head_model(target_layer=1, target_head=2, n_heads=20)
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
    assert res.exploratory is False
    assert res.n_train == 4 and res.n_eval == 4
    assert len(res.circuit_heads) == 1
    assert (res.circuit_heads[0].layer, res.circuit_heads[0].head) == (1, 2)
    assert res.circuit_heads[0].ref == "L1 H2"
    assert res.layer_cardinality == {"L1": 1}
    assert res.n_unique_null_circuits == 19 and res.null_circuit_capacity == 19

    # Exact planted-circuit sufficiency, necessity, and dual circuit + token null significance
    assert res.eval_sufficiency_recovery is not None and res.eval_sufficiency_recovery > 0.9
    assert res.eval_necessity_drop is not None and res.eval_necessity_drop > 0.9
    assert res.rank_sufficiency == 1
    assert res.p_sufficiency_vs_random_circuits == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.p_sufficiency_vs_random_tokens == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.p_sufficiency == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.rank_necessity == 1
    assert res.p_necessity_vs_random_circuits == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.p_necessity_vs_random_tokens == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.p_necessity == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert res.eval_sufficiency_ci_95[0] <= res.eval_sufficiency_ci_95[1]
    assert res.eval_necessity_ci_95[0] <= res.eval_necessity_ci_95[1]

    # Compiled o_proj zero-ablation check matches hooks bit-for-bit
    assert res.compile_check is not None
    assert res.compile_check.equal is True
    assert res.compile_check.restored is True
    assert res.compile_check.max_abs_diff < 1e-11
    json.dumps(res.to_dict(), allow_nan=False)

    # Zero eval leakage proof: mutating ONLY EVAL prompts (same alignment policy) leaves discovered circuit & TRAIN split bit-identical
    perm = np.random.default_rng(np.random.SeedSequence(0).spawn(5)[0]).permutation(8).tolist()
    eval_idx = set(perm[4:])
    clean_mut = [f"completely new eval {i} X ->" if i in eval_idx else clean[i] for i in range(8)]
    corrupt_mut = [f"completely new eval {i} Y ->" if i in eval_idx else corrupt[i] for i in range(8)]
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
    assert len(res.control_sufficiency_scores) == res.n_unique_null_circuits == min(5, res.null_circuit_capacity)
    assert len(res.control_necessity_scores) == res.n_unique_null_circuits == min(5, res.null_circuit_capacity)
    assert len(res.token_null_sufficiency_deltas) == 5
    assert len(res.token_null_necessity_deltas) == 5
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
        "MediatorPairEntry",
        "MediatorAuditResult",
        "mediator_interaction_audit",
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
        ("denoise", ["patch", "--tiny", "--mode", "denoise", "--granularity", "head", "--prompts-json", str(pj_flat),
                     "--n-controls", "2", "--seed", "0"]),
        ("noise", ["patch", "--tiny", "--mode", "noise", "--granularity", "mlp", "--prompts-json", str(pj_flat),
                   "--n-controls", "1", "--seed", "0"]),
        ("atp", ["patch", "--tiny", "--mode", "atp", "--prompts-json", str(pj_pairs), "--verify-top-k", "3",
                 "--n-controls", "2", "--seed", "0"]),
        ("circuit", ["patch", "--tiny", "--mode", "circuit", "--prompts-json", str(pj_flat), "--k-heads", "2",
                     "--n-controls", "2", "--seed", "0", "--compile-check"]),
        ("mediators", ["patch", "--tiny", "--mode", "mediators", "--prompts-json", str(pj_flat), "--k-heads", "2",
                       "--direction", "noise", "--n-controls", "2", "--seed", "0"]),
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

        # Prereg check passes against realized control count (and dla works with n_controls=0, fails with n_controls=3;
        # mediators on 4-head tiny layer where both k_heads=2 land in one layer has C(2,2)=1 realized unique circuit)
        req_nc = 0 if tag == "dla" else (1 if tag in ("noise", "mediators") else 2)
        spec = PreregSpec(verb="patch", model=payload["model"], n_controls=req_nc, seed=0)
        v = verify_result_against_prereg(payload, spec)
        assert v.passed is True, (tag, v.deviations)
        if tag == "mediators" and payload["n_unique_null_circuits"] == 1:
            v_over = verify_result_against_prereg(
                payload, PreregSpec(verb="patch", model=payload["model"], n_controls=2, seed=0)
            )
            assert v_over.passed is False and v_over.checks["n_controls"] is False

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


def _make_planted_redundant_or_model(target_tok: str = "A", foil_tok: str = "B"):
    """Construct a tiny qwen3 model with two redundant backup heads (L0 H0, L0 H1) feeding a saturating RMSNorm gate.

    On clean prompts (containing 'X'), both L0 H0 and L0 H1 write strongly along e_0 into the residual stream;
    on corrupt prompts (containing 'Y'), neither writes along e_0. Final RMSNorm saturates e_0 / sqrt(e_0^2 + eps^2)
    so knocking out either head alone barely changes the logit diff, while knocking out both collapses it.
    """
    h = tiny_model(
        "qwen3",
        seed=11,
        n_layers=2,
        d_model=64,
        d_mlp=128,
        dtype="float64",
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=8,
    )
    tid = h.tokenizer.encode(target_tok, add_special_tokens=False)[0]
    fid = h.tokenizer.encode(foil_tok, add_special_tokens=False)[0]
    x_id = h.tokenizer.encode("X", add_special_tokens=False)[0]

    with torch.no_grad():
        for p in h.model.parameters():
            p.zero_()
        # Small orthogonal background on all embeddings along e_2; strong clean cue on 'X' along e_1
        emb = h.adapter.embed().weight
        emb[:, 2] = 0.2
        emb[x_id, 1] = 4.0

        # Layer 0 input norm & final norm weights = 1 (standard 1-centered Qwen3 RMSNorm)
        attn0 = h.adapter.attn(0)
        h.adapter.layer(0).input_layernorm.weight.fill_(1.0)
        h.adapter.final_norm().weight.fill_(1.0)

        # Uniform attention (q_proj = k_proj = 0); v_proj maps e_1 -> first dim of every KV head
        hd = h.adapter.head_dim(0)
        v_w = attn0.v_proj.weight  # [n_kv_heads * hd, d_model]
        n_kv = v_w.shape[0] // hd
        for kv in range(n_kv):
            v_w[kv * hd, 1] = 1.0

        # Heads 0 and 1 write strongly and identically along e_0; heads 2 and 3 stay zero
        wo = h.w_o(0)  # [d_model, n_heads * hd]
        wo[0, 0 * hd] = 12.0
        wo[0, 1 * hd] = 12.0

        # Unembedding reads e_0 for logit[target] - logit[foil] (untie first if tied)
        lm = h.adapter.lm_head()
        if lm.weight.data_ptr() == emb.data_ptr():
            lm.weight = torch.nn.Parameter(lm.weight.detach().clone())
        lm.weight.zero_()
        lm.weight[tid, 0] = 1.0
        lm.weight[fid, 0] = -1.0
    return h


def _make_planted_conjunctive_and_model(target_tok: str = "A", foil_tok: str = "B"):
    """Construct a tiny qwen3 model where L0 H0 (gate) and L0 H1 (up) multiply in L1 SwiGLU neuron 0 (AND gate)."""
    h = tiny_model("qwen3", seed=13, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    tid = h.tokenizer.encode(target_tok, add_special_tokens=False)[0]
    fid = h.tokenizer.encode(foil_tok, add_special_tokens=False)[0]
    x_id = h.tokenizer.encode("X", add_special_tokens=False)[0]

    with torch.no_grad():
        for p in h.model.parameters():
            p.zero_()
        emb = h.adapter.embed().weight
        # Large constant anchor on e_3 so final RMSNorm stays in the linear regime for small e_2 writes
        emb[:, 3] = 5.0
        emb[x_id, 1] = 4.0

        h.adapter.layer(0).input_layernorm.weight.fill_(1.0)
        h.adapter.layer(1).post_attention_layernorm.weight.fill_(1.0)
        h.adapter.final_norm().weight.fill_(1.0)

        attn0 = h.adapter.attn(0)
        hd = h.adapter.head_dim(0)
        v_w = attn0.v_proj.weight
        n_kv = v_w.shape[0] // hd
        for kv in range(n_kv):
            v_w[kv * hd, 1] = 1.0

        # L0 H0 writes e_0, L0 H1 writes e_4 (orthogonal channels into L1 SwiGLU gate & up)
        wo = h.w_o(0)
        wo[0, 0 * hd] = 4.0
        wo[4, 1 * hd] = 4.0

        # L1 MLP neuron 0 computes silu(gate * e_0) * (up * e_4) -> writes e_2 (exact conjunctive AND!)
        mlp1 = h.adapter.mlp(1)
        mlp1.gate_proj.weight[0, 0] = 2.0
        mlp1.up_proj.weight[0, 4] = 2.0
        mlp1.down_proj.weight[2, 0] = 0.5

        lm = h.adapter.lm_head()
        if lm.weight.data_ptr() == emb.data_ptr():
            lm.weight = torch.nn.Parameter(lm.weight.detach().clone())
        lm.weight.zero_()
        lm.weight[tid, 2] = 1.0
        lm.weight[fid, 2] = -1.0
    return h


@pytest.mark.parametrize("mode", ("noise", "denoise"))
def test_mediator_interaction_audit_detects_planted_redundant_or_backup_heads(mode: str):
    h = _make_planted_redundant_or_model()
    clean = [f"item {i} X end" for i in range(6)]
    corrupt = [f"item {i} Y end" for i in range(6)]
    targets = ["A"] * 6
    foils = ["B"] * 6

    hooks_before = count_hooks(h)
    res = mediator_interaction_audit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        heads=[(0, 0), (0, 1)],
        mode=mode,
        n_controls=5,
        seed=0,
    )
    assert isinstance(res, MediatorAuditResult)
    assert count_hooks(h) == hooks_before
    assert res.patch_mode == "mediators" and res.direction == mode
    assert res.heads_prespecified is True and res.n_train == 0 and res.n_eval == 6
    assert res.interaction_regime == "redundant_OR"
    assert res.baseline_gap > 1.0
    assert len(res.pair_matrix) == 2
    for pair in res.pair_matrix:
        assert isinstance(pair, MediatorPairEntry)
        assert pair.backup_amplification > 1.0
        assert pair.backup_detected is True
        assert pair.joint_ci_95[0] <= pair.joint_ci_95[1]
    assert res.n_backup_pairs == 2
    assert set(res.backup_heads) == {"L0 H0", "L0 H1"}
    if mode == "noise":
        # Ablating either head alone has tiny effect while ablating both collapses logit diff
        assert abs(res.marginal_effects["L0 H0"]) < 0.05 * res.joint_effect
        assert abs(res.marginal_effects["L0 H1"]) < 0.05 * res.joint_effect
        assert res.interaction_surplus > 0.8 * res.joint_effect
    else:
        # Denoising either head alone nearly saturates, so joint is strongly subadditive
        assert res.interaction_surplus < -0.5 * res.joint_effect
        assert res.additivity_ratio is not None and 0.45 < res.additivity_ratio < 0.6
    # Ranked first against matched random controls (heads L0 H2, L0 H3 have zero surplus)
    assert res.rank_interaction == 1
    assert res.p_interaction == pytest.approx(1.0 / 6.0, abs=1e-12)
    d = res.to_dict()
    assert d["kind"] == "patch"
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("mode", ("denoise", "noise"))
def test_mediator_interaction_audit_detects_planted_conjunctive_and(mode: str):
    h = _make_planted_conjunctive_and_model()
    clean = [f"item {i} X end" for i in range(6)]
    corrupt = [f"item {i} Y end" for i in range(6)]
    hooks_before = count_hooks(h)

    res = mediator_interaction_audit(
        h,
        clean,
        corrupt,
        ["A"] * 6,
        ["B"] * 6,
        heads=["L0 H0", "L0 H1"],
        mode=mode,
        n_controls=3,
        seed=0,
    )
    assert count_hooks(h) == hooks_before
    assert res.interaction_regime == "conjunctive_AND"
    assert res.n_backup_pairs == 0
    assert all(p.backup_amplification < -0.1 for p in res.pair_matrix)
    assert all(p.backup_detected is False for p in res.pair_matrix)
    if mode == "denoise":
        assert res.interaction_surplus > 0.5 * res.joint_effect
    else:
        assert res.interaction_surplus < -0.3 * res.joint_effect
    json.dumps(res.to_dict(), allow_nan=False)


def test_mediator_interaction_audit_train_eval_split_and_zero_eval_leakage():
    h = tiny_model("qwen3", n_layers=3, d_model=48, d_mlp=96, dtype="float64")
    ioi = get_patching_preset("ioi")
    clean = ioi["clean_prompts"][:8]
    corrupt = ioi["corrupt_prompts"][:8]
    targets = ioi["targets"][:8]
    foils = ioi["foils"][:8]

    hooks_before = count_hooks(h)
    res = mediator_interaction_audit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        heads=None,
        k_heads=3,
        mode="denoise",
        n_controls=5,
        seed=4,
        preset="ioi",
    )
    assert count_hooks(h) == hooks_before
    assert res.heads_prespecified is False
    assert res.n_train == 4 and res.n_eval == 4
    assert res.train_split_sha256 is not None and res.train_split_sha256 != res.eval_split_sha256
    assert len(res.candidate_heads) == 3
    assert len(res.pair_matrix) == 6  # 3 * 2 ordered pairs
    assert len(res.control_surpluses) == res.n_unique_null_circuits == min(5, res.null_circuit_capacity)
    assert res.p_interaction is not None and 0.0 < res.p_interaction <= 1.0
    assert res.joint_effect_ci_95[0] <= res.joint_effect_ci_95[1]
    assert res.surplus_ci_95[0] <= res.surplus_ci_95[1]
    assert 0.0 <= res.joint_sign_consistency <= 1.0
    json.dumps(res.to_dict(), allow_nan=False)

    # Zero eval leakage: mutating ONLY eval prompt contents (same alignment policy) leaves TRAIN split & candidate_heads bit-identical
    perm = np.random.default_rng(np.random.SeedSequence(4).spawn(5)[0]).permutation(8).tolist()
    eval_idx = set(perm[4:])
    clean_mut = [f"mutated eval clean text {i}" if i in eval_idx else clean[i] for i in range(8)]
    corrupt_mut = [f"mutated eval dirty text {i}" if i in eval_idx else corrupt[i] for i in range(8)]
    res_mut = mediator_interaction_audit(
        h,
        clean_mut,
        corrupt_mut,
        targets,
        foils,
        heads=None,
        k_heads=3,
        mode="denoise",
        n_controls=3,
        seed=4,
    )
    assert res_mut.train_split_sha256 == res.train_split_sha256
    assert res_mut.eval_split_sha256 != res.eval_split_sha256
    assert res_mut.candidate_heads == res.candidate_heads


def test_activation_patching_60seed_random_weight_null_calibration():
    """Under random weights with independent prompts, split_train_eval must NOT force rank 1 and stays calibrated."""
    preset = get_patching_preset("ioi")
    clean = preset["clean_prompts"][:8]
    corrupt = preset["corrupt_prompts"][:8]
    targets = preset["targets"][:8]
    foils = preset["foils"][:8]

    ranks: list[int] = []
    p_raws: list[float] = []
    for seed in range(60):
        # 5 layers x 4 heads = 20 heads -> 1 selected + 19 unselected controls
        h = tiny_model("qwen3", seed=seed, n_layers=5, d_model=16, d_mlp=32, dtype="float32")
        res = activation_patching(
            h,
            clean,
            corrupt,
            targets,
            foils,
            mode="denoise",
            granularity="head",
            top_k=1,
            n_controls=19,
            seed=seed,
        )
        assert res.inference_mode == "split_train_eval"
        assert len(res.train_indices) == 4 and len(res.eval_indices) == 4
        assert set(res.train_indices).isdisjoint(set(res.eval_indices))
        assert res.train_effect is not None and res.eval_effect is not None
        assert res.max_stat_rank is not None and res.max_stat_p is not None
        assert res.n_controls == 19
        ranks.append(res.max_stat_rank)
        p_raws.append(res.max_stat_p)

    # Must NOT collapse to rank 1 on every seed (old circular code gave 60/60 = 100% FPR)
    assert len(set(ranks)) >= 5, f"ranks collapsed: {ranks[:15]}"
    fpr_05 = sum(1 for p in p_raws if p <= 0.05 + 1e-12) / len(p_raws)
    assert fpr_05 <= 0.15, f"activation_patching null FPR={fpr_05:.3f} > 0.15 (ranks={ranks[:20]})"


def test_activation_patching_exploratory_no_split_omits_p_values():
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    ioi = get_patching_preset("ioi")

    # 1. Explicit split_inference=False
    r_nosplit = activation_patching(
        h,
        ioi["clean_prompts"][:6],
        ioi["corrupt_prompts"][:6],
        ioi["targets"][:6],
        ioi["foils"][:6],
        n_controls=5,
        seed=0,
        split_inference=False,
    )
    assert r_nosplit.inference_mode == "exploratory_no_split"
    assert r_nosplit.max_stat_p is None and r_nosplit.max_stat_p_holm is None
    assert r_nosplit.max_stat_rank is None and r_nosplit.significant is False
    assert r_nosplit.train_indices == [] and r_nosplit.eval_indices == []
    assert all(c.p_raw is None and c.p_holm is None and c.significant is False for c in r_nosplit.top_components)
    assert any("split_inference=False" in w for w in r_nosplit.warnings)
    json.dumps(r_nosplit.to_dict(), allow_nan=False)

    # 2. Too few prompts (< 4)
    r_small = activation_patching(
        h,
        ioi["clean_prompts"][:2],
        ioi["corrupt_prompts"][:2],
        ioi["targets"][:2],
        ioi["foils"][:2],
        n_controls=5,
        seed=0,
    )
    assert r_small.inference_mode == "exploratory_no_split"
    assert r_small.max_stat_p is None and r_small.max_stat_p_holm is None and r_small.significant is False
    assert any("< 4" in w for w in r_small.warnings)
    json.dumps(r_small.to_dict(), allow_nan=False)

    # 3. n_controls == 0
    r_zero_ctl = activation_patching(
        h,
        ioi["clean_prompts"][:4],
        ioi["corrupt_prompts"][:4],
        ioi["targets"][:4],
        ioi["foils"][:4],
        n_controls=0,
        seed=0,
    )
    assert r_zero_ctl.inference_mode == "exploratory_no_split"
    assert r_zero_ctl.max_stat_p is None and r_zero_ctl.max_stat_p_holm is None and r_zero_ctl.significant is False
    assert any("n_controls=0" in w for w in r_zero_ctl.warnings)
    json.dumps(r_zero_ctl.to_dict(), allow_nan=False)


def test_frozen_patch_position_policy_across_train_eval():
    """positions='auto' must resolve ONCE across the full pair list so train_effective_positions == eval_effective_positions."""
    h = tiny_model("qwen3", seed=1, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    perm = np.random.default_rng(np.random.SeedSequence(0).spawn(5)[0]).permutation(6).tolist()
    train_set = set(perm[:3])

    # Case 1: ONLY TRAIN pairs have unequal length -> both TRAIN and EVAL use 'last'
    clean_tr_uneq = [f"short {i} X" if i in train_set else f"same len {i} X" for i in range(6)]
    corrupt_tr_uneq = [f"much longer corrupt {i} Y" if i in train_set else f"same len {i} Y" for i in range(6)]
    targets = ["A"] * 6
    foils = ["B"] * 6

    cir = discover_and_verify_circuit(
        h, clean_tr_uneq, corrupt_tr_uneq, targets, foils, k_heads=2, train_frac=0.5, n_controls=3, seed=0, positions="auto"
    )
    assert cir.train_effective_positions == "last"
    assert cir.eval_effective_positions == "last"

    # Case 2: ALL TRAIN pairs have equal length, ONLY EVAL has unequal length -> BOTH TRAIN and EVAL still use 'last'!
    clean_ev_uneq = [f"same len {i} X" if i in train_set else f"short {i} X" for i in range(6)]
    corrupt_ev_uneq = [f"same len {i} Y" if i in train_set else f"much longer eval corrupt {i} Y" for i in range(6)]
    cir_ev = discover_and_verify_circuit(
        h, clean_ev_uneq, corrupt_ev_uneq, targets, foils, k_heads=2, train_frac=0.5, n_controls=3, seed=0, positions="auto"
    )
    assert cir_ev.train_effective_positions == cir_ev.eval_effective_positions == "last"

    med_ev = mediator_interaction_audit(
        h, clean_ev_uneq, corrupt_ev_uneq, targets, foils, heads=None, k_heads=2, train_frac=0.5, n_controls=3, seed=0, positions="auto"
    )
    assert med_ev.effective_positions == "last"

    ap = activation_patching(
        h, clean_ev_uneq, corrupt_ev_uneq, targets, foils, top_k=2, n_controls=3, seed=0, positions="auto"
    )
    assert ap.inference_mode == "split_train_eval"
    assert ap.effective_positions == "last"


def test_circuit_collapsed_null_pool_warning_and_unique_count():
    """When combinatorial null capacity < n_controls, sample strictly without replacement (never fake p=1/40 on 3 circuits)."""
    h = _make_planted_head_model(target_layer=1, target_head=2, n_heads=4)
    # 2 layers x 4 heads; k_heads=1 on L1 leaves only 3 outside heads -> capacity C(3, 1) = 3 < n_controls=39!
    clean = [f"item {i} X ->" for i in range(8)]
    corrupt = [f"item {i} Y ->" for i in range(8)]
    res = discover_and_verify_circuit(
        h,
        clean,
        corrupt,
        ["A"] * 8,
        ["B"] * 8,
        k_heads=1,
        train_frac=0.5,
        discovery="atp",
        n_controls=39,
        seed=0,
    )
    assert res.null_circuit_capacity == 3
    assert res.n_unique_null_circuits == 3
    assert len(res.control_sufficiency_scores) == 3
    assert len(res.control_necessity_scores) == 3
    assert res.p_sufficiency_vs_random_circuits is not None and res.p_sufficiency_vs_random_circuits >= 0.25
    assert res.p_necessity_vs_random_circuits is not None and res.p_necessity_vs_random_circuits >= 0.25
    assert res.p_sufficiency is not None and res.p_sufficiency >= 0.25
    assert res.p_necessity is not None and res.p_necessity >= 0.25
    assert any("collapsed" in w and "without replacement" in w for w in res.warnings)
    d = res.to_dict()
    assert d["n_unique_null_circuits"] == 3
    assert d["null_circuit_capacity"] == 3
    json.dumps(d, allow_nan=False)


def test_duplicate_prompt_pairs_rejected_unless_allow_overlap():
    """Repeated identical observations [pair0]*8 must raise ValueError unless allow_overlap=True (which forces exploratory=True and None p-values)."""
    h = tiny_model("qwen3", seed=2, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    s = get_patching_preset("syntax")
    dup_clean = [s["clean_prompts"][0]] * 8
    dup_corrupt = [s["corrupt_prompts"][0]] * 8
    dup_targets = [s["targets"][0]] * 8
    dup_foils = [s["foils"][0]] * 8

    with pytest.raises(ValueError, match="unique"):
        activation_patching(h, dup_clean, dup_corrupt, dup_targets, dup_foils, top_k=1, n_controls=5, seed=0)
    with pytest.raises(ValueError, match="unique"):
        discover_and_verify_circuit(h, dup_clean, dup_corrupt, dup_targets, dup_foils, k_heads=2, n_controls=5, seed=0)
    with pytest.raises(ValueError, match="unique"):
        mediator_interaction_audit(h, dup_clean, dup_corrupt, dup_targets, dup_foils, heads=None, k_heads=2, n_controls=5, seed=0)
    with pytest.raises(ValueError, match="unique"):
        mediator_interaction_audit(h, dup_clean, dup_corrupt, dup_targets, dup_foils, heads=[(0, 0), (0, 1)], n_controls=5, seed=0)

    ap_ov = activation_patching(
        h, dup_clean, dup_corrupt, dup_targets, dup_foils, top_k=1, n_controls=5, seed=0, allow_overlap=True
    )
    assert ap_ov.exploratory is True
    assert ap_ov.max_stat_p is None and ap_ov.max_stat_p_holm is None and ap_ov.significant is False
    assert all(
        c.p_raw is None and c.p_holm is None and c.p_localization_raw is None and c.p_task_raw is None
        for c in ap_ov.top_components
    )
    assert any("allow_overlap=True" in w for w in ap_ov.warnings)

    cir_ov = discover_and_verify_circuit(
        h, dup_clean, dup_corrupt, dup_targets, dup_foils, k_heads=2, n_controls=5, seed=0, allow_overlap=True
    )
    assert cir_ov.exploratory is True
    assert cir_ov.p_sufficiency is None and cir_ov.p_necessity is None
    assert cir_ov.p_sufficiency_vs_random_circuits is None and cir_ov.p_sufficiency_vs_random_tokens is None
    assert cir_ov.p_necessity_vs_random_circuits is None and cir_ov.p_necessity_vs_random_tokens is None
    assert any("allow_overlap=True" in w for w in cir_ov.warnings)

    med_ov = mediator_interaction_audit(
        h, dup_clean, dup_corrupt, dup_targets, dup_foils, heads=None, k_heads=2, n_controls=5, seed=0, allow_overlap=True
    )
    assert med_ov.exploratory is True
    assert med_ov.p_interaction is None and med_ov.rank_interaction is None
    assert any("allow_overlap=True" in w for w in med_ov.warnings)


@pytest.mark.parametrize("preset_name", ("ioi", "syntax"))
def test_activation_patching_60seed_ioi_and_syntax_random_weight_calibration(preset_name: str):
    """60-seed random-weight Monte Carlo (seeds 60..119) on full IOI & Syntax presets stays <= 0.10 FPR."""
    preset = get_patching_preset(preset_name)
    p_vals: list[float] = []
    for seed in range(60, 120):
        h = tiny_model("qwen3", seed=seed, n_layers=5, d_model=16, d_mlp=32, dtype="float32")
        res = activation_patching(
            h,
            preset["clean_prompts"],
            preset["corrupt_prompts"],
            preset["targets"],
            preset["foils"],
            mode="denoise",
            granularity="head",
            top_k=1,
            n_controls=19,
            seed=seed,
            preset=preset_name,
        )
        assert res.inference_mode == "split_train_eval" and res.exploratory is False
        best = res.top_components[0]
        assert best.p_localization_raw is not None and best.p_task_raw is not None
        assert best.p_raw == pytest.approx(max(best.p_localization_raw, best.p_task_raw), abs=1e-15)
        assert res.max_stat_p == best.p_raw
        p_vals.append(float(res.max_stat_p))

    fpr = sum(1 for p in p_vals if p <= 0.05 + 1e-12) / len(p_vals)
    assert fpr <= 0.10, f"activation_patching ({preset_name}, seeds 60..119) empirical FPR={fpr:.3f} > 0.10"


def test_discover_and_verify_circuit_40seed_syntax_random_weight_calibration():
    """40-seed random-weight Monte Carlo (seeds 60..99, 2L x 16H Qwen3) on Syntax stays <= 0.10 joint pass rate."""
    syntax = get_patching_preset("syntax")
    joint_passes = 0
    for seed in range(60, 100):
        h = tiny_model(
            "qwen3",
            seed=seed,
            n_layers=2,
            d_model=64,
            d_mlp=128,
            dtype="float32",
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=4,
        )
        res = discover_and_verify_circuit(
            h,
            syntax["clean_prompts"],
            syntax["corrupt_prompts"],
            syntax["targets"],
            syntax["foils"],
            k_heads=4,
            train_frac=0.5,
            discovery="atp",
            n_controls=19,
            seed=seed,
            preset="syntax",
        )
        assert res.exploratory is False
        assert res.n_unique_null_circuits == 19
        assert res.p_sufficiency_vs_random_circuits is not None and res.p_sufficiency_vs_random_tokens is not None
        assert res.p_necessity_vs_random_circuits is not None and res.p_necessity_vs_random_tokens is not None
        assert res.p_sufficiency == pytest.approx(
            max(res.p_sufficiency_vs_random_circuits, res.p_sufficiency_vs_random_tokens), abs=1e-15
        )
        assert res.p_necessity == pytest.approx(
            max(res.p_necessity_vs_random_circuits, res.p_necessity_vs_random_tokens), abs=1e-15
        )
        if res.p_sufficiency <= 0.05 + 1e-12 and res.p_necessity <= 0.05 + 1e-12:
            joint_passes += 1

    joint_rate = joint_passes / 40.0
    assert joint_rate <= 0.10, f"discover_and_verify_circuit (syntax, seeds 60..99) joint FPR={joint_rate:.3f} > 0.10"


@pytest.mark.parametrize(
    ("family", "extra"),
    (
        ("gemma2", {"final_logit_softcapping": None}),
        ("gemma3", {}),
        ("olmo", {}),
    ),
)
def test_dla_post_norm_exact_linearization_float64(family: str, extra: dict):
    """Post-norm families (gemma2, gemma3, olmo2) reconstruct residual < 1e-12 and logit diff < 1e-5 in float64."""
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype="float64", **extra)
    preset = get_patching_preset("ioi")
    res = direct_logit_attribution(
        h,
        preset["clean_prompts"][:3],
        preset["targets"][:3],
        preset["foils"][:3],
    )
    assert res.has_post_attn_norm is True and res.has_post_mlp_norm is True
    assert res.residual_reconstruction_max_abs_err < 1e-12, (family, res.residual_reconstruction_max_abs_err)
    assert res.reconstruction_max_abs_err < 1e-5, (family, res.reconstruction_max_abs_err)
    assert any("frozen-norm linearization" in w for w in res.warnings)
    json.dumps(res.to_dict(), allow_nan=False)

    # Also verify Gemma2 with default softcap=30.0 still keeps exact < 1e-12 residual reconstruction
    if family == "gemma2":
        h_cap = tiny_model("gemma2", n_layers=2, d_model=64, d_mlp=128, dtype="float64")
        r_cap = direct_logit_attribution(h_cap, preset["clean_prompts"][:3], preset["targets"][:3], preset["foils"][:3])
        assert r_cap.residual_reconstruction_max_abs_err < 1e-12
        assert any("final_logit_softcapping" in w for w in r_cap.warnings)


def test_dla_olmo_v1_final_norm_eps_and_indexed_lm_head(monkeypatch):
    """OLMo v1 resolves exact eps=1e-5 (not 1e-6) and DLA indexes only unique target/foil lm_head rows."""
    import transformers as tf

    from assay.analysis.patching import _resolve_norm_eps
    from assay.core.model import wrap_model
    from assay.core.testing import ByteTokenizer

    cfg = tf.OlmoConfig(
        vocab_size=ByteTokenizer.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = tf.OlmoForCausalLM(cfg).double().eval()
    h = wrap_model(model, ByteTokenizer(), name="tiny-olmo-v1", family="olmo")

    fn = h.adapter.final_norm()
    assert not hasattr(fn, "eps") and not hasattr(fn, "variance_epsilon")
    assert _resolve_norm_eps(fn, h.adapter.text_config) == pytest.approx(1e-5, abs=0.0)

    preset = get_patching_preset("factual")
    res = direct_logit_attribution(h, preset["clean_prompts"][:3], preset["targets"][:3], preset["foils"][:3])
    assert res.has_post_attn_norm is False and res.has_post_mlp_norm is False
    assert res.residual_reconstruction_max_abs_err < 1e-12
    assert res.reconstruction_max_abs_err < 1e-5

    # Verify DLA only indexes unique target/foil rows of lm_head.weight instead of converting full [vocab, d_model]
    h_q = tiny_model("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    selected_lens: list[int] = []
    orig_index_select = torch.Tensor.index_select
    lm_w = h_q.adapter.lm_head().weight

    def spy_index_select(self, dim, index):
        if self.data_ptr() == lm_w.data_ptr() and dim == 0:
            selected_lens.append(int(index.numel()))
        return orig_index_select(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", spy_index_select)
    r_q = direct_logit_attribution(h_q, ["2 + 2 =", "3 + 3 ="], [" 4", " 4"], [" 5", " 5"])
    assert selected_lens == [2], f"expected indexing exactly 2 unique lm_head rows, got {selected_lens}"
    assert r_q.residual_reconstruction_max_abs_err < 1e-5


@pytest.mark.parametrize("discovery_mode", ("atp", "exact"))
def test_random_token_null_replay_oracle_circuit_discovery_seed_7210(monkeypatch, discovery_mode: str):
    """Tuple-by-tuple replay oracle at seed=7210: every random-token draw U^(b) matches public n_controls=0 replay."""
    from assay.analysis import patching as P

    h = tiny_model("qwen3", seed=7210, n_layers=3, d_model=32, d_mlp=64, dtype="float32")
    ioi = get_patching_preset("ioi")
    clean = ioi["clean_prompts"]
    corrupt = ioi["corrupt_prompts"]
    targets = ioi["targets"]
    foils = ioi["foils"]

    captured: dict[str, object] = {}
    orig_sampler = P._sample_random_vocab_tuples

    def spy_sampler(vocab_size, target_ids, foil_ids, n_draws, rng):
        out = orig_sampler(vocab_size, target_ids, foil_ids, n_draws, rng)
        if n_draws > 0:
            captured["t_map"] = list(out[1])
            captured["f_map"] = list(out[2])
            captured["draws"] = [list(u) for u in out[3]]
        return out

    monkeypatch.setattr(P, "_sample_random_vocab_tuples", spy_sampler)

    res = discover_and_verify_circuit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        k_heads=3,
        train_frac=0.5,
        discovery=discovery_mode,
        n_controls=19,
        seed=7210,
        preset="ioi",
    )
    draws = captured["draws"]
    t_map = captured["t_map"]
    f_map = captured["f_map"]
    assert isinstance(draws, list) and len(draws) == 19
    assert len(res.token_null_sufficiency_deltas) == 19
    assert len(res.token_null_necessity_deltas) == 19

    max_suff_diff = 0.0
    max_nec_diff = 0.0
    n_pos_gap = 0
    n_neg_gap = 0
    mismatches = 0
    for b, ut in enumerate(draws):
        t_ids_b = [int(ut[m]) for m in t_map]  # type: ignore[index]
        f_ids_b = [int(ut[m]) for m in f_map]  # type: ignore[index]
        rep_b = discover_and_verify_circuit(
            h,
            clean,
            corrupt,
            t_ids_b,
            f_ids_b,
            k_heads=3,
            train_frac=0.5,
            discovery=discovery_mode,
            n_controls=0,
            seed=7210,
        )
        assert rep_b.train_effective_positions == res.train_effective_positions
        assert rep_b.eval_effective_positions == res.eval_effective_positions
        if rep_b.train_baseline_gap > 1e-9:
            n_pos_gap += 1
        elif rep_b.train_baseline_gap < -1e-9:
            n_neg_gap += 1
        suff_diff = abs(res.token_null_sufficiency_deltas[b] - rep_b.eval_sufficiency_delta)
        nec_diff = abs(res.token_null_necessity_deltas[b] - rep_b.eval_necessity_delta)
        max_suff_diff = max(max_suff_diff, suff_diff)
        max_nec_diff = max(max_nec_diff, nec_diff)
        if suff_diff >= 1e-12 or nec_diff >= 1e-12:
            mismatches += 1

    assert n_pos_gap >= 1 and n_neg_gap >= 1, (n_pos_gap, n_neg_gap)
    assert mismatches == 0
    assert max_suff_diff < 1e-12, (discovery_mode, max_suff_diff)
    assert max_nec_diff < 1e-12, (discovery_mode, max_nec_diff)


@pytest.mark.parametrize("patch_mode", ("denoise", "noise"))
def test_random_token_null_replay_oracle_activation_patching_seed_7210(monkeypatch, patch_mode: str):
    """Tuple-by-tuple replay oracle at seed=7210 for activation_patching across all 19 random-token draws."""
    from assay.analysis import patching as P
    from assay.core.stats import empirical_p_upper

    h = tiny_model("qwen3", seed=7210, n_layers=3, d_model=32, d_mlp=64, dtype="float32")
    ioi = get_patching_preset("ioi")
    clean = ioi["clean_prompts"]
    corrupt = ioi["corrupt_prompts"]
    targets = ioi["targets"]
    foils = ioi["foils"]

    captured: dict[str, object] = {}
    orig_sampler = P._sample_random_vocab_tuples

    def spy_sampler(vocab_size, target_ids, foil_ids, n_draws, rng):
        out = orig_sampler(vocab_size, target_ids, foil_ids, n_draws, rng)
        if n_draws > 0:
            captured["t_map"] = list(out[1])
            captured["f_map"] = list(out[2])
            captured["draws"] = [list(u) for u in out[3]]
        return out

    monkeypatch.setattr(P, "_sample_random_vocab_tuples", spy_sampler)

    res = activation_patching(
        h,
        clean,
        corrupt,
        targets,
        foils,
        mode=patch_mode,
        granularity="head",
        top_k=2,
        n_controls=19,
        seed=7210,
        preset="ioi",
    )
    draws = captured["draws"]
    t_map = captured["t_map"]
    f_map = captured["f_map"]
    assert isinstance(draws, list) and len(draws) == 19
    assert len(res.token_null_deltas) == 19

    tr_idx = res.train_indices
    ev_idx = res.eval_indices
    tr_clean = [res.prompts[i] for i in tr_idx]
    tr_corrupt = [res.corrupt_prompts[i] for i in tr_idx]
    ev_clean = [res.prompts[i] for i in ev_idx]
    ev_corrupt = [res.corrupt_prompts[i] for i in ev_idx]

    replayed_deltas: list[float] = []
    max_diff = 0.0
    n_pos_gap = 0
    n_neg_gap = 0
    mismatches = 0
    for b, ut in enumerate(draws):
        t_ids_b = [int(ut[m]) for m in t_map]  # type: ignore[index]
        f_ids_b = [int(ut[m]) for m in f_map]  # type: ignore[index]
        ap_tr = activation_patching(
            h,
            tr_clean,
            tr_corrupt,
            [t_ids_b[i] for i in tr_idx],
            [f_ids_b[i] for i in tr_idx],
            mode=patch_mode,
            granularity="head",
            top_k=1,
            n_controls=0,
            split_inference=False,
            positions=res.effective_positions,
        )
        if ap_tr.baseline_gap > 1e-9:
            n_pos_gap += 1
        elif ap_tr.baseline_gap < -1e-9:
            n_neg_gap += 1
        winner_ref = ap_tr.top_components[0].ref

        ap_ev = activation_patching(
            h,
            ev_clean,
            ev_corrupt,
            [t_ids_b[i] for i in ev_idx],
            [f_ids_b[i] for i in ev_idx],
            mode=patch_mode,
            granularity="head",
            top_k=1,
            n_controls=0,
            split_inference=False,
            positions=res.effective_positions,
        )
        comp_ev = next(c for c in ap_ev.components if c.ref == winner_ref)
        replayed_deltas.append(comp_ev.delta_logit_diff)
        diff = abs(res.token_null_deltas[b] - comp_ev.delta_logit_diff)
        max_diff = max(max_diff, diff)
        if diff >= 1e-12:
            mismatches += 1

    assert n_pos_gap >= 1 and n_neg_gap >= 1, (n_pos_gap, n_neg_gap)
    assert mismatches == 0
    assert max_diff < 1e-12, (patch_mode, max_diff)
    for comp in res.top_components:
        _, exp_p_task = empirical_p_upper(comp.delta_logit_diff, replayed_deltas)
        assert comp.p_task_raw == pytest.approx(exp_p_task, abs=1e-15)
