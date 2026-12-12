"""Tests for compiled o_proj verification, DLA, activation patching, AtP, and circuit discovery."""

from __future__ import annotations

import json

import pytest

from assay.analysis.patching import (
    PATCHING_PRESETS,
    AtPResult,
    DLAResult,
    HeadEqualityResult,
    PatchingResult,
    activation_patching,
    attribution_patching,
    compile_head_edit,
    direct_logit_attribution,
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



