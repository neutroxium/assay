"""Tests for directional concept erasure (assay.analysis.erasure)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from assay.analysis.erasure import (
    ConceptDirection,
    ErasureEqualityResult,
    ErasureTestResult,
    causal_erasure_test,
    compile_erasure,
    erasure_equality_check,
    extract_concept_direction,
    haar_orthogonal_directions,
)
from assay.analysis.transplant import full_weights_sha256
from assay.core.hooks import count_hooks
from assay.core.testing import tiny_model


def test_extract_concept_direction_recovers_planted_axis_with_zero_eval_leakage():
    h = tiny_model("qwen3", dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    pos = [f"Positive sentence {i:02d} end Z" for i in range(10)]
    neg = [f"Negative sentence {i:02d} end a" for i in range(10)]

    # Plant a clean residual direction v_true at layer 1 whenever last token is 'Z'
    g = torch.Generator().manual_seed(42)
    v_true = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    v_true = v_true / torch.linalg.vector_norm(v_true)

    z_id = h.tokenizer("Z", add_special_tokens=False)["input_ids"][-1]
    last_ids: dict[str, torch.Tensor] = {}

    def cap_ids(module, args, kwargs):
        ids = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else args[0]
        mask = kwargs.get("attention_mask")
        if mask is None:
            last_ids["last"] = ids[:, -1]
        else:
            idx = mask.long().sum(1) - 1
            last_ids["last"] = ids[torch.arange(ids.shape[0]), idx]

    def plant_resid(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        is_z = (last_ids["last"] == z_id).to(dtype=hs.dtype, device=hs.device)
        hs = hs + 500.0 * is_z[:, None, None] * v_true.to(dtype=hs.dtype, device=hs.device)[None, None, :]
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    hd0 = h.model.register_forward_pre_hook(cap_ids, with_kwargs=True)
    hd1 = h.adapter.layer(1).register_forward_hook(plant_resid)
    try:
        cd = extract_concept_direction(h, pos, neg, layer=1, position="last", train_frac=0.5, seed=2)
    finally:
        hd0.remove()
        hd1.remove()

    assert isinstance(cd, ConceptDirection)
    assert cd.layer == 1 and cd.n_pos_train == 5 and cd.n_pos_eval == 5
    assert cd.train_split_sha256 != cd.eval_split_sha256
    u = cd.unit_tensor()
    assert float(torch.linalg.vector_norm(u)) == pytest.approx(1.0, abs=1e-12)
    assert float(u @ v_true) > 0.99
    assert cd.heldout_auroc == pytest.approx(1.0)
    assert cd.heldout_cohens_d > 5.0
    json.dumps(cd.to_dict(), allow_nan=False)

    # Strict zero-leakage test: corrupt ONLY eval texts for the same seed -> fitted direction u is bit-identical
    rng = np.random.default_rng(np.random.SeedSequence(2).spawn(1)[0])
    p_ord = rng.permutation(len(pos)).tolist()
    n_ord = rng.permutation(len(neg)).tolist()
    pos_alt, neg_alt = list(pos), list(neg)
    for idx in p_ord[5:]:
        pos_alt[idx] = f"Completely altered eval prompt {idx}"
    for idx in n_ord[5:]:
        neg_alt[idx] = f"Another altered eval prompt {idx}"

    c1 = extract_concept_direction(h, pos, neg, layer=1, position="last", train_frac=0.5, seed=2)
    c2 = extract_concept_direction(h, pos_alt, neg_alt, layer=1, position="last", train_frac=0.5, seed=2)
    assert c1.train_split_sha256 == c2.train_split_sha256
    assert c1.eval_split_sha256 != c2.eval_split_sha256
    assert c1.direction == pytest.approx(c2.direction, abs=1e-12)
    assert c1.direction_norm == pytest.approx(c2.direction_norm, abs=1e-12)

    with pytest.raises(IndexError):
        extract_concept_direction(h, pos, neg, layer=99)
    with pytest.raises(ValueError, match="at least 2"):
        extract_concept_direction(h, ["only one"], ["neg1", "neg2"], layer=0)


def test_haar_orthogonal_directions_exact_orthogonality_and_causal_erasure_test():
    h = tiny_model("qwen3", dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    cd = extract_concept_direction(h, preset="factual_vs_math", layer=1, train_frac=0.5, seed=0)
    u = cd.unit_tensor()
    orthos = haar_orthogonal_directions(u, 15, np.random.default_rng(7))
    assert len(orthos) == 15
    for w in orthos:
        assert float(torch.linalg.vector_norm(w)) == pytest.approx(1.0, abs=1e-12)
        assert abs(float(w @ u)) < 1e-13

    hooks_before = count_hooks(h)
    res = causal_erasure_test(h, cd, n_controls=5, strength=1.0, seed=1)
    assert count_hooks(h) == hooks_before
    assert isinstance(res, ErasureTestResult)
    assert res.layer == 1 and res.n_controls == 5
    # At strength=1.0, ResidProjectOut zeroes the projection along u completely
    assert res.proj_rms_after < 1e-12
    assert res.projection_drop_fraction == pytest.approx(1.0, abs=1e-11)
    assert res.target_kl >= 0.0 and res.collateral_kl >= 0.0
    assert res.target_js >= 0.0 and res.collateral_js >= 0.0
    assert len(res.control_target_kls) == 5 and len(res.control_collateral_kls) == 5
    assert 1 <= res.rank_target_kl <= 6 and res.p_target_kl == pytest.approx(res.rank_target_kl / 6)
    assert 1 <= res.rank_selectivity <= 6 and res.p_selectivity == pytest.approx(res.rank_selectivity / 6)
    # Full projection erasure zeroes r . u to rounding noise, so post-erasure AUROC is reported as None
    assert res.heldout_auroc_before is not None and res.heldout_auroc_after is None

    # Partial strength preserves a non-zero projection along u, so post-erasure AUROC is computed
    r_half = causal_erasure_test(h, cd, n_controls=2, strength=0.5, seed=1)
    assert r_half.proj_rms_after > 1e-6 and r_half.heldout_auroc_after is not None

    # Strength 0.0 leaves logits completely unchanged
    r0 = causal_erasure_test(h, cd, n_controls=2, strength=0.0, seed=1)
    assert r0.target_kl == pytest.approx(0.0, abs=1e-12)
    assert r0.collateral_kl == pytest.approx(0.0, abs=1e-12)
    assert r0.projection_drop_fraction == pytest.approx(0.0, abs=1e-12)

    payload = res.to_dict()
    assert payload["kind"] == "erasure"
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_erasure_post_auroc_is_none_at_full_strength_across_low_precision_dtypes(dtype):
    h = tiny_model("qwen3", dtype=dtype, n_layers=3, d_model=32, d_mlp=64)
    cd = extract_concept_direction(h, preset="factual_vs_math", layer=1, train_frac=0.5, seed=0)
    full = causal_erasure_test(h, cd, n_controls=1, strength=1.0, seed=0)
    assert full.heldout_auroc_before is not None and full.heldout_auroc_after is None
    half = causal_erasure_test(h, cd, n_controls=1, strength=0.5, seed=0)
    assert half.heldout_auroc_after is not None


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "llama", "gemma2"])
def test_compile_erasure_zeroes_write_leakage_and_restores_bit_for_bit(family):
    h = tiny_model(family, dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    # Give GPT-2 a non-zero bias to verify bias orthogonalization too
    mod = h.adapter.down_proj(1)
    if getattr(mod, "bias", None) is not None:
        with torch.no_grad():
            mod.bias.copy_(torch.linspace(-0.5, 0.5, h.d_model, dtype=mod.bias.dtype))

    g = torch.Generator().manual_seed(11)
    u = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    u = u / torch.linalg.vector_norm(u)
    sha_before = full_weights_sha256(h)

    texts = ["The river rose over its banks today.", "A small creek feeds the lake below."]
    got: dict[str, torch.Tensor] = {}

    def cap_down(module, args, output):
        got["y"] = output.detach().double().cpu()

    with compile_erasure(h, 1, u, strength=1.0) as info:
        assert info["delta_frob"] > 1e-6
        assert info["conv1d"] is (family == "gpt2")
        assert full_weights_sha256(h) != sha_before
        # Column projection along u is zero in float64
        W_eff = h.w_out(1).detach().double().cpu()
        assert float((u @ W_eff).abs().max()) < 1e-13
        if info["bias_orthogonalized"]:
            assert abs(float(u @ mod.bias.detach().double().cpu())) < 1e-13
        # Forward write from down_proj has near-zero projection along u on every token
        hd = mod.register_forward_hook(cap_down)
        try:
            h.forward(texts)
        finally:
            hd.remove()
        leak = float((got["y"] @ u).abs().max())
        assert leak < 1e-12, (family, leak)

    assert full_weights_sha256(h) == sha_before

    # Restoration also holds when an exception occurs inside the context
    with pytest.raises(RuntimeError, match="abort"):
        with compile_erasure(h, 1, u):
            assert full_weights_sha256(h) != sha_before
            raise RuntimeError("abort")
    assert full_weights_sha256(h) == sha_before


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2"])
def test_erasure_equality_check_compiled_vs_hook_and_post_mlp_caveat(family):
    # Equal-length texts so Gemma2 eager float64 has no padding rows
    texts = ["The river rose over its banks today.", "A small creek feeds the lake below.."]
    h = tiny_model(family, dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    g = torch.Generator().manual_seed(5)
    u = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    u = u / torch.linalg.vector_norm(u)

    eq = erasure_equality_check(h, 1, u, texts, strength=1.0)
    assert isinstance(eq, ErasureEqualityResult)
    assert eq.equal is True, (family, eq.mlp_hook_max_abs_diff)
    assert eq.mlp_hook_max_abs_diff < 1e-11
    assert eq.mlp_hook_kl < 1e-12
    assert eq.mlp_hook_top1_agree == pytest.approx(1.0)
    assert eq.distribution_equal is True
    assert "matches the down_proj projection hook within tolerance" in eq.caveat
    assert eq.compiled_edit_effect > 1e-6
    assert eq.write_leakage_before > 1e-4
    assert eq.write_leakage_after < 1e-12
    assert eq.restored is True and eq.fingerprint_before == eq.fingerprint_after
    if family == "gemma2":
        assert eq.has_post_mlp_norm is True
        assert any("post-MLP norm" in w for w in eq.warnings)
        assert "Post-MLP-norm family" in eq.caveat
    else:
        assert eq.has_post_mlp_norm is False
        assert eq.warnings == []
    json.dumps(eq.to_dict(), allow_nan=False)


def test_erasure_equality_check_bf16_distribution_equal_and_honest_not_equal_caveat(monkeypatch: pytest.MonkeyPatch):
    import assay.analysis.erasure as erasure_mod

    texts = ["The river rose over its banks today.", "A small creek feeds the lake below.."]
    h = tiny_model("qwen3", dtype="bfloat16", n_layers=4, d_model=64, d_mlp=256)
    g = torch.Generator().manual_seed(19)
    u = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    u = u / torch.linalg.vector_norm(u)

    eq_bf16 = erasure_equality_check(h, 1, u, texts, strength=1.0)
    assert eq_bf16.restored is True
    assert eq_bf16.mlp_hook_kl >= 0.0 and eq_bf16.mlp_hook_kl <= 0.01
    assert 0.0 <= eq_bf16.mlp_hook_top1_agree <= 1.0
    assert eq_bf16.write_leakage_after <= 0.02 * max(eq_bf16.write_leakage_before, 1e-12)
    assert eq_bf16.distribution_equal is True

    # At strength=0.0, raw logits match identically (equal=True) while write leakage is not reduced -> distribution_equal=False
    eq_zero = erasure_equality_check(h, 1, u, texts, strength=0.0)
    assert eq_zero.equal is True and eq_zero.mlp_hook_max_abs_diff == 0.0
    assert eq_zero.mlp_hook_kl == 0.0 and eq_zero.mlp_hook_top1_agree == 1.0
    assert eq_zero.distribution_equal is False

    # Honest not-equal case: raw-logit diff exceeds tolerance (e.g. BF16 ~2-ULP drift with large unembedding scale)
    # while KL <= 0.01, top-1 agreement stays high, and >=98% write leakage is eliminated.
    with torch.no_grad():
        h.adapter.lm_head().weight.mul_(32.0)
    eq_exceed = erasure_equality_check(h, 1, u, texts, strength=1.0)
    if eq_exceed.equal:
        # Guarantee we also test the strict not-equal branch deterministically if random tiny init stayed <= 0.05
        monkeypatch.setattr(erasure_mod, "tolerance", lambda _dt: 1e-12)
        eq_exceed = erasure_equality_check(h, 1, u, texts, strength=1.0)
    assert eq_exceed.equal is False
    assert eq_exceed.restored is True
    assert eq_exceed.distribution_equal is True
    assert "exceeds raw-logit tolerance" in eq_exceed.caveat
    assert "matches the down_proj projection hook within tolerance" not in eq_exceed.caveat
    assert "KL " in eq_exceed.caveat and "top-1 agreement " in eq_exceed.caveat
    payload = eq_exceed.to_dict()
    assert payload["equal"] is False and payload["distribution_equal"] is True
    assert isinstance(payload["mlp_hook_kl"], float) and isinstance(payload["mlp_hook_top1_agree"], float)
    json.dumps(payload, allow_nan=False)


def test_erasure_public_exports():
    import assay

    for name in ("extract_concept_direction", "causal_erasure_test", "compile_erasure", "erasure_equality_check"):
        assert name in assay.__all__ and getattr(assay, name) is not None




