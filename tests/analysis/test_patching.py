"""Tests for compiled o_proj verification, DLA, activation patching, AtP, and circuit discovery."""

from __future__ import annotations

import json

import pytest

from assay.analysis.patching import HeadEqualityResult, compile_head_edit, head_equality_check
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
