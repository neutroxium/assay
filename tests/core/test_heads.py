"""Tests for attention-head adapter support across all registered model families."""

from __future__ import annotations

import pytest
import torch

from assay.core.testing import TINY_FAMILIES, tiny_looped_model, tiny_model

POST_ATTN_NORM_FAMILIES = frozenset({"gemma2", "gemma3", "olmo", "ouro"})


@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_attention_adapter_all_tiny_families(family: str):
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype="float32")
    ad = h.adapter

    attn_layers = ad.attn_layers()
    if family == "qwen3_5":
        assert attn_layers == [1]
        assert ad.has_attn_o_proj(0) is False
        assert ad.has_attn_o_proj(1) is True
        with pytest.raises(ValueError, match="no standard attention"):
            ad.attn(0)
        with pytest.raises(ValueError, match="no standard attention output projection"):
            ad.o_proj(0)
    else:
        assert attn_layers == [0, 1]
        assert all(ad.has_attn_o_proj(i) for i in range(h.n_layers))

    assert h.n_heads == 4
    assert h.head_dim == 16
    assert ad.has_post_attn_norm() is (family in POST_ATTN_NORM_FAMILIES)

    for layer in attn_layers:
        assert ad.attn(layer) is not None
        assert ad.o_proj(layer) is not None
        assert ad.n_heads(layer) == 4
        assert ad.head_dim(layer) == 16
        assert ad.has_post_attn_norm(layer) is (family in POST_ATTN_NORM_FAMILIES)

        wo = h.w_o(layer)
        assert wo.shape == (64, 64)
        for head in range(h.n_heads):
            wh = h.w_o_head(layer, head)
            assert wh.shape == (64, 16)
            assert torch.equal(wh, wo[:, head * 16 : (head + 1) * 16])
            assert wh.data_ptr() == wo[:, head * 16 : (head + 1) * 16].data_ptr()

        with pytest.raises(IndexError):
            h.w_o_head(layer, -1)
        with pytest.raises(IndexError):
            h.w_o_head(layer, h.n_heads)
        with pytest.raises(TypeError):
            h.w_o_head(layer, True)  # type: ignore[arg-type]

    summary = h.summary()
    assert summary["n_heads"] == 4
    assert summary["head_dim"] == 16
    assert summary["has_post_attn_norm"] is (family in POST_ATTN_NORM_FAMILIES)


def test_attention_adapter_ouro_looped():
    h = tiny_looped_model(n_layers=2, d_model=32, d_mlp=64, total_ut_steps=2, dtype="float32")
    assert h.adapter.attn_layers() == [0, 1]
    assert h.n_heads == 1
    assert h.head_dim == 32
    assert h.adapter.has_post_attn_norm(0) is True
    assert h.w_o(0).shape == (32, 32)
    assert h.w_o_head(0, 0).shape == (32, 32)
    s = h.summary()
    assert s["n_heads"] == 1 and s["head_dim"] == 32 and s["has_post_attn_norm"] is True


@pytest.mark.parametrize("family", ("qwen3", "gemma2", "gemma3"))
def test_attention_adapter_nonstandard_head_dim_not_d_model_div_n_heads(family: str):
    """head_dim must come from o_proj input width // n_heads, never d_model // n_heads."""
    extra = {"head_dim": 24, "query_pre_attn_scalar": 24} if family.startswith("gemma") else {"head_dim": 24}
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype="float32", **extra)
    assert h.d_model == 64
    assert h.n_heads == 4
    assert h.head_dim == 24
    assert h.n_heads * h.head_dim == 96 != h.d_model
    assert h.w_o(0).shape == (64, 96)
    assert h.w_o_head(0, 3).shape == (64, 24)
    assert torch.equal(h.w_o_head(0, 3), h.w_o(0)[:, 72:96])
    s = h.summary()
    assert s["n_heads"] == 4 and s["head_dim"] == 24
