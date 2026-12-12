"""Tests for attention-head adapter support across all registered model families."""

from __future__ import annotations

import pytest
import torch

from assay.core.hooks import (
    HeadIntervention,
    HeadRef,
    Intervention,
    PositionGate,
    count_hooks,
    intervene,
    intervene_heads,
    record,
    record_heads,
)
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


def test_head_ref_parsing_and_validation():
    for raw in ("L10 H3", "L10H3", "L10/H3", "L10:H3", "  L10 / H3  "):
        ref = HeadRef.parse(raw)
        assert ref == HeadRef(None, 10, 3)
        assert ref.key == (10, 3)
        assert str(ref) == "L10 H3"

    prefixed = HeadRef.parse("Qwen/Qwen3-0.6B L4H1")
    assert prefixed == HeadRef("Qwen/Qwen3-0.6B", 4, 1)
    assert prefixed.intervention(mode="scale", value=0.5) == HeadIntervention(4, 1, mode="scale", value=0.5)

    for bad in ("", "L-1 H3", "L10 H-3", "L10 H", "H3", "10 3", "L10 N3", "L10 H3 extra", "L\u0661 H2"):
        with pytest.raises(ValueError):
            HeadRef.parse(bad)

    with pytest.raises(ValueError):
        HeadRef(None, -1, 0)
    with pytest.raises(ValueError):
        HeadRef(None, 0, True)  # type: ignore[arg-type]


@pytest.mark.parametrize("family", ("qwen3", "llama", "gpt2", "gpt_neox", "gemma2"))
def test_record_heads_exact_o_proj_reconstruction_float64(family: str):
    """Exact algebraic identity: sum_H (z_H @ W_o_H.T) + b_o == o_proj(z) to < 1e-12 in float64."""
    h = tiny_model(family, n_layers=2, d_model=64, d_mlp=128, dtype="float64")
    texts = ["The quick brown fox jumps.", "A bright star shines now.."]
    assert len(texts[0]) == len(texts[1])

    hooks_before = count_hooks(h)
    rec = record_heads(h, texts)
    assert count_hooks(h) == hooks_before
    assert rec["layers"] == [0, 1]

    # Also verify pre-tokenized inputs= dict produces identical tensors
    batch = h.model_inputs(texts)
    rec_in = record_heads(h, inputs=batch)
    assert count_hooks(h) == hooks_before

    for layer in (0, 1):
        z = rec[layer]  # [B, T, H, d_h]
        assert z.dtype == torch.float64
        assert z.shape == (2, batch["input_ids"].shape[1], h.n_heads, h.head_dim)
        assert torch.equal(z, rec_in[layer])

        # Reconstruct o_proj(z) via sum_H z_H @ W_o_H.T + b_o
        z_flat = z.reshape(z.shape[0], z.shape[1], h.n_heads * h.head_dim)
        with torch.no_grad():
            direct = h.adapter.o_proj(layer)(z_flat)
            reconstructed = torch.zeros_like(direct)
            for head in range(h.n_heads):
                wh = h.w_o_head(layer, head)  # [d_model, head_dim]
                reconstructed = reconstructed + z[:, :, head, :] @ wh.t()
            bo = h.adapter.b_o(layer)
            if bo is not None:
                reconstructed = reconstructed + bo
        max_err = float((direct - reconstructed).abs().max())
        assert max_err < 1e-12, (family, layer, max_err)


def test_head_interventions_all_modes_positions_mixed_and_leak_free():
    h = tiny_model("qwen3", n_layers=2, d_model=64, d_mlp=128, dtype="float64", head_dim=24)
    texts = ["Alpha beta gamma.", "Delta zeta omega."]
    assert len(texts[0]) == len(texts[1])
    base_hooks = count_hooks(h)

    clean = record_heads(h, texts, return_logits=True)
    z0 = clean[0]  # [B, T, 4, 24]

    # 1. zero mode zeroes target head only
    with intervene_heads(h, HeadIntervention(0, 2, mode="zero")):
        rec_z = record_heads(h, texts, layers=[0])
    assert count_hooks(h) == base_hooks
    assert float(rec_z[0][:, :, 2, :].abs().max()) == 0.0
    assert float((rec_z[0][:, :, 0, :] - z0[:, :, 0, :]).abs().max()) == 0.0

    # 2. scale mode multiplies target head exactly
    with intervene_heads(h, HeadIntervention(0, 1, mode="scale", value=2.5)):
        rec_s = record_heads(h, texts, layers=[0])
    assert count_hooks(h) == base_hooks
    assert float((rec_s[0][:, :, 1, :] - 2.5 * z0[:, :, 1, :]).abs().max()) < 1e-12

    # 3. mean mode (auto batch/position mean and explicit vector)
    with intervene_heads(h, HeadIntervention(0, 3, mode="mean")):
        rec_m = record_heads(h, texts, layers=[0])
    expected_mean = z0[:, :, 3, :].reshape(-1, h.head_dim).mean(dim=0)
    assert float((rec_m[0][:, :, 3, :] - expected_mean[None, None, :]).abs().max()) < 1e-12

    custom_vec = torch.linspace(-1.0, 1.0, h.head_dim, dtype=torch.float64)
    with intervene_heads(h, HeadIntervention(0, 3, mode="mean", replacement=custom_vec)):
        rec_mc = record_heads(h, texts, layers=[0])
    assert float((rec_mc[0][:, :, 3, :] - custom_vec[None, None, :]).abs().max()) < 1e-12

    # 4. patch mode: [B, T, d_h] full patch AND [B, d_h] at positions=[-1] AND PositionGate
    alt_texts = ["One two three....", "Four five six...."]
    alt = record_heads(h, alt_texts, layers=[0])
    with intervene_heads(h, HeadIntervention(0, 0, mode="patch", replacement=alt[0][:, :, 0, :])):
        rec_p = record_heads(h, texts, layers=[0])
    assert float((rec_p[0][:, :, 0, :] - alt[0][:, :, 0, :]).abs().max()) < 1e-12

    last_vec = alt[0][:, -1, 0, :]  # [B, d_h]
    with intervene_heads(h, HeadIntervention(0, 0, mode="patch", replacement=last_vec, positions=[-1])):
        rec_plast = record_heads(h, texts, layers=[0])
    assert float((rec_plast[0][:, -1, 0, :] - last_vec).abs().max()) < 1e-12
    assert float((rec_plast[0][:, :-1, 0, :] - z0[:, :-1, 0, :]).abs().max()) == 0.0

    gate = PositionGate(mode="all_tokens", skip_bos=True)
    with intervene_heads(h, HeadIntervention(0, 0, mode="zero", positions=gate)):
        rec_g = record_heads(h, texts, layers=[0])
    assert float((rec_g[0][:, 0, 0, :] - z0[:, 0, 0, :]).abs().max()) == 0.0
    assert float(rec_g[0][:, 1:, 0, :].abs().max()) == 0.0

    # 5. Mixed HeadIntervention + MLP Intervention in a single intervene() context
    with intervene(h, [HeadIntervention(0, 2, mode="zero"), Intervention(0, 5, mode="clamp", value=3.25)]):
        rec_h_mix = record_heads(h, texts, layers=[0])
        rec_n_mix = record(h, texts, layers=[0])
    assert count_hooks(h) == base_hooks
    assert float(rec_h_mix[0][:, :, 2, :].abs().max()) == 0.0
    assert float((rec_n_mix[0][:, :, 5] - 3.25).abs().max()) < 1e-5

    # 6. Zero leaked hooks when exception is raised inside intervene / intervene_heads
    with pytest.raises(RuntimeError, match="boom"):
        with intervene_heads(h, [HeadIntervention(0, 0, mode="zero"), HeadIntervention(1, 1, mode="scale", value=0.5)]):
            assert count_hooks(h) == base_hooks + 2
            raise RuntimeError("boom")
    assert count_hooks(h) == base_hooks

    # 7. Hybrid qwen3_5: record_heads(layers=None) skips linear layer 0; intervening on layer 0 raises ValueError
    hq35 = tiny_model("qwen3_5", n_layers=2, d_model=64, d_mlp=128, dtype="float32")
    r35 = record_heads(hq35, texts)
    assert r35["layers"] == [1] and 0 not in r35 and 1 in r35
    with pytest.raises(ValueError, match="no standard attention output projection"):
        with intervene_heads(hq35, HeadIntervention(0, 0, mode="zero")):
            pass
    assert count_hooks(hq35) == 1

