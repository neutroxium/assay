"""load_model() from local checkpoints (no network): wrapper unwrapping + tied embeddings."""

import pytest
import torch

from assay.core.model import load_model
from assay.core.testing import ByteTokenizer, tiny_config, tiny_model


def _tiny_qwen35_wrapper(tie: bool):
    import transformers as tf

    text = tiny_config("qwen3_5", tie=tie).to_dict()
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=4,
                  temporal_patch_size=1, spatial_merge_size=1, num_position_embeddings=16)
    cfg = tf.Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=tie)
    torch.manual_seed(0)
    m = tf.Qwen3_5ForConditionalGeneration(cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.2)
    return m.eval()


@pytest.mark.parametrize("tie", [True, False])
def test_qwen3_5_wrapper_is_unwrapped_and_tie_kept(tmp_path, tie):
    wrapper = _tiny_qwen35_wrapper(tie)
    wrapper.save_pretrained(tmp_path)
    assert wrapper.config.text_config.tie_word_embeddings == tie
    h = load_model(str(tmp_path), tokenizer=ByteTokenizer())
    assert h.family == "qwen3_5"
    assert type(h.model).__name__ == "Qwen3_5ForCausalLM"
    assert h.adapter.tied == tie
    assert h.meta["tie_word_embeddings"] == tie
    torch.testing.assert_close(h.adapter.lm_head().weight, wrapper.lm_head.weight)
    ids = torch.tensor([[1, 50, 60, 70, 80, 90]])
    with torch.no_grad():
        want = wrapper(input_ids=ids).logits
    torch.testing.assert_close(h.forward(ids), want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["qwen3", "llama", "gpt2", "gpt_neox"])
def test_roundtrip_local_checkpoint(tmp_path, family):
    t = tiny_model(family)
    t.model.save_pretrained(tmp_path)
    h = load_model(str(tmp_path), tokenizer=ByteTokenizer(), dtype="float32")
    assert h.family == t.family and h.adapter.tied == t.adapter.tied
    torch.testing.assert_close(h.forward(["hello"]), t.forward(["hello"]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5", "gpt2"])
def test_partial_model_matches_full(tmp_path, family):
    from assay.core.hooks import record

    full = tiny_model(family, n_layers=4)
    full.model.save_pretrained(tmp_path)
    part = load_model(str(tmp_path), tokenizer=ByteTokenizer(), max_layer=1)
    assert part.n_layers == 2 and part.truncated and not full.truncated
    texts = ["partial execution", "of a model"]
    a = record(full, texts, layers=[0, 1], resid=[1])
    b = record(part, texts, layers=[0, 1], resid=[1])
    for l in (0, 1):
        torch.testing.assert_close(a[l], b[l], atol=0, rtol=0)
    torch.testing.assert_close(a["resid"][1], b["resid"][1], atol=0, rtol=0)
    torch.testing.assert_close(part.unembed(torch.ones(64)), full.unembed(torch.ones(64)))
    nohead = load_model(str(tmp_path), tokenizer=ByteTokenizer(), max_layer=0, drop_lm_head=True)
    torch.testing.assert_close(record(nohead, texts, layers=[0])[0], a[0], atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        nohead.unembed(torch.ones(64))
    with pytest.raises(ValueError):
        load_model(str(tmp_path), tokenizer=ByteTokenizer(), max_layer=9)


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gpt_neox"])
def test_record_stop_at_layer(family):
    from assay.core.hooks import Intervention, intervene, record

    h = tiny_model(family, n_layers=4)
    calls = []
    hd = h.adapter.layer(3).register_forward_hook(lambda *a: calls.append(1))
    try:
        texts = ["stop early", "please"]
        fast = record(h, texts, layers=[0, 1], resid=[1])
        assert calls == []  # layers after the deepest hook point never ran
        slow = record(h, texts, layers=[0, 1], resid=[1], stop_at_layer=False)
        assert calls == [1]
        for k in (0, 1):
            torch.testing.assert_close(fast[k], slow[k], atol=0, rtol=0)
        torch.testing.assert_close(fast["resid"][1], slow["resid"][1], atol=0, rtol=0)
        with intervene(h, Intervention(1, 3, "clamp", 4.0)):
            r = record(h, texts, layers=[1])
        assert torch.all(r[1][..., 3][r["mask"]] == 4.0)
        # model still usable after an early exit
        assert h.forward(texts).shape[0] == 2
    finally:
        hd.remove()


def test_model_handle_summary_metadata_and_memory_footprint():
    import json

    from assay.core.testing import tiny_looped_model

    h_tied = tiny_model("qwen3", n_layers=2, d_model=64, d_mlp=128, dtype="float32", tie=True)
    h_untied = tiny_model("qwen3", n_layers=2, d_model=64, d_mlp=128, dtype="float32", tie=False)
    s_tied = h_tied.summary()
    s_untied = h_untied.summary()
    # Strict JSON-safe
    assert json.loads(json.dumps(s_tied, allow_nan=False)) == s_tied
    assert s_tied["family"] == "qwen3" and s_tied["n_layers"] == 2
    assert s_tied["d_model"] == 64 and s_tied["d_mlp"] == 128 and s_tied["vocab_size"] == 260
    assert s_tied["tied_embeddings"] is True and s_untied["tied_embeddings"] is False
    assert s_tied["has_post_mlp_norm"] is False and s_tied["loop_steps"] == 1 and s_tied["dtype"] == "float32"
    # Untied model has exactly one extra vocab_size * d_model embedding/head table
    assert s_untied["n_params"] - s_tied["n_params"] == h_tied.vocab_size * h_tied.d_model
    assert s_tied["param_bytes"] == s_tied["n_params"] * 4
    assert s_tied["ram_gb"] == pytest.approx(s_tied["param_bytes"] / 1e9, rel=0, abs=1e-15)
    assert s_tied["ram_mb"] == pytest.approx(s_tied["param_bytes"] / (1024.0 * 1024.0), rel=0, abs=1e-15)
    # float64 doubles byte footprint vs float32
    h_f64 = tiny_model("qwen3", n_layers=2, d_model=64, d_mlp=128, dtype="float64", tie=True)
    assert h_f64.summary()["param_bytes"] == 2 * s_tied["param_bytes"]
    # Post-MLP norm and looped model flags
    assert tiny_model("gemma2").summary()["has_post_mlp_norm"] is True
    s_loop = tiny_looped_model(total_ut_steps=4).summary()
    assert s_loop["family"] == "ouro" and s_loop["loop_steps"] == 4 and s_loop["has_post_mlp_norm"] is True


def test_model_handle_close_context_manager_and_weakref_release():
    import gc
    import weakref

    h = tiny_model()
    h.forward(["prime forward state"])
    h._cache["test_entry"] = 42
    h._gen_prompt_lens = torch.tensor([3])
    assert h._state_hook is not None and bool(h._fwd_state) and bool(h._cache)

    ref = weakref.ref(h.model)
    h.close()
    assert h._state_hook is None
    assert h._cache == {} and h._fwd_state == {} and h._gen_prompt_lens is None
    # Idempotent second close
    h.close()
    del h
    gc.collect()
    assert ref() is None

    # Context manager protocol also calls close() and releases model cleanly
    with tiny_model() as h_ctx:
        ref_ctx = weakref.ref(h_ctx.model)
        assert h_ctx.forward(["context manager forward"]).shape[0] == 1
    assert h_ctx._state_hook is None
    del h_ctx
    gc.collect()
    assert ref_ctx() is None
