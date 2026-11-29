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
