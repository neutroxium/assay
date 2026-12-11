import pytest
import torch

from assay.core.hooks import NeuronRef, ResidAdd, intervene, record, record_residual
from assay.core.registry import FAMILY_ALIASES, detect_family, get_adapter
from assay.core.testing import TINY_FAMILIES, ByteTokenizer, tiny_looped_model

TEXTS = ["Hello there, world.", "a", "Neurons all the way down!"]


@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_registry_detection_and_shapes(make_tiny, family):
    h = make_tiny(family)
    expect = {"gpt_neox": "gpt_neox"}.get(family, family)
    assert h.family == expect == detect_family(h.model)
    assert get_adapter(h.model).family == expect
    assert h.n_layers == 2 and h.d_model == 64 and h.d_mlp == 128
    g, u = h.w_in(0)
    assert u.shape == (128, 64) and h.w_out(1).shape == (64, 128)
    assert (g is None) == (family in ("gpt2", "gpt_neox"))
    if g is not None:
        assert g.shape == (128, 64)
    assert h.unembed(torch.zeros(3, 64)).shape == (3, h.vocab_size)


@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_hook_point_is_down_proj_input(make_tiny, family):
    """Recorded activation == act(x W_gate^T) * (x W_up^T) (or act(x W_up^T + b) for non-gated)."""
    h = make_tiny(family)
    mlp_in = {}
    hd = h.adapter.mlp(1).register_forward_pre_hook(lambda m, a: mlp_in.__setitem__("x", a[0].detach()))
    try:
        acts = record(h, TEXTS, layers=[1])
    finally:
        hd.remove()
    x = mlp_in["x"]
    g, u = h.w_in(1)
    act = h.adapter.act_fn(1)
    up = x @ u.T
    b_up = getattr(h.adapter.up_proj(1), "bias", None)
    if b_up is not None:
        up = up + b_up
    want = act(x @ g.T) * up if g is not None else act(up)
    m = acts["mask"]
    torch.testing.assert_close(acts[1][m], want[m].float(), atol=1e-6, rtol=1e-6)
    # residual write of neuron n is a[n] * W_down[:, n] (+ bias)
    out = want @ h.w_out(1).T
    b = h.adapter.b_down(1)
    if b is not None:
        out = out + b
    torch.testing.assert_close(out, h.adapter.down_proj(1)(want), atol=1e-10, rtol=1e-10)


def test_tied_embeddings(make_tiny):
    for fam in ("qwen2", "qwen3", "qwen3_5", "gemma", "gemma2", "gpt2"):
        assert make_tiny(fam).adapter.tied, fam
    assert not make_tiny("llama").adapter.tied


def test_tiny_looped_model_ouro_fixture():
    h1 = tiny_looped_model(seed=0, total_ut_steps=3, n_layers=2, dtype="float64")
    h2 = tiny_looped_model(seed=0, total_ut_steps=3, n_layers=2, dtype="float64")
    assert h1.family == "ouro" and h1.adapter.loop_steps == 3 and h1.adapter.has_post_mlp_norm
    assert h1.n_layers == 2 and h1.d_model == 32 and h1.d_mlp == 64
    out1 = h1.forward(["hello world"])
    out2 = h2.forward(["hello world"])
    torch.testing.assert_close(out1, out2, atol=0, rtol=0)
    with torch.no_grad():
        step0 = h1.model(**h1.model_inputs(["hello world"]), exit_at_step=0).logits
    assert float((out1 - step0).abs().max()) > 1e-4
    with pytest.raises(ValueError):
        tiny_looped_model(total_ut_steps=0)
    with pytest.raises(ValueError):
        tiny_looped_model(n_layers=0)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5", "llama", "gpt2"])
def test_record_shapes_and_masking(make_tiny, family):
    h = make_tiny(family)
    acts = record(h, TEXTS, layers=[0, 1], resid=True, return_logits=True)
    m = acts["mask"]
    B, T = m.shape
    assert B == 3 and acts[0].shape == (B, T, h.d_mlp) and acts[0].dtype == torch.float32
    assert acts["resid"][1].shape == (B, T, h.d_model)
    assert acts["logits"].shape == (B, T, h.vocab_size)
    assert torch.all(acts[1][~m] == 0)
    lens = [len(h.tokenizer.encode(t)) for t in TEXTS]
    assert m.sum(1).tolist() == lens
    for i, t in enumerate(TEXTS):
        single = record(h, [t], layers=[1])
        torch.testing.assert_close(acts[1][i, : lens[i]], single[1][0], atol=1e-5, rtol=1e-5)
    # positions
    last = record(h, TEXTS, layers=[1], positions="last")
    assert last[1].shape == (B, h.d_mlp)
    for i in range(B):
        torch.testing.assert_close(last[1][i], acts[1][i, lens[i] - 1])
    sel = record(h, TEXTS, layers=[1], positions=[0, -1, 5])
    assert sel[1].shape == (B, 3, h.d_mlp)
    torch.testing.assert_close(sel[1][:, 0], acts[1][:, 0])
    assert torch.all(sel[1][1, 2] == 0)  # "a" has only 2 tokens -> out of range -> zeros
    # batch_size chunking gives identical results
    chunked = record(h, TEXTS, layers=[1], batch_size=1)
    torch.testing.assert_close(chunked[1], acts[1], atol=1e-5, rtol=1e-5)


def test_record_left_padding(make_tiny):
    h = make_tiny("qwen3")
    right = record(h, TEXTS, layers=[1], positions="last")
    h.tokenizer.padding_side = "left"
    left = record(h, TEXTS, layers=[1], positions="last")
    torch.testing.assert_close(left[1], right[1], atol=1e-5, rtol=1e-5)


def test_neuronref_parse():
    r = NeuronRef.parse("L10 N7757 +1.3")
    assert (r.layer, r.neuron, r.pole, r.value) == (10, 7757, "+", 1.3)
    assert str(r) == "L10 N7757 +1.3"
    r = NeuronRef.parse("L3 N5 -")
    assert (r.pole, r.value, r.sign) == ("-", None, -1) and str(r) == "L3 N5 -"
    r = NeuronRef.parse("L3 N5 -2")
    assert r.value == -2.0 and r.pole == "-"
    r = NeuronRef.parse("L0 N1")
    assert r.pole == "+" and r.value is None and str(r) == "L0 N1 +"
    r = NeuronRef.parse("Qwen/Qwen3-0.6B L10 N7757 +", model=None)
    assert r.model == "Qwen/Qwen3-0.6B"
    assert NeuronRef.parse("L1/N2+0.5").value == 0.5
    assert NeuronRef("m", 10, 7757, "+").key == (10, 7757, "+")
    assert str(NeuronRef("m", 10, 7757, "-")) == "L10 N7757 -"
    iv = NeuronRef.parse("L1 N2 -0.5").intervention()
    assert (iv.layer, iv.neurons, iv.mode, iv.value) == (1, [2], "add", -0.5)
    for bad in ["N5 L3", "L3", "layer 3 neuron 5", "L3 N5 *2"]:
        with pytest.raises(ValueError):
            NeuronRef.parse(bad)
    with pytest.raises(ValueError):
        NeuronRef(None, 1, 2, "x")


def test_byte_tokenizer_roundtrip():
    tok = ByteTokenizer()
    s = "héllo 世界"
    ids = tok.encode(s)
    assert ids[0] == tok.bos_token_id
    assert tok.decode(ids, skip_special_tokens=True) == s
    enc = tok(["ab", "abcd"], return_tensors="pt", padding=True)
    assert enc["input_ids"].shape == (2, 5) and enc["attention_mask"].sum().item() == 8
    assert tok.convert_ids_to_tokens(ord("a") + 4) == "a"


def test_family_aliases_and_structural_probes():
    from types import SimpleNamespace

    from torch import nn

    for alias, want in (
        ("qwen2_5", "qwen2"),
        ("qwen2.5", "qwen2"),
        ("llama3", "llama"),
        ("smollm", "llama"),
        ("smollm3", "llama"),
        ("deepseek", "llama"),
        ("pythia", "gpt_neox"),
    ):
        assert FAMILY_ALIASES[alias] == want

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)
            self.act_fn = nn.SiLU()

    class _Block(nn.Module):
        def __init__(self, post_norm: str | None = None):
            super().__init__()
            self.mlp = _MLP()
            if post_norm:
                setattr(self, post_norm, nn.Identity())

    class _GenericCausalLM(nn.Module):
        def __init__(self, model_type: str | None = None, post_norm: str | None = None):
            super().__init__()
            if model_type is not None:
                self.config = SimpleNamespace(model_type=model_type)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(post_norm)])
            self.model.norm = nn.Identity()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

    # Alias detection by config.model_type (including mixed case)
    assert detect_family(_GenericCausalLM("SmolLM3")) == "llama"
    assert detect_family(_GenericCausalLM("Qwen2_5")) == "qwen2"
    assert detect_family(_GenericCausalLM("deepseek")) == "llama"
    # Structural probe: generic llama-like falls back to "llama"
    assert detect_family(_GenericCausalLM("unknown_arch")) == "llama"
    # Structural probe: post-MLP norm presence resolves to a post-MLP-norm family
    post_ff = _GenericCausalLM("unknown_post_norm", post_norm="post_feedforward_layernorm")
    ad = get_adapter(post_ff)
    assert ad.has_post_mlp_norm and ad.post_mlp_norm(0) is not None
    post_ouro = _GenericCausalLM("unknown_loop", post_norm="post_attention_layernorm_2")
    assert detect_family(post_ouro) == "ouro"
    # Explicit alias in get_adapter
    assert get_adapter(_GenericCausalLM(), "LLAMA3").family == "llama"
    assert get_adapter(_GenericCausalLM(), "qwen2.5").family == "qwen2"


@pytest.mark.parametrize("family", ["qwen3", "llama", "gpt2"])
def test_record_residual_matches_record_and_is_hook_isolated(make_tiny, family):
    h = make_tiny(family)
    ref = record(h, TEXTS, layers=[], resid=[0, 1])
    got = record_residual(h, TEXTS)
    assert got["layers"] == [0, 1]
    assert torch.equal(got["mask"], ref["mask"])
    for L in (0, 1):
        assert got[L].shape == (*got["mask"].shape, h.d_model) and got[L].dtype == torch.float32
        torch.testing.assert_close(got[L], ref["resid"][L], atol=0, rtol=0)
    # Hook-isolated: outer ResidAdd does not contaminate record_residual
    with intervene(h, ResidAdd(0, torch.ones(h.d_model), scale=5.0, units="raw")):
        isolated = record_residual(h, TEXTS, layers=[0, 1])
    for L in (0, 1):
        torch.testing.assert_close(isolated[L], got[L], atol=0, rtol=0)
    # skip_bos masks and zeroes the first real token for both right and left padding
    nb = record_residual(h, TEXTS, layers=[1], skip_bos=True)
    assert not bool(nb["mask"][:, 0].any())
    assert int(nb["mask"].sum()) == int(got["mask"].sum()) - len(TEXTS)
    assert bool((nb[1][:, 0] == 0).all())
    torch.testing.assert_close(nb[1][nb["mask"]], got[1][nb["mask"]], atol=0, rtol=0)
    h.tokenizer.padding_side = "left"
    nb_left = record_residual(h, TEXTS, layers=[1], skip_bos=True)
    assert int(nb_left["mask"].sum()) == int(nb["mask"].sum())
    # batch_size chunking parity
    chunked = record_residual(h, TEXTS, layers=[0], batch_size=1)
    torch.testing.assert_close(chunked[0], record_residual(h, TEXTS, layers=[0])[0], atol=1e-5, rtol=1e-5)


def test_record_residual_stop_at_layer_and_looped():
    h = tiny_looped_model(seed=0, total_ut_steps=3, n_layers=2, dtype="float64")
    r1 = record_residual(h, ["hello world"], layers=[1], ut_step=1)
    r3 = record_residual(h, ["hello world"], layers=[1], ut_step=3)
    assert float((r1[1] - r3[1]).abs().max()) > 1e-4
    with pytest.raises(IndexError):
        record_residual(h, ["hello"], layers=[5])
    with pytest.raises(ValueError, match="ut_step"):
        record_residual(h, ["hello"], layers=[0], ut_step=4)
