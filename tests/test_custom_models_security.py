"""Custom / user-uploaded models: wrap_model, source normalisation, safe-by-default loading, LoRA merging, limits.

Everything here is offline: tiny random-weight checkpoints written to ``tmp_path``, a byte-level tokenizer saved with
``tokenizers``, synthetic PEFT-format LoRA adapters. No network, no Qwen download.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import assay
from assay import cli
from assay.analysis import audit as A
from assay.analysis.causal import ablation_test
from assay.analysis.oscilloscope import inspect_neuron_oscilloscope
from assay.analysis.verify import Procedure, equality_check
from assay.core.model import (
    MAX_CHAT_TEMPLATE_CHARS,
    MAX_CONFIG_BYTES,
    apply_lora_adapter,
    load_model,
    normalize_model_source,
    validate_chat_template,
    wrap_model,
)
from assay.core.norms import residual_norms
from assay.core.testing import ByteTokenizer, tiny_config, tiny_model

TEXTS = ["The river rose over its banks today.", "A small creek feeds the lake below the hills."]
QKEY = "base_model.model.model.layers.0.self_attn.q_proj"
DKEY = "base_model.model.model.layers.1.mlp.down_proj"


# ============================================================================ fixtures
def _ckpt(tmp_path: Path, family: str = "qwen3", n_layers: int = 2, name: str = "ckpt", **kw):
    """A weight-only local checkpoint (config.json + model.safetensors, no tokenizer files) and its source handle."""
    t = tiny_model(family, n_layers=n_layers, **kw)
    d = tmp_path / name
    t.model.save_pretrained(d)
    assert (d / "model.safetensors").exists() and not (d / "tokenizer_config.json").exists()
    return d, t


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table used by byte-level BPE."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(sorted(zip(bs, map(chr, cs))))


def _tok_dir(tmp_path: Path) -> Path:
    """A real Hugging Face fast tokenizer (byte-level BPE, 260 ids, no merges) saved to disk, built offline."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for b, ch in _bytes_to_unicode().items():  # byte b -> id b + 4, as ByteTokenizer
        vocab[ch] = b + 4
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<unk>")
    d = tmp_path / "tok"
    fast.save_pretrained(d)
    return d


def _rand(*shape, seed=0, std=0.3):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * std


def _qwen_lora_tensors(r: int = 4, r_down: int | None = None) -> dict[str, torch.Tensor]:
    rd = r if r_down is None else r_down
    return {
        f"{QKEY}.lora_A.weight": _rand(r, 64, seed=1),
        f"{QKEY}.lora_B.weight": _rand(64, r, seed=2),
        f"{DKEY}.lora_A.weight": _rand(rd, 128, seed=3),
        f"{DKEY}.lora_B.weight": _rand(64, rd, seed=4),
    }


def _write_lora(d: Path, tensors: dict[str, torch.Tensor], **cfg) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    base = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "down_proj"], "bias": "none",
            "fan_in_fan_out": False, "use_rslora": False, "base_model_name_or_path": "tiny-qwen3"}
    base.update(cfg)
    (d / "adapter_config.json").write_text(json.dumps(base), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(d / "adapter_model.safetensors"))
    return d


def _expected(w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float, transpose: bool = False):
    delta = (b.double() @ a.double()) * scale
    return w.detach().double() + (delta.t() if transpose else delta)


def _no_unpickling(monkeypatch):
    """Make any torch.load (unpickling) call fail loudly; returns the list of attempted calls."""
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError("torch.load must not be called")

    monkeypatch.setattr(torch, "load", boom)
    return calls


# ============================================================================ 1. wrap_model
@pytest.mark.parametrize("family", ["qwen3", "gpt2"])
def test_wrap_model_runs_every_instrument(family):
    t = tiny_model(family, n_layers=3, d_model=32, d_mlp=64)
    ptr = next(t.model.parameters()).data_ptr()
    h = assay.wrap_model(t.model, ByteTokenizer(), name="my-finetune", meta={"note": "in memory"})
    assert h.family == t.family and h.n_layers == 3 and h.d_mlp == 64 and h.name == "my-finetune"
    assert h.device == torch.device("cpu") and h.dtype == torch.float32 and h.max_length == 512
    assert h.meta == {"note": "in memory"} and next(h.model.parameters()).data_ptr() == ptr  # used in place
    torch.testing.assert_close(h.forward(TEXTS), t.forward(TEXTS), atol=0, rtol=0)

    res = assay.audit_recipe(h, "L1 N5 +1", n_controls=2, n_mixtures=2, gen_tokens=2, run_position_split=False)
    assert res.model == "my-finetune" and math.isfinite(res.dose_audit.max_abs_ratio)
    ab = ablation_test(h, TEXTS, 1, 3, n_controls=3, mode="zero", seed=0)
    assert math.isfinite(ab.delta) and ab.n_controls == 3
    osc = inspect_neuron_oscilloscope(h, "L1 N5 +", "Wrapped models are measured like loaded ones.", max_tokens=24)
    assert osc is not None
    eq = equality_check(h, Procedure(1, (3, 7), "add", 1.0), TEXTS)
    assert eq.equal and eq.restored and eq.edit_effect > 0


def test_wrap_model_casts_only_when_asked_and_rejects_bad_modules():
    from transformers import AutoModelForCausalLM

    t = tiny_model("qwen3")
    h = wrap_model(t.model, ByteTokenizer(), dtype="float64", max_length=128)
    assert h.dtype == torch.float64 and all(p.dtype == torch.float64 for p in h.model.parameters())
    assert h.max_length == 128 and h.forward(["x"]).dtype == torch.float64
    for bad in ("not a model", object(), None):
        with pytest.raises(ValueError, match="nn.Module"):
            wrap_model(bad, ByteTokenizer())
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(tiny_config("qwen3"))
    with pytest.raises(ValueError, match="meta"):
        wrap_model(meta_model, ByteTokenizer())
    with pytest.raises(ValueError, match="parameters"):
        wrap_model(torch.nn.Sequential(), ByteTokenizer())
    with pytest.raises(ValueError, match="unknown family"):
        wrap_model(tiny_model("qwen3").model, ByteTokenizer(), family="no-such-family")
    with pytest.raises(ValueError, match="max_length"):
        wrap_model(tiny_model("qwen3").model, ByteTokenizer(), max_length=0)


# ============================================================================ 2. normalize_model_source
def test_normalize_accepts_hub_ids_canonical_urls_and_local_dirs(tmp_path):
    assert normalize_model_source("owner/repo") == ("owner/repo", None, False)
    assert normalize_model_source("Qwen/Qwen3-0.6B", revision="main") == ("Qwen/Qwen3-0.6B", "main", False)
    assert normalize_model_source("gpt2") == ("gpt2", None, False)
    assert normalize_model_source("https://huggingface.co/owner/repo") == ("owner/repo", None, False)
    assert normalize_model_source("https://huggingface.co/owner/repo/") == ("owner/repo", None, False)
    assert normalize_model_source("https://huggingface.co/owner/repo/tree/v1.0") == ("owner/repo", "v1.0", False)
    assert normalize_model_source("https://huggingface.co/o/r/tree/refs/pr/1") == ("o/r", "refs/pr/1", False)
    assert normalize_model_source("https://huggingface.co/o/r/tree/v1", revision="v1") == ("o/r", "v1", False)
    assert normalize_model_source("https://huggingface.co/o/r", revision="abc123") == ("o/r", "abc123", False)
    d = tmp_path / "my ckpt"
    d.mkdir()
    assert normalize_model_source(str(d)) == (str(d.resolve()), None, True)


@pytest.mark.parametrize("src", [
    "http://huggingface.co/owner/repo",
    "https://evil.com/a/b",
    "https://huggingface.co.evil.com/a/b",
    "file:///etc/passwd",
    "ftp://huggingface.co/a/b",
    "https://user:pass@huggingface.co/a/b",
    "https://huggingface.co:8443/a/b",
    "https://huggingface.co/a/b?x=1",
    "https://huggingface.co/a/b#frag",
    "https://huggingface.co/a",
    "https://huggingface.co/a/b/blob/main/model.safetensors",
    "https://huggingface.co/a/b/resolve/main/model.safetensors",
    "https://huggingface.co/datasets/a/b",
    "https://huggingface.co/a/b/tree/../x",
    "https://huggingface.co/../b",
    "https://huggingface.co/a/b%2e%2e",
    "javascript:alert(1)",
    "owner/../evil",
    "a/b/c",
    "owner/re po",
    "owner/repo\x00",
    "own\ner/repo",
    "a..b/c",
    "",
    "   ",
])
def test_normalize_rejects_unsafe_sources(src):
    with pytest.raises(ValueError):
        normalize_model_source(src)


@pytest.mark.parametrize("src", ["../escape", "./missing", "C:\\missing\\dir", "..\\up", "~/assay-no-such-dir-xyz"])
def test_normalize_rejects_missing_local_paths(src):
    with pytest.raises((FileNotFoundError, ValueError)):
        normalize_model_source(src)


def test_normalize_rejects_non_strings_single_files_and_conflicting_revisions(tmp_path):
    for bad in (None, 123, b"owner/repo", ["owner/repo"]):
        with pytest.raises(ValueError, match="string"):
            normalize_model_source(bad)
    f = tmp_path / "model.safetensors"
    f.write_bytes(b"\0" * 16)
    with pytest.raises(ValueError, match="not a single file"):
        normalize_model_source(str(f))
    with pytest.raises(ValueError, match="conflicting revision"):
        normalize_model_source("https://huggingface.co/o/r/tree/v1", revision="v2")
    with pytest.raises(ValueError, match="control"):
        normalize_model_source("o/r", revision="main\x00")


def test_load_model_rejects_arbitrary_urls_before_any_network():
    with pytest.raises(ValueError, match="arbitrary URLs are rejected"):
        load_model("https://evil.example/owner/repo", tokenizer=ByteTokenizer())
    assert cli.main(["oscilloscope", "L0 N1 +", "--model", "http://huggingface.co/a/b"]) == 1


# ============================================================================ 3. pickle refusal
def _bin_ckpt(tmp_path: Path) -> tuple[Path, object]:
    t = tiny_model("qwen3")
    d = tmp_path / "bin_ckpt"
    d.mkdir()
    t.model.config.save_pretrained(d)
    torch.save({k: v.contiguous() for k, v in t.model.state_dict().items()}, d / "pytorch_model.bin")
    return d, t


def test_pickled_weights_refused_by_default_and_loaded_only_with_allow_pickle(tmp_path, monkeypatch, capsys):
    d, t = _bin_ckpt(tmp_path)
    real_load = torch.load
    calls = _no_unpickling(monkeypatch)
    with pytest.raises(ValueError, match="refusing to load pickled"):
        load_model(str(d), tokenizer=ByteTokenizer())
    with pytest.raises(ValueError, match="refusing to load pickled"):
        load_model(str(d), tokenizer=ByteTokenizer(), use_safetensors=True)
    with pytest.raises(ValueError, match="requires allow_pickle"):
        load_model(str(d), tokenizer=ByteTokenizer(), use_safetensors=False)
    assert cli.main(["oscilloscope", "L0 N1 +", "--model", str(d), "--dtype", "float32"]) == 1
    err = capsys.readouterr().err
    assert "refusing to load pickled" in err and "Traceback" not in err
    assert cli.main(["oscilloscope", "L0 N1 +", "--model", str(d), "--allow-pickle", "--safetensors-only"]) == 2
    assert "contradict" in capsys.readouterr().err
    assert calls == []  # nothing was ever unpickled
    monkeypatch.setattr(torch, "load", real_load)

    h = load_model(str(d), tokenizer=ByteTokenizer(), allow_pickle=True, dtype="float32")
    assert h.meta["allow_pickle"] is True and h.meta["use_safetensors"] is None
    torch.testing.assert_close(h.forward(TEXTS), t.forward(TEXTS), atol=1e-5, rtol=1e-5)
    tok = _tok_dir(tmp_path)
    code = cli.main(["oscilloscope", "L1 N5 +", "--model", str(d), "--tokenizer", str(tok), "--allow-pickle",
                     "--dtype", "float32", "--max-tokens", "16", "--json"])
    out = capsys.readouterr()
    assert code == 0, out.err


def test_safetensors_default_recorded(tmp_path):
    d, _ = _ckpt(tmp_path)
    h = load_model(str(d), tokenizer=ByteTokenizer(), dtype="float32")
    assert h.meta["use_safetensors"] is True and h.meta["allow_pickle"] is False and h.meta["adapter"] is None


# ============================================================================ 4. safetensors header preflight
@pytest.mark.parametrize("damage", ["huge_header", "zero_header", "header_past_eof", "short_file"])
def test_header_bombs_fail_before_transformers_or_safetensors(damage, tmp_path, monkeypatch, capsys):
    import safetensors
    import safetensors.torch
    import transformers

    d, _ = _ckpt(tmp_path)
    st = d / "model.safetensors"
    if damage == "huge_header":
        st.write_bytes(struct.pack("<Q", 2 ** 62) + b"{}")
    elif damage == "zero_header":
        st.write_bytes(struct.pack("<Q", 0) + b"{}")
    elif damage == "header_past_eof":
        st.write_bytes(struct.pack("<Q", 4096) + b"{}")
    else:
        st.write_bytes(b"\x01\x02\x03")

    def untouched(*a, **k):
        raise AssertionError("parsed before the preflight")

    for mod, name in ((transformers.AutoConfig, "from_pretrained"), (transformers.AutoModelForCausalLM,
                      "from_pretrained"), (safetensors, "safe_open"), (safetensors.torch, "load_file")):
        monkeypatch.setattr(mod, name, untouched)
    with pytest.raises(ValueError, match="header"):
        load_model(str(d), tokenizer=ByteTokenizer())
    assert cli.main(["oscilloscope", "L0 N1 +", "--model", str(d), "--dtype", "float32"]) == 1
    err = capsys.readouterr().err
    assert "header" in err and "Traceback" not in err


def test_oversized_or_non_regular_config_refused(tmp_path):
    d, _ = _ckpt(tmp_path)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["padding"] = "x" * (MAX_CONFIG_BYTES + 1)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="byte limit"):
        load_model(str(d), tokenizer=ByteTokenizer())
    d2, _ = _ckpt(tmp_path, name="ckpt2")
    (d2 / "generation_config.json").unlink(missing_ok=True)
    (d2 / "generation_config.json").mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        load_model(str(d2), tokenizer=ByteTokenizer())


# ============================================================================ 5. silent layer truncation
@pytest.mark.parametrize("family", ["qwen3", "gpt2"])
def test_extra_layer_weights_refused_unless_max_layer(family, tmp_path):
    d, t = _ckpt(tmp_path, family, n_layers=3)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["n_layer" if family == "gpt2" else "num_hidden_layers"] = 2
    if isinstance(cfg.get("layer_types"), list):
        cfg["layer_types"] = cfg["layer_types"][:2]
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="extra decoder layer weights not declared by config.json"):
        load_model(str(d), tokenizer=ByteTokenizer(), dtype="float32")
    part = load_model(str(d), tokenizer=ByteTokenizer(), dtype="float32", max_layer=1)
    assert part.n_layers == 2 and part.truncated
    assert any(".2." in k for k in part.meta["unexpected_keys"])


def test_multimodal_keys_are_not_mistaken_for_extra_layers():
    from assay.core.model import _extra_layer_keys

    keys = ["model.visual.blocks.0.attn.qkv.weight", "vision_tower.vision_model.encoder.layers.5.mlp.fc1.weight",
            "mtp.layers.0.mlp.up_proj.weight", "model.layers.1.extra_buffer"]
    assert _extra_layer_keys(keys, 2) == []
    assert _extra_layer_keys(["model.layers.2.mlp.up_proj.weight", "transformer.h.7.attn.c_attn.weight",
                              "gpt_neox.layers.3.mlp.dense_h_to_4h.weight"], 2) == [
        "model.layers.2.mlp.up_proj.weight", "transformer.h.7.attn.c_attn.weight",
        "gpt_neox.layers.3.mlp.dense_h_to_4h.weight"]


# ============================================================================ 6. LoRA merging
@pytest.mark.parametrize("dtype,tol", [("float32", 1e-6), ("float64", 1e-12)])
def test_lora_merge_matches_formula(dtype, tol, tmp_path):
    d, t = _ckpt(tmp_path)
    tens = _qwen_lora_tensors(r=4, r_down=2)
    lora = _write_lora(tmp_path / "lora", tens, r=4, lora_alpha=8, rank_pattern={"down_proj": 2},
                       alpha_pattern={"down_proj": 3})
    base = load_model(str(d), tokenizer=ByteTokenizer(), dtype=dtype)
    h = load_model(str(d), tokenizer=ByteTokenizer(), dtype=dtype, adapter=str(lora))
    wq0 = base.model.model.layers[0].self_attn.q_proj.weight
    wd0 = base.model.model.layers[1].mlp.down_proj.weight
    want_q = _expected(wq0, tens[f"{QKEY}.lora_A.weight"], tens[f"{QKEY}.lora_B.weight"], 8 / 4)
    want_d = _expected(wd0, tens[f"{DKEY}.lora_A.weight"], tens[f"{DKEY}.lora_B.weight"], 3 / 2)
    got_q = h.model.model.layers[0].self_attn.q_proj.weight.detach().double()
    got_d = h.model.model.layers[1].mlp.down_proj.weight.detach().double()
    assert float((got_q - want_q).abs().max()) < tol and float((got_d - want_d).abs().max()) < tol
    # untouched modules are bit-identical
    torch.testing.assert_close(h.model.model.layers[0].mlp.up_proj.weight, base.model.model.layers[0].mlp.up_proj.weight,
                               atol=0, rtol=0)
    meta = h.meta["adapter"]
    assert meta["n_modules"] == 2 and meta["peft_type"] == "LORA" and meta["r"] == 4 and meta["lora_alpha"] == 8
    assert meta["source"] == str(lora.resolve()) and len(meta["sha256"]) == 64
    import hashlib

    assert meta["sha256"] == hashlib.sha256((lora / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert not torch.equal(h.forward(TEXTS), base.forward(TEXTS))


def test_lora_rslora_and_tied_embeddings(tmp_path):
    h = tiny_model("qwen3")
    assert h.adapter.tied
    tens = _qwen_lora_tensors(r=4)
    w0 = h.model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    apply_lora_adapter(h, str(_write_lora(tmp_path / "rs", tens, use_rslora=True)))
    want = _expected(w0, tens[f"{QKEY}.lora_A.weight"], tens[f"{QKEY}.lora_B.weight"], 8 / math.sqrt(4))
    assert float((h.model.model.layers[0].self_attn.q_proj.weight.detach().double() - want).abs().max()) < 1e-6
    assert h.meta["adapter"]["use_rslora"] is True

    # LoRA on the tied lm_head: the shared matrix moves once and stays tied
    emb0 = h.adapter.embed().weight.detach().clone()
    head = {"base_model.model.lm_head.lora_A.weight": _rand(2, 64, seed=8),
            "base_model.model.lm_head.lora_B.weight": _rand(260, 2, seed=9)}
    info = apply_lora_adapter(h, str(_write_lora(tmp_path / "head", head, r=2, lora_alpha=2)))
    assert h.adapter.tied and info["tied_weight_modified"] is True
    want = _expected(emb0, head["base_model.model.lm_head.lora_A.weight"],
                     head["base_model.model.lm_head.lora_B.weight"], 1.0)
    assert float((h.adapter.embed().weight.detach().double() - want).abs().max()) < 1e-6
    assert len(h.meta["adapters"]) == 2
    both = {"base_model.model.model.embed_tokens.lora_A.weight": _rand(2, 64, seed=8),
            "base_model.model.model.embed_tokens.lora_B.weight": _rand(260, 2, seed=9), **head}
    with pytest.raises(ValueError, match="same \\(tied\\) weight"):
        apply_lora_adapter(h, str(_write_lora(tmp_path / "both", both, r=2, lora_alpha=2)))


def test_lora_fan_in_fan_out_on_gpt2_conv1d(tmp_path):
    h = tiny_model("gpt2")
    key = "base_model.model.transformer.h.0.attn.c_attn"
    tens = {f"{key}.lora_A.weight": _rand(4, 64, seed=5), f"{key}.lora_B.weight": _rand(192, 4, seed=6)}
    w0 = h.model.transformer.h[0].attn.c_attn.weight.detach().clone()
    assert tuple(w0.shape) == (64, 192)
    with pytest.raises(ValueError, match="fan_in_fan_out"):  # Conv1D needs fan_in_fan_out
        apply_lora_adapter(h, str(_write_lora(tmp_path / "nofan", tens, target_modules=["c_attn"])))
    torch.testing.assert_close(h.model.transformer.h[0].attn.c_attn.weight, w0, atol=0, rtol=0)
    apply_lora_adapter(h, str(_write_lora(tmp_path / "fan", tens, target_modules=["c_attn"], fan_in_fan_out=True)))
    want = _expected(w0, tens[f"{key}.lora_A.weight"], tens[f"{key}.lora_B.weight"], 2.0, transpose=True)
    assert float((h.model.transformer.h[0].attn.c_attn.weight.detach().double() - want).abs().max()) < 1e-6
    assert h.meta["adapter"]["fan_in_fan_out"] is True


def test_lora_invalidates_dose_unit_caches_and_runs_instruments(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSAY_CACHE_DIR", str(tmp_path / "cache"))
    d, _ = _ckpt(tmp_path)
    tens = {k: v * 4 for k, v in _qwen_lora_tensors(r=4).items()}
    lora = _write_lora(tmp_path / "lora", tens)
    h = load_model(str(d), tokenizer=ByteTokenizer(), dtype="float32")
    n0 = residual_norms(h)  # memory + disk cache for the base weights
    apply_lora_adapter(h, str(lora))
    assert not any(isinstance(k, tuple) and k and k[0] == "resid_norms" for k in h._cache)
    n1 = residual_norms(h)
    assert not np.allclose(n0, n1, rtol=1e-3)
    np.testing.assert_allclose(n1, residual_norms(h, force=True), rtol=1e-6, atol=1e-6)
    h2 = load_model(str(d), tokenizer=ByteTokenizer(), dtype="float32", adapter=str(lora))
    np.testing.assert_allclose(residual_norms(h2), n1, rtol=1e-6, atol=1e-6)  # disk key includes the adapter

    res = assay.audit_recipe(h2, "L1 N5 +1", n_controls=2, n_mixtures=2, gen_tokens=2, run_position_split=False)
    assert math.isfinite(res.dose_audit.max_abs_ratio)
    eq = equality_check(h2, Procedure(1, (3,), "add", 1.0), TEXTS)
    assert eq.equal and eq.restored


def _qproj_snapshot(h):
    return {n: p.detach().clone() for n, p in h.model.named_parameters()}


def _write_raw(d: Path, cfg: dict | None = None, tensors: dict | None = None, extra: dict[str, bytes] | None = None):
    d.mkdir(parents=True, exist_ok=True)
    if cfg is not None:
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if tensors is not None:
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(d / "adapter_model.safetensors"))
    for name, raw in (extra or {}).items():
        (d / name).write_bytes(raw)
    return d


GOOD_CFG = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none", "target_modules": ["q_proj", "down_proj"]}


def _bad_adapters():
    t = _qwen_lora_tensors()
    nan_a = dict(t)
    nan_a[f"{QKEY}.lora_A.weight"] = t[f"{QKEY}.lora_A.weight"].clone()
    nan_a[f"{QKEY}.lora_A.weight"][0, 0] = float("nan")
    inf_b = dict(t)
    inf_b[f"{DKEY}.lora_B.weight"] = t[f"{DKEY}.lora_B.weight"].clone()
    inf_b[f"{DKEY}.lora_B.weight"][1, 1] = float("inf")
    orphan = {k: v for k, v in t.items() if k != f"{DKEY}.lora_B.weight"}
    wrong_shape = dict(t)
    wrong_shape[f"{QKEY}.lora_B.weight"] = _rand(32, 4)
    wrong_rank = dict(t)
    wrong_rank[f"{QKEY}.lora_A.weight"] = _rand(3, 64)
    wrong_rank[f"{QKEY}.lora_B.weight"] = _rand(64, 3)
    missing_mod = {**t, "base_model.model.model.layers.7.self_attn.q_proj.lora_A.weight": _rand(4, 64),
                   "base_model.model.model.layers.7.self_attn.q_proj.lora_B.weight": _rand(64, 4)}
    dunder = {**t, "base_model.model.model.__class__.lora_A.weight": _rand(4, 64),
              "base_model.model.model.__class__.lora_B.weight": _rand(64, 4)}
    one_d = dict(t)
    one_d[f"{QKEY}.lora_A.weight"] = _rand(4)
    big_cfg = dict(GOOD_CFG, padding="x" * (MAX_CONFIG_BYTES + 1))
    return {
        "pickle_bin": (None, None, {"adapter_model.bin": b"\x80\x04not-really-a-pickle"}, "refusing pickled"),
        "nan": (GOOD_CFG, nan_a, None, "NaN or Inf"),
        "inf": (GOOD_CFG, inf_b, None, "NaN or Inf"),
        "extra_key": (GOOD_CFG, {**t, f"{QKEY}.evil_payload": _rand(2, 2)}, None, "unexpected tensor"),
        "extra_magnitude": (GOOD_CFG, {**t, f"{QKEY}.lora_magnitude_vector": _rand(64)}, None, "unexpected tensor"),
        "orphan": (GOOD_CFG, orphan, None, "orphan lora_A"),
        "dora": (dict(GOOD_CFG, use_dora=True), t, None, "DoRA"),
        "megatron": (dict(GOOD_CFG, megatron_config={"x": 1}), t, None, "Megatron"),
        "peft_type": (dict(GOOD_CFG, peft_type="IA3"), t, None, "peft_type"),
        "bias": (dict(GOOD_CFG, bias="all"), t, None, "bias"),
        "auto_mapping": (dict(GOOD_CFG, auto_mapping={"base_model_class": "Evil", "parent_library": "evil.lib"}), t,
                         None, "auto_mapping"),
        "big_config": (big_cfg, t, None, "byte limit"),
        "bad_r": (dict(GOOD_CFG, r=0), t, None, "r must be"),
        "nan_alpha": (dict(GOOD_CFG, lora_alpha=float("nan")), t, None, "lora_alpha"),
        "regex_pattern": (dict(GOOD_CFG, rank_pattern={"(a+)+$": 2}), t, None, "rank_pattern"),
        "shape": (GOOD_CFG, wrong_shape, None, "does not match the weight"),
        "rank": (GOOD_CFG, wrong_rank, None, "rank 4"),
        "missing_module": (GOOD_CFG, missing_mod, None, "does not have"),
        "dunder_path": (GOOD_CFG, dunder, None, "invalid module path"),
        "one_d": (GOOD_CFG, one_d, None, "2-D"),
        "no_config": (None, t, None, "adapter_config.json"),
    }


@pytest.mark.parametrize("case", list(_bad_adapters()))
def test_bad_adapters_refused_and_weights_untouched(case, tmp_path, monkeypatch):
    cfg, tensors, extra, match = _bad_adapters()[case]
    d = _write_raw(tmp_path / case, cfg if case != "pickle_bin" else GOOD_CFG, tensors, extra)
    h = tiny_model("qwen3")
    before = _qproj_snapshot(h)
    calls = _no_unpickling(monkeypatch)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        apply_lora_adapter(h, str(d))
    assert calls == []
    after = _qproj_snapshot(h)
    assert all(torch.equal(before[n], after[n]) for n in before)  # all-or-nothing
    assert "adapter" not in h.meta


def test_auto_mapping_allowed_only_with_trust_remote_code(tmp_path):
    cfg = dict(GOOD_CFG, auto_mapping={"base_model_class": "X", "parent_library": "x"})
    d = _write_raw(tmp_path / "am", cfg, _qwen_lora_tensors())
    h = tiny_model("qwen3")
    info = apply_lora_adapter(h, str(d), trust_remote_code=True)  # metadata only: nothing is imported or run
    assert info["n_modules"] == 2


def test_lora_adapter_header_bomb_and_cli_refusals(tmp_path, capsys):
    d = _write_raw(tmp_path / "bomb", GOOD_CFG, None, {"adapter_model.safetensors": struct.pack("<Q", 2 ** 62)})
    with pytest.raises(ValueError, match="header"):
        apply_lora_adapter(tiny_model("qwen3"), str(d))
    ckpt, _ = _ckpt(tmp_path)
    tok = _tok_dir(tmp_path)
    pk = _write_raw(tmp_path / "pk", GOOD_CFG, None, {"adapter_model.bin": b"\x80\x04junk"})
    for adapter in (d, pk):
        code = cli.main(["oscilloscope", "L1 N5 +", "--model", str(ckpt), "--tokenizer", str(tok), "--adapter",
                         str(adapter), "--dtype", "float32", "--max-tokens", "16"])
        err = capsys.readouterr().err
        assert code == 1 and "Traceback" not in err and ("header" in err or "refusing pickled" in err), err
    assert cli.main(["oscilloscope", "L1 N5 +", "--model", str(ckpt), "--adapter-revision", "v1"]) == 2
    assert "--adapter-revision needs --adapter" in capsys.readouterr().err


def test_cli_adapter_tokenizer_and_family_flags(tmp_path, capsys):
    ckpt, t = _ckpt(tmp_path)
    tok = _tok_dir(tmp_path)
    lora = _write_lora(tmp_path / "lora", _qwen_lora_tensors())
    base = ["--model", str(ckpt), "--tokenizer", str(tok), "--family", "qwen3", "--dtype", "float32"]
    code = cli.main(["audit", "L1 N5 +1", *base, "--adapter", str(lora), "--n-controls", "2", "--n-mixtures", "2",
                     "--gen-tokens", "2", "--no-position-split", "--json"])
    out = capsys.readouterr()
    assert code == 0, out.err
    assert json.loads(out.out)
    code = cli.main(["verify", "L1 N5", "--value", "1", *base, "--adapter", str(lora), "--n-controls", "0", "--json"])
    out = capsys.readouterr()
    assert code == 0, out.err
    assert json.loads(out.out)["verified"] is True
    assert cli.main(["oscilloscope", "L1 N5 +", "--model", str(ckpt), "--tokenizer", str(tok), "--family",
                     "no-such-family"]) == 2
    assert "unknown family" in capsys.readouterr().err


# ============================================================================ 7. tokenizer sources
def test_weight_only_checkpoint_with_separate_tokenizer(tmp_path):
    from transformers import PreTrainedTokenizerFast

    ckpt, t = _ckpt(tmp_path)
    tok = _tok_dir(tmp_path)
    with pytest.raises(ValueError, match="tokenizer .* is empty"):  # no tokenizer files next to the weights
        load_model(str(ckpt), dtype="float32")
    assert cli.main(["oscilloscope", "L0 N1 +", "--model", str(ckpt), "--dtype", "float32"]) == 1
    h = load_model(str(ckpt), tokenizer=str(tok), dtype="float32", family="qwen3")
    assert isinstance(h.tokenizer, PreTrainedTokenizerFast) and h.meta["tokenizer_source"] == str(tok.resolve())
    assert h.tokenizer.pad_token_id == 0 and h.family == "qwen3"
    # same ids as the byte tokenizer for ASCII text without BOS: logits agree with the source model
    ids = h.tokenizer("hello world", return_tensors="pt")["input_ids"]
    want = torch.tensor([[b + 4 for b in b"hello world"]])
    assert torch.equal(ids, want)
    torch.testing.assert_close(h.forward(want), t.forward(want), atol=1e-5, rtol=1e-5)
    h2 = load_model(str(ckpt), tokenizer=ByteTokenizer(), dtype="float32")  # object tokenizers still work
    assert isinstance(h2.tokenizer, ByteTokenizer)
    with pytest.raises(ValueError, match="arbitrary URLs"):
        load_model(str(ckpt), tokenizer="https://evil.com/a/b")
    with pytest.raises((FileNotFoundError, ValueError)):
        load_model(str(ckpt), tokenizer="../no-such-tokenizer")


# ============================================================================ 8. chat_template guard
class _Spy:
    def __init__(self):
        self.calls = 0

    def __call__(self, messages, **kw):
        self.calls += 1
        return f"<user>{messages[0]['content']}</user>"


@pytest.mark.parametrize("tpl", [
    "{{ ''.__class__.__mro__[1].__subclasses__() }}",
    "{{ cycler.__init__.__globals__.os.popen('id').read() }}",
    "{{ lipsum.__globals__['os'].system('id') }}",
    "{{ joiner.__init__.__globals__ }}",
    "{{ ''|attr('\\x5f\\x5fclass\\x5f\\x5f') }}",
    "{{ self.__init__.__globals__.__builtins__.__import__('os') }}",
    "{% for m in messages %}{{ m.content }}{% endfor %}" + " " * (MAX_CHAT_TEMPLATE_CHARS + 1),
])
def test_unsafe_chat_templates_refused_before_rendering(tpl):
    h = tiny_model("qwen3")
    spy = _Spy()
    h.tokenizer.chat_template = tpl
    h.tokenizer.apply_chat_template = spy
    with pytest.raises(ValueError, match="chat_template"):
        validate_chat_template(tpl)
    with pytest.raises(ValueError, match="chat_template"):
        A._format_prompts(h, ["Who are you?"], True)
    with pytest.raises(ValueError, match="chat_template"):
        assay.audit_recipe(h, "L1 N5 +1", n_controls=2, n_mixtures=2, gen_tokens=2, run_position_split=False,
                           use_chat_template=True)
    h.tokenizer.chat_template = {"default": "{{ messages }}", "tool_use": tpl}
    with pytest.raises(ValueError, match="chat_template"):
        A._format_prompts(h, ["Who are you?"], True)
    assert spy.calls == 0


def test_ordinary_chat_templates_still_render():
    tpl = ("{%- set ns = namespace(first=true) -%}{%- for message in messages -%}"
           "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] | trim + '<|im_end|>\\n' }}"
           "{%- endfor -%}{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}")
    assert validate_chat_template(tpl) == tpl
    h = tiny_model("qwen3")
    spy = _Spy()
    h.tokenizer.chat_template = tpl
    h.tokenizer.apply_chat_template = spy
    assert A._format_prompts(h, ["hi", "there"], True) == ["<user>hi</user>", "<user>there</user>"]
    assert spy.calls == 2
    assert A._format_prompts(h, ["hi"], False) == ["hi"] and spy.calls == 2
    for bad in (None, 5, ["x"]):
        with pytest.raises(ValueError, match="string"):
            validate_chat_template(bad)


# ============================================================================ 9. CLI text-file limits
def test_cli_text_file_limits_exit_2(tmp_path, capsys):
    big = tmp_path / "big.txt"
    big.write_bytes(b"a\n" * (cli.MAX_TEXT_FILE_BYTES // 2 + 1))
    assert big.stat().st_size > 2 * 1024 * 1024
    small = tmp_path / "small.txt"
    small.write_text("hello\nworld\n", encoding="utf-8")
    roles_big = tmp_path / "roles.json"
    roles_big.write_text(json.dumps({"a": {"pos": ["x" * (cli.MAX_TEXT_FILE_BYTES + 1)], "neg": ["y"]},
                                     "b": {"pos": ["z"], "neg": ["w"]}}), encoding="utf-8")
    cases = [
        (["--pos-file", str(big), "--neg-file", str(small)], "over the"),
        (["--pos-file", str(small), "--neg-file", str(big)], "over the"),
        (["--roles-json", str(roles_big)], "over the"),
        (["--pos-file", str(tmp_path), "--neg-file", str(small)], "not a regular file"),
        (["--roles-json", str(tmp_path)], "not a regular file"),
        (["--pos-file", str(tmp_path / "missing.txt"), "--neg-file", str(small)], "--pos-file"),
    ]
    for extra, match in cases:
        code = cli.main(["decompose", "--layer", "1", *extra, "--tiny"])
        err = capsys.readouterr().err
        assert code == 2, (extra, err)
        assert match in err and "Traceback" not in err, err
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert cli.main(["decompose", "--layer", "1", "--roles-json", str(bad_json), "--tiny"]) == 2
    assert "not valid JSON" in capsys.readouterr().err


# ============================================================================ 10. Fable C1-C3 & NB security regressions
def test_lora_fan_in_fan_out_mismatch_refused_on_square_layers(tmp_path):
    # C1: square Linear with fan_in_fan_out=True and square GPT-2 Conv1D with fan_in_fan_out=False must refuse
    h_q = tiny_model("qwen3", seed=0, n_layers=2, d_model=64, d_mlp=128, dtype="float64")
    A = torch.randn(4, 64, dtype=torch.float64) * 0.1
    B = torch.randn(64, 4, dtype=torch.float64) * 0.1
    bad_lin = _write_lora(
        tmp_path / "bad_lin",
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
         "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B},
        fan_in_fan_out=True,
    )
    with pytest.raises(ValueError, match="fan_in_fan_out"):
        apply_lora_adapter(h_q, str(bad_lin))

    h_g = tiny_model("gpt2", seed=0, n_layers=2, d_model=64, d_mlp=128, dtype="float64")
    bad_c1d = _write_lora(
        tmp_path / "bad_c1d",
        {"base_model.model.transformer.h.0.attn.c_proj.lora_A.weight": A,
         "base_model.model.transformer.h.0.attn.c_proj.lora_B.weight": B},
        fan_in_fan_out=False,
    )
    with pytest.raises(ValueError, match="fan_in_fan_out"):
        apply_lora_adapter(h_g, str(bad_c1d))


def test_lora_duplicate_module_spellings_and_fp16_overflow_refused(tmp_path):
    # C2: both base_model.model.<mod> and <mod> in one safetensors file must raise instead of dropping one
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=64, d_mlp=128, dtype="float32")
    A = torch.randn(4, 64, dtype=torch.float32) * 0.1
    B = torch.randn(64, 4, dtype=torch.float32) * 0.1
    dup = _write_lora(
        tmp_path / "dup",
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
         "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
         "model.layers.0.self_attn.q_proj.lora_A.weight": A * 2,
         "model.layers.0.self_attn.q_proj.lora_B.weight": B * 2},
    )
    with pytest.raises(ValueError, match="duplicate lora_"):
        apply_lora_adapter(h, str(dup))

    # NB2: finite float64 update that overflows float16 must refuse atomically without writing inf
    h16 = tiny_model("qwen3", seed=0, n_layers=2, d_model=64, d_mlp=128, dtype="float16")
    before = h16.model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    huge = _write_lora(
        tmp_path / "huge16",
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(4, 64, dtype=torch.float32) * 1e4,
         "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(64, 4, dtype=torch.float32) * 1e4},
        lora_alpha=16,
    )
    with pytest.raises(ValueError, match="overflows"):
        apply_lora_adapter(h16, str(huge))
    assert torch.equal(h16.model.model.layers[0].self_attn.q_proj.weight, before)


def test_unc_paths_bad_revisions_wrap_immutability_and_tiny_conflicts(capsys):
    # C3: UNC network paths refused
    for unc in (r"\\localhost\C$\Windows", "//localhost/C$/Windows", r"\\evil.example\share\model"):
        with pytest.raises(ValueError, match="UNC"):
            normalize_model_source(unc)
    # NB1: explicit revision traversal refused
    for bad_rev in ("../../../outside_ref", "main/../evil", "a b", ".."):
        with pytest.raises(ValueError, match="invalid revision"):
            normalize_model_source("owner/repo", revision=bad_rev)
    # NB4: failed wrap_model with bad family does not mutate model dtype
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    with pytest.raises(ValueError, match="unknown family"):
        wrap_model(h.model, h.tokenizer, family="no-such-family", dtype="float64")
    assert next(h.model.parameters()).dtype == torch.float32
    # NB6: conflicting flags rejected even under --tiny
    assert cli.main(["oscilloscope", "L1 N5 +", "--tiny", "--safetensors-only", "--allow-pickle"]) == 2
    assert "contradict" in capsys.readouterr().err
