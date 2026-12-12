"""Offline test fixtures: tiny random-weight models + a byte-level tokenizer.

    from assay.core.testing import tiny_model
    h = tiny_model("qwen3")          # ModelHandle, 2 layers, d_model=64, d_mlp=128, no network

Families: qwen2, qwen3, qwen3_5, llama, mistral, gemma, gemma2, gemma3, gpt2, gpt_neox (alias pythia), olmo.
Known HF quirk: gemma2 (eager attention) in float64 with LEFT padding yields NaN rows;
use right padding (the default) or float32 there.

Weights are drawn with a fixed seed (``seed=0``), so the same call returns the same
model. ``ByteTokenizer`` implements the subset of the HF tokenizer call interface
used by ModelHandle / Corpus / ActivationStore (``__call__``, ``encode``, ``decode``,
``batch_decode``, ``convert_ids_to_tokens``, pad/bos/eos ids, ``padding_side``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from .model import ModelHandle, resolve_dtype, wrap_model
from .registry import FAMILY_ALIASES, get_adapter

__all__ = [
    "ByteTokenizer",
    "tiny_config",
    "tiny_model",
    "tiny_looped_model",
    "tiny_transplant_pair",
    "TINY_FAMILIES",
]

TINY_FAMILIES = ("qwen2", "qwen3", "qwen3_5", "llama", "mistral", "gemma", "gemma2", "gemma3", "gpt2", "gpt_neox", "olmo")


class ByteTokenizer:
    """Byte-level tokenizer: ids 0..3 are <pad>, <s>, </s>, <unk>; byte b -> id b + 4."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    pad_token = "<pad>"
    bos_token = "<s>"
    eos_token = "</s>"
    unk_token = "<unk>"
    OFFSET = 4
    vocab_size = 256 + 4

    def __init__(self, add_bos: bool = True, model_max_length: int = 512, padding_side: str = "right") -> None:
        self.add_bos = add_bos
        self.model_max_length = model_max_length
        self.padding_side = padding_side
        self.name_or_path = "assay-byte-tokenizer"

    def __len__(self) -> int:
        return self.vocab_size

    @property
    def all_special_ids(self) -> list[int]:
        return [0, 1, 2, 3]

    @property
    def all_special_tokens(self) -> list[str]:
        return [self.pad_token, self.bos_token, self.eos_token, self.unk_token]

    def get_vocab(self) -> dict[str, int]:
        v = {t: i for i, t in enumerate(self.all_special_tokens)}
        for b in range(256):
            v[f"<0x{b:02X}>"] = b + self.OFFSET
        return v

    # ------------------------------------------------------------------ encode
    def encode(self, text: str, add_special_tokens: bool = True, **kw: Any) -> list[int]:
        ids = [b + self.OFFSET for b in text.encode("utf-8")]
        if add_special_tokens and self.add_bos:
            ids = [self.bos_token_id] + ids
        return ids

    def __call__(
        self,
        text: str | Sequence[str],
        return_tensors: str | None = None,
        padding: bool | str = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
        **kw: Any,
    ):
        from transformers import BatchEncoding

        single = isinstance(text, str)
        texts = [text] if single else list(text)
        seqs = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]
        if padding == "max_length" and max_length:
            L = max_length
        elif padding in (True, "longest") or (return_tensors and len(seqs) > 1):
            L = max((len(s) for s in seqs), default=0)
        else:
            L = None
        masks = [[1] * len(s) for s in seqs]
        if L is not None:
            for i, s in enumerate(seqs):
                pad = L - len(s)
                if pad > 0:
                    if self.padding_side == "left":
                        seqs[i] = [self.pad_token_id] * pad + s
                        masks[i] = [0] * pad + masks[i]
                    else:
                        seqs[i] = s + [self.pad_token_id] * pad
                        masks[i] = masks[i] + [0] * pad
        data: dict[str, Any] = {"input_ids": seqs}
        if return_attention_mask:
            data["attention_mask"] = masks
        if return_tensors == "pt":
            data = {k: torch.tensor(v, dtype=torch.long) for k, v in data.items()}
        elif single:
            data = {k: v[0] for k, v in data.items()}
        return BatchEncoding(data)

    # ------------------------------------------------------------------ decode
    def _ids(self, ids: Any) -> list[int]:
        if torch.is_tensor(ids):
            ids = ids.tolist()
        if isinstance(ids, int):
            return [ids]
        return [int(i) for i in ids]

    def decode(self, ids: Any, skip_special_tokens: bool = False, **kw: Any) -> str:
        out = bytearray()
        parts: list[str] = []
        for i in self._ids(ids):
            if i >= self.OFFSET:
                out.append(i - self.OFFSET)
            else:
                if not skip_special_tokens:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out = bytearray()
                    parts.append(self.all_special_tokens[i] if 0 <= i < 4 else self.unk_token)
        parts.append(out.decode("utf-8", errors="replace"))
        return "".join(parts)

    def batch_decode(self, seqs: Any, skip_special_tokens: bool = False, **kw: Any) -> list[str]:
        if torch.is_tensor(seqs):
            seqs = seqs.tolist()
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    def convert_ids_to_tokens(self, ids: Any) -> str | list[str]:
        single = isinstance(ids, int)
        toks = []
        for i in self._ids(ids):
            if i < self.OFFSET:
                toks.append(self.all_special_tokens[i] if 0 <= i < 4 else self.unk_token)
            else:
                b = i - self.OFFSET
                toks.append(chr(b) if 32 <= b < 127 else f"<0x{b:02X}>")
        return toks[0] if single else toks

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        vocab = self.get_vocab()
        single = isinstance(tokens, str)
        out = []
        for t in [tokens] if single else tokens:
            if t in vocab:
                out.append(vocab[t])
            elif len(t) == 1 and ord(t) < 256:
                out.append(ord(t) + self.OFFSET)
            else:
                out.append(self.unk_token_id)
        return out[0] if single else out


def tiny_config(
    family: str,
    n_layers: int = 2,
    d_model: int = 64,
    d_mlp: int = 128,
    vocab_size: int = ByteTokenizer.vocab_size,
    tie: bool | None = None,
    **overrides: Any,
):
    """Small HF config for ``family`` (no network)."""
    import transformers as tf

    fam = FAMILY_ALIASES.get(family, family)
    heads, kv, hd = 4, 2, d_model // 4
    common = dict(vocab_size=vocab_size, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    llama_like = dict(
        hidden_size=d_model,
        intermediate_size=d_mlp,
        num_hidden_layers=n_layers,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        max_position_embeddings=512,
        **common,
    )
    if fam == "qwen2":
        cfg = tf.Qwen2Config(tie_word_embeddings=True if tie is None else tie, **llama_like)
    elif fam == "qwen3":
        cfg = tf.Qwen3Config(head_dim=hd, tie_word_embeddings=True if tie is None else tie, **llama_like)
    elif fam == "qwen3_5":
        types = ["linear_attention" if (i + 1) % 2 else "full_attention" for i in range(n_layers)]
        cfg = tf.Qwen3_5TextConfig(
            head_dim=hd,
            layer_types=types,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=True if tie is None else tie,
            **llama_like,
        )
    elif fam == "llama":
        cfg = tf.LlamaConfig(head_dim=hd, tie_word_embeddings=False if tie is None else tie, **llama_like)
    elif fam == "mistral":
        cfg = tf.MistralConfig(head_dim=hd, tie_word_embeddings=False if tie is None else tie, **llama_like)
    elif fam == "olmo":
        cfg = tf.Olmo2Config(tie_word_embeddings=False if tie is None else tie, **llama_like)
    elif fam == "gemma":
        cfg = tf.GemmaConfig(
            head_dim=hd,
            hidden_activation="gelu_pytorch_tanh",
            tie_word_embeddings=True if tie is None else tie,
            **llama_like,
        )
    elif fam == "gemma2":
        cfg = tf.Gemma2Config(
            head_dim=hd,
            query_pre_attn_scalar=hd,
            sliding_window=64,
            final_logit_softcapping=30.0,
            attn_logit_softcapping=50.0,
            hidden_activation="gelu_pytorch_tanh",
            tie_word_embeddings=True if tie is None else tie,
            **llama_like,
        )
    elif fam == "gemma3":
        cfg = tf.Gemma3TextConfig(
            head_dim=hd,
            query_pre_attn_scalar=hd,
            sliding_window=64,
            tie_word_embeddings=True if tie is None else tie,
            **llama_like,
        )
    elif fam == "gpt2":
        cfg = tf.GPT2Config(
            n_embd=d_model,
            n_layer=n_layers,
            n_head=heads,
            n_inner=d_mlp,
            n_positions=512,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            tie_word_embeddings=True if tie is None else tie,
            **common,
        )
    elif fam == "gpt_neox":
        cfg = tf.GPTNeoXConfig(
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_hidden_layers=n_layers,
            num_attention_heads=heads,
            max_position_embeddings=512,
            use_parallel_residual=True,
            tie_word_embeddings=False if tie is None else tie,
            **common,
        )
    else:
        raise ValueError(f"no tiny config for family {family!r}; choose from {TINY_FAMILIES}")
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def tiny_model(
    family: str = "qwen3",
    seed: int = 0,
    dtype: str | torch.dtype = "float32",
    n_layers: int = 2,
    d_model: int = 64,
    d_mlp: int = 128,
    tie: bool | None = None,
    init_std: float | None = 0.2,
    **overrides: Any,
) -> ModelHandle:
    """Deterministic random-weight tiny model of ``family`` wrapped in a ModelHandle.

    ``init_std``: weights are re-drawn N(0, init_std) (norm weights left at init) so
    activations are O(1) instead of HF's tiny 0.02-std init; ``None`` keeps HF init.
    """
    from transformers import AutoModelForCausalLM

    cfg = tiny_config(family, n_layers=n_layers, d_model=d_model, d_mlp=d_mlp, tie=tie, **overrides)
    dt = resolve_dtype(dtype)
    gen_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        attn = "eager" if getattr(cfg, "model_type", "") == "gemma2" else "sdpa"
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn)
        if init_std is not None:
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.dim() >= 2:
                        p.copy_(torch.randn(p.shape, generator=g) * init_std)
                    elif "bias" in name:
                        p.copy_(torch.randn(p.shape, generator=g) * init_std * 0.1)
        model = model.to(dt)
    finally:
        torch.random.set_rng_state(gen_state)
    adapter = get_adapter(model)
    if bool(getattr(cfg, "tie_word_embeddings", False)):
        adapter.ensure_tied(True)
    fam = adapter.family
    return ModelHandle(
        model=model,
        tokenizer=ByteTokenizer(),
        name=f"tiny-{fam}-s{seed}",
        adapter=adapter,
        device=torch.device("cpu"),
        dtype=dt,
        max_length=512,
        meta={"tiny": True, "seed": seed, "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False))},
    )


def tiny_transplant_pair(
    family: str = "qwen3",
    seed: int = 0,
    n_neurons: int = 8,
    neuron_std: float = 0.6,
    attn_std: float = 0.05,
    **kw: Any,
) -> tuple[ModelHandle, ModelHandle]:
    """A tiny Base model and a synthetic "fine-tuned" Target with a known, structured diff (no network).

    Target = Base plus N(0, ``neuron_std``) noise on the gate / up / down vectors of ``n_neurons`` neurons spread over
    the middle layers, plus small N(0, ``attn_std``) noise on one layer's attention output projection. ``kw`` goes to
    :func:`tiny_model` (``n_layers``, ``d_mlp``, ``dtype``, ...). Returns ``(base, target)``; ``target.meta`` records
    the edited neurons.
    """
    base = tiny_model(family, seed=seed, **kw)
    target = tiny_model(family, seed=seed, **kw)
    target.name = base.name + "-target"
    a = target.adapter
    g = torch.Generator().manual_seed(seed + 1)
    n_l = target.n_layers
    layers = list(range(1, n_l - 1)) or list(range(n_l))
    edited = []
    with torch.no_grad():
        for j in range(int(n_neurons)):
            L = layers[j % len(layers)]
            n = int(torch.randint(target.d_mlp, (1,), generator=g))
            edited.append((L, n))
            for w in (a.w_gate(L), a.w_up(L)):
                if w is not None:
                    w[n] += (torch.randn(w.shape[1], generator=g) * neuron_std).to(w)
            wd = a.w_down(L)
            wd[:, n] += (torch.randn(wd.shape[0], generator=g) * neuron_std).to(wd)
        o = getattr(a.layer(layers[0]), "self_attn", None) or getattr(a.layer(layers[0]), "attn", None)
        proj = None if o is None else (getattr(o, "o_proj", None) or getattr(o, "c_proj", None)
                                       or getattr(o, "dense", None))
        if proj is not None:
            proj.weight += (torch.randn(proj.weight.shape, generator=g) * attn_std).to(proj.weight)
    target.meta["transplant_edits"] = {"neurons": edited, "attn_layer": layers[0]}
    return base, target


def tiny_looped_model(
    seed: int = 0,
    *,
    total_ut_steps: int = 3,
    n_layers: int = 2,
    d_model: int = 32,
    d_mlp: int = 64,
    vocab_size: int = ByteTokenizer.vocab_size,
    dtype: str | torch.dtype = "float32",
) -> ModelHandle:
    """Minimal deterministic Ouro-style looped causal LM (``n_layers`` physical layers x ``total_ut_steps`` passes)."""
    if isinstance(total_ut_steps, bool) or not isinstance(total_ut_steps, int) or total_ut_steps < 1:
        raise ValueError(f"total_ut_steps must be an integer >= 1, got {total_ut_steps!r}")
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError(f"n_layers must be an integer >= 1, got {n_layers!r}")
    dt = resolve_dtype(dtype)
    g = torch.Generator().manual_seed(seed)

    def _lin(i: int, o: int, scale: float = 0.25) -> nn.Linear:
        m = nn.Linear(i, o, bias=False, dtype=torch.float64)
        with torch.no_grad():
            m.weight.copy_(torch.randn(o, i, generator=g, dtype=torch.float64) * scale)
        return m

    class _RMS(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.weight * x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (_lin(d_model, d_model) for _ in range(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            t = x.shape[1]
            sc = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            sc = sc.masked_fill(mask, float("-inf"))
            return self.o_proj(torch.softmax(sc, -1) @ v)

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = (
                _lin(d_model, d_mlp),
                _lin(d_model, d_mlp),
                _lin(d_mlp, d_model),
            )
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = _Attn(), _MLP()
            self.input_layernorm, self.input_layernorm_2 = _RMS(d_model), _RMS(d_model)
            self.post_attention_layernorm, self.post_attention_layernorm_2 = _RMS(d_model), _RMS(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.input_layernorm_2(self.self_attn(self.input_layernorm(x)))
            x = x + self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(x)))
            return x

    class _OuroInner(nn.Module):
        def __init__(self, cfg: SimpleNamespace):
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(vocab_size, d_model, dtype=torch.float64)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.randn(vocab_size, d_model, generator=g, dtype=torch.float64) * 0.3)
            self.layers = nn.ModuleList([_Layer() for _ in range(n_layers)])
            self.norm = _RMS(d_model)
            self.early_exit_gate = _lin(d_model, 1)

        def forward(self, input_ids: torch.Tensor):
            h = self.embed_tokens(input_ids)
            hs_list, gates = [], []
            for _ in range(self.config.total_ut_steps):
                for layer in self.layers:
                    h = layer(h)
                h = self.norm(h)
                hs_list.append(h)
                gates.append(self.early_exit_gate(h))
            return h, hs_list, gates

    class OuroForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="ouro",
                total_ut_steps=total_ut_steps,
                vocab_size=vocab_size,
                hidden_size=d_model,
                num_attention_heads=1,
                max_position_embeddings=512,
            )
            self.model = _OuroInner(self.config)
            self.lm_head = _lin(d_model, vocab_size)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, exit_at_step=None, **kw):
            h, hs_list, _ = self.model(input_ids)
            sel_h = hs_list[exit_at_step] if exit_at_step is not None else h
            return SimpleNamespace(logits=self.lm_head(sel_h))

    model = OuroForCausalLM().to(dt).eval()
    return wrap_model(
        model,
        ByteTokenizer(),
        name=f"tiny-ouro-s{seed}",
        device="cpu",
        dtype=dt,
        meta={"tiny": True, "seed": seed, "total_ut_steps": total_ut_steps},
    )
