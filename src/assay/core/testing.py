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
    "HybridRecurrentCache",
    "tiny_config",
    "tiny_model",
    "tiny_looped_model",
    "tiny_hybrid_model",
    "tiny_moe_model",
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


class HybridRecurrentCache:
    """Mutable per-layer FP32 recurrent-state + KV cache for hybrid recurrent/attention models."""

    def __init__(
        self,
        *,
        recurrent_states: dict[int, torch.Tensor] | None = None,
        log_decays: dict[int, torch.Tensor] | None = None,
        write_gates: dict[int, torch.Tensor] | None = None,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        seq_len: int = 0,
    ) -> None:
        self.recurrent_states: dict[int, torch.Tensor] = {} if recurrent_states is None else dict(recurrent_states)
        self.log_decays: dict[int, torch.Tensor] = {} if log_decays is None else dict(log_decays)
        self.write_gates: dict[int, torch.Tensor] = {} if write_gates is None else dict(write_gates)
        self.kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {} if kv_cache is None else dict(kv_cache)
        self.seq_len: int = int(seq_len)

    def get_seq_length(self) -> int:
        return self.seq_len

    def clone(self) -> HybridRecurrentCache:
        return HybridRecurrentCache(
            recurrent_states={k: v.detach().clone().to(dtype=torch.float32) for k, v in self.recurrent_states.items()},
            log_decays={k: v.detach().clone().to(dtype=torch.float32) for k, v in self.log_decays.items()},
            write_gates={k: v.detach().clone().to(dtype=torch.float32) for k, v in self.write_gates.items()},
            kv_cache={k: (kv[0].detach().clone(), kv[1].detach().clone()) for k, kv in self.kv_cache.items()},
            seq_len=self.seq_len,
        )


def tiny_hybrid_model(
    seed: int = 0,
    *,
    n_layers: int = 4,
    d_model: int = 32,
    d_mlp: int = 64,
    n_heads: int = 4,
    state_dim: int = 8,
    hc_count: int = 4,
    top_k_attn: int | None = 4,
    vocab_size: int = ByteTokenizer.vocab_size,
    dtype: str | torch.dtype = "float32",
) -> ModelHandle:
    """Deterministic tiny hybrid causal LM: linear-recurrent state layers, sparse attention, and multi-lane residuals.

    Even layers run gated FP32 linear-recurrent state updates ``S_t = exp(g_t) * S_{t-1} + beta_t * k_t v_t^T``;
    odd layers run causal multi-head attention with optional top-K sparse key selection. All layers read/write a
    ``hc_count``-lane residual stream via hookable ``lane_gate`` modules.
    """
    for val, name, lo in (
        (n_layers, "n_layers", 1),
        (d_model, "d_model", 4),
        (d_mlp, "d_mlp", 4),
        (n_heads, "n_heads", 1),
        (state_dim, "state_dim", 2),
        (hc_count, "hc_count", 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")
    if d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
    if top_k_attn is not None and (isinstance(top_k_attn, bool) or not isinstance(top_k_attn, int) or top_k_attn < 1):
        raise ValueError(f"top_k_attn must be a positive integer or None, got {top_k_attn!r}")

    dt = resolve_dtype(dtype)
    head_dim = d_model // n_heads
    g = torch.Generator().manual_seed(seed)

    def _lin(i: int, o: int, scale: float = 0.22) -> nn.Linear:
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

    class _LinearRecurrentMixer(nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.num_heads = n_heads
            self.state_dim = state_dim
            self.q_proj = _lin(d_model, n_heads * state_dim)
            self.k_proj = _lin(d_model, n_heads * state_dim)
            self.v_proj = _lin(d_model, n_heads * state_dim)
            self.decay_proj = _lin(d_model, n_heads, scale=0.15)
            self.beta_proj = _lin(d_model, n_heads, scale=0.15)
            self.o_proj = _lin(n_heads * state_dim, d_model)

        def forward(
            self,
            x: torch.Tensor,
            past_cache: HybridRecurrentCache | None = None,
            next_cache: HybridRecurrentCache | None = None,
        ) -> torch.Tensor:
            B, T, _ = x.shape
            q = self.q_proj(x).view(B, T, n_heads, state_dim).float()
            k = self.k_proj(x).view(B, T, n_heads, state_dim).float()
            v = self.v_proj(x).view(B, T, n_heads, state_dim).float()
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            g_t = -torch.nn.functional.softplus(self.decay_proj(x).float()) - 0.05
            beta_t = torch.sigmoid(self.beta_proj(x).float())
            if past_cache is not None and self.layer_idx in past_cache.recurrent_states:
                state = past_cache.recurrent_states[self.layer_idx].to(device=x.device, dtype=torch.float32).clone()
            else:
                state = torch.zeros(B, n_heads, state_dim, state_dim, device=x.device, dtype=torch.float32)
            outs = []
            for t in range(T):
                dec = torch.exp(g_t[:, t]).unsqueeze(-1).unsqueeze(-1)
                wr = beta_t[:, t].unsqueeze(-1).unsqueeze(-1)
                state = dec * state + wr * (k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2))
                y_t = torch.matmul(q[:, t].unsqueeze(-2), state).squeeze(-2)
                outs.append(y_t)
            if next_cache is not None:
                next_cache.recurrent_states[self.layer_idx] = state.detach()
                next_cache.log_decays[self.layer_idx] = g_t.detach()
                next_cache.write_gates[self.layer_idx] = beta_t.detach()
            y = torch.stack(outs, dim=1).reshape(B, T, n_heads * state_dim).to(dtype=x.dtype)
            return self.o_proj(y)

    class _SparseAttn(nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.num_heads = n_heads
            self.head_dim = head_dim
            self.top_k_attn = top_k_attn
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (_lin(d_model, d_model) for _ in range(4))

        def forward(
            self,
            x: torch.Tensor,
            past_cache: HybridRecurrentCache | None = None,
            next_cache: HybridRecurrentCache | None = None,
        ) -> torch.Tensor:
            B, T, _ = x.shape
            q = self.q_proj(x).view(B, T, n_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, n_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, n_heads, head_dim).transpose(1, 2)
            if past_cache is not None and self.layer_idx in past_cache.kv_cache:
                pk, pv = past_cache.kv_cache[self.layer_idx]
                k_all = torch.cat([pk.to(device=x.device, dtype=x.dtype), k], dim=2)
                v_all = torch.cat([pv.to(device=x.device, dtype=x.dtype), v], dim=2)
                past_len = pk.shape[2]
            else:
                k_all, v_all, past_len = k, v, 0
            if next_cache is not None:
                next_cache.kv_cache[self.layer_idx] = (k_all.detach(), v_all.detach())
            T_kv = k_all.shape[2]
            scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(head_dim)
            q_pos = torch.arange(past_len, past_len + T, device=x.device)[:, None]
            k_pos = torch.arange(T_kv, device=x.device)[None, :]
            causal = k_pos > q_pos
            scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
            if self.top_k_attn is not None and T_kv > self.top_k_attn:
                k_eff = min(self.top_k_attn, T_kv)
                top_idx = torch.topk(scores, k=k_eff, dim=-1).indices
                keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_idx, True)
                scores = scores.masked_fill(~keep, float("-inf"))
            attn = torch.softmax(scores.float(), dim=-1).to(dtype=x.dtype)
            ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(B, T, d_model)
            return self.o_proj(ctx)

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

    class _LaneBlock(nn.Module):
        def __init__(self, layer_idx: int, layer_type: str):
            super().__init__()
            self.layer_idx = layer_idx
            self.layer_type = layer_type
            self.input_layernorm = _RMS(d_model)
            self.post_attention_layernorm = _RMS(d_model)
            if layer_type == "linear_recurrent":
                self.linear_attn = _LinearRecurrentMixer(layer_idx)
            else:
                self.self_attn = _SparseAttn(layer_idx)
            self.mlp = _MLP()
            self.lane_gate = nn.Identity()
            # Per-lane read/write/mixing parameters (distinct across lanes so lanes carry non-identical signal)
            rw = torch.randn(hc_count, generator=g, dtype=torch.float64) * 0.6
            rw[layer_idx % hc_count] += 0.8
            ww = torch.randn(hc_count, generator=g, dtype=torch.float64) * 0.5
            ww[layer_idx % hc_count] += 0.9
            mix = torch.eye(hc_count, dtype=torch.float64) * 0.85 + torch.full(
                (hc_count, hc_count), 0.15 / hc_count, dtype=torch.float64
            )
            self.lane_read_logits = nn.Parameter(rw)
            self.lane_write_scale = nn.Parameter(ww)
            self.lane_mix_weight = nn.Parameter(mix)

        def forward(
            self,
            x: torch.Tensor,
            lanes: torch.Tensor | None = None,
            past_cache: HybridRecurrentCache | None = None,
            next_cache: HybridRecurrentCache | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if lanes is None:
                lanes = x.unsqueeze(2).expand(-1, -1, hc_count, -1).clone()
            gated = self.lane_gate(lanes)
            read_w = torch.softmax(self.lane_read_logits, dim=0).to(dtype=gated.dtype)
            h_in = torch.einsum("c,btcd->btd", read_w, gated)
            if self.layer_type == "linear_recurrent":
                mix_out = self.linear_attn(self.input_layernorm(h_in), past_cache=past_cache, next_cache=next_cache)
            else:
                mix_out = self.self_attn(self.input_layernorm(h_in), past_cache=past_cache, next_cache=next_cache)
            h_mid = h_in + mix_out
            mlp_out = self.mlp(self.post_attention_layernorm(h_mid))
            delta = mix_out + mlp_out
            mix_m = self.lane_mix_weight.to(dtype=gated.dtype)
            mixed_lanes = torch.einsum("ij,btjd->btid", mix_m, gated)
            write_w = torch.sigmoid(self.lane_write_scale).to(dtype=gated.dtype)
            lanes_next = mixed_lanes + write_w[None, None, :, None] * delta[:, :, None, :]
            h_out = torch.einsum("c,btcd->btd", read_w, lanes_next)
            return h_out, lanes_next

    class _LaneReadout(nn.Module):
        def __init__(self):
            super().__init__()
            self.lane_gate = nn.Identity()
            w = torch.linspace(1.2, 0.4, hc_count, dtype=torch.float64)
            self.readout_logits = nn.Parameter(w)

        def forward(self, lanes: torch.Tensor) -> torch.Tensor:
            gated = self.lane_gate(lanes)
            w = torch.softmax(self.readout_logits, dim=0).to(dtype=gated.dtype)
            return torch.einsum("c,btcd->btd", w, gated)

    layer_types = ["linear_recurrent" if (i % 2 == 0) else "sparse_attention" for i in range(n_layers)]

    class _HybridInner(nn.Module):
        def __init__(self, cfg: SimpleNamespace):
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(vocab_size, d_model, dtype=torch.float64)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.randn(vocab_size, d_model, generator=g, dtype=torch.float64) * 0.3)
            self.lane_expand = nn.Parameter(torch.randn(hc_count, d_model, generator=g, dtype=torch.float64) * 0.15)
            self.layers = nn.ModuleList([_LaneBlock(i, layer_types[i]) for i in range(n_layers)])
            self.lane_readout = _LaneReadout()
            self.norm = _RMS(d_model)

        def forward(
            self,
            input_ids: torch.Tensor,
            past_key_values: HybridRecurrentCache | None = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor, HybridRecurrentCache | None]:
            h = self.embed_tokens(input_ids)
            lanes = h.unsqueeze(2) + self.lane_expand.to(dtype=h.dtype)[None, None, :, :]
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            next_cache = HybridRecurrentCache(seq_len=past_len + int(input_ids.shape[1])) if use_cache else None
            for layer in self.layers:
                h, lanes = layer(h, lanes=lanes, past_cache=past_key_values, next_cache=next_cache)
            h_final = self.norm(self.lane_readout(lanes))
            return h_final, next_cache

    class HybridForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="hybrid",
                vocab_size=vocab_size,
                hidden_size=d_model,
                intermediate_size=d_mlp,
                num_hidden_layers=n_layers,
                num_attention_heads=n_heads,
                layer_types=list(layer_types),
                hc_count=hc_count,
                state_dim=state_dim,
                top_k_attn=top_k_attn,
                max_position_embeddings=512,
            )
            self.model = _HybridInner(self.config)
            self.lm_head = _lin(d_model, vocab_size)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask=None,
            past_key_values: HybridRecurrentCache | None = None,
            use_cache: bool = False,
            **kw,
        ):
            h_final, next_cache = self.model(input_ids, past_key_values=past_key_values, use_cache=use_cache)
            return SimpleNamespace(logits=self.lm_head(h_final), past_key_values=next_cache)

    model = HybridForCausalLM().to(dt).eval()
    return wrap_model(
        model,
        ByteTokenizer(),
        name=f"tiny-hybrid-s{seed}",
        device="cpu",
        dtype=dt,
        meta={
            "tiny": True,
            "seed": seed,
            "hc_count": hc_count,
            "layer_types": list(layer_types),
            "top_k_attn": top_k_attn,
        },
    )


def tiny_moe_model(
    seed: int = 0,
    *,
    n_layers: int = 2,
    d_model: int = 32,
    d_expert: int = 64,
    num_experts: int = 8,
    top_k: int = 2,
    use_shared_expert: bool = True,
    vocab_size: int = ByteTokenizer.vocab_size,
    dtype: str | torch.dtype = "float32",
) -> ModelHandle:
    """Deterministic tiny top-k routed MoE causal LM (``num_experts`` SwiGLU experts + optional shared expert)."""
    for name, val, lo in (
        ("n_layers", n_layers, 1),
        ("d_model", d_model, 8),
        ("d_expert", d_expert, 8),
        ("num_experts", num_experts, 2),
        ("top_k", top_k, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed num_experts ({num_experts})")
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
            self.num_heads = 4
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (_lin(d_model, d_model) for _ in range(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            nh, hd = self.num_heads, d // self.num_heads
            q = self.q_proj(x).view(b, t, nh, hd).transpose(1, 2)
            k = self.k_proj(x).view(b, t, nh, hd).transpose(1, 2)
            v = self.v_proj(x).view(b, t, nh, hd).transpose(1, 2)
            sc = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            sc = sc.masked_fill(mask, float("-inf"))
            ctx = (torch.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(b, t, d)
            return self.o_proj(ctx)

    class _SwiGLU(nn.Module):
        def __init__(self, d_in: int, d_hid: int):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = _lin(d_in, d_hid), _lin(d_in, d_hid), _lin(d_hid, d_in)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _SparseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.gate = _lin(d_model, num_experts, scale=0.35)
            self.experts = nn.ModuleList([_SwiGLU(d_model, d_expert) for _ in range(num_experts)])
            self.shared_expert = _SwiGLU(d_model, d_expert) if use_shared_expert else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            router_logits = self.gate(x)
            probs = torch.softmax(router_logits.float(), dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(dtype=x.dtype)
            out = torch.zeros_like(x)
            for e_idx, expert in enumerate(self.experts):
                em = topk_idx == e_idx
                if bool(em.any()):
                    w_e = (topk_w * em.to(dtype=topk_w.dtype)).sum(dim=-1, keepdim=True)
                    out = out + w_e * expert(x)
            if self.shared_expert is not None:
                out = out + self.shared_expert(x)
            return out

    class _MoELayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _RMS(d_model)
            self.self_attn = _Attn()
            self.post_attention_layernorm = _RMS(d_model)
            self.mlp = _SparseMoE()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class _MoEInner(nn.Module):
        def __init__(self, cfg: SimpleNamespace):
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(vocab_size, d_model, dtype=torch.float64)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.randn(vocab_size, d_model, generator=g, dtype=torch.float64) * 0.3)
            self.layers = nn.ModuleList([_MoELayer() for _ in range(n_layers)])
            self.norm = _RMS(d_model)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return self.norm(h)

    class MoEForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="moe",
                vocab_size=vocab_size,
                hidden_size=d_model,
                intermediate_size=d_expert,
                num_hidden_layers=n_layers,
                num_attention_heads=4,
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                use_shared_expert=use_shared_expert,
                max_position_embeddings=512,
            )
            self.model = _MoEInner(self.config)
            self.lm_head = _lin(d_model, vocab_size)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, **kw):
            return SimpleNamespace(logits=self.lm_head(self.model(input_ids)))

    model = MoEForCausalLM().to(dt).eval()
    return wrap_model(
        model,
        ByteTokenizer(),
        name=f"tiny-moe-s{seed}",
        device="cpu",
        dtype=dt,
        meta={
            "tiny": True,
            "seed": seed,
            "num_experts": num_experts,
            "top_k": top_k,
            "use_shared_expert": use_shared_expert,
        },
    )
