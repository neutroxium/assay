"""Model-family adapters.

An :class:`Adapter` answers "where does X live?" for one loaded causal LM:
decoder layers, the MLP of each layer, the MLP output projection (``down_proj``
or equivalent) whose *input* is the neuron activation vector, the MLP input
weights, the final norm, the unembedding (``lm_head``) and the token embedding.

Canonical weight shapes returned by the adapter (regardless of whether the
family stores them as ``nn.Linear`` or GPT-2 style ``Conv1D``)::

    w_gate(layer) -> Tensor[d_mlp, d_model] or None (non-gated MLP)
    w_up(layer)   -> Tensor[d_mlp, d_model]
    w_down(layer) -> Tensor[d_model, d_mlp]

The neuron activation at layer L is the input of ``down_proj(L)``:

* gated families (Qwen3, Qwen3.5, Llama, Mistral, Gemma2/3, OLMo):
  ``act_fn(gate_proj(x)) * up_proj(x)``
* GPT-2 / GPT-NeoX (Pythia): ``act(c_fc(x))`` / ``act(dense_h_to_4h(x))``

so that the MLP output is ``W_down @ a (+ b_down)`` and neuron ``n`` writes
``a[n] * W_down[:, n]`` into the residual stream (for Gemma, followed by the
post-feedforward RMSNorm).

Detection is automatic (:func:`get_adapter`) from the model class name /
``config.model_type``, with a structural fallback for unknown llama-like models.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

__all__ = [
    "FamilySpec",
    "Adapter",
    "FAMILIES",
    "FAMILY_ALIASES",
    "get_adapter",
    "detect_family",
    "register_family",
]


@dataclass(frozen=True)
class FamilySpec:
    """Attribute paths (dotted, relative to the causal-LM module) for a family.

    Each ``*_paths`` entry is a tuple of candidates; the first that resolves wins.
    """

    name: str
    layers_paths: tuple[str, ...]
    mlp_attr: str
    down_attr: str
    up_attr: str
    gate_attr: str | None
    act_attr: str
    norm_paths: tuple[str, ...]
    embed_paths: tuple[str, ...]
    lm_head_paths: tuple[str, ...]
    conv1d: bool = False          # GPT-2 Conv1D: weight stored as [in, out]
    gated: bool = True
    parallel_residual: bool = False
    post_mlp_norm_attr: str | None = None   # Gemma2/3 post_feedforward_layernorm
    attn_attr: str = "self_attn"
    o_proj_attr: str = "o_proj"
    post_attn_norm_attr: str | None = None  # Gemma2/3 / OLMo2/3 post_attention_layernorm, Ouro input_layernorm_2
    model_types: tuple[str, ...] = ()
    class_prefixes: tuple[str, ...] = ()


_LLAMA_LIKE = dict(
    layers_paths=("model.layers", "model.language_model.layers", "language_model.model.layers"),
    mlp_attr="mlp",
    down_attr="down_proj",
    up_attr="up_proj",
    gate_attr="gate_proj",
    act_attr="act_fn",
    norm_paths=("model.norm", "model.language_model.norm", "language_model.model.norm"),
    embed_paths=(
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "language_model.model.embed_tokens",
    ),
    lm_head_paths=("lm_head", "language_model.lm_head"),
)

FAMILIES: dict[str, FamilySpec] = {}


def register_family(spec: FamilySpec) -> FamilySpec:
    """Register (or override) a family spec. Later registrations win."""
    FAMILIES[spec.name] = spec
    return spec


register_family(FamilySpec(name="qwen3", model_types=("qwen3",), class_prefixes=("Qwen3For",), **_LLAMA_LIKE))
register_family(
    FamilySpec(
        name="qwen3_5",
        model_types=("qwen3_5", "qwen3_5_text"),
        class_prefixes=("Qwen3_5For",),
        **_LLAMA_LIKE,
    )
)
register_family(FamilySpec(name="qwen2", model_types=("qwen2",), class_prefixes=("Qwen2For",), **_LLAMA_LIKE))
register_family(FamilySpec(name="llama", model_types=("llama",), class_prefixes=("LlamaFor",), **_LLAMA_LIKE))
register_family(FamilySpec(name="mistral", model_types=("mistral",), class_prefixes=("MistralFor",), **_LLAMA_LIKE))
register_family(
    FamilySpec(
        name="olmo",
        model_types=("olmo", "olmo2", "olmo3"),
        class_prefixes=("OlmoFor", "Olmo2For", "Olmo3For"),
        post_mlp_norm_attr="post_feedforward_layernorm",  # OLMo2/3 only; absent on OLMo v1
        post_attn_norm_attr="post_attention_layernorm",   # OLMo2/3 only (pre-MLP on OLMo v1)
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="ouro",
        model_types=("ouro",),
        class_prefixes=("OuroFor",),
        post_mlp_norm_attr="post_attention_layernorm_2",
        post_attn_norm_attr="input_layernorm_2",
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="hybrid",
        model_types=("hybrid", "jamba", "falcon_h1", "mamba", "mamba2"),
        class_prefixes=("HybridFor", "JambaFor", "FalconH1For", "MambaFor", "Mamba2For"),
        layers_paths=(
            "model.layers",
            "backbone.layers",
            "model.language_model.layers",
            "language_model.model.layers",
        ),
        mlp_attr="mlp",
        down_attr="down_proj",
        up_attr="up_proj",
        gate_attr="gate_proj",
        act_attr="act_fn",
        norm_paths=(
            "model.norm",
            "backbone.norm_f",
            "model.language_model.norm",
            "language_model.model.norm",
        ),
        embed_paths=(
            "model.embed_tokens",
            "backbone.embeddings",
            "model.language_model.embed_tokens",
            "language_model.model.embed_tokens",
        ),
        lm_head_paths=("lm_head", "language_model.lm_head"),
    )
)
register_family(
    FamilySpec(
        name="moe",
        model_types=("moe", "qwen2_moe", "qwen3_moe", "mixtral", "olmoe", "deepseek_v2", "deepseek_v3"),
        class_prefixes=(
            "MoEFor",
            "Qwen2MoeFor",
            "Qwen3MoeFor",
            "MixtralFor",
            "OlmoeFor",
            "DeepseekV2For",
            "DeepseekV3For",
        ),
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="gemma",
        model_types=("gemma",),
        class_prefixes=("GemmaFor",),
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="gemma2",
        model_types=("gemma2",),
        class_prefixes=("Gemma2For",),
        post_mlp_norm_attr="post_feedforward_layernorm",
        post_attn_norm_attr="post_attention_layernorm",
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="gemma3",
        model_types=("gemma3", "gemma3_text"),
        class_prefixes=("Gemma3For",),
        post_mlp_norm_attr="post_feedforward_layernorm",
        post_attn_norm_attr="post_attention_layernorm",
        **_LLAMA_LIKE,
    )
)
register_family(
    FamilySpec(
        name="gpt2",
        model_types=("gpt2",),
        class_prefixes=("GPT2",),
        layers_paths=("transformer.h",),
        mlp_attr="mlp",
        down_attr="c_proj",
        up_attr="c_fc",
        gate_attr=None,
        act_attr="act",
        norm_paths=("transformer.ln_f",),
        embed_paths=("transformer.wte",),
        lm_head_paths=("lm_head",),
        conv1d=True,
        gated=False,
        attn_attr="attn",
        o_proj_attr="c_proj",
    )
)
register_family(
    FamilySpec(
        name="gpt_neox",
        model_types=("gpt_neox",),
        class_prefixes=("GPTNeoX",),
        layers_paths=("gpt_neox.layers",),
        mlp_attr="mlp",
        down_attr="dense_4h_to_h",
        up_attr="dense_h_to_4h",
        gate_attr=None,
        act_attr="act",
        norm_paths=("gpt_neox.final_layer_norm",),
        embed_paths=("gpt_neox.embed_in",),
        lm_head_paths=("lm_head", "embed_out"),
        gated=False,
        parallel_residual=True,  # actual value read from config at runtime
        attn_attr="attention",
        o_proj_attr="dense",
    )
)

# aliases accepted by detect_family / tiny_model / get_adapter
FAMILY_ALIASES = {
    "pythia": "gpt_neox",
    "neox": "gpt_neox",
    "gptneox": "gpt_neox",
    "qwen2.5": "qwen2",
    "qwen2_5": "qwen2",
    "qwen25": "qwen2",
    "qwen3.5": "qwen3_5",
    "qwen35": "qwen3_5",
    "llama2": "llama",
    "llama3": "llama",
    "llama3.1": "llama",
    "llama3.2": "llama",
    "llama3_1": "llama",
    "llama3_2": "llama",
    "smollm": "llama",
    "smollm2": "llama",
    "smollm3": "llama",
    "deepseek": "llama",
    "yi": "llama",
    "olmo2": "olmo",
    "olmo3": "olmo",
    "gemma3_text": "gemma3",
    "qwen3_5_text": "qwen3_5",
    "mamba": "hybrid",
    "mamba2": "hybrid",
    "jamba": "hybrid",
    "falcon_h1": "hybrid",
}


def _resolve(root: nn.Module, path: str) -> Any:
    obj: Any = root
    for part in path.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


def _first(root: nn.Module, paths: tuple[str, ...]) -> tuple[str, Any] | tuple[None, None]:
    for p in paths:
        obj = _resolve(root, p)
        if obj is not None:
            return p, obj
    return None, None


def detect_family(model: nn.Module) -> str:
    """Return the registered family name for a causal-LM module.

    Order: class-name prefix, then ``config.model_type``, then a structural probe
    (``model.layers[i].mlp.{gate,up,down}_proj`` -> "llama").
    """
    cls = type(model).__name__
    for spec in FAMILIES.values():
        if any(cls.startswith(p) for p in spec.class_prefixes):
            return spec.name
    cfg = getattr(model, "config", None)
    mt = getattr(cfg, "model_type", None)
    if mt:
        mt_s = str(mt)
        mt_norm = FAMILY_ALIASES.get(mt_s, FAMILY_ALIASES.get(mt_s.lower(), mt_s.lower()))
        for spec in FAMILIES.values():
            if mt_norm == spec.name or mt_norm in spec.model_types or mt_s == spec.name or mt_s in spec.model_types:
                return spec.name
    # structural fallback: prefer specs whose post-MLP norm matches, then "llama" for generic gated llama-like blocks
    post_norm_matches: list[str] = []
    plain_matches: list[str] = []
    for name, spec in FAMILIES.items():
        _, layers = _first(model, spec.layers_paths)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            mlp = getattr(layers[0], spec.mlp_attr, None)
            if mlp is not None and hasattr(mlp, spec.down_attr) and hasattr(mlp, spec.up_attr):
                if spec.gate_attr is None or hasattr(mlp, spec.gate_attr):
                    if spec.post_mlp_norm_attr and getattr(layers[0], spec.post_mlp_norm_attr, None) is not None:
                        post_norm_matches.append(name)
                    elif spec.post_mlp_norm_attr is None:
                        plain_matches.append(name)
    if post_norm_matches:
        return post_norm_matches[0]
    if "llama" in plain_matches:
        return "llama"
    if plain_matches:
        return plain_matches[0]
    raise ValueError(
        f"Unsupported model class {cls} (model_type={mt!r}). "
        f"Known families: {sorted(FAMILIES)}. Register one with assay.core.registry.register_family."
    )


@dataclass
class Adapter:
    """Resolved family adapter bound to one model instance."""

    spec: FamilySpec
    model: nn.Module
    layers_path: str = ""
    _layers: nn.ModuleList | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        path, layers = _first(self.model, self.spec.layers_paths)
        if layers is None:
            raise ValueError(f"Could not find decoder layers for family {self.spec.name} in {type(self.model).__name__}")
        self.layers_path = path
        self._layers = layers

    # ------------------------------------------------------------------ basics
    @property
    def family(self) -> str:
        return self.spec.name

    @property
    def gated(self) -> bool:
        return self.spec.gated

    @property
    def conv1d(self) -> bool:
        return self.spec.conv1d

    @property
    def config(self) -> Any:
        return getattr(self.model, "config", None)

    @property
    def text_config(self) -> Any:
        cfg = self.config
        return getattr(cfg, "text_config", None) or cfg

    @property
    def parallel_residual(self) -> bool:
        if self.spec.name == "gpt_neox":
            return bool(getattr(self.text_config, "use_parallel_residual", True))
        return self.spec.parallel_residual

    @property
    def has_post_mlp_norm(self) -> bool:
        a = self.spec.post_mlp_norm_attr
        return a is not None and getattr(self.layers()[0], a, None) is not None

    @property
    def loop_steps(self) -> int:
        """Recurrent passes through ``layers`` per forward (1 for standard transformers; e.g. 4 for Ouro LoopLM)."""
        v = getattr(self.text_config, "total_ut_steps", None)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            return 1
        return int(v)

    def layers(self) -> nn.ModuleList:
        assert self._layers is not None
        return self._layers

    @property
    def n_layers(self) -> int:
        return len(self.layers())

    def layer(self, i: int) -> nn.Module:
        return self.layers()[i]

    def mlp(self, i: int) -> nn.Module:
        lay = self.layer(i)
        m = getattr(lay, self.spec.mlp_attr, None)
        if m is not None:
            return m
        for alt in ("block_sparse_moe", "feed_forward"):
            m = getattr(lay, alt, None)
            if m is not None:
                return m
        raise AttributeError(f"layer {i} of family {self.family!r} has no MLP module {self.spec.mlp_attr!r}")

    def has_dense_mlp(self, i: int = 0) -> bool:
        """True iff layer ``i`` exposes a dense MLP output projection module (not a routed MoE block)."""
        try:
            m = self.mlp(i)
        except AttributeError:
            return False
        down = getattr(m, self.spec.down_attr, None)
        return isinstance(down, nn.Module) and hasattr(down, "weight") and down.weight.ndim == 2

    def _require_dense_mlp(self, i: int, attr: str) -> nn.Module:
        try:
            m = self.mlp(i)
        except AttributeError as exc:
            raise ValueError(
                f"layer {i} of family {self.family!r} has no dense MLP module {self.spec.mlp_attr!r} "
                "(e.g. standalone SSM / Mamba block); dense MLP projections are not supported"
            ) from exc
        proj = getattr(m, attr, None)
        if isinstance(proj, nn.Module) and hasattr(proj, "weight") and proj.weight.ndim == 2:
            return proj
        if getattr(m, "experts", None) is not None and (
            getattr(m, "gate", None) is not None or getattr(m, "router", None) is not None
        ):
            raise ValueError(
                f"layer {i} of family {self.family!r} is a routed MoE block (not a dense MLP); "
                "dense MLP projections/recipes are not supported on routed MoE layers — use assay.analysis.moe (assay moe)"
            )
        raise ValueError(
            f"layer {i} of family {self.family!r} has no dense MLP projection {self.spec.mlp_attr}.{attr}"
        )

    def down_proj(self, i: int) -> nn.Module:
        """Module whose forward *input* is the neuron activation vector [.., d_mlp]."""
        return self._require_dense_mlp(i, self.spec.down_attr)

    def up_proj(self, i: int) -> nn.Module:
        return self._require_dense_mlp(i, self.spec.up_attr)

    def gate_proj(self, i: int) -> nn.Module | None:
        if self.spec.gate_attr is None:
            return None
        return self._require_dense_mlp(i, self.spec.gate_attr)

    def act_fn(self, i: int) -> nn.Module:
        return getattr(self.mlp(i), self.spec.act_attr)

    def post_mlp_norm(self, i: int) -> nn.Module | None:
        a = self.spec.post_mlp_norm_attr
        return getattr(self.layer(i), a, None) if a else None

    # --------------------------------------------------------------- attention
    def has_attn_o_proj(self, i: int) -> bool:
        """True iff layer ``i`` has a standard attention block with an output projection."""
        attn_mod = getattr(self.layer(i), self.spec.attn_attr, None)
        return attn_mod is not None and getattr(attn_mod, self.spec.o_proj_attr, None) is not None

    def attn_layers(self) -> list[int]:
        """Layer indices that expose a standard attention output projection."""
        return [i for i in range(self.n_layers) if self.has_attn_o_proj(i)]

    def attn(self, i: int) -> nn.Module:
        """Standard attention submodule of layer ``i`` (raises ValueError on hybrid linear-attention layers)."""
        attn_mod = getattr(self.layer(i), self.spec.attn_attr, None)
        if attn_mod is None:
            raise ValueError(
                f"layer {i} of family {self.family!r} has no standard attention module {self.spec.attn_attr!r} "
                "(e.g. hybrid linear-attention layer)"
            )
        return attn_mod

    def o_proj(self, i: int) -> nn.Module:
        """Attention output projection whose forward *input* is the concatenated per-head activations."""
        if not self.has_attn_o_proj(i):
            raise ValueError(
                f"layer {i} of family {self.family!r} has no standard attention output projection "
                f"{self.spec.attn_attr}.{self.spec.o_proj_attr} (e.g. hybrid linear-attention layer)"
            )
        return getattr(getattr(self.layer(i), self.spec.attn_attr), self.spec.o_proj_attr)

    def post_attn_norm(self, i: int) -> nn.Module | None:
        """Norm applied directly to attention output before residual addition, or None."""
        a = self.spec.post_attn_norm_attr
        if not a:
            return None
        # OLMo v1 uses post_attention_layernorm as a pre-MLP norm (it lacks post_feedforward_layernorm);
        # OLMo2/3 apply post_attention_layernorm directly to the attention output.
        if self.spec.name == "olmo" and self.post_mlp_norm(i) is None:
            return None
        return getattr(self.layer(i), a, None)

    def has_post_attn_norm(self, layer: int | None = None) -> bool:
        """True if a post-attention norm is applied directly to attention output (Gemma2/3, OLMo2/3, Ouro)."""
        if layer is None:
            return any(self.post_attn_norm(i) is not None for i in range(self.n_layers))
        return self.post_attn_norm(layer) is not None

    def n_heads(self, layer: int | None = None) -> int:
        """Number of attention query heads at ``layer`` (or the first standard-attention layer)."""
        if layer is None:
            al = self.attn_layers()
            idx = al[0] if al else 0
        else:
            idx = operator.index(layer)
        attn_mod = getattr(self.layer(idx), self.spec.attn_attr, None)
        if attn_mod is not None:
            for attr in ("num_heads", "num_attention_heads", "n_head"):
                v = getattr(attn_mod, attr, None)
                if not isinstance(v, bool) and isinstance(v, int) and v >= 1:
                    return int(v)
        cfg = self.text_config
        for attr in ("num_attention_heads", "n_head", "num_heads"):
            v = getattr(cfg, attr, None)
            if not isinstance(v, bool) and isinstance(v, int) and v >= 1:
                return int(v)
        raise ValueError(f"cannot determine n_heads for family {self.family!r} at layer {idx}")

    def w_o(self, i: int) -> torch.Tensor:
        """[d_model, n_heads * head_dim] view (no copy) of the attention output projection weight."""
        w = self.o_proj(i).weight
        return w.t() if self.spec.conv1d else w

    def b_o(self, i: int) -> torch.Tensor | None:
        return getattr(self.o_proj(i), "bias", None)

    def head_dim(self, layer: int | None = None) -> int:
        """Per-head dimension derived from ``o_proj`` input width (handles ``n_heads * head_dim != d_model``)."""
        if layer is None:
            al = self.attn_layers()
            if not al:
                raise ValueError(f"family {self.family!r} has no standard attention layers with {self.spec.o_proj_attr}")
            idx = al[0]
        else:
            idx = operator.index(layer)
        in_dim = int(self.w_o(idx).shape[1])
        nh = self.n_heads(idx)
        if in_dim % nh != 0:
            raise ValueError(
                f"layer {idx} of {self.family!r}: o_proj input dim {in_dim} is not divisible by n_heads={nh}"
            )
        return in_dim // nh

    def w_o_head(self, layer: int, head: int) -> torch.Tensor:
        """[d_model, head_dim] view (no copy) of head ``head``'s output projection slice."""
        if isinstance(head, bool):
            raise TypeError(f"head index must be an int, got {type(head).__name__}")
        h_idx = operator.index(head)
        nh = self.n_heads(layer)
        if not 0 <= h_idx < nh:
            raise IndexError(f"head {h_idx} out of range [0, {nh}) at layer {layer}")
        hd = self.head_dim(layer)
        return self.w_o(layer)[:, h_idx * hd : (h_idx + 1) * hd]

    # ----------------------------------------------------------------- weights
    def _canon_in(self, mod: nn.Module) -> torch.Tensor:
        # returns [d_mlp, d_model]
        w = mod.weight
        return w.t() if self.spec.conv1d else w

    def w_gate(self, i: int) -> torch.Tensor | None:
        g = self.gate_proj(i)
        return None if g is None else self._canon_in(g)

    def w_up(self, i: int) -> torch.Tensor:
        return self._canon_in(self.up_proj(i))

    def w_down(self, i: int) -> torch.Tensor:
        """[d_model, d_mlp] view (no copy) of the output projection weight."""
        w = self.down_proj(i).weight
        return w.t() if self.spec.conv1d else w

    def b_down(self, i: int) -> torch.Tensor | None:
        return getattr(self.down_proj(i), "bias", None)

    @property
    def d_mlp(self) -> int:
        try:
            m = self.mlp(0)
        except AttributeError:
            inter = getattr(self.text_config, "intermediate_size", None)
            if not isinstance(inter, bool) and isinstance(inter, int) and inter > 0:
                return int(inter)
            return 0
        down = getattr(m, self.spec.down_attr, None)
        if isinstance(down, nn.Module) and hasattr(down, "weight") and down.weight.ndim == 2:
            return int(self.w_down(0).shape[1])
        experts = getattr(m, "experts", None)
        if isinstance(experts, nn.ModuleList) and len(experts) > 0:
            ex0 = experts[0]
            for attr in (self.spec.down_attr, "w2", "c_proj"):
                proj = getattr(ex0, attr, None)
                if proj is not None and hasattr(proj, "weight") and proj.weight.ndim == 2:
                    w = proj.weight
                    return int(w.shape[0] if self.spec.conv1d else w.shape[1])
        elif experts is not None:
            # transformers >= 5.2 packed 3D-tensor Experts modules (e.g. MixtralExperts, Qwen3MoeExperts,
            # Qwen2MoeExperts, OlmoeExperts, DeepseekV2Experts, DeepseekV3Experts)
            for attr in (self.spec.down_attr, "w2", "c_proj"):
                t = getattr(experts, attr, None)
                if torch.is_tensor(t) and t.ndim == 3:
                    return int(t.shape[2])
            gup = getattr(experts, "gate_up_proj", None)
            if torch.is_tensor(gup) and gup.ndim == 3 and int(gup.shape[1]) % 2 == 0:
                return int(gup.shape[1]) // 2
        shared = getattr(m, "shared_expert", None) or getattr(m, "shared_experts", None)
        if shared is not None and hasattr(shared, self.spec.down_attr):
            w = getattr(shared, self.spec.down_attr).weight
            return int(w.shape[0] if self.spec.conv1d else w.shape[1])
        moe_inter = getattr(self.text_config, "moe_intermediate_size", None)
        if not isinstance(moe_inter, bool) and isinstance(moe_inter, int) and moe_inter > 0:
            return int(moe_inter)
        return int(getattr(self.text_config, "intermediate_size", 0))

    @property
    def d_model(self) -> int:
        try:
            m = self.mlp(0)
        except AttributeError:
            m = None
        if m is not None:
            down = getattr(m, self.spec.down_attr, None)
            if isinstance(down, nn.Module) and hasattr(down, "weight") and down.weight.ndim == 2:
                return int(self.w_down(0).shape[0])
        emb = self.embed()
        if hasattr(emb, "weight"):
            return int(emb.weight.shape[1])
        return int(getattr(self.text_config, "hidden_size", 0))

    # ------------------------------------------------------- norm / embed / head
    def final_norm(self) -> nn.Module:
        _, m = _first(self.model, self.spec.norm_paths)
        if m is None:
            raise ValueError("final norm not found")
        return m

    def embed(self) -> nn.Module:
        _, m = _first(self.model, self.spec.embed_paths)
        if m is None:
            raise ValueError("embedding not found")
        return m

    def lm_head(self) -> nn.Module:
        _, m = _first(self.model, self.spec.lm_head_paths)
        if m is None:
            raise ValueError("lm_head not found")
        return m

    @property
    def tied(self) -> bool:
        """True if lm_head shares storage with the input embedding."""
        try:
            return self.lm_head().weight.data_ptr() == self.embed().weight.data_ptr()
        except Exception:
            return False

    def ensure_tied(self, tie: bool) -> bool:
        """If ``tie`` and the head is not yet tied, tie lm_head to the embedding.

        Returns True if weights are tied afterwards.
        """
        if tie and not self.tied:
            head, emb = self.lm_head(), self.embed()
            if head.weight.shape == emb.weight.shape:
                head.weight = emb.weight
        return self.tied

    @property
    def logit_softcap(self) -> float | None:
        v = getattr(self.text_config, "final_logit_softcapping", None)
        return float(v) if v else None

    def unembed(self, x: torch.Tensor) -> torch.Tensor:
        """final norm + lm_head (+ Gemma final-logit softcap)."""
        y = self.lm_head()(self.final_norm()(x))
        cap = self.logit_softcap
        if cap:
            y = torch.tanh(y / cap) * cap
        return y


def get_adapter(model: nn.Module, family: str | None = None) -> Adapter:
    """Build an :class:`Adapter` for ``model`` (auto-detected unless ``family`` given)."""
    if family is None:
        fam = detect_family(model)
    elif family in FAMILIES:
        fam = family
    else:
        fam = FAMILY_ALIASES.get(family, FAMILY_ALIASES.get(family.lower(), family.lower()))
    if fam not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    return Adapter(FAMILIES[fam], model)
