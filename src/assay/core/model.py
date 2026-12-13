"""Model loading and the :class:`ModelHandle` every assay module codes against.

    from assay.core.model import load_model
    h = load_model("Qwen/Qwen3-0.6B", device="cpu", dtype="auto")
    logits = h.forward(["Hello world"])          # [batch, seq, vocab]

Cache: ``ASSAY_HF_HOME`` if set, else ``HF_HOME``, else ``./hf-cache`` when that folder already exists, else the
Hugging Face default (``~/.cache/huggingface``). It is passed as an explicit ``cache_dir``; importing assay never
changes ``HF_HOME``, so a ``huggingface-cli login`` token keeps working.

``dtype="auto"`` loads float32 when the float32 weights take at most 60% of the RAM assay may plan for
(:func:`assay.core.ram.ram_gb`), else bfloat16. ``trust_remote_code`` defaults to False: checkpoint code never runs
unless you ask for it.

Your own models: ``load_model`` takes a hub id, an ``https://huggingface.co/<owner>/<repo>`` URL or a local checkpoint
directory (safetensors only unless ``allow_pickle=True``), an optional separate ``tokenizer`` source and a PEFT LoRA
``adapter`` merged in pure safetensors (:func:`apply_lora_adapter`); :func:`wrap_model` wraps a module already in
memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .registry import Adapter, get_adapter

__all__ = ["ModelHandle", "load_model", "wrap_model", "apply_lora_adapter", "normalize_model_source",
           "validate_chat_template", "default_hf_home", "default_hub_cache", "resolve_dtype", "repo_root",
           "auto_dtype", "estimate_params", "MAX_CONFIG_BYTES", "MAX_SAFETENSORS_HEADER_BYTES",
           "MAX_CHAT_TEMPLATE_CHARS", "check_text", "preflight_safetensors", "preflight_local_dir",
           "read_json", "file_sha256"]


def repo_root() -> Path:
    """Repository root for an editable/src install, else the current directory."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").exists() and (p / "src" / "assay").exists():
            return p
    return Path.cwd()


def _local_cache() -> Path | None:
    p = repo_root() / "hf-cache"
    return p if p.is_dir() else None


def default_hf_home() -> str:
    """``ASSAY_HF_HOME``, else ``HF_HOME``, else ``./hf-cache`` if it exists, else the Hugging Face default."""
    for var in ("ASSAY_HF_HOME", "HF_HOME"):
        if os.environ.get(var):
            return os.environ[var]
    local = _local_cache()
    if local is not None:
        return str(local)
    try:
        from huggingface_hub import constants

        return str(constants.HF_HOME)
    except Exception:  # noqa: BLE001 - huggingface_hub missing or broken
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def default_hub_cache() -> str:
    """The hub cache passed as ``cache_dir``: ``<home>/hub`` for the homes above (``HF_HUB_CACHE`` if set)."""
    if os.environ.get("ASSAY_HF_HOME"):
        return os.path.join(os.environ["ASSAY_HF_HOME"], "hub")
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    return os.path.join(default_hf_home(), "hub")

_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
}


def resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    if dtype is None or dtype == "auto":
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        return _DTYPES[str(dtype).lower()]
    except KeyError as e:
        raise ValueError(f"unknown dtype {dtype!r}") from e


def estimate_params(cfg: Any) -> int:
    """Parameter count of the model ``cfg`` describes: built on the meta device (no memory), else a dense formula."""
    try:
        from transformers import AutoModelForCausalLM

        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(cfg)
        return int(sum(p.numel() for p in m.parameters()))
    except Exception:  # noqa: BLE001 - unknown architecture: fall back to the dense transformer formula
        d = int(getattr(cfg, "hidden_size", 0) or 0)
        ffn = int(getattr(cfg, "intermediate_size", 0) or 4 * d)
        n_l = int(getattr(cfg, "num_hidden_layers", 0) or 0)
        vocab = int(getattr(cfg, "vocab_size", 0) or 0)
        heads = 1 if getattr(cfg, "tie_word_embeddings", False) else 2
        return heads * vocab * d + n_l * (4 * d * d + 3 * d * ffn)


def auto_dtype(n_params: int, ram: float | None = None) -> torch.dtype:
    """float32 if ``2 * bf16_gb <= 0.6 * ram_gb()`` (float32 weights fit in 60% of RAM), else bfloat16."""
    from .ram import ram_gb

    bf16_gb = 2.0 * n_params / 1e9
    return torch.float32 if 2.0 * bf16_gb <= 0.6 * (ram_gb() if ram is None else ram) else torch.bfloat16


TextsOrIds = str | Sequence[str] | torch.Tensor | dict


@dataclass
class ModelHandle:
    """A loaded causal LM plus everything assay needs to poke at its neurons.

    Fields: ``model, tokenizer, name, n_layers, d_model, d_mlp, device, adapter``
    (+ ``dtype``, ``family``, ``vocab_size``).

    The handle tracks the attention mask / cache position of the forward pass in
    flight (``h._fwd_state``) so hooks can be padding- and generation-aware.
    """

    model: nn.Module
    tokenizer: Any
    name: str
    adapter: Adapter
    device: torch.device
    dtype: torch.dtype
    max_length: int = 2048
    meta: dict = field(default_factory=dict)
    _fwd_state: dict = field(default_factory=dict, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)
    _gen_prompt_lens: torch.Tensor | None = field(default=None, repr=False)
    _state_hook: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.model.eval()
        # capture attention_mask / cache_position of every top-level forward (incl. generate)
        self._state_hook = self.model.register_forward_pre_hook(self._capture_state, with_kwargs=True)

    def close(self) -> None:
        """Remove the handle's forward-state pre-hook and clear cached forward/norm state."""
        if self._state_hook is not None:
            self._state_hook.remove()
            self._state_hook = None
        self._cache.clear()
        self._fwd_state.clear()
        self._gen_prompt_lens = None

    def __enter__(self) -> ModelHandle:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------------------------------------------------------------- metadata
    @property
    def family(self) -> str:
        return self.adapter.family

    @property
    def n_layers(self) -> int:
        return self.adapter.n_layers

    @property
    def d_model(self) -> int:
        return self.adapter.d_model

    @property
    def d_mlp(self) -> int:
        return self.adapter.d_mlp

    @property
    def n_heads(self) -> int:
        return self.adapter.n_heads()

    @property
    def head_dim(self) -> int:
        return self.adapter.head_dim()

    @property
    def vocab_size(self) -> int:
        w = getattr(self.adapter.lm_head(), "weight", None)
        return int(w.shape[0]) if w is not None else int(self.adapter.text_config.vocab_size)

    @property
    def config(self) -> Any:
        return self.adapter.text_config

    @property
    def truncated(self) -> bool:
        """True for partial models loaded with ``max_layer`` (forward logits are not predictions)."""
        return self.meta.get("max_layer") is not None

    def __repr__(self) -> str:
        return (
            f"ModelHandle(name={self.name!r}, family={self.family}, n_layers={self.n_layers}, "
            f"d_model={self.d_model}, d_mlp={self.d_mlp}, device={self.device}, dtype={self.dtype})"
        )

    def summary(self) -> dict[str, Any]:
        """Strict JSON-safe metadata and memory-footprint inspector (tied storage counted once)."""
        from .stats import json_safe

        seen: set[int] = set()
        n_params = 0
        param_bytes = 0
        for p in self.model.parameters():
            ptr = p.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            n = int(p.numel())
            n_params += n
            param_bytes += n * int(p.element_size())
        has_attn = bool(self.adapter.attn_layers())
        n_heads = self.n_heads if has_attn else None
        head_dim = self.head_dim if has_attn else None
        return json_safe(
            {
                "name": self.name,
                "family": self.family,
                "n_layers": self.n_layers,
                "d_model": self.d_model,
                "d_mlp": self.d_mlp,
                "n_heads": n_heads,
                "head_dim": head_dim,
                "vocab_size": self.vocab_size,
                "gated": self.adapter.gated,
                "tied_embeddings": self.adapter.tied,
                "has_post_attn_norm": self.adapter.has_post_attn_norm(),
                "has_post_mlp_norm": self.adapter.has_post_mlp_norm,
                "parallel_residual": self.adapter.parallel_residual,
                "loop_steps": self.adapter.loop_steps,
                "truncated": self.truncated,
                "dtype": str(self.dtype).replace("torch.", ""),
                "device": str(self.device),
                "max_length": self.max_length,
                "n_params": n_params,
                "param_bytes": param_bytes,
                "ram_mb": param_bytes / (1024.0 * 1024.0),
                "ram_gb": param_bytes / 1e9,
            }
        )

    # ------------------------------------------------------------- forward state
    def _capture_state(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0] if torch.is_tensor(args[0]) else None
        emb = kwargs.get("inputs_embeds")
        cur = None
        if ids is not None:
            cur = ids.shape[-1]
        elif emb is not None:
            cur = emb.shape[1]
        mask = kwargs.get("attention_mask")
        if mask is not None and (not torch.is_tensor(mask) or mask.dim() != 2):
            mask = None
        # transformers >= 5 generate() drops an all-ones attention_mask and passes no cache_position, so also
        # keep the KV-cache length and the position ids: hooks need the chunk's offset in the full sequence
        past_len = None
        pkv = kwargs.get("past_key_values")
        if pkv is not None and hasattr(pkv, "get_seq_length"):
            try:
                past_len = int(pkv.get_seq_length())
            except Exception:
                past_len = None
        self._fwd_state = {
            "attention_mask": mask,
            "cache_position": kwargs.get("cache_position"),
            "past_len": past_len,
            "position_ids": kwargs.get("position_ids"),
            "cur_len": cur,
        }

    # ----------------------------------------------------------------- tokenize
    def tokenize(self, texts: str | Sequence[str], max_length: int | None = None, **kw: Any):
        """Tokenize to a right-padded BatchEncoding(input_ids, attention_mask) on ``h.device``."""
        if isinstance(texts, str):
            texts = [texts]
        kw.setdefault("padding", True)
        kw.setdefault("truncation", True)
        kw.setdefault("max_length", max_length or self.max_length)
        enc = self.tokenizer(list(texts), return_tensors="pt", **kw)
        return enc.to(self.device) if hasattr(enc, "to") else {k: v.to(self.device) for k, v in enc.items()}

    def _prepare(self, inputs: TextsOrIds, attention_mask: torch.Tensor | None = None) -> dict:
        if isinstance(inputs, str) or (
            isinstance(inputs, (list, tuple)) and len(inputs) > 0 and isinstance(inputs[0], str)
        ):
            enc = self.tokenize(inputs)
            return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if torch.is_tensor(inputs):
            ids = inputs if inputs.dim() == 2 else inputs.unsqueeze(0)
            ids = ids.to(self.device)
            if attention_mask is None:
                attention_mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": attention_mask.to(self.device)}
        if hasattr(inputs, "keys"):  # BatchEncoding / dict
            ids = inputs["input_ids"].to(self.device)
            m = inputs.get("attention_mask") if hasattr(inputs, "get") else None
            if m is None:
                m = attention_mask if attention_mask is not None else torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": m.to(self.device)}
        raise TypeError(f"forward() expects texts, input_ids tensor or BatchEncoding, got {type(inputs)}")

    @staticmethod
    def position_ids_for(attention_mask: torch.Tensor) -> torch.Tensor | None:
        """Mask-derived position ids when any row is left-padded (else None: model default)."""
        if attention_mask is None or attention_mask.dim() != 2 or bool(attention_mask[:, 0].all()):
            return None
        return (attention_mask.long().cumsum(-1) - 1).clamp_min(0)

    def model_inputs(self, inputs: TextsOrIds, attention_mask: torch.Tensor | None = None) -> dict:
        """Tensors to pass to ``h.model(**...)``: input_ids, attention_mask (+ position_ids if left-padded)."""
        batch = self._prepare(inputs, attention_mask)
        pos = self.position_ids_for(batch["attention_mask"])
        if pos is not None:
            batch["position_ids"] = pos
        return batch

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        inputs: TextsOrIds,
        attention_mask: torch.Tensor | None = None,
        grad: bool = False,
        **kw: Any,
    ) -> torch.Tensor:
        """Run the model and return logits ``[batch, seq, vocab]``.

        ``inputs``: a string, list of strings (tokenized + right-padded), an
        ``input_ids`` tensor ``[batch, seq]`` or a BatchEncoding/dict.
        """
        batch = self.model_inputs(inputs, attention_mask)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.model(**batch, use_cache=False, **kw)
        return out.logits

    __call__ = forward

    def generate(self, texts: str | Sequence[str], max_new_tokens: int = 32, **kw: Any) -> list[str]:
        """Greedy (by default) generation; returns only the new text per prompt. Interventions apply."""
        if isinstance(texts, str):
            texts = [texts]
        tok = self.tokenizer
        old_side = getattr(tok, "padding_side", "right")
        try:
            tok.padding_side = "left"
            enc = self.tokenize(texts)
        finally:
            tok.padding_side = old_side
        kw.setdefault("do_sample", False)
        pad = getattr(tok, "pad_token_id", None)
        if pad is not None:
            kw.setdefault("pad_token_id", pad)
        # real prompt lengths P_b, read by PositionGate('prefix_only' | 'generation_only') during generation
        self._gen_prompt_lens = enc["attention_mask"].long().sum(dim=1)
        try:
            with torch.no_grad():
                out = self.model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    **kw,
                )
        finally:
            self._gen_prompt_lens = None
        new = out[:, enc["input_ids"].shape[1] :]
        return [tok.decode(row, skip_special_tokens=True) for row in new]

    # --------------------------------------------------------- weights / lenses
    def unembed(self, vec: torch.Tensor) -> torch.Tensor:
        """Logit lens: final norm + lm_head on ``vec[..., d_model]`` -> logits[..., vocab]."""
        if self.meta.get("drop_lm_head"):
            raise RuntimeError("unembed unavailable: model was loaded with drop_lm_head=True")
        p = next(self.model.parameters())
        with torch.no_grad():
            return self.adapter.unembed(vec.to(device=p.device, dtype=p.dtype))

    def w_in(self, layer: int) -> tuple[torch.Tensor | None, torch.Tensor]:
        """(W_gate[d_mlp, d_model] or None for non-gated MLPs, W_up[d_mlp, d_model]); views, no copy."""
        return self.adapter.w_gate(layer), self.adapter.w_up(layer)

    def w_out(self, layer: int) -> torch.Tensor:
        """W_down[d_model, d_mlp] (view). Column n is neuron n's write direction."""
        return self.adapter.w_down(layer)

    def w_o(self, layer: int) -> torch.Tensor:
        """W_o[d_model, n_heads * head_dim] (view) of the attention output projection."""
        return self.adapter.w_o(layer)

    def w_o_head(self, layer: int, head: int) -> torch.Tensor:
        """W_o_head[d_model, head_dim] (view) for attention head ``head`` at ``layer``."""
        return self.adapter.w_o_head(layer, head)

    def to_tokens(self, text: str) -> list[str]:
        ids = self.tokenizer(text)["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [self.tokenizer.decode([i]) for i in ids]


def _ensure_pad(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos = getattr(tokenizer, "eos_token", None)
        if eos is not None:
            tokenizer.pad_token = eos
    try:
        tokenizer.padding_side = "right"
    except Exception:
        pass


# ============================================================================ untrusted sources
MAX_CONFIG_BYTES = 2 * 1024 * 1024
"""Largest JSON config (config.json, adapter_config.json, tokenizer_config.json, generation_config.json) accepted."""
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
"""Largest safetensors JSON header accepted (the format's own limit); checked from the first 8 bytes only."""
MAX_CHAT_TEMPLATE_CHARS = 32_768
"""Longest tokenizer ``chat_template`` rendered."""

_HF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_HF_REV = re.compile(r"[A-Za-z0-9._/-]{1,128}")
_HF_RESERVED = frozenset({"api", "blog", "collections", "datasets", "docs", "models", "organizations", "papers",
                          "settings", "spaces"})
_CONFIG_FILES = ("config.json", "adapter_config.json", "tokenizer_config.json", "generation_config.json")
_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_URL_ERROR = "only https://huggingface.co/<owner>/<repo> URLs are accepted; arbitrary URLs are rejected"
_PICKLE_ERROR = ("refusing to load pickled .bin/.pt weights; convert to safetensors or pass allow_pickle=True / "
                 "--allow-pickle")


def _check_text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} is empty")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{what} contains control characters")
    return value


def _valid_name(seg: str) -> bool:
    return _HF_NAME.fullmatch(seg) is not None and ".." not in seg


def _valid_rev(rev: str) -> bool:
    return _HF_REV.fullmatch(rev) is not None and all(p not in ("", ".", "..") for p in rev.split("/"))


def _looks_like_path(s: str) -> bool:
    return (s in (".", "..") or s.startswith(("./", "../", ".\\", "..\\", "/", "\\", "~")) or "\\" in s
            or re.match(r"[A-Za-z]:", s) is not None)


def _normalize_url(source: str, revision: str | None) -> tuple[str, str | None, bool]:
    if any(c in source for c in "?#;") or any(c.isspace() for c in source):
        raise ValueError(_URL_ERROR)
    u = urllib.parse.urlparse(source)
    if u.scheme != "https" or u.netloc != "huggingface.co" or u.params or u.query or u.fragment:
        raise ValueError(_URL_ERROR)
    if not u.path.startswith("/"):
        raise ValueError(_URL_ERROR)
    segs = u.path[1:].split("/")
    if len(segs) > 2 and segs[-1] == "":
        segs = segs[:-1]  # one trailing slash
    if len(segs) < 2:
        raise ValueError(_URL_ERROR)
    owner, repo, rest = segs[0], segs[1], segs[2:]
    if not (_valid_name(owner) and _valid_name(repo)) or owner.lower() in _HF_RESERVED:
        raise ValueError(_URL_ERROR)
    url_rev = None
    if rest:
        if rest[0] != "tree" or len(rest) < 2:
            raise ValueError(_URL_ERROR)
        url_rev = "/".join(rest[1:])
        if not _valid_rev(url_rev):
            raise ValueError(f"invalid revision {url_rev!r} in URL")
    if url_rev is not None and revision is not None and revision != url_rev:
        raise ValueError("conflicting revision in URL and --revision")
    return f"{owner}/{repo}", (url_rev if url_rev is not None else revision), False


def normalize_model_source(source: str, *, revision: str | None = None) -> tuple[str, str | None, bool]:
    """Validate a model / tokenizer / adapter source: ``(normalized id or path, revision, is_local)``.

    Accepted: an existing local *directory* (returned resolved; UNC network paths ``\\\\`` / ``//`` are refused), a
    Hugging Face repo id (``owner/repo`` or a canonical single-segment id like ``gpt2``), or
    ``https://huggingface.co/<owner>/<repo>[/tree/<rev>]``. Other URL schemes/hosts, credentials, ports, queries,
    fragments, control characters, ``..`` segments in URLs/Hub ids/revisions, and single files are refused with
    ``ValueError``; a path-shaped source that does not exist raises ``FileNotFoundError``.
    """
    _check_text(source, "model source")
    if revision is not None:
        _check_text(revision, "revision")
        if not _valid_rev(revision):
            raise ValueError(f"invalid revision {revision!r}")
    if "://" in source:
        return _normalize_url(source, revision)
    if source.startswith(("\\\\", "//")):
        raise ValueError("UNC network paths are refused")
    p = Path(source).expanduser()
    try:
        exists = p.exists()
    except OSError:
        exists = False
    if exists:
        if not p.is_dir():
            raise ValueError("pass the checkpoint directory containing config.json and *.safetensors, not a single "
                             "file")
        return str(p.resolve()), revision, True
    if _looks_like_path(source):
        raise FileNotFoundError(f"local model directory {source!r} does not exist")
    parts = source.split("/")
    if len(parts) > 2 or not all(_valid_name(x) for x in parts):
        raise ValueError(f"{source!r} is neither an existing local directory nor a valid Hugging Face repo id "
                         "(owner/repo)")
    return source, revision, False


def _regular_file(fp: Path, what: str) -> os.stat_result:
    try:
        st = fp.stat()
    except OSError as e:
        raise ValueError(f"cannot read {what} {fp.name}: {e}") from None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{what} {fp.name} is not a regular file")
    return st


def _preflight_safetensors(fp: Path) -> None:
    """Check a .safetensors file's 8-byte header length against the file size before any library parses it."""
    size = _regular_file(fp, "weights file").st_size
    with open(fp, "rb") as f:
        head = f.read(8)
    if len(head) < 8:
        raise ValueError(f"{fp.name}: safetensors header truncated (file is {size} bytes)")
    (n,) = struct.unpack("<Q", head)
    if not 0 < n <= MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"{fp.name}: safetensors header length {n} is outside 1..{MAX_SAFETENSORS_HEADER_BYTES} "
                         "bytes; refusing a corrupt or malicious header")
    if 8 + n > size:
        raise ValueError(f"{fp.name}: safetensors header length {n} exceeds the file size {size} (truncated file)")


def _preflight_local_dir(root: Path, *, require_safetensors: bool, kind: str = "checkpoint") -> None:
    """Cheap checks on a local folder before transformers / safetensors open anything in it.

    JSON configs must be regular files of at most :data:`MAX_CONFIG_BYTES`; every ``*.safetensors`` header length
    must be in range and fit the file; a checkpoint holding only pickled weights is refused when
    ``require_safetensors``.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    for name in _CONFIG_FILES:
        fp = root / name
        if fp.exists() or fp.is_symlink():
            size = _regular_file(fp, name).st_size
            if size > MAX_CONFIG_BYTES:
                raise ValueError(f"{name} is {size} bytes, over the {MAX_CONFIG_BYTES}-byte limit")
    entries = sorted(root.iterdir())
    st_files = [fp for fp in entries if fp.suffix == ".safetensors"]
    for fp in st_files:
        _preflight_safetensors(fp)
    if kind == "checkpoint" and require_safetensors and not st_files:
        if any(fp.suffix.lower() in _PICKLE_SUFFIXES for fp in entries):
            raise ValueError(_PICKLE_ERROR)


def _read_json(fp: Path, what: str) -> dict:
    size = _regular_file(fp, what).st_size
    if size > MAX_CONFIG_BYTES:
        raise ValueError(f"{what} is {size} bytes, over the {MAX_CONFIG_BYTES}-byte limit")
    with open(fp, "rb") as f:
        raw = f.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError(f"{what} is over the {MAX_CONFIG_BYTES}-byte limit")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{what} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{what} must hold a JSON object")
    return data


_UNSAFE_TEMPLATE = ("__class__", "__mro__", "__subclasses__", "__globals__", "__builtins__", "__import__", "__init__",
                    "__getattribute__", "__dict__", "__base__", "cycler", "joiner", "lipsum", "os.popen", "os.system",
                    "subprocess", "importlib", "eval(", "exec(", "open(", "|attr", "\\x5f", "\\u005f", "\\137")


def validate_chat_template(template: str) -> str:
    """Return ``template`` if it is a plausible chat template, else raise ``ValueError``.

    Defence in depth on top of transformers' sandboxed Jinja2 environment: refuses templates longer than
    :data:`MAX_CHAT_TEMPLATE_CHARS` and any that mention Python introspection or Jinja2 globals used in template
    injection (``__class__``, ``__globals__``, ``cycler``, ``lipsum``, ``|attr``, escaped underscores, ...).
    """
    if not isinstance(template, str):
        raise ValueError(f"chat_template must be a string, got {type(template).__name__}")
    if len(template) > MAX_CHAT_TEMPLATE_CHARS:
        raise ValueError(f"chat_template is {len(template)} characters, over the {MAX_CHAT_TEMPLATE_CHARS} limit")
    low = template.lower()
    if any(bad in low for bad in _UNSAFE_TEMPLATE):
        raise ValueError("refusing unsafe chat_template containing restricted Jinja2/Python construct")
    return template


# Unexpected checkpoint keys of these sub-models are expected when a text-only LM is unwrapped from a multimodal (or
# multi-token-prediction) checkpoint; they are not extra decoder layers.
_NON_DECODER_SEGMENTS = frozenset({"visual", "vision", "vision_tower", "vision_model", "vision_encoder", "audio",
                                   "audio_tower", "audio_model", "image", "mtp", "multi_modal_projector",
                                   "mm_projector", "embed_vision", "embed_audio"})
_LAYER_KEY = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)\.")


def _extra_layer_keys(keys: Sequence[str], n_layers: int) -> list[str]:
    """Unexpected keys that belong to a decoder layer index the config does not declare (``>= n_layers``)."""
    out = []
    for k in keys:
        k = str(k)
        if any(s in _NON_DECODER_SEGMENTS for s in k.split(".")):
            continue
        m = _LAYER_KEY.search(k)
        if m is not None and int(m.group(1)) >= n_layers:
            out.append(k)
    return out


def _load_tokenizer(src: str, rev: str | None, trust_remote_code: bool, cache_dir: str | None) -> Any:
    """AutoTokenizer, refusing an empty one: transformers >= 5 builds a 1-token tokenizer from a config alone."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code, revision=rev, cache_dir=cache_dir)
    try:
        n_ids = len(tok("Hello world", add_special_tokens=False)["input_ids"])
        size = len(tok)
    except Exception:  # noqa: BLE001 - a tokenizer that cannot even encode is as unusable as an empty one
        n_ids = size = 0
    if n_ids == 0 or size < 2:
        raise ValueError(f"the tokenizer loaded from {src} is empty (no vocabulary files there); pass the tokenizer "
                         "separately with tokenizer=... / --tokenizer")
    return tok


# ============================================================================ load
def load_model(
    name_or_path: str,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype = "auto",
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    family: str | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    max_layer: int | None = None,
    drop_lm_head: bool = False,
    use_safetensors: bool | None = None,
    allow_pickle: bool = False,
    adapter: str | None = None,
    adapter_revision: str | None = None,
    **kw: Any,
) -> ModelHandle:
    """Load a causal LM (hub id, ``https://huggingface.co/...`` URL or local directory) as a :class:`ModelHandle`.

    The source goes through :func:`normalize_model_source`; a local directory is preflighted (config sizes,
    safetensors header lengths, pickle-only weights) before transformers opens it.

    Multimodal wrapper configs (e.g. Qwen3.5's ``Qwen3_5Config`` with a
    ``text_config``, Gemma3) are unwrapped to the text-only causal LM. The
    wrapper's ``tie_word_embeddings`` flag is copied onto the text config
    (otherwise the text config's default ``False`` leaves ``lm_head`` randomly
    initialised for tied checkpoints) and tying is verified after loading.

    Partial models (``max_layer``): only decoder layers ``0..max_layer`` are built and
    loaded (later layers' weights are never materialised), so e.g. an 8B model's early
    layers fit on a 12-16 GB machine and scans run faster. Activations / residuals of
    the kept layers are identical to the full model. ``h.forward`` logits of a truncated
    model are NOT the model's predictions (final norm + head applied to layer
    ``max_layer``'s output); ``h.unembed`` still works as a logit lens unless
    ``drop_lm_head=True`` (frees the head; ``h.unembed`` then raises and ``h.forward``
    returns final-normed hidden states). ``h.meta["max_layer"]`` / ``h.truncated``.
    Without ``max_layer``, a checkpoint holding weights for decoder layers its config does not declare is refused
    rather than silently truncated.

    ``dtype="auto"`` (the default) picks float32 or bfloat16 from the parameter count of the layers actually loaded
    and :func:`assay.core.ram.ram_gb` (see the module docstring); ``h.meta["dtype_auto"]`` records the choice.

    Safe by default: only safetensors weights load. ``allow_pickle=True`` lets Hugging Face fall back to pickled
    ``.bin`` weights; ``use_safetensors=False`` (forces ``.bin``) requires ``allow_pickle=True``. ``trust_remote_code``
    (default False) is passed through unchanged.

    ``tokenizer``: a tokenizer object, or a hub id / URL / local directory to load it from (default: the model
    source). ``adapter``: a PEFT LoRA adapter (hub id / URL / local directory) merged into the weights with
    :func:`apply_lora_adapter` (``adapter_revision`` selects its revision). ``h.meta`` records ``unexpected_keys``
    (checkpoint tensors the architecture did not use), ``source_dir`` (the local folder the files came from, when it
    can be resolved) and ``adapter``.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if isinstance(name_or_path, os.PathLike):
        name_or_path = os.fspath(name_or_path)
    if use_safetensors is False and not allow_pickle:
        raise ValueError("use_safetensors=False requires allow_pickle=True")
    if use_safetensors is None and not allow_pickle:
        use_safetensors = True
    if adapter is None and adapter_revision is not None:
        raise ValueError("adapter_revision given without adapter")
    src, rev, is_local = normalize_model_source(name_or_path, revision=revision)
    if is_local:
        _preflight_local_dir(Path(src), require_safetensors=bool(use_safetensors), kind="checkpoint")

    dev = torch.device(device)
    is_auto = isinstance(dtype, str) and dtype.lower() == "auto"
    dt = None if is_auto else resolve_dtype(dtype)
    cache_dir = cache_dir or default_hub_cache()
    common = dict(trust_remote_code=trust_remote_code, revision=rev, cache_dir=cache_dir)

    tok_src = tok_rev = None
    if tokenizer is None:
        tok_src, tok_rev = src, rev
    elif isinstance(tokenizer, (str, os.PathLike)):
        tok_src, tok_rev, tok_local = normalize_model_source(os.fspath(tokenizer))
        if tok_local:
            _preflight_local_dir(Path(tok_src), require_safetensors=False, kind="tokenizer")
        # load a named tokenizer first: a bad tokenizer source fails before any weights are read
        tokenizer = _load_tokenizer(tok_src, tok_rev, trust_remote_code, cache_dir)

    config = AutoConfig.from_pretrained(src, **common)
    tie = bool(getattr(config, "tie_word_embeddings", False))
    text_cfg = getattr(config, "text_config", None)
    load_cfg = config
    if text_cfg is not None and text_cfg is not config:
        # unwrap multimodal wrapper; KEEP the wrapper's tie flag
        tie = bool(getattr(config, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", False)))
        text_cfg.tie_word_embeddings = tie
        load_cfg = text_cfg

    if max_layer is not None:
        n_full = int(load_cfg.num_hidden_layers)
        if not 0 <= max_layer < n_full:
            raise ValueError(f"max_layer={max_layer} out of range for {n_full} layers")
        load_cfg.num_hidden_layers = max_layer + 1
        lt = getattr(load_cfg, "layer_types", None)
        if isinstance(lt, (list, tuple)):
            load_cfg.layer_types = list(lt)[: max_layer + 1]

    auto_note = None
    if is_auto:
        n_params = estimate_params(load_cfg)
        dt = auto_dtype(n_params)
        auto_note = {"n_params": n_params, "dtype": str(dt).replace("torch.", "")}

    if use_safetensors is not None:
        kw["use_safetensors"] = bool(use_safetensors)
    model, info = AutoModelForCausalLM.from_pretrained(
        src, config=load_cfg, dtype=dt, output_loading_info=True, **common, **kw
    )
    missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]
    if missing:
        raise RuntimeError(
            f"{len(missing)} weights were not found in the checkpoint when loading {name_or_path} "
            f"as {type(model).__name__} (e.g. {missing[:3]}); refusing to run on random weights."
        )
    unexpected = sorted(str(k) for k in (info.get("unexpected_keys") or []))
    if max_layer is None:
        n_decl = int(getattr(load_cfg, "num_hidden_layers", 0) or 0)
        extra = _extra_layer_keys(unexpected, n_decl) if n_decl > 0 else []
        if extra:
            raise RuntimeError(
                "checkpoint contains extra decoder layer weights not declared by config.json; refusing silent "
                f"truncation (pass max_layer explicitly to truncate): config declares {n_decl} layers, e.g. "
                f"{extra[:3]}"
            )
    model.to(dev)
    adapter_obj = get_adapter(model, family)
    head_missing = any("lm_head" in k for k in info.get("missing_keys", []))
    if tie or head_missing:
        if not adapter_obj.ensure_tied(True) and head_missing:
            raise RuntimeError("lm_head missing from checkpoint and could not be tied to the embedding")

    if drop_lm_head:
        if max_layer is None:
            raise ValueError("drop_lm_head=True only makes sense with max_layer")
        head_attr = "lm_head" if hasattr(model, "lm_head") else None
        if head_attr is None:
            raise ValueError("cannot drop lm_head for this family")
        setattr(model, head_attr, nn.Identity())

    if tokenizer is None:
        tokenizer = _load_tokenizer(tok_src, tok_rev, trust_remote_code, cache_dir)
    _ensure_pad(tokenizer)
    max_len = int(getattr(adapter_obj.text_config, "max_position_embeddings", 2048) or 2048)
    h = ModelHandle(
        model=model,
        tokenizer=tokenizer,
        name=str(name_or_path) if is_local else src,
        adapter=adapter_obj,
        device=dev,
        dtype=dt,
        max_length=min(max_len, 8192),
        meta={
            "tie_word_embeddings": tie,
            "revision": rev,
            "source": src,
            "config_class": type(config).__name__,
            "max_layer": max_layer,
            "drop_lm_head": drop_lm_head,
            "dtype_auto": auto_note,
            "use_safetensors": use_safetensors,
            "allow_pickle": bool(allow_pickle),
            "trust_remote_code": bool(trust_remote_code),
            "unexpected_keys": unexpected,
            "source_dir": _source_dir(src, rev, cache_dir),
            "tokenizer_source": tok_src,
            "adapter": None,
        },
    )
    if adapter is not None:
        apply_lora_adapter(h, adapter, revision=adapter_revision, cache_dir=cache_dir, allow_pickle=allow_pickle,
                           trust_remote_code=trust_remote_code)
    return h


# ============================================================================ in-memory models
def wrap_model(
    model: nn.Module,
    tokenizer: Any,
    *,
    name: str = "custom",
    family: str | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
    max_length: int | None = None,
    meta: dict[str, Any] | None = None,
) -> ModelHandle:
    """Wrap an already-built causal LM (e.g. your own fine-tune in memory) in a :class:`ModelHandle`.

    The module is used in place: it is moved or cast only when ``device`` / ``dtype`` are given and differ from its
    parameters. ``family`` overrides architecture detection. The handle puts the module in eval mode.
    """
    if not isinstance(model, nn.Module):
        raise ValueError(f"wrap_model needs a torch.nn.Module, got {type(model).__name__}")
    params = list(model.parameters())
    if not params:
        raise ValueError("wrap_model: the module has no parameters")
    if any(p.device.type == "meta" for p in params):
        raise ValueError("wrap_model: the module has parameters on the 'meta' device (weights not materialised)")
    if tokenizer is None:
        raise ValueError("wrap_model needs a tokenizer")
    adapter = get_adapter(model, family)
    first = params[0]
    dev = torch.device(device) if device is not None else first.device
    dt = resolve_dtype(dtype) if dtype is not None else first.dtype
    if (device is not None and any(p.device != dev for p in params)) or (
            dtype is not None and any(p.is_floating_point() and p.dtype != dt for p in params)):
        model.to(device=dev, dtype=dt if dtype is not None else None)
    _ensure_pad(tokenizer)
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
        max_len = int(max_length)
    else:
        max_len = min(int(getattr(adapter.text_config, "max_position_embeddings", 2048) or 2048), 8192)
    return ModelHandle(model=model, tokenizer=tokenizer, name=str(name), adapter=adapter, device=dev, dtype=dt,
                       max_length=max_len, meta=dict(meta or {}))


# ============================================================================ LoRA adapters
_LORA_UNSUPPORTED = {
    "use_dora": "DoRA",
    "megatron_config": "Megatron-parallel LoRA",
    "layer_replication": "layer replication",
    "lora_bias": "LoRA bias terms",
    "use_qalora": "QA-LoRA",
    "target_parameters": "LoRA on raw nn.Parameters",
    "alora_invocation_tokens": "activated LoRA",
    "trainable_token_indices": "trainable token indices",
}
_LORA_KEY = re.compile(r"(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight")
_PATTERN_KEY = re.compile(r"[A-Za-z0-9_.]{1,256}")
_MODULE_SEG = re.compile(r"[A-Za-z0-9_]+")


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _lora_config(cfg: dict, trust_remote_code: bool) -> dict:
    if cfg.get("auto_mapping") is not None and not trust_remote_code:
        raise ValueError("adapter_config.json declares auto_mapping (custom code); refusing without "
                         "trust_remote_code=True")
    pt = cfg.get("peft_type")
    if not isinstance(pt, str) or pt.upper() != "LORA":
        raise ValueError(f"unsupported adapter peft_type {pt!r}; only LORA adapters can be merged")
    for key, label in _LORA_UNSUPPORTED.items():
        v = cfg.get(key)
        if v not in (None, False, "", [], {}):
            raise ValueError(f"unsupported LoRA variant: {label} ({key}={v!r})")
    if cfg.get("bias", "none") not in (None, "none"):
        raise ValueError(f"unsupported LoRA bias={cfg.get('bias')!r}; only bias='none' adapters can be merged")
    r = cfg.get("r")
    if not _is_int(r) or not 0 < r <= 65536:
        raise ValueError(f"adapter_config.json: r must be a positive integer, got {r!r}")
    alpha = cfg.get("lora_alpha")
    if not _is_num(alpha):
        raise ValueError(f"adapter_config.json: lora_alpha must be a finite number, got {alpha!r}")
    flags = {}
    for key in ("use_rslora", "fan_in_fan_out"):
        v = cfg.get(key, False)
        if v is None:
            v = False
        if not isinstance(v, bool):
            raise ValueError(f"adapter_config.json: {key} must be true or false, got {v!r}")
        flags[key] = v
    patterns = {}
    for key, ok, what in (("rank_pattern", lambda v: _is_int(v) and 0 < v <= 65536, "a positive integer"),
                          ("alpha_pattern", _is_num, "a finite number")):
        pat = cfg.get(key) or {}
        if not isinstance(pat, dict):
            raise ValueError(f"adapter_config.json: {key} must be an object")
        for k, v in pat.items():
            if not isinstance(k, str) or _PATTERN_KEY.fullmatch(k) is None:
                raise ValueError(f"adapter_config.json: unsupported {key} key {k!r} (plain module names only)")
            if not ok(v):
                raise ValueError(f"adapter_config.json: {key}[{k!r}] must be {what}, got {v!r}")
        patterns[key] = dict(pat)
    mts = cfg.get("modules_to_save") or []
    if not isinstance(mts, list) or not all(isinstance(m, str) and _PATTERN_KEY.fullmatch(m) for m in mts):
        raise ValueError("adapter_config.json: modules_to_save must be a list of module names")
    return {"r": r, "lora_alpha": alpha, **flags, **patterns, "modules_to_save": mts,
            "base_model_name_or_path": cfg.get("base_model_name_or_path")}


def _pattern_value(path: str, pattern: dict, default: Any) -> Any:
    for k, v in pattern.items():  # PEFT: the first key matching the end of the module name wins
        if path == k or path.endswith("." + k):
            return v
    return default


def _resolve_module(model: nn.Module, path: str) -> tuple[str, nn.Module]:
    segs = path.split(".")
    if not all(_MODULE_SEG.fullmatch(s) and not s.startswith("__") for s in segs):
        raise ValueError(f"adapter targets an invalid module path {path!r}")
    cands = [path, path[len("model."):] if path.startswith("model.") else "model." + path]
    if "language_model." in path:  # adapters trained on a multimodal wrapper, merged into its text-only LM
        cands.append(path.replace("language_model.", "", 1))
    for c in cands:
        try:
            return c, model.get_submodule(c)
        except AttributeError:
            continue
    raise ValueError(f"adapter targets module {path!r}, which this model does not have")


def _sha256(fp: Path) -> str:
    d = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def _adapter_files(src: str, rev: str | None, is_local: bool, cache_dir: str | None) -> tuple[Path, Path]:
    pickled = ("adapter_model.bin", "adapter_model.pt", "adapter_model.pth")
    if is_local:
        root = Path(src)
        _preflight_local_dir(root, require_safetensors=True, kind="adapter")
        cfg, wts = root / "adapter_config.json", root / "adapter_model.safetensors"
        if not wts.exists():
            if any((root / n).exists() for n in pickled):
                raise ValueError("refusing pickled adapter_model.bin; convert adapter to safetensors")
            raise FileNotFoundError(f"{root} has no adapter_model.safetensors")
        if not cfg.exists():
            raise FileNotFoundError(f"{root} has no adapter_config.json")
        return cfg, wts
    from huggingface_hub import hf_hub_download

    cfg = Path(hf_hub_download(src, "adapter_config.json", revision=rev, cache_dir=cache_dir))
    try:
        wts = Path(hf_hub_download(src, "adapter_model.safetensors", revision=rev, cache_dir=cache_dir))
    except Exception as e:  # noqa: BLE001 - only a missing file is re-worded; everything else propagates
        if any("EntryNotFound" in c.__name__ for c in type(e).__mro__):
            raise ValueError(f"adapter repo {src} has no adapter_model.safetensors; refusing pickled "
                             "adapter_model.bin; convert adapter to safetensors") from None
        raise
    _preflight_safetensors(wts)
    return cfg, wts


def apply_lora_adapter(
    h: ModelHandle,
    adapter: str,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    allow_pickle: bool = False,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into ``h``'s weights in place: ``W += scale * (B @ A)`` per targeted module.

    Pure safetensors, no ``peft`` needed: only ``adapter_config.json`` and ``adapter_model.safetensors`` are read
    (fetched alone from the hub for a remote adapter); pickled adapter files are refused whatever ``allow_pickle``
    says. ``scale = lora_alpha / r`` (``/ sqrt(r)`` with ``use_rslora``), per-module ``rank_pattern`` /
    ``alpha_pattern``; ``fan_in_fan_out`` adapters (GPT-2 ``Conv1D``) are transposed. Every tensor key must be a
    ``lora_A`` / ``lora_B`` pair or a ``modules_to_save`` weight, every tensor finite, every target module present and
    every shape exact; all checks run before any weight changes, so a refused adapter leaves ``h`` untouched. The
    product is formed in float64. Clears ``h``'s caches and records ``h.meta["adapter"]``, which is returned.
    """
    from safetensors.torch import load_file

    del allow_pickle  # adapters are never unpickled; accepted for symmetry with load_model
    src, rev, is_local = normalize_model_source(adapter, revision=revision)
    cache_dir = cache_dir or default_hub_cache()
    cfg_path, wts_path = _adapter_files(src, rev, is_local, cache_dir)
    lc = _lora_config(_read_json(cfg_path, "adapter_config.json"), trust_remote_code)
    sha = _sha256(wts_path)
    tensors = load_file(str(wts_path), device="cpu")
    if not tensors:
        raise ValueError("adapter_model.safetensors holds no tensors")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    full: dict[str, torch.Tensor] = {}
    prefix = "base_model.model."
    for k, t in tensors.items():
        rest = k[len(prefix):] if k.startswith(prefix) else k
        m = _LORA_KEY.fullmatch(rest)
        if m is not None:
            slot = pairs.setdefault(m["mod"], {})
            if m["ab"] in slot:
                raise ValueError(f"duplicate lora_{m['ab']} tensor for module {m['mod']!r} (key {k!r})")
            slot[m["ab"]] = t
            continue
        mod_path, _, pname = rest.rpartition(".")
        if (pname in ("weight", "bias") and ".lora_" not in rest and mod_path
                and any(mod_path == s or mod_path.endswith("." + s) for s in lc["modules_to_save"])):
            if rest in full:
                raise ValueError(f"duplicate modules_to_save tensor for {rest!r} (key {k!r})")
            full[rest] = t
            continue
        raise ValueError(f"unexpected tensor {k!r} in adapter_model.safetensors; refusing to drop it silently")
    for path, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            have = "lora_A" if "A" in ab else "lora_B"
            raise ValueError(f"orphan {have} for module {path!r} (its partner is missing)")
        for name, t in ab.items():
            if not t.is_floating_point() or t.dim() != 2:
                raise ValueError(f"lora_{name} of {path!r} must be a 2-D float tensor, got {tuple(t.shape)} {t.dtype}")
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"lora_{name} of {path!r} holds NaN or Inf values")
    for k, t in full.items():
        if not t.is_floating_point() or not bool(torch.isfinite(t).all()):
            raise ValueError(f"modules_to_save tensor {k!r} must be a finite float tensor")

    was_tied = h.adapter.tied
    seen: dict[int, str] = {}
    plan: list[tuple[str, torch.Tensor, torch.Tensor, bool]] = []  # (module, param, tensor, is_delta)
    for path in sorted(pairs):
        A, B = pairs[path]["A"], pairs[path]["B"]
        rpath, mod = _resolve_module(h.model, path)
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2:
            raise ValueError(f"adapter target {rpath!r} has no 2-D weight (only Linear / Conv1D layers are supported)")
        r_mod = _pattern_value(path, lc["rank_pattern"], lc["r"])
        a_mod = _pattern_value(path, lc["alpha_pattern"], lc["lora_alpha"])
        if A.shape[0] != r_mod or B.shape[1] != r_mod:
            raise ValueError(f"{path!r}: lora_A {tuple(A.shape)} / lora_B {tuple(B.shape)} do not have rank {r_mod}")
        is_conv1d = type(mod).__name__ == "Conv1D"
        if bool(lc["fan_in_fan_out"]) != is_conv1d:
            raise ValueError(
                f"{path!r}: fan_in_fan_out={lc['fan_in_fan_out']} disagrees with module type {type(mod).__name__} "
                "(Conv1D requires fan_in_fan_out=True; Linear requires False)"
            )
        scale = a_mod / math.sqrt(r_mod) if lc["use_rslora"] else a_mod / r_mod
        delta = (B.double() @ A.double()) * scale
        if is_conv1d:
            delta = delta.t()
        if tuple(delta.shape) != tuple(w.shape):
            raise ValueError(f"{path!r}: LoRA update shape {tuple(delta.shape)} does not match the weight "
                             f"{tuple(w.shape)}")
        if not bool(torch.isfinite(delta).all()):
            raise ValueError(f"{path!r}: the merged LoRA update is not finite")
        merged = w.detach() + delta.to(dtype=w.dtype, device=w.device)
        if not bool(torch.isfinite(merged).all()):
            raise ValueError(f"{path!r}: merging LoRA overflows {w.dtype} (non-finite weight after cast)")
        ptr = w.data_ptr()
        if ptr in seen:
            raise ValueError(f"adapter updates the same (tied) weight through {seen[ptr]!r} and {rpath!r}")
        seen[ptr] = rpath
        plan.append((rpath, w, merged, True))
    for k in sorted(full):
        mod_path, _, pname = k.rpartition(".")
        rpath, mod = _resolve_module(h.model, mod_path)
        p = getattr(mod, pname, None)
        if not isinstance(p, torch.Tensor) or tuple(p.shape) != tuple(full[k].shape):
            raise ValueError(f"modules_to_save tensor {k!r} does not match {rpath}.{pname}")
        cast = full[k].to(dtype=p.dtype, device=p.device)
        if not bool(torch.isfinite(cast).all()):
            raise ValueError(f"modules_to_save tensor {k!r} overflows {p.dtype} (non-finite after cast)")
        ptr = p.data_ptr()
        if ptr in seen:
            raise ValueError(f"adapter updates the same (tied) weight through {seen[ptr]!r} and {rpath!r}")
        seen[ptr] = rpath
        plan.append((f"{rpath}.{pname}", p, cast, False))

    with torch.no_grad():  # every check passed: now change the weights
        for _, p, new_val, _ in plan:
            p.copy_(new_val)
    if was_tied and not h.adapter.tied:
        h.adapter.ensure_tied(True)
    try:
        emb_ptr = h.adapter.embed().weight.data_ptr()
    except Exception:  # noqa: BLE001 - provenance only
        emb_ptr = None
    h._cache.clear()
    info = {
        "source": src, "revision": rev, "sha256": sha, "n_modules": sum(1 for x in plan if x[3]),
        "n_modules_to_save": sum(1 for x in plan if not x[3]), "modules": [x[0] for x in plan], "peft_type": "LORA",
        "r": lc["r"], "lora_alpha": lc["lora_alpha"], "use_rslora": lc["use_rslora"],
        "fan_in_fan_out": lc["fan_in_fan_out"], "base_model_name_or_path": lc["base_model_name_or_path"],
        "tied_weight_modified": bool(was_tied and emb_ptr is not None and emb_ptr in seen),
    }
    h.meta["adapter"] = info
    h.meta.setdefault("adapters", []).append(info)
    return info


def _source_dir(name_or_path: str, revision: str | None, cache_dir: str | None) -> str | None:
    """The local folder holding the checkpoint files (a local path, or the hub snapshot), or None."""
    p = Path(name_or_path).expanduser()
    if p.is_dir():
        return str(p.resolve())
    try:
        from transformers.utils import cached_file

        f = cached_file(name_or_path, "config.json", cache_dir=cache_dir, revision=revision, local_files_only=True,
                        _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False)
    except Exception:  # noqa: BLE001 - provenance only: never fail a load over it
        return None
    return str(Path(f).resolve().parent) if f else None


# Clean public aliases for cross-module internal helpers (underscore names remain for backward compatibility)
check_text = _check_text
preflight_safetensors = _preflight_safetensors
preflight_local_dir = _preflight_local_dir
read_json = _read_json
file_sha256 = _sha256
