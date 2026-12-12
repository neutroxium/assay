"""Sparse Autoencoder (SAE) loading, falsification auditing, LRH decomposition, FastICA, and concept-basis showdowns.

Zero-dependency pure-PyTorch + NumPy + safetensors implementation:
1. :class:`SAEWeights`, :func:`load_sae`, :func:`save_sae`, and :func:`tiny_sae`: pure-safetensors SAE weights supporting
   ReLU, TopK, and JumpReLU activations under Assay's exact security boundary (source allowlist, pickle refusal,
   2 MiB JSON cap, 100 MiB safetensors header preflight, SHA-256 integrity).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    jensen_shannon_rows,
    kl_rows,
    last_token_sel,
    next_token_sel,
    unembed_rows,
)
from assay.core.hooks import ResidAdd, ResidProjectOut, intervene, suspended
from assay.core.model import (
    ModelHandle,
    _check_text,
    _preflight_safetensors,
    _read_json,
    _sha256,
    default_hub_cache,
    normalize_model_source,
)
from assay.core.stats import auroc, bootstrap_ci, cohens_d, empirical_p_upper, holm_bonferroni, json_safe

from .audit import EXPLORATORY, _capture, _check_finite, heldout_passages
from .erasure import _capture_resid_vecs, _split_sha, causal_erasure_test
from .interactions import _is_layernorm, _vec_at
from .oscilloscope import radial_unembed_stats, unembedding_gram
from .scan import SCAN_PRESETS, get_scan_preset

__all__ = [
    "SAE_ACTIVATIONS",
    "SAEWeights",
    "load_sae",
    "save_sae",
    "tiny_sae",
    "sae_ablate_residual",
    "SAEFeatureAuditResult",
    "audit_sae_feature",
    "LRH_PRESETS",
    "get_lrh_preset",
    "LRHAuditResult",
    "audit_linear_representation",
    "FastICAResult",
    "fit_fastica",
    "BasisScoreEntry",
    "BasisShowdownResult",
    "compare_concept_bases",
]

SAE_ACTIVATIONS: tuple[str, ...] = ("relu", "topk", "jumprelu")

_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_SAE_WEIGHT_CANDIDATES = ("sae_weights.safetensors", "params.safetensors", "model.safetensors")
_SAE_CONFIG_CANDIDATES = ("cfg.json", "config.json")

_W_ENC_KEYS = ("W_enc", "encoder.weight", "w_enc", "enc.weight")
_B_ENC_KEYS = ("b_enc", "encoder.bias", "b_e", "enc.bias")
_W_DEC_KEYS = ("W_dec", "decoder.weight", "w_dec", "dec.weight")
_B_DEC_KEYS = ("b_dec", "decoder.bias", "b_d", "dec.bias")
_THRESH_KEYS = ("threshold", "jumprelu.threshold", "activation_fn.threshold")
_LOG_THRESH_KEYS = ("log_threshold", "jumprelu.log_threshold")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_SAE_ACTIVATION_ALIASES: dict[str, str] = {
    "relu": "relu",
    "topk": "topk",
    "top_k": "topk",
    "top-k": "topk",
    "jumprelu": "jumprelu",
    "jump_relu": "jumprelu",
    "jump-relu": "jumprelu",
}
_VALID_WEIGHT_LAYOUTS = frozenset(
    {"col_feature", "linear", "canonical", "assay", "row_feature", "saelens", "gemma_scope"}
)


def _sae_canonical_config(
    *,
    activation: str,
    k: int | None,
    d_in: int,
    d_sae: int,
    layer: int,
    dtype: str,
    apply_b_dec_to_input: bool,
    has_threshold: bool,
    weight_layout: str | None = None,
) -> dict[str, Any]:
    cfg_canon: dict[str, Any] = {
        "activation": activation,
        "apply_b_dec_to_input": apply_b_dec_to_input,
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": dtype,
        "has_threshold": has_threshold,
        "k": k,
        "layer": layer,
    }
    if weight_layout is not None:
        cfg_canon["weight_layout"] = weight_layout
    return cfg_canon


def _compute_sae_provenance(canonical_cfg: dict[str, Any], weight_sha256: str) -> tuple[str, str]:
    canon_cfg_json = json.dumps(canonical_cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_sha256 = hashlib.sha256(canon_cfg_json.encode("utf-8")).hexdigest()
    prov_payload = {
        "config_sha256": config_sha256,
        "weight_sha256": weight_sha256,
    }
    prov_json = json.dumps(prov_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    provenance_sha256 = hashlib.sha256(prov_json.encode("utf-8")).hexdigest()
    return config_sha256, provenance_sha256


def _parse_strict_bool(value: Any, name: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"{name} must be a bool or 'true'/'false'/'1'/'0'/'yes'/'no', got {value!r}")


def _parse_cfg_dim(cfg: dict[str, Any], keys: tuple[str, ...], label: str) -> int | None:
    seen: list[tuple[str, int]] = []
    for key in keys:
        if key not in cfg or cfg[key] is None:
            continue
        val = cfg[key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"SAE config {key!r} must be a positive integer, got {val!r}")
        seen.append((key, int(val)))
    if not seen:
        return None
    distinct = {v for _, v in seen}
    if len(distinct) > 1:
        raise ValueError(f"conflicting SAE config {label} declarations: {seen}")
    return seen[0][1]


def _validate_finite_tensor(t: torch.Tensor, name: str, expected_ndim: int) -> torch.Tensor:
    if not torch.is_tensor(t):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if not t.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got {t.dtype}")
    if t.dim() != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}-D, got shape {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} contains NaN or Inf values")
    return t


@dataclass
class SAEWeights:
    """Sparse Autoencoder weights in canonical Assay layout: ``W_enc[d_sae, d_model]``, ``W_dec[d_model, d_sae]``.

    Supports ``"relu"``, ``"topk"``, and ``"jumprelu"`` activations with exact finite and shape checks.
    """

    W_enc: torch.Tensor
    b_enc: torch.Tensor
    W_dec: torch.Tensor
    b_dec: torch.Tensor
    activation: str
    layer: int
    k: int | None = None
    threshold: torch.Tensor | None = None
    source: str = "in-memory"
    sha256: str = ""
    dtype: str = "float32"
    apply_b_dec_to_input: bool = False
    config_sha256: str = ""
    provenance_sha256: str = ""

    def __post_init__(self) -> None:
        self.W_enc = _validate_finite_tensor(self.W_enc, "W_enc", 2)
        self.b_enc = _validate_finite_tensor(self.b_enc, "b_enc", 1)
        self.W_dec = _validate_finite_tensor(self.W_dec, "W_dec", 2)
        self.b_dec = _validate_finite_tensor(self.b_dec, "b_dec", 1)

        d_sae, d_model = int(self.W_enc.shape[0]), int(self.W_enc.shape[1])
        if d_sae < 1 or d_model < 1:
            raise ValueError(f"SAE dimensions must be >= 1, got d_sae={d_sae}, d_model={d_model}")
        if tuple(self.b_enc.shape) != (d_sae,):
            raise ValueError(f"b_enc shape {tuple(self.b_enc.shape)} does not match d_sae={d_sae}")
        if tuple(self.W_dec.shape) != (d_model, d_sae):
            raise ValueError(
                f"W_dec shape {tuple(self.W_dec.shape)} does not match expected [d_model={d_model}, d_sae={d_sae}]"
            )
        if tuple(self.b_dec.shape) != (d_model,):
            raise ValueError(f"b_dec shape {tuple(self.b_dec.shape)} does not match d_model={d_model}")

        if not isinstance(self.activation, str) or self.activation.lower() not in SAE_ACTIVATIONS:
            raise ValueError(f"activation must be one of {SAE_ACTIVATIONS}, got {self.activation!r}")
        self.activation = self.activation.lower()

        if isinstance(self.layer, bool) or not isinstance(self.layer, (int, np.integer)) or int(self.layer) < 0:
            raise ValueError(f"layer must be a non-negative integer, got {self.layer!r}")
        self.layer = int(self.layer)

        if self.activation == "topk":
            if (
                self.k is None
                or isinstance(self.k, bool)
                or not isinstance(self.k, (int, np.integer))
                or not 1 <= int(self.k) <= d_sae
            ):
                raise ValueError(f"topk activation requires 1 <= k <= d_sae ({d_sae}), got k={self.k!r}")
            self.k = int(self.k)
        elif self.k is not None:
            if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)) or int(self.k) < 1:
                raise ValueError(f"k must be a positive integer or None, got {self.k!r}")
            self.k = int(self.k)

        if self.activation == "jumprelu":
            if self.threshold is None:
                raise ValueError("jumprelu activation requires a threshold tensor of shape [d_sae]")
            self.threshold = _validate_finite_tensor(self.threshold, "threshold", 1)
            if tuple(self.threshold.shape) != (d_sae,):
                raise ValueError(f"threshold shape {tuple(self.threshold.shape)} does not match d_sae={d_sae}")
        elif self.threshold is not None:
            self.threshold = _validate_finite_tensor(self.threshold, "threshold", 1)
            if tuple(self.threshold.shape) != (d_sae,):
                raise ValueError(f"threshold shape {tuple(self.threshold.shape)} does not match d_sae={d_sae}")

        if not isinstance(self.apply_b_dec_to_input, bool):
            raise TypeError(f"apply_b_dec_to_input must be bool, got {type(self.apply_b_dec_to_input).__name__}")
        self.dtype = str(self.W_dec.dtype).replace("torch.", "")
        if not self.config_sha256 or not self.provenance_sha256:
            cfg_sha, prov_sha = _compute_sae_provenance(
                _sae_canonical_config(
                    activation=self.activation,
                    k=self.k,
                    d_in=d_model,
                    d_sae=d_sae,
                    layer=self.layer,
                    dtype=self.dtype,
                    apply_b_dec_to_input=self.apply_b_dec_to_input,
                    has_threshold=(self.threshold is not None),
                ),
                self.sha256,
            )
            if not self.config_sha256:
                self.config_sha256 = cfg_sha
            if not self.provenance_sha256:
                self.provenance_sha256 = prov_sha

    @property
    def d_sae(self) -> int:
        return int(self.W_enc.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.W_enc.shape[1])

    def _compute_dtype(self, x: torch.Tensor) -> torch.dtype:
        if x.dtype == torch.float64 or self.W_enc.dtype == torch.float64:
            return torch.float64
        if x.dtype in (torch.float16, torch.bfloat16) and self.W_enc.dtype == torch.float32:
            return torch.float32
        return x.dtype

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode residual activations ``x[..., d_model]`` -> sparse feature activations ``z[..., d_sae]``."""
        if not torch.is_tensor(x) or not x.is_floating_point() or x.dim() < 1:
            raise ValueError(f"encode expects a floating-point tensor with dim >= 1, got {type(x).__name__}")
        if x.shape[-1] != self.d_model:
            raise ValueError(f"encode input last dim {x.shape[-1]} != SAE d_model={self.d_model}")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("encode input contains NaN or Inf values")

        dt = self._compute_dtype(x)
        dev = x.device
        xw = x.to(dtype=dt)
        w_enc = self.W_enc.to(device=dev, dtype=dt)
        b_enc = self.b_enc.to(device=dev, dtype=dt)
        if self.apply_b_dec_to_input:
            xw = xw - self.b_dec.to(device=dev, dtype=dt)
        pre = torch.matmul(xw, w_enc.t()) + b_enc

        if self.activation == "relu":
            z = torch.relu(pre)
        elif self.activation == "topk":
            assert self.k is not None
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            vals = torch.relu(vals)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
        else:  # jumprelu
            assert self.threshold is not None
            thr = self.threshold.to(device=dev, dtype=dt)
            z = torch.where((pre > thr) & (pre > 0), pre, torch.zeros_like(pre))

        if not bool(torch.isfinite(z).all()):
            raise FloatingPointError("SAE encode produced non-finite feature activations")
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode sparse features ``z[..., d_sae]`` -> reconstructed residual ``x_hat[..., d_model]``."""
        if not torch.is_tensor(z) or not z.is_floating_point() or z.dim() < 1:
            raise ValueError(f"decode expects a floating-point tensor with dim >= 1, got {type(z).__name__}")
        if z.shape[-1] != self.d_sae:
            raise ValueError(f"decode input last dim {z.shape[-1]} != SAE d_sae={self.d_sae}")
        if not bool(torch.isfinite(z).all()):
            raise ValueError("decode input contains NaN or Inf values")

        dt = self._compute_dtype(z)
        dev = z.device
        zw = z.to(dtype=dt)
        w_dec = self.W_dec.to(device=dev, dtype=dt)
        b_dec = self.b_dec.to(device=dev, dtype=dt)
        x_hat = torch.matmul(zw, w_dec.t()) + b_dec
        if not bool(torch.isfinite(x_hat).all()):
            raise FloatingPointError("SAE decode produced non-finite reconstructions")
        return x_hat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``encode`` then ``decode``, returning ``(x_hat, z)``."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def _find_tensor_key(tensors: dict[str, torch.Tensor], candidates: Sequence[str]) -> str | None:
    for key in candidates:
        if key in tensors:
            return key
    lower_map = {k.lower(): k for k in tensors}
    for key in candidates:
        if key.lower() in lower_map:
            return lower_map[key.lower()]
    return None


def _parse_layer_from_cfg(cfg: dict[str, Any]) -> int | None:
    for key in ("layer", "hook_layer", "layer_idx"):
        v = cfg.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            return int(v)
    hook_name = cfg.get("hook_name") or cfg.get("hook_point")
    if isinstance(hook_name, str):
        m = re.search(r"(?:blocks|layers|h)\.(\d+)\.", hook_name)
        if m is not None:
            return int(m.group(1))
    return None


def _parse_activation_from_cfg(cfg: dict[str, Any], has_threshold: bool) -> tuple[str, int | None]:
    k_val = cfg.get("k")
    if k_val is None:
        k_val = cfg.get("top_k")
    act_kw = cfg.get("activation_fn_kwargs")
    if k_val is None and isinstance(act_kw, dict):
        k_val = act_kw.get("k", act_kw.get("top_k"))
    if k_val is not None:
        if isinstance(k_val, bool) or not isinstance(k_val, int) or int(k_val) < 1:
            raise ValueError(f"SAE config k/top_k must be a positive integer, got {k_val!r}")
        k_int: int | None = int(k_val)
    else:
        k_int = None

    parsed: list[tuple[str, str]] = []
    for key in ("architecture", "activation", "activation_fn"):
        if key not in cfg or cfg[key] is None:
            continue
        val = cfg[key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"unsupported SAE {key} {val!r}; expected one of {SAE_ACTIVATIONS}")
        low = val.strip().lower()
        canon = _SAE_ACTIVATION_ALIASES.get(low)
        if canon is None:
            raise ValueError(
                f"unsupported SAE {key} {val!r}; only {SAE_ACTIVATIONS} are supported "
                "(gated, transcoder, and custom architectures are refused rather than silently treated as ReLU)"
            )
        parsed.append((key, canon))

    if parsed:
        distinct = {v for _, v in parsed}
        if len(distinct) > 1:
            raise ValueError(f"conflicting SAE architecture/activation fields in config: {parsed}")
        return parsed[0][1], k_int
    if has_threshold:
        return "jumprelu", k_int
    if k_int is not None:
        return "topk", k_int
    return "relu", None


def _resolve_sae_files(
    source: str | os.PathLike[str],
    *,
    revision: str | None,
    cache_dir: str | None,
) -> tuple[Path, Path | None, str]:
    """Resolve ``(safetensors_path, optional_cfg_path, canonical_source)`` under Assay's security boundary."""
    src_str = os.fspath(source) if isinstance(source, os.PathLike) else source
    _check_text(src_str, "SAE source")
    if src_str.startswith(("\\\\", "//")):
        raise ValueError("UNC network paths are refused")

    if "://" in src_str:
        repo_id, rev, _ = normalize_model_source(src_str, revision=revision)
        return _download_sae_from_hub(repo_id, rev, cache_dir)

    p = Path(src_str).expanduser()
    if p.suffix.lower() in _PICKLE_SUFFIXES:
        raise ValueError("refusing pickled SAE weights (.bin/.pt/.pth/.ckpt/.pkl); only safetensors format is accepted")

    try:
        exists = p.exists()
    except OSError:
        exists = False

    if exists:
        if p.is_file():
            if p.suffix.lower() != ".safetensors":
                raise ValueError(f"unsupported SAE file {p.name!r}; expected a .safetensors file or directory")
            _preflight_safetensors(p)
            cfg_p = None
            for cname in _SAE_CONFIG_CANDIDATES:
                cand = p.parent / cname
                if cand.exists() or cand.is_symlink():
                    cfg_p = cand
                    break
            return p.resolve(), cfg_p.resolve() if cfg_p is not None else None, str(p.resolve())

        if p.is_dir():
            resolved_dir, _, _ = normalize_model_source(str(p), revision=revision)
            root = Path(resolved_dir)
            entries = sorted(root.iterdir())
            st_files = [fp for fp in entries if fp.suffix.lower() == ".safetensors"]
            if not st_files:
                if any(fp.suffix.lower() in _PICKLE_SUFFIXES for fp in entries):
                    raise ValueError(
                        "refusing pickled SAE weights (.bin/.pt/.pth/.ckpt/.pkl); convert SAE to safetensors"
                    )
                raise FileNotFoundError(f"SAE directory {root} contains no .safetensors weight file")
            wts_p: Path | None = None
            for wname in _SAE_WEIGHT_CANDIDATES:
                cand = root / wname
                if cand.exists():
                    wts_p = cand
                    break
            if wts_p is None:
                if len(st_files) > 1:
                    raise ValueError(
                        f"SAE directory {root} contains multiple .safetensors files ({[f.name for f in st_files]}); "
                        "pass the exact .safetensors file path"
                    )
                wts_p = st_files[0]
            _preflight_safetensors(wts_p)
            cfg_p = None
            for cname in _SAE_CONFIG_CANDIDATES:
                cand = root / cname
                if cand.exists() or cand.is_symlink():
                    cfg_p = cand
                    break
            return wts_p.resolve(), cfg_p.resolve() if cfg_p is not None else None, str(root)

    # Not an existing local file or directory: enforce Assay's Hub/path allowlist
    repo_id, rev, _ = normalize_model_source(src_str, revision=revision)
    return _download_sae_from_hub(repo_id, rev, cache_dir)


def _download_sae_from_hub(repo_id: str, rev: str | None, cache_dir: str | None) -> tuple[Path, Path | None, str]:
    from huggingface_hub import hf_hub_download

    cdir = cache_dir or default_hub_cache()
    wts_p: Path | None = None
    last_err: Exception | None = None
    for wname in _SAE_WEIGHT_CANDIDATES:
        try:
            wts_p = Path(hf_hub_download(repo_id, wname, revision=rev, cache_dir=cdir))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            if any("EntryNotFound" in c.__name__ for c in type(e).__mro__):
                continue
            raise
    if wts_p is None:
        raise ValueError(
            f"SAE repo {repo_id!r} has none of {_SAE_WEIGHT_CANDIDATES}; refusing pickled SAE weights"
        ) from last_err
    _preflight_safetensors(wts_p)

    cfg_p: Path | None = None
    for cname in _SAE_CONFIG_CANDIDATES:
        try:
            cfg_p = Path(hf_hub_download(repo_id, cname, revision=rev, cache_dir=cdir))
            break
        except Exception as e:  # noqa: BLE001
            if any("EntryNotFound" in c.__name__ for c in type(e).__mro__):
                continue
            raise
    return wts_p, cfg_p, repo_id


def _normalize_sae_matrices(
    w_enc: torch.Tensor,
    w_dec: torch.Tensor,
    b_enc: torch.Tensor | None,
    b_dec: torch.Tensor | None,
    *,
    w_enc_key: str,
    w_dec_key: str,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize encoder/decoder matrices to canonical ``W_enc[d_sae, d_model]`` and ``W_dec[d_model, d_sae]``.

    Handles both PyTorch ``nn.Linear`` (``[d_sae, d_model]`` / ``[d_model, d_sae]``) and SAELens/Gemma-Scope
    row-feature convention (``W_enc[d_model, d_sae]`` / ``W_dec[d_sae, d_model]``). Refuses ambiguous square shapes
    unless an explicit convention is declared in config or via ``encoder.weight``/``decoder.weight`` naming.
    """
    _validate_finite_tensor(w_enc, w_enc_key, 2)
    _validate_finite_tensor(w_dec, w_dec_key, 2)

    cfg_d_model = _parse_cfg_dim(cfg, ("d_model", "d_in"), "d_in/d_model")
    cfg_d_sae = _parse_cfg_dim(cfg, ("d_sae", "dict_size", "n_features"), "d_sae")
    raw_layout = cfg.get("weight_layout") if "weight_layout" in cfg else cfg.get("convention")
    layout: str | None = None
    if raw_layout is not None:
        if not isinstance(raw_layout, str) or raw_layout.strip().lower() not in _VALID_WEIGHT_LAYOUTS:
            raise ValueError(
                f"unsupported SAE weight_layout/convention {raw_layout!r}; expected one of {sorted(_VALID_WEIGHT_LAYOUTS)}"
            )
        layout = raw_layout.strip().lower()

    if w_enc.shape[0] == w_enc.shape[1] and w_dec.shape[0] == w_dec.shape[1]:
        # Ambiguous square shape (d_sae == d_model): require an explicit convention
        if w_enc.shape[0] != w_dec.shape[0]:
            raise ValueError(f"incompatible square SAE weight shapes: {tuple(w_enc.shape)} vs {tuple(w_dec.shape)}")
        d_sae = d_model = int(w_enc.shape[0])
        if cfg_d_model is not None and cfg_d_model != d_model:
            raise ValueError(
                f"config d_in/d_model={cfg_d_model} does not match square SAE weight shape {tuple(w_enc.shape)}"
            )
        if cfg_d_sae is not None and cfg_d_sae != d_sae:
            raise ValueError(
                f"config d_sae={cfg_d_sae} does not match square SAE weight shape {tuple(w_enc.shape)}"
            )
        is_linear_keys = w_enc_key in ("encoder.weight", "enc.weight") and w_dec_key in (
            "decoder.weight",
            "dec.weight",
        )
        if layout in ("col_feature", "linear", "canonical", "assay"):
            w_enc_c, w_dec_c = w_enc, w_dec
        elif layout in ("row_feature", "saelens", "gemma_scope"):
            w_enc_c, w_dec_c = w_enc.t().contiguous(), w_dec.t().contiguous()
        elif is_linear_keys:
            w_enc_c, w_dec_c = w_enc, w_dec
        else:
            raise ValueError(
                f"ambiguous square SAE weight shape {tuple(w_enc.shape)} with keys ({w_enc_key!r}, {w_dec_key!r}) "
                "and no explicit 'weight_layout' ('col_feature'/'row_feature') in config"
            )
    else:
        # Determine (d_sae, d_model) from explicit config, biases, or matrix orientation
        dims_enc = {int(w_enc.shape[0]), int(w_enc.shape[1])}
        dims_dec = {int(w_dec.shape[0]), int(w_dec.shape[1])}
        if dims_enc != dims_dec:
            raise ValueError(f"W_enc shape {tuple(w_enc.shape)} and W_dec shape {tuple(w_dec.shape)} are incompatible")
        if cfg_d_model is not None and cfg_d_model not in dims_enc:
            raise ValueError(
                f"config d_in/d_model={cfg_d_model} does not match SAE weight shapes "
                f"W_enc={tuple(w_enc.shape)}, W_dec={tuple(w_dec.shape)}"
            )
        if cfg_d_sae is not None and cfg_d_sae not in dims_enc:
            raise ValueError(
                f"config d_sae={cfg_d_sae} does not match SAE weight shapes "
                f"W_enc={tuple(w_enc.shape)}, W_dec={tuple(w_dec.shape)}"
            )

        d_sae_hint: int | None = cfg_d_sae
        d_model_hint: int | None = cfg_d_model
        if b_enc is not None:
            _validate_finite_tensor(b_enc, "b_enc", 1)
            if d_sae_hint is not None and b_enc.shape[0] != d_sae_hint:
                raise ValueError(f"b_enc length {b_enc.shape[0]} disagrees with config d_sae={d_sae_hint}")
            d_sae_hint = int(b_enc.shape[0])
        if b_dec is not None:
            _validate_finite_tensor(b_dec, "b_dec", 1)
            if d_model_hint is not None and b_dec.shape[0] != d_model_hint:
                raise ValueError(f"b_dec length {b_dec.shape[0]} disagrees with config d_model={d_model_hint}")
            d_model_hint = int(b_dec.shape[0])

        if d_sae_hint is None and d_model_hint is not None and d_model_hint in dims_enc:
            other = [d for d in dims_enc if d != d_model_hint]
            d_sae_hint = other[0] if other else d_model_hint
        if d_model_hint is None and d_sae_hint is not None and d_sae_hint in dims_enc:
            other = [d for d in dims_enc if d != d_sae_hint]
            d_model_hint = other[0] if other else d_sae_hint

        if d_sae_hint is None or d_model_hint is None:
            # Infer from explicit layout or key convention when no biases/config dimensions are given
            if layout in ("row_feature", "saelens", "gemma_scope"):
                d_model_hint, d_sae_hint = int(w_enc.shape[0]), int(w_enc.shape[1])
            elif layout in ("col_feature", "linear", "canonical", "assay") or w_enc_key in (
                "encoder.weight",
                "enc.weight",
            ):
                d_sae_hint, d_model_hint = int(w_enc.shape[0]), int(w_enc.shape[1])
            else:
                raise ValueError(
                    f"cannot determine (d_sae, d_model) from {tuple(w_enc.shape)} without b_enc/b_dec or config dims"
                )

        d_sae, d_model = int(d_sae_hint), int(d_model_hint)
        if tuple(w_enc.shape) == (d_sae, d_model):
            w_enc_c = w_enc
        elif tuple(w_enc.shape) == (d_model, d_sae):
            w_enc_c = w_enc.t().contiguous()
        else:
            raise ValueError(f"W_enc shape {tuple(w_enc.shape)} incompatible with d_sae={d_sae}, d_model={d_model}")

        if tuple(w_dec.shape) == (d_model, d_sae):
            w_dec_c = w_dec
        elif tuple(w_dec.shape) == (d_sae, d_model):
            w_dec_c = w_dec.t().contiguous()
        else:
            raise ValueError(f"W_dec shape {tuple(w_dec.shape)} incompatible with d_model={d_model}, d_sae={d_sae}")

    b_enc_c = b_enc if b_enc is not None else torch.zeros(d_sae, dtype=w_enc_c.dtype)
    b_dec_c = b_dec if b_dec is not None else torch.zeros(d_model, dtype=w_dec_c.dtype)
    if tuple(b_enc_c.shape) != (d_sae,):
        raise ValueError(f"b_enc shape {tuple(b_enc_c.shape)} != ({d_sae},)")
    if tuple(b_dec_c.shape) != (d_model,):
        raise ValueError(f"b_dec shape {tuple(b_dec_c.shape)} != ({d_model},)")
    return w_enc_c, b_enc_c, w_dec_c, b_dec_c


def save_sae(
    sae: SAEWeights,
    out_dir: str | os.PathLike[str],
    *,
    layout: str = "col_feature",
) -> Path:
    """Save an :class:`SAEWeights` checkpoint as ``sae_weights.safetensors`` + ``cfg.json``."""
    from safetensors.torch import save_file

    if layout not in ("col_feature", "row_feature"):
        raise ValueError(f"layout must be 'col_feature' or 'row_feature', got {layout!r}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if layout == "col_feature":
        tensors: dict[str, torch.Tensor] = {
            "W_enc": sae.W_enc.detach().cpu().contiguous(),
            "b_enc": sae.b_enc.detach().cpu().contiguous(),
            "W_dec": sae.W_dec.detach().cpu().contiguous(),
            "b_dec": sae.b_dec.detach().cpu().contiguous(),
        }
    else:
        tensors = {
            "W_enc": sae.W_enc.detach().cpu().t().contiguous(),
            "b_enc": sae.b_enc.detach().cpu().contiguous(),
            "W_dec": sae.W_dec.detach().cpu().t().contiguous(),
            "b_dec": sae.b_dec.detach().cpu().contiguous(),
        }
    if sae.threshold is not None:
        tensors["threshold"] = sae.threshold.detach().cpu().contiguous()

    wts_path = root / "sae_weights.safetensors"
    save_file(tensors, str(wts_path), metadata={"format": "pt"})
    cfg: dict[str, Any] = {
        "layer": sae.layer,
        "d_model": sae.d_model,
        "d_sae": sae.d_sae,
        "activation": sae.activation,
        "k": sae.k,
        "weight_layout": layout,
        "apply_b_dec_to_input": sae.apply_b_dec_to_input,
    }
    (root / "cfg.json").write_text(json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return wts_path


def load_sae(
    source: str | os.PathLike[str],
    *,
    layer: int | None = None,
    activation: str | None = None,
    k: int | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    expected_sha256: str | None = None,
) -> SAEWeights:
    """Load an SAE in pure safetensors format under Assay's exact untrusted-source security boundary.

    Enforces :func:`assay.core.model.normalize_model_source`, refuses pickled ``.bin``/``.pt`` files unconditionally,
    caps ``cfg.json``/``config.json`` at 2 MiB regular files, preflights the safetensors header against the 100 MiB
    limit, validates ``expected_sha256`` fail-closed before reading tensors, strictly validates architecture/dimensions/
    booleans, and binds canonical config + weight SHA-256 into ``config_sha256`` and ``provenance_sha256``.
    """
    from safetensors.torch import load_file

    exp_sha: str | None = None
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str):
            raise ValueError(f"expected_sha256 must be a 64-character hex string, got {type(expected_sha256).__name__}")
        exp_sha = expected_sha256.strip().lower()
        if not _SHA256_HEX_RE.match(exp_sha):
            raise ValueError(f"expected_sha256 must be a 64-character hex SHA-256 digest, got {expected_sha256!r}")

    wts_path, cfg_path, canon_src = _resolve_sae_files(source, revision=revision, cache_dir=cache_dir)
    cfg = _read_json(cfg_path, cfg_path.name) if cfg_path is not None else {}

    sha = _sha256(wts_path)
    if exp_sha is not None and not hmac.compare_digest(sha.lower(), exp_sha):
        raise ValueError(f"SAE weight SHA-256 mismatch for {wts_path.name!r}: expected {exp_sha}, got {sha}")
    tensors = load_file(str(wts_path), device="cpu")
    if not tensors:
        raise ValueError(f"SAE safetensors file {wts_path.name!r} holds no tensors")

    k_w_enc = _find_tensor_key(tensors, _W_ENC_KEYS)
    k_w_dec = _find_tensor_key(tensors, _W_DEC_KEYS)
    if k_w_enc is None or k_w_dec is None:
        raise ValueError(
            f"SAE checkpoint missing encoder/decoder weights (found keys: {sorted(tensors)[:12]}; "
            f"expected one of {_W_ENC_KEYS} and {_W_DEC_KEYS})"
        )
    k_b_enc = _find_tensor_key(tensors, _B_ENC_KEYS)
    k_b_dec = _find_tensor_key(tensors, _B_DEC_KEYS)
    k_thr = _find_tensor_key(tensors, _THRESH_KEYS)
    k_log_thr = _find_tensor_key(tensors, _LOG_THRESH_KEYS)

    w_enc, b_enc, w_dec, b_dec = _normalize_sae_matrices(
        tensors[k_w_enc],
        tensors[k_w_dec],
        tensors[k_b_enc] if k_b_enc is not None else None,
        tensors[k_b_dec] if k_b_dec is not None else None,
        w_enc_key=k_w_enc,
        w_dec_key=k_w_dec,
        cfg=cfg,
    )

    threshold: torch.Tensor | None = None
    if k_thr is not None:
        threshold = _validate_finite_tensor(tensors[k_thr], k_thr, 1)
    elif k_log_thr is not None:
        lt = _validate_finite_tensor(tensors[k_log_thr], k_log_thr, 1)
        threshold = torch.exp(lt.double()).to(dtype=w_enc.dtype)
        _validate_finite_tensor(threshold, "exp(log_threshold)", 1)

    cfg_act, cfg_k = _parse_activation_from_cfg(cfg, has_threshold=(threshold is not None))
    if activation is not None:
        if not isinstance(activation, str) or activation.strip().lower() not in SAE_ACTIVATIONS:
            raise ValueError(f"activation must be one of {SAE_ACTIVATIONS}, got {activation!r}")
        eff_act = activation.strip().lower()
    else:
        eff_act = cfg_act
    if eff_act not in SAE_ACTIVATIONS:
        raise ValueError(f"activation must be one of {SAE_ACTIVATIONS}, got {eff_act!r}")
    eff_k = k if k is not None else cfg_k
    if eff_act == "topk" and eff_k is None:
        raise ValueError("topk SAE requires k=... or 'k'/'top_k' in cfg.json")

    eff_layer = layer if layer is not None else _parse_layer_from_cfg(cfg)
    if eff_layer is None:
        raise ValueError("SAE layer could not be inferred from cfg.json; pass layer=... explicitly")

    apply_b_dec = _parse_strict_bool(cfg.get("apply_b_dec_to_input"), "apply_b_dec_to_input", default=False)
    raw_layout = cfg.get("weight_layout") if "weight_layout" in cfg else cfg.get("convention")
    layout_norm = raw_layout.strip().lower() if isinstance(raw_layout, str) else None
    dtype_str = str(w_dec.dtype).replace("torch.", "")
    cfg_sha, prov_sha = _compute_sae_provenance(
        _sae_canonical_config(
            activation=eff_act,
            k=eff_k,
            d_in=int(w_enc.shape[1]),
            d_sae=int(w_enc.shape[0]),
            layer=int(eff_layer),
            dtype=dtype_str,
            apply_b_dec_to_input=apply_b_dec,
            has_threshold=(threshold is not None),
            weight_layout=layout_norm,
        ),
        sha,
    )
    return SAEWeights(
        W_enc=w_enc,
        b_enc=b_enc,
        W_dec=w_dec,
        b_dec=b_dec,
        activation=eff_act,
        layer=int(eff_layer),
        k=eff_k,
        threshold=threshold,
        source=canon_src,
        sha256=sha,
        dtype=dtype_str,
        apply_b_dec_to_input=apply_b_dec,
        config_sha256=cfg_sha,
        provenance_sha256=prov_sha,
    )


def tiny_sae(
    h: ModelHandle,
    layer: int,
    *,
    n_features: int = 64,
    activation: str = "relu",
    k: int = 8,
    planted_direction: torch.Tensor | np.ndarray | Sequence[float] | None = None,
    seed: int = 0,
) -> SAEWeights:
    """Build a deterministic offline unit-norm-column :class:`SAEWeights` fixture matching ``h.d_model``.

    When ``planted_direction`` is provided, feature ``0`` is aligned exactly to the unit planted direction (and the
    remaining features are orthogonalized against it and re-normalized to unit norm) for planted ground-truth tests.
    """
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    if isinstance(n_features, bool) or not isinstance(n_features, (int, np.integer)) or int(n_features) < 1:
        raise ValueError(f"n_features must be an integer >= 1, got {n_features!r}")
    if not isinstance(activation, str) or activation.strip().lower() not in SAE_ACTIVATIONS:
        raise ValueError(f"activation must be one of {SAE_ACTIVATIONS}, got {activation!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    act = activation.strip().lower()
    nf = int(n_features)
    d_model = h.d_model
    eff_k = min(int(k), nf) if act == "topk" else None
    if act == "topk" and (isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1):
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    rng = np.random.default_rng(int(seed))
    W = rng.standard_normal((d_model, nf)).astype(np.float64)

    if planted_direction is not None:
        raw = (
            planted_direction.detach().double().cpu().numpy()
            if torch.is_tensor(planted_direction)
            else np.asarray(planted_direction, dtype=np.float64)
        )
        if raw.ndim != 1 or raw.shape[0] != d_model:
            raise ValueError(f"planted_direction must be 1-D of length d_model={d_model}, got shape {raw.shape}")
        if not bool(np.isfinite(raw).all()):
            raise ValueError("planted_direction must be finite")
        u_norm = float(np.linalg.norm(raw))
        if u_norm <= 1e-12:
            raise ValueError("planted_direction must have non-zero norm")
        u = raw / u_norm
        W[:, 0] = u
        if nf > 1 and d_model > 1:
            # Orthogonalize remaining features against u so planted feature 0 is cleanly isolated
            rest = W[:, 1:]
            rest = rest - np.outer(u, u @ rest)
            W[:, 1:] = rest

    col_norms = np.linalg.norm(W, axis=0, keepdims=True)
    zero_cols = col_norms[0] <= 1e-12
    if bool(zero_cols.any()):
        for idx in np.flatnonzero(zero_cols):
            W[:, idx] = 0.0
            W[int(idx) % d_model, idx] = 1.0
        col_norms = np.linalg.norm(W, axis=0, keepdims=True)
    W = W / col_norms

    dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    W_dec = torch.from_numpy(W).to(dtype=dt).contiguous()
    W_enc = W_dec.t().contiguous()
    b_enc = torch.zeros(nf, dtype=dt)
    b_dec = torch.zeros(d_model, dtype=dt)
    threshold = torch.full((nf,), 0.05, dtype=dt) if act == "jumprelu" else None

    return SAEWeights(
        W_enc=W_enc,
        b_enc=b_enc,
        W_dec=W_dec,
        b_dec=b_dec,
        activation=act,
        layer=layer_i,
        k=eff_k,
        threshold=threshold,
        source=f"tiny-sae(L{layer_i},n={nf},{act},seed={int(seed)})",
        sha256="",
        dtype=str(dt).replace("torch.", ""),
        apply_b_dec_to_input=False,
    )


# ============================================================================ 5-Axis SAE Feature Falsification Audit
class _StopAtLastLayer(Exception):
    pass


def sae_ablate_residual(sae: SAEWeights, x: torch.Tensor, feature_idx: int) -> torch.Tensor:
    """Error-term-preserving causal SAE feature ablation: ``x_abl = x - z_f * W_dec[:, f]``.

    Algebraically identical to ``sae.decode(z_without_f) + (x - sae.decode(z))`` because ``b_dec`` and all other
    features cancel identically, preserving the full SAE reconstruction residual ``e = x - x_hat``.
    """
    if isinstance(feature_idx, bool) or not isinstance(feature_idx, (int, np.integer)):
        raise TypeError(f"feature_idx must be an integer, got {type(feature_idx).__name__}")
    f_i = int(feature_idx)
    if not 0 <= f_i < sae.d_sae:
        raise IndexError(f"feature_idx {f_i} out of range [0, {sae.d_sae})")
    z = sae.encode(x)
    dt = sae._compute_dtype(x)
    col = sae.W_dec[:, f_i].to(device=x.device, dtype=dt)
    x_abl = x.to(dtype=dt) - z[..., f_i : f_i + 1] * col
    return x_abl.to(dtype=x.dtype)


def _haar_unit_directions(d: int, n: int, rng: np.random.Generator) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for _ in range(n):
        for _attempt in range(16):
            z = torch.from_numpy(rng.standard_normal(d))
            zn = float(torch.linalg.vector_norm(z))
            if zn > 1e-12:
                out.append(z / zn)
                break
        else:
            raise FloatingPointError("failed to sample a non-zero Haar unit direction")
    return out


def _hidden_with_resid_transform(
    h: ModelHandle,
    inputs: dict[str, torch.Tensor],
    sel: torch.Tensor,
    *,
    layer: int | None = None,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ivs: Sequence[Any] = (),
) -> torch.Tensor:
    """Capture last-layer residuals at ``sel`` under an optional residual transform hook at ``layer`` or ``ivs``."""
    sel_d = sel.to(inputs["input_ids"].device)
    last_layer = h.n_layers - 1
    got: dict[str, torch.Tensor] = {}

    handles = []
    ctx = intervene(h, list(ivs)) if ivs else suspended(h)
    with ctx, torch.no_grad():
        try:
            if transform is not None and layer is not None and layer != last_layer:

                def edit_hook(module, args, output):
                    is_tup = isinstance(output, tuple)
                    hs = output[0] if is_tup else output
                    new_hs = transform(hs)
                    return (new_hs,) + tuple(output[1:]) if is_tup else new_hs

                handles.append(h.adapter.layer(layer).register_forward_hook(edit_hook, prepend=True))

            def cap_hook(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                if transform is not None and layer == last_layer:
                    hs = transform(hs)
                got["hs"] = hs[sel_d].detach()
                raise _StopAtLastLayer

            handles.append(h.adapter.layer(last_layer).register_forward_hook(cap_hook))
            try:
                h.model(**inputs, use_cache=False)
            except _StopAtLastLayer:
                pass
        finally:
            for hd in handles:
                hd.remove()
    return got["hs"]


def _chunked_kl_rows(
    h: ModelHandle,
    hs_clean: torch.Tensor,
    hs_edited: torch.Tensor,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> np.ndarray:
    """Per-position ``KL(P_clean || P_edited)`` streamed in ``chunk_rows`` chunks (float64 NumPy 1-D array)."""
    n = int(hs_clean.shape[0])
    if n == 0:
        raise ValueError("no positions selected to score")
    parts: list[torch.Tensor] = []
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        lp0 = torch.log_softmax(unembed_rows(h, hs_clean[r0:r1]), dim=-1)
        lp1 = torch.log_softmax(unembed_rows(h, hs_edited[r0:r1]), dim=-1)
        parts.append(kl_rows(lp0, lp1).double().cpu())
    arr = torch.cat(parts, dim=0).numpy().astype(np.float64)
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError("chunked KL produced non-finite values")
    return arr


def _prompt_means_from_sel(values: np.ndarray, sel: torch.Tensor) -> np.ndarray:
    """Aggregate per-selected-position values to one mean per prompt in ``sel`` (``[B, T]`` bool mask)."""
    counts = sel.cpu().long().sum(dim=1).tolist()
    out: list[float] = []
    offset = 0
    for c in counts:
        if c > 0:
            out.append(float(values[offset : offset + c].mean()))
            offset += c
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class SAEFeatureAuditResult:
    """Multi-axis falsification audit for one Sparse Autoencoder (SAE) feature."""

    model: str
    family: str
    dtype: str
    features_mode: str
    sae_source: str
    sae_sha256: str
    sae_activation: str
    sae_d_sae: int
    sae_d_model: int
    layer: int
    feature_idx: int
    position: str
    dose: float
    n_target_texts: int
    n_collateral_texts: int
    n_target_tokens: int
    # Axis 1: Reconstruction & absorption
    mean_l0: float
    explained_variance_r2: float
    recon_kl: float
    feature_firing_rate: float
    feature_mean_activation: float
    feature_max_activation: float
    top_siblings: list[dict[str, Any]]
    max_sibling_cosine: float
    absorption_warning: bool
    # Axis 2: Error-term-preserving causal ablation
    error_term_identity_max_diff: float
    ablation_target_kl: float
    ablation_collateral_kl: float
    ablation_selectivity: float
    ablation_target_kl_ci_95: tuple[float, float]
    control_ablation_target_kls: list[float]
    control_ablation_collateral_kls: list[float]
    control_ablation_selectivities: list[float]
    n_active_controls_available: int
    rank_ablation_kl: int
    p_ablation_kl: float
    p_ablation_kl_holm: float
    rank_ablation_selectivity: int
    p_ablation_selectivity: float
    p_ablation_selectivity_holm: float
    # Axis 3: Null-calibrated feature steering
    steering_target_kl: float
    steering_collateral_kl: float
    steering_selectivity: float
    steering_target_kl_ci_95: tuple[float, float]
    control_steer_feature_kls: list[float]
    control_steer_haar_kls: list[float]
    rank_steer_random_features: int
    p_steer_random_features: float
    p_steer_random_features_holm: float
    rank_steer_haar_directions: int
    p_steer_haar_directions: float
    p_steer_haar_directions_holm: float
    # Axis 4: Native weight & unembedding alignment
    top_aligned_neurons: list[dict[str, Any]]
    max_mlp_cosine: float
    unembed_energy: float
    eta_u: float
    null_space_proxy: float
    # Provenance
    n_controls: int
    n_mixtures: int
    seed: int
    warnings: list[str]
    caveat: str
    sae_config_sha256: str = ""
    sae_provenance_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "features"
        return d


def audit_sae_feature(
    h: ModelHandle,
    sae: SAEWeights,
    feature_idx: int,
    target_texts: Sequence[str],
    *,
    collateral_texts: Sequence[str] | None = None,
    dose: float = 1.0,
    n_controls: int = 19,
    n_mixtures: int = 19,
    seed: int = 0,
    position: str = "last",
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> SAEFeatureAuditResult:
    """Run a 5-axis falsification audit of SAE feature ``feature_idx`` at ``sae.layer``.

    Axes:
      1. Reconstruction & absorption: mean L0, explained variance R^2, spliced reconstruction ``KL(P_clean || P_recon)``,
         and top-5 decoder cosine siblings (flagging ``max_sibling_cosine > 0.5``).
      2. Error-term-preserving causal ablation (``x - z_f W_dec[:, f] == decode(z_abl) + (x - x_hat)``): target KL,
         collateral KL, selectivity, and empirical rank against ``n_controls`` matched active same-layer SAE features.
      3. Null-calibrated feature steering at ``dose`` residual-norm units: ranked against ``n_controls`` random
         same-layer SAE features AND ``n_mixtures`` Haar-rotated residual directions, with Holm-Bonferroni adjustment
         and 95% prompt bootstrap CI.
      4. Native MLP ``W_out`` neuron alignment and cached unembedding projection energy ``eta_u``.
    """
    if not isinstance(sae, SAEWeights):
        raise TypeError(f"sae must be an SAEWeights instance, got {type(sae).__name__}")
    if sae.d_model != h.d_model:
        raise ValueError(f"SAE d_model={sae.d_model} does not match model d_model={h.d_model}")
    if not 0 <= sae.layer < h.n_layers:
        raise IndexError(f"SAE layer {sae.layer} out of range [0, {h.n_layers})")
    if isinstance(feature_idx, bool) or not isinstance(feature_idx, (int, np.integer)):
        raise TypeError(f"feature_idx must be an integer, got {type(feature_idx).__name__}")
    f_idx = int(feature_idx)
    if not 0 <= f_idx < sae.d_sae:
        raise IndexError(f"feature_idx {f_idx} out of range [0, {sae.d_sae})")
    if position not in ("last", "all"):
        raise ValueError(f"position must be 'last' or 'all', got {position!r}")
    if isinstance(dose, bool) or not (isinstance(dose, (int, float, np.integer, np.floating)) and math.isfinite(dose)):
        raise ValueError(f"dose must be a finite float, got {dose!r}")
    if float(dose) == 0.0:
        raise ValueError("dose must be non-zero for feature steering audit")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(n_mixtures, bool) or not isinstance(n_mixtures, (int, np.integer)) or int(n_mixtures) < 1:
        raise ValueError(f"n_mixtures must be an integer >= 1, got {n_mixtures!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(target_texts, (str, bytes)):
        raise TypeError("target_texts must be a sequence of strings, not a bare string")

    tgt = [t for t in target_texts if isinstance(t, str) and t.strip()]
    if not tgt:
        raise ValueError("target_texts must contain at least one non-empty string")
    col = (
        heldout_passages(0, max_chars=100)[:6]
        if collateral_texts is None
        else [t for t in collateral_texts if isinstance(t, str) and t.strip()]
    )
    if not col:
        raise ValueError("collateral_texts must contain at least one non-empty string")

    nc_req = int(n_controls)
    nm_req = int(n_mixtures)
    seed_i = int(seed)
    dose_f = float(dose)
    layer = sae.layer
    warnings: list[str] = []
    if h.truncated:
        warnings.append("Truncated model (max_layer): logits do not represent full-network predictions.")

    ss = np.random.SeedSequence(seed_i)
    s_abl_ctl, s_steer_ctl, s_haar, s_boot_abl, s_boot_steer = ss.spawn(5)

    tgt_batch = h.model_inputs(tgt)
    tgt_sel = last_token_sel(tgt_batch["attention_mask"]) if position == "last" else next_token_sel(tgt_batch["attention_mask"])
    if not bool(tgt_sel.any()):
        raise ValueError("target_texts have no scorable positions (texts too short)")

    col_batch = h.model_inputs(col)
    col_sel = next_token_sel(col_batch["attention_mask"])
    if not bool(col_sel.any()):
        raise ValueError("collateral_texts have no next-token predictions (texts too short)")

    # ---- Axis 1: Reconstruction & absorption
    cap_tgt = _capture(h, tgt_batch, resid=[layer], clean=True)
    x_raw = cap_tgt["resid"][layer]  # [B, T, d_model] CPU
    mask_cpu = cap_tgt["mask"].bool().cpu()
    x_tokens = x_raw[mask_cpu].double()  # [N_tok, d_model] float64
    n_tok = int(x_tokens.shape[0])

    x_hat_tok, z_tok = sae.forward(x_tokens)
    x_hat64 = x_hat_tok.double()
    z64 = z_tok.double()

    mean_l0 = float((z64 > 0.0).double().sum(dim=-1).mean())
    x_centered = x_tokens - x_tokens.mean(dim=0, keepdim=True)
    tot_ss = float((x_centered * x_centered).sum())
    err_ss = float(((x_tokens - x_hat64) ** 2).sum())
    r2 = float(1.0 - err_ss / tot_ss) if tot_ss > 1e-18 else 0.0

    zf = z64[:, f_idx]
    firing_rate = float((zf > 0.0).double().mean())
    mean_act = float(zf.mean())
    max_act = float(zf.max())
    if firing_rate == 0.0:
        warnings.append(
            f"SAE feature {f_idx} at layer {layer} never fired on target_texts (firing_rate=0); "
            "causal ablation KL will be 0."
        )

    # Self-verify exact error-term-preserving identity on target tokens in float64
    z_abl_full = z64.clone()
    z_abl_full[:, f_idx] = 0.0
    x_abl_full = sae.decode(z_abl_full).double() + (x_tokens - x_hat64)
    x_abl_fast = sae_ablate_residual(sae, x_tokens, f_idx).double()
    err_term_diff = float((x_abl_fast - x_abl_full).abs().max())
    _check_finite(mean_l0, r2, firing_rate, mean_act, max_act, err_term_diff)

    # Clean final-layer hidden states
    hs_tgt_clean = _hidden_with_resid_transform(h, tgt_batch, tgt_sel)
    hs_col_clean = _hidden_with_resid_transform(h, col_batch, col_sel)

    # Spliced SAE reconstruction KL: replace residual at sae.layer with x_hat on real tokens
    def _recon_transform(hs: torch.Tensor) -> torch.Tensor:
        xh, _ = sae.forward(hs)
        return xh.to(dtype=hs.dtype)

    hs_tgt_recon = _hidden_with_resid_transform(h, tgt_batch, tgt_sel, layer=layer, transform=_recon_transform)
    recon_kl = float(_chunked_kl_rows(h, hs_tgt_clean, hs_tgt_recon, chunk_rows=chunk_rows).mean())

    # Top-5 decoder cosine siblings (absorption / feature-splitting check)
    W_dec64 = sae.W_dec.detach().double().cpu()  # [d_model, d_sae]
    col_norms = torch.linalg.vector_norm(W_dec64, dim=0)
    f_norm = float(col_norms[f_idx])
    if f_norm <= 1e-12:
        raise ValueError(f"SAE decoder column {f_idx} has near-zero norm ({f_norm:.3e})")
    u_f = W_dec64[:, f_idx] / f_norm
    live_dec = col_norms > 1e-12
    W_dec_unit = torch.zeros_like(W_dec64)
    W_dec_unit[:, live_dec] = W_dec64[:, live_dec] / col_norms[live_dec][None, :]
    sib_cos = (W_dec_unit.t() @ u_f).numpy()
    other_idxs = [j for j in range(sae.d_sae) if j != f_idx and bool(live_dec[j])]
    other_sorted = sorted(other_idxs, key=lambda j: (-abs(float(sib_cos[j])), j))
    top_siblings = [{"feature_idx": int(j), "cosine": float(sib_cos[j])} for j in other_sorted[:5]]
    max_sib_cos = max((abs(s["cosine"]) for s in top_siblings), default=0.0)
    absorption_warn = bool(max_sib_cos > 0.5)
    if absorption_warn:
        warnings.append(
            f"High decoder sibling cosine ({max_sib_cos:.3f} > 0.50; top sibling feature "
            f"{top_siblings[0]['feature_idx']}): feature absorption or splitting risk."
        )

    # ---- Axis 2: Error-term-preserving causal ablation vs matched active same-layer SAE features
    def _eval_ablation(feat: int) -> tuple[np.ndarray, float]:
        def _abl_fn(hs: torch.Tensor) -> torch.Tensor:
            return sae_ablate_residual(sae, hs, feat)

        hs_t = _hidden_with_resid_transform(h, tgt_batch, tgt_sel, layer=layer, transform=_abl_fn)
        hs_c = _hidden_with_resid_transform(h, col_batch, col_sel, layer=layer, transform=_abl_fn)
        t_rows = _chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows)
        c_kl = float(_chunked_kl_rows(h, hs_col_clean, hs_c, chunk_rows=chunk_rows).mean())
        return t_rows, c_kl

    abl_t_rows, abl_col_kl = _eval_ablation(f_idx)
    abl_tgt_kl = float(abl_t_rows.mean())
    abl_sel = abl_tgt_kl / max(abl_col_kl, 1e-8)
    abl_prompt_kls = _prompt_means_from_sel(abl_t_rows, tgt_sel)
    abl_ci = bootstrap_ci(abl_prompt_kls, seed=int(s_boot_abl.generate_state(1)[0]))

    active_others = [j for j in range(sae.d_sae) if j != f_idx and bool((z64[:, j] > 0.0).any())]
    inactive_others = [j for j in range(sae.d_sae) if j != f_idx and j not in set(active_others)]
    n_active_avail = len(active_others)
    rng_abl = np.random.default_rng(s_abl_ctl)
    max_possible_ctl = sae.d_sae - 1
    nc_eff = min(nc_req, max_possible_ctl)
    if nc_eff < nc_req:
        warnings.append(
            f"SAE has only {max_possible_ctl} other feature(s) (requested n_controls={nc_req}); "
            f"smallest attainable empirical p is {1.0 / (nc_eff + 1):.3g}."
        )
    if n_active_avail >= nc_eff:
        abl_ctl_feats = [int(x) for x in rng_abl.choice(active_others, size=nc_eff, replace=False)]
    else:
        if n_active_avail < nc_eff:
            warnings.append(
                f"Only {n_active_avail} other SAE feature(s) were active on target_texts (need {nc_eff}); "
                "padded ablation controls with inactive same-layer features."
            )
        need_pad = nc_eff - n_active_avail
        pad = [int(x) for x in rng_abl.choice(inactive_others, size=need_pad, replace=False)] if need_pad > 0 else []
        abl_ctl_feats = active_others + pad

    ctrl_abl_tkl: list[float] = []
    ctrl_abl_ckl: list[float] = []
    ctrl_abl_sel: list[float] = []
    for cf in abl_ctl_feats:
        ct_rows, cc_kl = _eval_ablation(cf)
        ct_kl = float(ct_rows.mean())
        ctrl_abl_tkl.append(ct_kl)
        ctrl_abl_ckl.append(cc_kl)
        ctrl_abl_sel.append(ct_kl / max(cc_kl, 1e-8))

    r_abl_kl, p_abl_kl = empirical_p_upper(abl_tgt_kl, ctrl_abl_tkl)
    r_abl_sel, p_abl_sel = empirical_p_upper(abl_sel, ctrl_abl_sel)

    # ---- Axis 3: Null-calibrated feature steering vs random SAE features & Haar-rotated residual directions
    def _eval_steer_dir(unit_vec: torch.Tensor) -> tuple[np.ndarray, float]:
        iv = ResidAdd(layer, unit_vec, scale=dose_f, units="resid")
        hs_t = _hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv])
        hs_c = _hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv])
        t_rows = _chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows)
        c_kl = float(_chunked_kl_rows(h, hs_col_clean, hs_c, chunk_rows=chunk_rows).mean())
        return t_rows, c_kl

    steer_t_rows, steer_col_kl = _eval_steer_dir(u_f)
    steer_tgt_kl = float(steer_t_rows.mean())
    steer_sel = steer_tgt_kl / max(steer_col_kl, 1e-8)
    steer_prompt_kls = _prompt_means_from_sel(steer_t_rows, tgt_sel)
    steer_ci = bootstrap_ci(steer_prompt_kls, seed=int(s_boot_steer.generate_state(1)[0]))

    rng_st = np.random.default_rng(s_steer_ctl)
    live_others = [j for j in other_idxs]
    nc_st_eff = min(nc_req, len(live_others))
    steer_ctl_feats = (
        [int(x) for x in rng_st.choice(live_others, size=nc_st_eff, replace=False)] if nc_st_eff > 0 else []
    )
    ctrl_steer_feat_kls: list[float] = []
    for cf in steer_ctl_feats:
        iv = ResidAdd(layer, W_dec_unit[:, cf], scale=dose_f, units="resid")
        hs_t = _hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv])
        ctrl_steer_feat_kls.append(float(_chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows).mean()))

    rng_haar = np.random.default_rng(s_haar)
    haar_dirs = _haar_unit_directions(h.d_model, nm_req, rng_haar)
    ctrl_steer_haar_kls: list[float] = []
    for w_dir in haar_dirs:
        iv = ResidAdd(layer, w_dir, scale=dose_f, units="resid")
        hs_t = _hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv])
        ctrl_steer_haar_kls.append(float(_chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows).mean()))

    r_st_feat, p_st_feat = empirical_p_upper(steer_tgt_kl, ctrl_steer_feat_kls)
    r_st_haar, p_st_haar = empirical_p_upper(steer_tgt_kl, ctrl_steer_haar_kls)

    p_abl_kl_h, p_abl_sel_h, p_st_feat_h, p_st_haar_h = holm_bonferroni(
        [p_abl_kl, p_abl_sel, p_st_feat, p_st_haar]
    )

    # ---- Axis 4: Native MLP W_out neuron alignment & unembedding projection energy
    W_down64 = h.w_out(layer).detach().double().cpu()  # [d_model, d_mlp]
    mlp_norms = torch.linalg.vector_norm(W_down64, dim=0)
    mlp_live = mlp_norms > 1e-12
    mlp_cos = np.zeros(h.d_mlp, dtype=np.float64)
    if bool(mlp_live.any()):
        W_down_unit = W_down64[:, mlp_live] / mlp_norms[mlp_live][None, :]
        mlp_cos[mlp_live.numpy()] = (W_down_unit.t() @ u_f).numpy()
    top_n_idxs = sorted(range(h.d_mlp), key=lambda n: (-abs(float(mlp_cos[n])), n))[:5]
    top_aligned = [
        {"layer": layer, "neuron": int(n), "ref": f"L{layer} N{int(n)}", "cosine": float(mlp_cos[n])}
        for n in top_n_idxs
    ]
    max_mlp_cos = max((abs(e["cosine"]) for e in top_aligned), default=0.0)

    S_u = unembedding_gram(h)
    ln_final = _is_layernorm(h.adapter.final_norm())
    u_stats = radial_unembed_stats(u_f, None, S_u, ln_final)
    eta_u = float(u_stats["eta_u"])
    null_proxy = max(0.0, 1.0 - eta_u)
    unembed_energy = float(u_f @ (S_u @ u_f))
    _check_finite(recon_kl, abl_tgt_kl, abl_col_kl, abl_sel, steer_tgt_kl, steer_col_kl, steer_sel, max_mlp_cos, eta_u, unembed_energy)

    caveat = (
        f"SAE feature audit for L{layer} F{f_idx} ({sae.activation}, d_sae={sae.d_sae}) on {h.name} ({h.dtype}). "
        f"Recon R^2={r2:+.3f}, mean L0={mean_l0:.2f}, recon KL={recon_kl:.4g}, max sibling |cos|={max_sib_cos:.3f}. "
        f"Error-term-preserving ablation (max identity diff {err_term_diff:.2e}): target KL={abl_tgt_kl:.4g} "
        f"(p={p_abl_kl:.3g}, Holm={p_abl_kl_h:.3g}), selectivity={abl_sel:.3g} (p={p_abl_sel:.3g}). "
        f"Steering (dose={dose_f:g} resid): target KL={steer_tgt_kl:.4g} (p_sae={p_st_feat:.3g}, p_haar={p_st_haar:.3g}). "
        f"Max native MLP |cos|={max_mlp_cos:.3f}, eta_u={eta_u:.3f}. {EXPLORATORY}"
    )

    return SAEFeatureAuditResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        features_mode="sae",
        sae_source=sae.source,
        sae_sha256=sae.sha256,
        sae_activation=sae.activation,
        sae_d_sae=sae.d_sae,
        sae_d_model=sae.d_model,
        layer=layer,
        feature_idx=f_idx,
        position=position,
        dose=dose_f,
        n_target_texts=len(tgt),
        n_collateral_texts=len(col),
        n_target_tokens=n_tok,
        mean_l0=mean_l0,
        explained_variance_r2=r2,
        recon_kl=recon_kl,
        feature_firing_rate=firing_rate,
        feature_mean_activation=mean_act,
        feature_max_activation=max_act,
        top_siblings=top_siblings,
        max_sibling_cosine=max_sib_cos,
        absorption_warning=absorption_warn,
        error_term_identity_max_diff=err_term_diff,
        ablation_target_kl=abl_tgt_kl,
        ablation_collateral_kl=abl_col_kl,
        ablation_selectivity=abl_sel,
        ablation_target_kl_ci_95=abl_ci,
        control_ablation_target_kls=ctrl_abl_tkl,
        control_ablation_collateral_kls=ctrl_abl_ckl,
        control_ablation_selectivities=ctrl_abl_sel,
        n_active_controls_available=n_active_avail,
        rank_ablation_kl=int(r_abl_kl),
        p_ablation_kl=float(p_abl_kl),
        p_ablation_kl_holm=float(p_abl_kl_h),
        rank_ablation_selectivity=int(r_abl_sel),
        p_ablation_selectivity=float(p_abl_sel),
        p_ablation_selectivity_holm=float(p_abl_sel_h),
        steering_target_kl=steer_tgt_kl,
        steering_collateral_kl=steer_col_kl,
        steering_selectivity=steer_sel,
        steering_target_kl_ci_95=steer_ci,
        control_steer_feature_kls=ctrl_steer_feat_kls,
        control_steer_haar_kls=ctrl_steer_haar_kls,
        rank_steer_random_features=int(r_st_feat),
        p_steer_random_features=float(p_st_feat),
        p_steer_random_features_holm=float(p_st_feat_h),
        rank_steer_haar_directions=int(r_st_haar),
        p_steer_haar_directions=float(p_st_haar),
        p_steer_haar_directions_holm=float(p_st_haar_h),
        top_aligned_neurons=top_aligned,
        max_mlp_cosine=max_mlp_cos,
        unembed_energy=unembed_energy,
        eta_u=eta_u,
        null_space_proxy=null_proxy,
        n_controls=nc_eff,
        n_mixtures=nm_req,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        sae_config_sha256=sae.config_sha256,
        sae_provenance_sha256=sae.provenance_sha256,
    )


# ============================================================================ 4-Axis LRH Decomposition Audit
LRH_PRESETS: dict[str, dict[str, Any]] = {
    "factual_vs_math": {
        "description": "Geography/world facts vs arithmetic/algebra across two distinct lexical templates.",
        "template_a": (
            (
                "Which river flows through the city of Cairo?",
                "Name the capital city of Norway.",
                "What gas makes up the majority of Earth's atmosphere?",
                "In which century was the printing press introduced in Europe?",
                "Which planet in the solar system has the largest ring system?",
                "What instrument measures atmospheric pressure?",
                "Which ocean borders the western coast of Peru?",
                "Who wrote the novel Pride and Prejudice?",
                "What mineral is the main component of limestone?",
                "Which continent contains the Atacama Desert?",
            ),
            (
                "Compute 17 multiplied by 23 and show the result.",
                "Solve the linear equation 4x + 7 = 31 for x.",
                "What is the greatest common divisor of 84 and 126?",
                "Evaluate the integral of 3x^2 from x = 0 to x = 2.",
                "Find the sum of the first twelve positive integers.",
                "If a right triangle has legs 5 and 12, what is its hypotenuse?",
                "Compute the remainder when 257 is divided by 13.",
                "What is 15 percent of 240?",
                "Simplify the fraction 42/98 to lowest terms.",
                "Solve x^2 - 9x + 20 = 0 for all real roots.",
            ),
        ),
        "template_b": (
            (
                "Encyclopedia note: The Amazon basin drains into the Atlantic Ocean.",
                "Atlas summary: Mount Kilimanjaro rises in northeastern Tanzania.",
                "Reference card: Mercury orbits closer to the Sun than Venus.",
                "Historical record: The Magna Carta was sealed in the year 1215.",
                "Geology entry: Granite forms slowly beneath continental crust.",
                "Botany note: Maple trees shed broad leaves every autumn.",
                "Geography brief: Lake Baikal lies in southern Siberia.",
                "Science fact: Diamond consists of carbon atoms in a cubic lattice.",
                "History brief: Ancient Carthage stood along the coast of Tunisia.",
                "Oceanography note: The Mariana Trench is located in the Pacific.",
            ),
            (
                "Worksheet item: Given 5y - 9 = 26, isolate y to get 7.",
                "Calculation log: 19 squared minus 11 squared equals 240.",
                "Number theory card: 29 and 31 form a pair of twin primes.",
                "Calculus lemma: The derivative of x^4 with respect to x is 4x^3.",
                "Series identity: The sum 1 + 2 + 4 + 8 + 16 equals 31.",
                "Geometry check: A circle of radius 6 has circumference 12 pi.",
                "Modular arithmetic: 100 congruent to 2 modulo 7.",
                "Ratio note: Dividing 144 by 12 yields a quotient of 12.",
                "Factorization step: x^2 - 16 factors cleanly as (x - 4)(x + 4).",
                "Matrix trace: The trace of diag(3, 8, -2) is equal to 9.",
            ),
        ),
    },
    "formal_vs_casual": {
        "description": "Formal institutional prose vs casual everyday speech across memo and dialogue templates.",
        "template_a": (
            (
                "Dear Committee Members, please find attached the quarterly budget review.",
                "We regret to inform you that the scheduled maintenance window is postponed.",
                "Pursuant to our earlier correspondence, kindly confirm receipt of the contract.",
                "The research group appreciates your prompt response regarding the timeline.",
                "Please be advised that laboratory access badges expire at month end.",
                "I am writing to formally request an extension for compliance documentation.",
                "Kindly direct technical inquiries to the engineering office during office hours.",
                "Thank you for your continued cooperation throughout the verification process.",
                "We hereby certify that the enclosed figures reflect preliminary measurements.",
                "Should clarification be required, please contact our administrative staff.",
            ),
            (
                "Hey folks, dropped the budget numbers in the folder, take a quick look!",
                "Heads up, we are pushing the maintenance stuff back until Tuesday.",
                "Just checking in from earlier, did you grab the signed copy okay?",
                "Thanks a ton for getting back so fast about the new deadline!",
                "Quick reminder to renew your lab badge before the month wraps up.",
                "Hey, any chance we can get a couple extra days on the paperwork?",
                "Got tech questions? Just ping the engineering crew during the workday.",
                "Really appreciate you sticking with us through all the audit checks.",
                "Yep, those numbers look solid and match our first measurements.",
                "Let me know if anything looks weird and we will sort it out.",
            ),
        ),
        "template_b": (
            (
                "Announcement: The board convenes at nine o'clock sharp in the assembly hall.",
                "Protocol directive: Personnel shall log every calibration adjustment in triplicate.",
                "Official notice: Applications submitted after Friday cannot be adjudicated.",
                "Executive summary: Revenue growth exceeded projections across all divisions.",
                "Legal addendum: Neither party shall assign obligations without written consent.",
                "Academic preface: The present monograph examines coastal sediment dynamics.",
                "Diplomatic statement: Both delegations reaffirmed their commitment to dialogue.",
                "Policy memorandum: Travel reimbursements require itemized original receipts.",
                "Editorial note: The committee selected three manuscripts for publication.",
                "Annual report: Capital reserves remain adequate under conservative assumptions.",
            ),
            (
                "So basically everyone is meeting up at nine in the big room downstairs.",
                "Don't forget to jot down any tweaks you make so nobody gets confused.",
                "Seriously, try to turn your form in by Friday or you miss the cut.",
                "Good news, sales beat our guesses pretty much everywhere this quarter!",
                "Long story short, nobody hands off their part unless everyone says cool.",
                "Anyway, this book is all about how sand moves along the beach.",
                "Both sides chatted and agreed they want to keep talking things through.",
                "Keep your receipts from the trip so accounting can pay you back.",
                "The editors picked three cool drafts to print in the next issue.",
                "We still have plenty of cash stashed away just in case things slow down.",
            ),
        ),
    },
    "sentiment": {
        "description": "Positive vs negative valence across review and personal-journal lexical templates.",
        "template_a": (
            (
                "Review: This film was a brilliant triumph with unforgettable performances.",
                "Review: The novel captivated me from the very first joyful chapter.",
                "Review: Every dish at the restaurant tasted fresh, vibrant, and delicious.",
                "Review: The concert delivered pure magic and left the audience beaming.",
                "Review: Exceptional craftsmanship makes this headphones model a true delight.",
                "Review: Our guide was warm, knowledgeable, and made the tour wonderful.",
                "Review: The exhibition showcased inspiring artistry in every bright gallery.",
                "Review: Crisp design and effortless reliability make this tool a pleasure.",
                "Review: The symphony finale was exhilarating, luminous, and deeply moving.",
                "Review: Fast service and cheerful hospitality made our stay memorable.",
            ),
            (
                "Review: This film was a tedious disaster with painfully flat acting.",
                "Review: The novel dragged miserably and wasted a promising premise.",
                "Review: Every dish arrived lukewarm, bland, and thoroughly disappointing.",
                "Review: The concert suffered terrible acoustics and bored the whole crowd.",
                "Review: Flimsy construction makes this headphones model a frustrating waste.",
                "Review: Our guide seemed impatient, disorganized, and ruined the afternoon.",
                "Review: The exhibition felt cramped, dull, and completely uninspired.",
                "Review: Clunky controls and constant crashes make this tool exasperating.",
                "Review: The symphony finale sounded muddled, sluggish, and lifeless.",
                "Review: Slow service and rude staff made our stay thoroughly unpleasant.",
            ),
        ),
        "template_b": (
            (
                "Journal: Today felt wonderfully peaceful, energizing, and full of hope.",
                "Journal: Walking under the golden sunrise filled me with quiet gratitude.",
                "Journal: Sharing laughter with old friends lifted my spirits all evening.",
                "Journal: Finishing the project ahead of schedule brought genuine pride.",
                "Journal: The garden bloomed vibrantly after the gentle spring rain.",
                "Journal: A kind note from a colleague brightened my entire afternoon.",
                "Journal: Everything clicked into place smoothly during today's rehearsal.",
                "Journal: Watching the clear starry sky left me calm and optimistic.",
                "Journal: We celebrated a joyful milestone together around the dinner table.",
                "Journal: Warm sunshine and crisp breeze made the hike truly refreshing.",
            ),
            (
                "Journal: Today felt exhausting, dreary, and weighed down by setbacks.",
                "Journal: Trudging through the freezing drizzle left me utterly miserable.",
                "Journal: Endless arguments drained my patience and spoiled the evening.",
                "Journal: Missing the deadline after all that effort felt deeply discouraging.",
                "Journal: The garden wilted sadly under the harsh, relentless heatwave.",
                "Journal: A harsh email from management soured my entire afternoon.",
                "Journal: Nothing went right during today's chaotic, stressful rehearsal.",
                "Journal: Staring at the gray ceiling left me anxious and gloomy.",
                "Journal: We endured a tense, awkward silence around the dinner table.",
                "Journal: Heavy fog and muddy trails made the hike completely grueling.",
            ),
        ),
    },
}


def get_lrh_preset(name: str) -> dict[str, Any]:
    """Return a copy of one built-in cross-template LRH preset (``factual_vs_math``, ``formal_vs_casual``, ``sentiment``)."""
    if not isinstance(name, str) or name.strip().lower() not in LRH_PRESETS:
        raise ValueError(f"unknown LRH preset {name!r}; expected one of {tuple(LRH_PRESETS)}")
    key = name.strip().lower()
    entry = LRH_PRESETS[key]
    pos_a, neg_a = entry["template_a"]
    pos_b, neg_b = entry["template_b"]
    return {
        "name": key,
        "description": entry["description"],
        "pos_a": list(pos_a),
        "neg_a": list(neg_a),
        "pos_b": list(pos_b),
        "neg_b": list(neg_b),
    }


def _safe_cohens_d_arr(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size + neg.size < 3:
        return 0.0
    d = cohens_d(pos, neg)
    return 0.0 if not math.isfinite(d) else float(d)


def _label_perm_p(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Exact Fisher-Pitman upper-tail label permutation p-value (monotone-equivalent to Cohen's d)."""
    obs = float(pos_scores.mean() - neg_scores.mean())
    combined = np.concatenate([pos_scores, neg_scores])
    n_pos = int(pos_scores.size)
    n_tot = int(combined.size)
    nulls = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n_tot)
        p_grp = combined[perm[:n_pos]]
        n_grp = combined[perm[n_pos:]]
        nulls[i] = float(p_grp.mean() - n_grp.mean())
    return empirical_p_upper(obs, nulls)


def _clean_unique_prompt_seq(
    seq: Sequence[str],
    name: str,
    *,
    warnings: list[str],
    require_min_unique: int = 1,
) -> list[str]:
    """Validate a prompt sequence: reject bare str/bytes, deduplicate strings, and enforce minimum unique count."""
    if isinstance(seq, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings, not a bare {type(seq).__name__}")
    if not isinstance(seq, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, got {type(seq).__name__}")
    raw = list(seq)
    cleaned: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        cleaned.append(item)
    unique = list(dict.fromkeys(cleaned))
    if len(unique) < len(cleaned):
        n_dup = len(cleaned) - len(unique)
        warnings.append(
            f"Deduplicated {n_dup} duplicate prompt string(s) in {name} before splitting to prevent TRAIN/EVAL leakage."
        )
    if len(unique) < require_min_unique:
        raise ValueError(
            f"{name} requires at least {require_min_unique} unique non-empty prompt string(s), got {len(unique)}"
        )
    return unique


def _split_pos_neg(
    pos: Sequence[str],
    neg: Sequence[str],
    train_frac: float,
    rng: np.random.Generator,
) -> tuple[list[str], list[str], list[str], list[str]]:
    if len(pos) < 4 or len(neg) < 4:
        raise ValueError(
            f"need at least 4 unique positive and 4 unique negative prompts for a >=2/split train/eval partition "
            f"(got {len(pos)} pos, {len(neg)} neg)"
        )
    overlap = set(pos) & set(neg)
    if overlap:
        raise ValueError(
            f"pos_texts and neg_texts share {len(overlap)} identical prompt string(s); classes must be strictly disjoint"
        )
    n_pos_tr = int(round(len(pos) * train_frac))
    n_neg_tr = int(round(len(neg) * train_frac))
    if n_pos_tr < 2 or (len(pos) - n_pos_tr) < 2 or n_neg_tr < 2 or (len(neg) - n_neg_tr) < 2:
        raise ValueError(
            f"train_frac={train_frac:g} leaves fewer than 2 unique prompts in TRAIN or EVAL "
            f"(pos: {n_pos_tr}/{len(pos) - n_pos_tr}, neg: {n_neg_tr}/{len(neg) - n_neg_tr})"
        )
    pos_ord = rng.permutation(len(pos)).tolist()
    neg_ord = rng.permutation(len(neg)).tolist()
    return (
        [pos[i] for i in pos_ord[:n_pos_tr]],
        [pos[i] for i in pos_ord[n_pos_tr:]],
        [neg[i] for i in neg_ord[:n_neg_tr]],
        [neg[i] for i in neg_ord[n_neg_tr:]],
    )


def _chunked_js_mean(
    h: ModelHandle,
    hs_a: torch.Tensor,
    hs_b: torch.Tensor,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> float:
    n = int(hs_a.shape[0])
    if n == 0:
        raise ValueError("no positions selected to score")
    parts: list[torch.Tensor] = []
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        lp_a = torch.log_softmax(unembed_rows(h, hs_a[r0:r1]), dim=-1)
        lp_b = torch.log_softmax(unembed_rows(h, hs_b[r0:r1]), dim=-1)
        parts.append(jensen_shannon_rows(lp_a, lp_b).double().cpu())
    val = float(torch.cat(parts, dim=0).mean())
    _check_finite(val)
    return val


@dataclass(frozen=True)
class LRHAuditResult:
    """4-axis Linear Representation Hypothesis decomposition: Read vs Erase vs Steer vs Cross-Template."""

    model: str
    family: str
    dtype: str
    features_mode: str
    preset: str
    layer: int
    position: str
    dose: float
    alpha: float
    train_frac: float
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    direction_norm: float
    # Axis 1: READ
    train_auroc: float
    read_auroc: float
    read_cohens_d: float
    rank_read: int
    p_read: float
    p_read_holm: float
    # Axis 2: ERASE
    erase_proj_drop: float
    erase_target_kl: float
    erase_collateral_kl: float
    erase_selectivity: float
    p_erase_target: float
    p_erase_target_holm: float
    p_erase_selectivity: float
    p_erase_selectivity_holm: float
    # Axis 3: STEER
    steer_pos_kl: float
    steer_neg_kl: float
    steer_mean_kl: float
    steer_bidirectional_js: float
    steer_proj_shift_pos: float
    steer_proj_shift_neg: float
    steer_monotonic: bool
    rank_steer_kl: int
    p_steer_kl: float
    p_steer_kl_holm: float
    rank_steer_shift: int
    p_steer_shift: float
    p_steer_shift_holm: float
    # Axis 4: CROSS-TEMPLATE INVARIANCE
    has_template_b: bool
    template_b_train_sha256: str | None
    template_b_eval_sha256: str | None
    cross_template_cosine: float | None
    transfer_auroc_a_to_b: float | None
    transfer_auroc_b_to_a: float | None
    p_transfer_a_to_b: float | None
    p_transfer_a_to_b_holm: float | None
    p_transfer_b_to_a: float | None
    p_transfer_b_to_a_holm: float | None
    # Verdict matrix
    verdict_matrix: dict[str, bool | None]
    lrh_dissociation: bool
    # Provenance
    n_controls: int
    n_perm: int
    seed: int
    warnings: list[str]
    caveat: str
    # Primary 4-axis Holm summary, power metadata, and optional orthogonal diagnostic
    p_erase: float = 1.0
    p_erase_holm: float = 1.0
    p_steer: float = 1.0
    p_steer_holm: float = 1.0
    p_cross_template: float | None = None
    p_cross_template_holm: float | None = None
    axis_power: dict[str, dict[str, Any]] = field(default_factory=dict)
    power_sufficient: bool = False
    exploratory: bool = False
    calibration_null: str = "exchangeable_label_permutation"
    p_erase_vs_orthogonal: float | None = None
    orthogonal_diagnostic: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "features"
        return d


def audit_linear_representation(
    h: ModelHandle,
    layer: int,
    *,
    preset: str | None = None,
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    pos_template_b: Sequence[str] | None = None,
    neg_template_b: Sequence[str] | None = None,
    collateral_texts: Sequence[str] | None = None,
    dose: float = 1.0,
    n_controls: int = 79,
    n_perm: int = 99,
    alpha: float = 0.05,
    train_frac: float = 0.5,
    seed: int = 0,
    position: str = "last",
    chunk_rows: int = UNEMBED_ROW_CHUNK,
    allow_overlap: bool = False,
    include_orthogonal_diagnostic: bool = False,
) -> LRHAuditResult:
    """Decouple Read vs Erase vs Steer vs Cross-Template claims for a linear concept direction at ``layer``.

    Operationalizes the 4-axis LRH falsification protocol with strict unique-prompt TRAIN/EVAL separation,
    exchangeable TRAIN label-permutation nulls for ERASE and STEER (preventing Haar-orthogonal false-positive
    inflation under residual anisotropy), 4-axis Holm-Bonferroni FWER control, explicit statistical power guards
    (``min_attainable_p_holm <= alpha``), and power-gated ``lrh_dissociation``.
    """
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(dose, bool) or not (isinstance(dose, (int, float, np.integer, np.floating)) and math.isfinite(dose) and float(dose) > 0.0):
        raise ValueError(f"dose must be a positive finite float, got {dose!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or int(n_perm) < 1:
        raise ValueError(f"n_perm must be an integer >= 1, got {n_perm!r}")
    if isinstance(alpha, bool) or not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if not isinstance(include_orthogonal_diagnostic, bool):
        raise TypeError(
            f"include_orthogonal_diagnostic must be a bool, got {type(include_orthogonal_diagnostic).__name__}"
        )

    warnings: list[str] = []
    if preset is not None:
        if pos_texts is not None or neg_texts is not None:
            raise ValueError("give either preset or pos_texts/neg_texts, not both")
        p_data = get_lrh_preset(preset)
        pos_a_in: Sequence[str] = p_data["pos_a"]
        neg_a_in: Sequence[str] = p_data["neg_a"]
        if (pos_template_b is None) != (neg_template_b is None):
            raise ValueError("pos_template_b and neg_template_b must either both be provided or both be omitted")
        pos_b_in: Sequence[str] | None = pos_template_b if pos_template_b is not None else p_data["pos_b"]
        neg_b_in: Sequence[str] | None = neg_template_b if neg_template_b is not None else p_data["neg_b"]
        preset_name = p_data["name"]
    else:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or pass preset=...")
        pos_a_in, neg_a_in = pos_texts, neg_texts
        pos_b_in, neg_b_in = pos_template_b, neg_template_b
        preset_name = "custom"

    if (pos_b_in is None) != (neg_b_in is None):
        raise ValueError("pos_template_b and neg_template_b must either both be provided or both be omitted")

    pos_a = _clean_unique_prompt_seq(pos_a_in, "pos_texts", warnings=warnings, require_min_unique=4)
    neg_a = _clean_unique_prompt_seq(neg_a_in, "neg_texts", warnings=warnings, require_min_unique=4)

    has_b = pos_b_in is not None and neg_b_in is not None
    pos_b: list[str] = []
    neg_b: list[str] = []
    exploratory = False
    if has_b:
        assert pos_b_in is not None and neg_b_in is not None
        pos_b = _clean_unique_prompt_seq(pos_b_in, "pos_template_b", warnings=warnings, require_min_unique=4)
        neg_b = _clean_unique_prompt_seq(neg_b_in, "neg_template_b", warnings=warnings, require_min_unique=4)
        ab_overlap = (set(pos_a) | set(neg_a)) & (set(pos_b) | set(neg_b))
        if ab_overlap:
            if not allow_overlap:
                raise ValueError(
                    f"Template A and Template B share {len(ab_overlap)} overlapping prompt string(s); "
                    "pass disjoint templates or allow_overlap=True for exploratory analysis."
                )
            exploratory = True
            warnings.append(
                f"EXPLORATORY: Template A and Template B share {len(ab_overlap)} overlapping prompt string(s) "
                "(allow_overlap=True); all passing verdicts and lrh_dissociation are blocked."
            )

    if collateral_texts is not None:
        col_txts = _clean_unique_prompt_seq(collateral_texts, "collateral_texts", warnings=warnings, require_min_unique=1)
    else:
        col_txts = heldout_passages(0, max_chars=100)[:6]

    dose_f = float(dose)
    nc_i = int(n_controls)
    np_i = int(n_perm)
    alpha_f = float(alpha)
    seed_i = int(seed)

    ss = np.random.SeedSequence(seed_i)
    s_split_a, s_perm_read, s_perm_dirs, s_orth_diag, s_split_b, s_perm_ab, s_perm_ba = ss.spawn(7)

    # ---- Disjoint TRAIN / EVAL split on Template A (separate forwards, zero eval leakage)
    pos_tr, pos_ev, neg_tr, neg_ev = _split_pos_neg(pos_a, neg_a, float(train_frac), np.random.default_rng(s_split_a))
    train_sha = _split_sha(pos_tr, neg_tr)
    eval_sha = _split_sha(pos_ev, neg_ev)

    r_pos_tr = _capture_resid_vecs(h, pos_tr, layer_i, position)
    r_neg_tr = _capture_resid_vecs(h, neg_tr, layer_i, position)
    diff_a = r_pos_tr.mean(dim=0) - r_neg_tr.mean(dim=0)
    dir_norm = float(torch.linalg.vector_norm(diff_a))
    if not math.isfinite(dir_norm) or dir_norm <= 1e-12:
        raise ValueError(f"train mean-difference vector at layer {layer_i} has near-zero norm ({dir_norm:.3e})")
    u_read = diff_a / dir_norm
    train_auc = float(auroc((r_pos_tr @ u_read).numpy(), (r_neg_tr @ u_read).numpy()))

    # Generate n_controls exchangeable TRAIN label-permutation directions on the EXACT SAME training activations
    r_tr_all = torch.cat([r_pos_tr, r_neg_tr], dim=0)
    n_p_tr = len(pos_tr)
    n_tr_tot = int(r_tr_all.shape[0])
    n_label_comb = math.comb(n_tr_tot, n_p_tr)
    if n_label_comb < nc_i:
        warnings.append(
            f"TRAIN label-permutation pool has C({n_tr_tot}, {n_p_tr})={n_label_comb} partitions (< n_controls={nc_i}); "
            "duplicate null directions reduce effective causal null resolution."
        )
    rng_perm_dirs = np.random.default_rng(s_perm_dirs)
    perm_dirs: list[torch.Tensor | None] = []
    for _ in range(nc_i):
        perm_idx = rng_perm_dirs.permutation(n_tr_tot)
        p_idx = torch.as_tensor(perm_idx[:n_p_tr], dtype=torch.long)
        n_idx = torch.as_tensor(perm_idx[n_p_tr:], dtype=torch.long)
        diff_p = r_tr_all[p_idx].mean(dim=0) - r_tr_all[n_idx].mean(dim=0)
        dn_p = float(torch.linalg.vector_norm(diff_p))
        if math.isfinite(dn_p) and dn_p > 1e-12:
            perm_dirs.append(diff_p / dn_p)
        else:
            perm_dirs.append(None)

    # ---- Axis 1: READ on disjoint EVAL
    r_pos_ev = _capture_resid_vecs(h, pos_ev, layer_i, position)
    r_neg_ev = _capture_resid_vecs(h, neg_ev, layer_i, position)
    ev_pos_proj = (r_pos_ev @ u_read).numpy()
    ev_neg_proj = (r_neg_ev @ u_read).numpy()
    read_auc = float(auroc(ev_pos_proj, ev_neg_proj))
    read_d = _safe_cohens_d_arr(ev_pos_proj, ev_neg_proj)
    rank_read, p_read = _label_perm_p(ev_pos_proj, ev_neg_proj, np_i, np.random.default_rng(s_perm_read))

    # ---- Axis 2: ERASE on EVAL calibrated against exchangeable TRAIN label-permutation directions
    eval_all = pos_ev + neg_ev
    ev_batch = h.model_inputs(eval_all)
    ev_sel = last_token_sel(ev_batch["attention_mask"])
    hs_clean = _hidden_with_resid_transform(h, ev_batch, ev_sel)

    col_batch = h.model_inputs(col_txts)
    col_sel = next_token_sel(col_batch["attention_mask"])
    hs_col_clean = _hidden_with_resid_transform(h, col_batch, col_sel)

    r_ev_all = torch.cat([r_pos_ev, r_neg_ev], dim=0)
    proj_before = (r_ev_all @ u_read).numpy()
    rms_before = float(np.sqrt(np.mean(proj_before ** 2)))
    iv_erase = ResidProjectOut(layer_i, u_read, strength=1.0)
    with intervene(h, [iv_erase]):
        cap_erased = _capture(h, ev_batch, resid=[layer_i], clean=False)
    r_ev_erased = _vec_at(cap_erased["resid"][layer_i], cap_erased["mask"], position)
    proj_after = (r_ev_erased @ u_read).numpy()
    rms_after = float(np.sqrt(np.mean(proj_after ** 2)))
    erase_proj_drop = float(1.0 - rms_after / rms_before) if rms_before > 1e-12 else 0.0

    hs_ev_erased = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_erase])
    hs_col_erased = _hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv_erase])
    erase_target_kl = float(_chunked_kl_rows(h, hs_clean, hs_ev_erased, chunk_rows=chunk_rows).mean())
    erase_collateral_kl = float(_chunked_kl_rows(h, hs_col_clean, hs_col_erased, chunk_rows=chunk_rows).mean())
    erase_selectivity = float(erase_target_kl / max(erase_collateral_kl, 1e-8))

    ctrl_erase_t_kls: list[float] = []
    ctrl_erase_sels: list[float] = []
    for u_perm in perm_dirs:
        if u_perm is None:
            ctrl_erase_t_kls.append(0.0)
            ctrl_erase_sels.append(0.0)
            continue
        iv_p = ResidProjectOut(layer_i, u_perm, strength=1.0)
        hs_ev_p = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_p])
        hs_col_p = _hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv_p])
        t_kl_p = float(_chunked_kl_rows(h, hs_clean, hs_ev_p, chunk_rows=chunk_rows).mean())
        c_kl_p = float(_chunked_kl_rows(h, hs_col_clean, hs_col_p, chunk_rows=chunk_rows).mean())
        ctrl_erase_t_kls.append(t_kl_p)
        ctrl_erase_sels.append(float(t_kl_p / max(c_kl_p, 1e-8)))

    _, p_er_t = empirical_p_upper(erase_target_kl, ctrl_erase_t_kls)
    _, p_er_s = empirical_p_upper(erase_selectivity, ctrl_erase_sels)
    p_erase = float(max(p_er_t, p_er_s))

    # Optional geometric Haar-orthogonal diagnostic (strictly secondary metadata, never primary inference)
    p_erase_vs_orth: float | None = None
    orth_diag: dict[str, Any] | None = None
    if include_orthogonal_diagnostic:
        er_orth = causal_erasure_test(
            h,
            u_read,
            layer=layer_i,
            target_texts=eval_all,
            collateral_texts=col_txts,
            n_controls=nc_i,
            strength=1.0,
            seed=int(s_orth_diag.generate_state(1)[0]),
            position=position,
            chunk_rows=chunk_rows,
        )
        p_erase_vs_orth = float(er_orth.p_selectivity)
        orth_diag = {
            "n_controls": nc_i,
            "p_erase_target_vs_orthogonal": float(er_orth.p_target_kl),
            "p_erase_selectivity_vs_orthogonal": float(er_orth.p_selectivity),
            "note": "Secondary geometric Haar-orthogonal diagnostic; primary inference uses exchangeable label permutations.",
        }

    # ---- Axis 3: STEER (+dose / -dose along u_read vs exchangeable TRAIN label-permutation directions)
    iv_pos = ResidAdd(layer_i, u_read, scale=dose_f, units="resid")
    iv_neg = ResidAdd(layer_i, u_read, scale=-dose_f, units="resid")
    hs_pos = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_pos])
    hs_neg = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[iv_neg])

    steer_pos_kl = float(_chunked_kl_rows(h, hs_clean, hs_pos, chunk_rows=chunk_rows).mean())
    steer_neg_kl = float(_chunked_kl_rows(h, hs_clean, hs_neg, chunk_rows=chunk_rows).mean())
    steer_mean_kl = 0.5 * (steer_pos_kl + steer_neg_kl)
    steer_bidir_js = _chunked_js_mean(h, hs_pos, hs_neg, chunk_rows=chunk_rows)

    # Measure bidirectional residual projection shift along u_read at the final layer
    r_clean_fin = hs_clean.detach().double().cpu()
    r_pos_fin = hs_pos.detach().double().cpu()
    r_neg_fin = hs_neg.detach().double().cpu()
    shift_pos = float(((r_pos_fin - r_clean_fin) @ u_read).mean())
    shift_neg = float(((r_neg_fin - r_clean_fin) @ u_read).mean())
    steer_mono = bool(shift_pos > 0.0 and shift_neg < 0.0)

    ctrl_steer_kls: list[float] = []
    ctrl_steer_shifts: list[float] = []
    for u_perm in perm_dirs:
        if u_perm is None:
            ctrl_steer_kls.append(0.0)
            ctrl_steer_shifts.append(0.0)
            continue
        hs_wp = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_perm, scale=dose_f, units="resid")])
        hs_wn = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_perm, scale=-dose_f, units="resid")])
        kl_p = float(_chunked_kl_rows(h, hs_clean, hs_wp, chunk_rows=chunk_rows).mean())
        kl_n = float(_chunked_kl_rows(h, hs_clean, hs_wn, chunk_rows=chunk_rows).mean())
        ctrl_steer_kls.append(0.5 * (kl_p + kl_n))
        ctrl_steer_shifts.append(_chunked_js_mean(h, hs_wp, hs_wn, chunk_rows=chunk_rows))

    r_st_kl, p_st_kl = empirical_p_upper(steer_mean_kl, ctrl_steer_kls)
    r_st_sh, p_st_sh = empirical_p_upper(steer_bidir_js, ctrl_steer_shifts)
    p_steer = float(max(p_st_kl, p_st_sh))

    # ---- Axis 4: CROSS-TEMPLATE INVARIANCE (when Template B is provided)
    tb_train_sha: str | None = None
    tb_eval_sha: str | None = None
    cross_cos: float | None = None
    auc_a2b: float | None = None
    auc_b2a: float | None = None
    p_a2b: float | None = None
    p_b2a: float | None = None
    p_cross: float | None = None

    if has_b:
        pos_b_tr, pos_b_ev, neg_b_tr, neg_b_ev = _split_pos_neg(
            pos_b, neg_b, float(train_frac), np.random.default_rng(s_split_b)
        )
        tb_train_sha = _split_sha(pos_b_tr, neg_b_tr)
        tb_eval_sha = _split_sha(pos_b_ev, neg_b_ev)

        r_b_pos_tr = _capture_resid_vecs(h, pos_b_tr, layer_i, position)
        r_b_neg_tr = _capture_resid_vecs(h, neg_b_tr, layer_i, position)
        diff_b = r_b_pos_tr.mean(dim=0) - r_b_neg_tr.mean(dim=0)
        norm_b = float(torch.linalg.vector_norm(diff_b))
        if not math.isfinite(norm_b) or norm_b <= 1e-12:
            raise ValueError(f"Template B train mean-difference at layer {layer_i} has near-zero norm ({norm_b:.3e})")
        u_b = diff_b / norm_b
        cross_cos = float(u_read @ u_b)

        r_b_pos_ev = _capture_resid_vecs(h, pos_b_ev, layer_i, position)
        r_b_neg_ev = _capture_resid_vecs(h, neg_b_ev, layer_i, position)
        p_a2b_pos = (r_b_pos_ev @ u_read).numpy()
        p_a2b_neg = (r_b_neg_ev @ u_read).numpy()
        auc_a2b = float(auroc(p_a2b_pos, p_a2b_neg))
        _, p_a2b = _label_perm_p(p_a2b_pos, p_a2b_neg, np_i, np.random.default_rng(s_perm_ab))

        p_b2a_pos = (r_pos_ev @ u_b).numpy()
        p_b2a_neg = (r_neg_ev @ u_b).numpy()
        auc_b2a = float(auroc(p_b2a_pos, p_b2a_neg))
        _, p_b2a = _label_perm_p(p_b2a_pos, p_b2a_neg, np_i, np.random.default_rng(s_perm_ba))
        p_cross = float(max(p_a2b, p_b2a))

    # ---- Holm-Bonferroni FWER across the 4 primary axis p-values (or 3 when Template B is absent)
    axis_null_counts: dict[str, int] = {
        "read": np_i,
        "erase": nc_i,
        "steer": nc_i,
    }
    primary_raw_ps: list[float] = [float(p_read), p_erase, p_steer]
    if has_b:
        assert p_cross is not None
        axis_null_counts["cross_template"] = np_i
        primary_raw_ps.append(p_cross)

    n_axes = len(primary_raw_ps)
    primary_holm_ps = holm_bonferroni(primary_raw_ps)
    p_read_h = float(primary_holm_ps[0])
    p_erase_h = float(primary_holm_ps[1])
    p_steer_h = float(primary_holm_ps[2])
    p_cross_h: float | None = float(primary_holm_ps[3]) if has_b else None

    # Power analysis per axis: worst-case Holm-adjusted minimum attainable p-value is n_axes / (n_null + 1)
    axis_power: dict[str, dict[str, Any]] = {}
    for ax_name, ax_n in axis_null_counts.items():
        min_raw = 1.0 / float(ax_n + 1)
        min_holm = min(1.0, float(n_axes) * min_raw)
        underpowered = bool(min_holm > alpha_f + 1e-12)
        axis_power[ax_name] = {
            "n_null": int(ax_n),
            "min_attainable_p_raw": min_raw,
            "min_attainable_p_holm": min_holm,
            "underpowered": underpowered,
        }
        if underpowered:
            needed = math.ceil(float(n_axes) / alpha_f) - 1
            warnings.append(
                f"UNDERPOWERED: axis {ax_name!r} has min_attainable_p_holm={min_holm:.4g} > alpha={alpha_f:g} "
                f"(n_null={ax_n}, n_axes={n_axes}); use at least {needed} null draws to make significance reachable."
            )
    power_sufficient = bool(all(not info["underpowered"] for info in axis_power.values()))

    if exploratory:
        read_passes = False
        erase_passes = False
        steer_passes = False
        cross_passes: bool | None = False if has_b else None
    else:
        read_passes = bool(p_read_h <= alpha_f and read_auc > 0.5)
        erase_passes = bool(p_erase_h <= alpha_f and erase_proj_drop > 0.5)
        steer_passes = bool(p_steer_h <= alpha_f and steer_mono)
        if has_b:
            assert p_cross_h is not None and cross_cos is not None
            cross_passes = bool(p_cross_h <= alpha_f and cross_cos > 0.0)
        else:
            cross_passes = None

    verdict_matrix: dict[str, bool | None] = {
        "read_passes": read_passes,
        "erase_passes": erase_passes,
        "steer_passes": steer_passes,
        "cross_template_passes": cross_passes,
    }
    causal_powered = not axis_power["erase"]["underpowered"] and not axis_power["steer"]["underpowered"]
    if exploratory:
        dissociation = False
    elif read_passes and not (erase_passes and steer_passes):
        if causal_powered:
            dissociation = True
        else:
            dissociation = False
            warnings.append(
                "UNDERPOWERED: causal axes (erase/steer) have min_attainable_p_holm > alpha; "
                "lrh_dissociation is forced to False rather than claiming a dissociation without causal power."
            )
    else:
        dissociation = False

    _check_finite(
        dir_norm,
        train_auc,
        read_auc,
        read_d,
        erase_proj_drop,
        erase_target_kl,
        erase_collateral_kl,
        erase_selectivity,
        steer_pos_kl,
        steer_neg_kl,
        steer_mean_kl,
        steer_bidir_js,
        shift_pos,
        shift_neg,
    )

    cross_txt = (
        f"Cross-template: cos={cross_cos:+.3f}, A->B AUROC={auc_a2b:.3f}, B->A AUROC={auc_b2a:.3f} "
        f"(p={p_cross:.3g}, Holm p={p_cross_h:.3g}). "
        if has_b
        else "Cross-template: omitted (no Template B provided). "
    )
    caveat = (
        f"4-axis LRH decomposition at L{layer_i} ({preset_name}, {position}, dose={dose_f:g} resid) on {h.name} "
        f"({h.dtype}), calibrated via exchangeable TRAIN label permutations across {n_axes} primary axes. "
        f"Read AUROC={read_auc:.3f} (Holm p={p_read_h:.3g}); Erase drop={erase_proj_drop:.1%}, "
        f"sel={erase_selectivity:.3g} (p={p_erase:.3g}, Holm p={p_erase_h:.3g}); Steer mean KL="
        f"{steer_mean_kl:.4g}, monotonic={steer_mono} (p={p_steer:.3g}, Holm p={p_steer_h:.3g}). "
        f"{cross_txt}Power sufficient={power_sufficient}, Dissociation={dissociation}. {EXPLORATORY}"
    )

    return LRHAuditResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        features_mode="lrh",
        preset=preset_name,
        layer=layer_i,
        position=position,
        dose=dose_f,
        alpha=alpha_f,
        train_frac=float(train_frac),
        n_pos_train=len(pos_tr),
        n_neg_train=len(neg_tr),
        n_pos_eval=len(pos_ev),
        n_neg_eval=len(neg_ev),
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        direction_norm=dir_norm,
        train_auroc=train_auc,
        read_auroc=read_auc,
        read_cohens_d=read_d,
        rank_read=int(rank_read),
        p_read=float(p_read),
        p_read_holm=p_read_h,
        erase_proj_drop=erase_proj_drop,
        erase_target_kl=erase_target_kl,
        erase_collateral_kl=erase_collateral_kl,
        erase_selectivity=erase_selectivity,
        p_erase_target=float(p_er_t),
        p_erase_target_holm=p_erase_h,
        p_erase_selectivity=float(p_er_s),
        p_erase_selectivity_holm=p_erase_h,
        steer_pos_kl=steer_pos_kl,
        steer_neg_kl=steer_neg_kl,
        steer_mean_kl=steer_mean_kl,
        steer_bidirectional_js=steer_bidir_js,
        steer_proj_shift_pos=shift_pos,
        steer_proj_shift_neg=shift_neg,
        steer_monotonic=steer_mono,
        rank_steer_kl=int(r_st_kl),
        p_steer_kl=float(p_st_kl),
        p_steer_kl_holm=p_steer_h,
        rank_steer_shift=int(r_st_sh),
        p_steer_shift=float(p_st_sh),
        p_steer_shift_holm=p_steer_h,
        has_template_b=has_b,
        template_b_train_sha256=tb_train_sha,
        template_b_eval_sha256=tb_eval_sha,
        cross_template_cosine=cross_cos,
        transfer_auroc_a_to_b=auc_a2b,
        transfer_auroc_b_to_a=auc_b2a,
        p_transfer_a_to_b=p_a2b,
        p_transfer_a_to_b_holm=p_cross_h,
        p_transfer_b_to_a=p_b2a,
        p_transfer_b_to_a_holm=p_cross_h,
        verdict_matrix=verdict_matrix,
        lrh_dissociation=dissociation,
        n_controls=nc_i,
        n_perm=np_i,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        p_erase=p_erase,
        p_erase_holm=p_erase_h,
        p_steer=p_steer,
        p_steer_holm=p_steer_h,
        p_cross_template=p_cross,
        p_cross_template_holm=p_cross_h,
        axis_power=axis_power,
        power_sufficient=power_sufficient,
        exploratory=exploratory,
        calibration_null="exchangeable_label_permutation",
        p_erase_vs_orthogonal=p_erase_vs_orth,
        orthogonal_diagnostic=orth_diag,
    )


# ============================================================================ Pure-NumPy FastICA & 4-Way Basis Showdown
@dataclass(frozen=True)
class FastICAResult:
    """Deterministic pure-NumPy float64 FastICA decomposition (``logcosh`` / ``tanh`` contrast)."""

    components: np.ndarray  # [m, d] unit-norm mixing directions in original feature space
    unmixing: np.ndarray  # [m, d] unmixing matrix W @ K mapping centered X -> unit-variance sources
    unmixing_directions: np.ndarray  # [m, d] unit-norm rows of unmixing
    mean: np.ndarray  # [d] training column mean
    n_components: int
    n_components_requested: int
    effective_rank: int
    n_iter: int
    converged: bool
    final_tol: float
    seed: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X[N, d]`` into the ``n_components`` independent source coordinates."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.mean.shape[0]:
            raise ValueError(f"X must be 2-D with width {self.mean.shape[0]}, got shape {arr.shape}")
        if not bool(np.isfinite(arr).all()):
            raise FloatingPointError("X contains NaN or Inf values")
        return (arr - self.mean[None, :]) @ self.unmixing.T


def fit_fastica(
    X: np.ndarray,
    n_components: int,
    *,
    max_iter: int = 200,
    tol: float = 1e-5,
    seed: int = 0,
) -> FastICAResult:
    """Deterministic pure-NumPy float64 symmetric FastICA with SVD whitening (safe for ``N < d``).

    Centers ``X[N, d]``, whitens via truncated thin SVD over active singular values (handling rank-deficient
    ``N < d`` without NaN/Inf), and runs symmetric fixed-point FastICA with ``g(u) = tanh(u)``,
    ``g'(u) = 1 - tanh^2(u)`` and exact SVD polar decorrelation.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"fit_fastica expects a 2-D array with N >= 2 and d >= 1, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError("fit_fastica input X contains NaN or Inf values")
    if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or int(n_components) < 1:
        raise ValueError(f"n_components must be an integer >= 1, got {n_components!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")
    if isinstance(tol, bool) or not (isinstance(tol, (int, float)) and math.isfinite(tol) and float(tol) > 0.0):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    n_samples, d = arr.shape
    nc_req = int(n_components)
    max_it = int(max_iter)
    tol_f = float(tol)
    seed_i = int(seed)

    mean = arr.mean(axis=0)
    xc = arr - mean[None, :]
    u_svd, s_svd, vt_svd = np.linalg.svd(xc, full_matrices=False)
    if s_svd.size == 0 or float(s_svd[0]) <= 1e-15:
        raise ValueError("fit_fastica input X has near-zero variance")

    eps = np.finfo(np.float64).eps
    thresh = max(n_samples, d) * eps * float(s_svd[0])
    eff_rank = int(np.sum(s_svd > thresh))
    if eff_rank < 1:
        raise ValueError("fit_fastica input X has zero effective rank")

    m = min(nc_req, eff_rank)
    sqrt_n = math.sqrt(float(n_samples))
    u_m = u_svd[:, :m]  # [N, m]
    s_m = s_svd[:m]  # [m]
    vt_m = vt_svd[:m, :]  # [m, d]

    # Exact unit-variance whitened matrix Z[N, m]: Z^T Z / N = I_m
    Z = u_m * sqrt_n  # [N, m]
    K = (sqrt_n / s_m)[:, None] * vt_m  # [m, d]
    K_pinv = vt_m.T * (s_m / sqrt_n)[None, :]  # [d, m]

    rng = np.random.default_rng(seed_i)
    w_init = rng.standard_normal((m, m))
    u0, _, vt0 = np.linalg.svd(w_init, full_matrices=False)
    W = u0 @ vt0  # exact orthogonal [m, m]

    converged = False
    final_lim = math.inf
    n_iter = 0
    for it in range(1, max_it + 1):
        n_iter = it
        wx = W @ Z.T  # [m, N]
        g_wx = np.tanh(wx)
        gp_wx = 1.0 - g_wx * g_wx
        W_new = (g_wx @ Z) / float(n_samples) - gp_wx.mean(axis=1, keepdims=True) * W
        uw, _, vtw = np.linalg.svd(W_new, full_matrices=False)
        W_orth = uw @ vtw
        lim = float(np.max(np.abs(np.abs(np.sum(W_orth * W, axis=1)) - 1.0)))
        W = W_orth
        final_lim = lim
        if lim < tol_f:
            converged = True
            break

    # Mixing matrix A[d, m] = K_pinv @ W.T -> mixing directions are columns of A (rows of A.T)
    unmixing = W @ K  # [m, d]
    mixing_rows = (K_pinv @ W.T).T  # [m, d]

    mix_norms = np.linalg.norm(mixing_rows, axis=1, keepdims=True)
    mix_norms = np.where(mix_norms > 1e-12, mix_norms, 1.0)
    components = mixing_rows / mix_norms

    unmix_norms = np.linalg.norm(unmixing, axis=1, keepdims=True)
    unmix_norms = np.where(unmix_norms > 1e-12, unmix_norms, 1.0)
    unmix_dirs = unmixing / unmix_norms

    if not (bool(np.isfinite(components).all()) and bool(np.isfinite(unmixing).all())):
        raise FloatingPointError("fit_fastica produced non-finite components")

    return FastICAResult(
        components=components,
        unmixing=unmixing,
        unmixing_directions=unmix_dirs,
        mean=mean,
        n_components=m,
        n_components_requested=nc_req,
        effective_rank=eff_rank,
        n_iter=n_iter,
        converged=converged,
        final_tol=float(final_lim),
        seed=seed_i,
    )


def _capture_mlp_vecs(
    h: ModelHandle,
    texts: Sequence[str],
    layer: int,
    position: str,
    batch_size: int = 16,
) -> torch.Tensor:
    """Hook-isolated MLP activations at ``layer`` reduced to ``[N, d_mlp]`` float64 CPU."""
    chunks: list[torch.Tensor] = []
    for s in range(0, len(texts), batch_size):
        batch = h.model_inputs(list(texts[s : s + batch_size]))
        cap = _capture(h, batch, layers=[layer], clean=True)
        chunks.append(_vec_at(cap["acts"][layer], cap["mask"], position))
    return torch.cat(chunks, dim=0)


def _best_feature_by_train_d(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    live_mask: np.ndarray,
) -> tuple[int, float, int]:
    """Select column ``j`` among ``live_mask`` maximizing ``|Cohen's d|`` on TRAIN; return ``(idx, d_signed, sign)``."""
    n_p, n_n = pos_scores.shape[0], neg_scores.shape[0]
    mu_p = pos_scores.mean(axis=0)
    mu_n = neg_scores.mean(axis=0)
    diff = mu_p - mu_n
    df = max(n_p + n_n - 2, 1)
    ss = np.sum((pos_scores - mu_p[None, :]) ** 2, axis=0) + np.sum((neg_scores - mu_n[None, :]) ** 2, axis=0)
    sp = np.sqrt(ss / float(df))
    ds = np.where(sp > 1e-12, diff / np.where(sp > 1e-12, sp, 1.0), np.where(np.abs(diff) > 1e-12, np.sign(diff) * 1e6, 0.0))
    abs_ds = np.where(live_mask, np.abs(ds), -1.0)
    best_j = int(np.argmax(abs_ds))
    d_val = float(ds[best_j])
    sign = 1 if d_val >= 0.0 else -1
    return best_j, d_val, sign


@dataclass(frozen=True)
class BasisScoreEntry:
    """Held-out evaluation of one concept basis (linear probe, native MLP neuron, FastICA, or SAE feature)."""

    basis: str
    selection_info: str
    train_cohens_d: float
    train_auroc: float
    heldout_auroc: float
    heldout_cohens_d: float
    erasure_proj_drop: float
    erasure_target_kl: float
    erasure_collateral_kl: float
    erasure_selectivity: float
    p_erasure_target: float
    p_erasure_selectivity: float
    p_erasure_selectivity_holm: float
    steering_kl: float
    p_steering_kl: float
    p_steering_kl_holm: float


@dataclass(frozen=True)
class BasisShowdownResult:
    """Head-to-head comparison of Linear Probe vs Native MLP Neuron vs FastICA vs SAE on one shared TRAIN/EVAL split."""

    model: str
    family: str
    dtype: str
    features_mode: str
    preset: str
    layer: int
    position: str
    dose: float
    train_frac: float
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    n_ica_components: int
    ica_converged: bool
    has_sae: bool
    sae_source: str | None
    bases: list[BasisScoreEntry]
    pairwise_cosines: dict[str, dict[str, float]]
    best_by_heldout_auroc: str
    best_by_erasure_selectivity: str
    best_by_steering_kl: str
    n_controls: int
    seed: int
    warnings: list[str]
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "features"
        return d


def compare_concept_bases(
    h: ModelHandle,
    layer: int,
    *,
    sae: SAEWeights | None = None,
    preset: str | None = "factual_vs_math",
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    collateral_texts: Sequence[str] | None = None,
    n_ica_components: int = 8,
    n_controls: int = 19,
    dose: float = 1.0,
    train_frac: float = 0.5,
    seed: int = 0,
    position: str = "last",
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> BasisShowdownResult:
    """Compare Linear Probe, Native MLP Neuron, FastICA, and (optional) SAE on one shared zero-leakage TRAIN/EVAL split.

    Every basis fits or selects its direction strictly on TRAIN activations and is scored identically on disjoint EVAL
    prompts using held-out AUROC, Cohen's d, Haar-orthogonal causal erasure selectivity, and Haar-rotated steering KL,
    plus the exact pairwise cosine matrix between all selected directions.
    """
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(n_ica_components, bool) or not isinstance(n_ica_components, (int, np.integer)) or int(n_ica_components) < 1:
        raise ValueError(f"n_ica_components must be an integer >= 1, got {n_ica_components!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(dose, bool) or not (isinstance(dose, (int, float, np.integer, np.floating)) and math.isfinite(dose) and float(dose) > 0.0):
        raise ValueError(f"dose must be a positive finite float, got {dose!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if sae is not None:
        if not isinstance(sae, SAEWeights):
            raise TypeError(f"sae must be an SAEWeights instance, got {type(sae).__name__}")
        if sae.d_model != h.d_model:
            raise ValueError(f"SAE d_model={sae.d_model} does not match model d_model={h.d_model}")
        if sae.layer != layer_i:
            raise ValueError(f"SAE layer {sae.layer} does not match requested layer {layer_i}")

    warnings: list[str] = []
    if pos_texts is not None or neg_texts is not None:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or use preset=...")
        pos_in: Sequence[str] = pos_texts
        neg_in: Sequence[str] = neg_texts
        preset_name = "custom"
    else:
        if preset is None:
            raise ValueError("give either preset or pos_texts/neg_texts")
        key = preset.strip().lower()
        if key in LRH_PRESETS:
            p_info = get_lrh_preset(key)
            pos_in, neg_in = p_info["pos_a"], p_info["neg_a"]
            preset_name = key
        elif key in SCAN_PRESETS:
            pos_in, neg_in = get_scan_preset(key)
            preset_name = key
        else:
            valid = tuple(sorted(set(LRH_PRESETS) | set(SCAN_PRESETS)))
            raise ValueError(f"unknown preset {preset!r}; expected one of {valid}")

    pos = _clean_unique_prompt_seq(pos_in, "pos_texts", warnings=warnings, require_min_unique=4)
    neg = _clean_unique_prompt_seq(neg_in, "neg_texts", warnings=warnings, require_min_unique=4)
    if collateral_texts is not None:
        col_clean: Sequence[str] | None = _clean_unique_prompt_seq(
            collateral_texts, "collateral_texts", warnings=warnings, require_min_unique=1
        )
    else:
        col_clean = None

    nc_i = int(n_controls)
    dose_f = float(dose)
    seed_i = int(seed)

    ss = np.random.SeedSequence(seed_i)
    s_split, s_ica, s_steer_haar, s_erase_root = ss.spawn(4)

    # Shared zero-leakage TRAIN / EVAL split
    pos_tr, pos_ev, neg_tr, neg_ev = _split_pos_neg(pos, neg, float(train_frac), np.random.default_rng(s_split))
    train_sha = _split_sha(pos_tr, neg_tr)
    eval_sha = _split_sha(pos_ev, neg_ev)

    # ---- Stage 1: TRAIN-only fitting/selection (separate forwards, zero eval leakage)
    r_pos_tr = _capture_resid_vecs(h, pos_tr, layer_i, position)
    r_neg_tr = _capture_resid_vecs(h, neg_tr, layer_i, position)
    a_pos_tr = _capture_mlp_vecs(h, pos_tr, layer_i, position)
    a_neg_tr = _capture_mlp_vecs(h, neg_tr, layer_i, position)

    selected: list[tuple[str, str, torch.Tensor, float, float]] = []

    # 1. linear_probe
    diff = r_pos_tr.mean(dim=0) - r_neg_tr.mean(dim=0)
    dn = float(torch.linalg.vector_norm(diff))
    if not math.isfinite(dn) or dn <= 1e-12:
        raise ValueError(f"train mean-difference at layer {layer_i} has near-zero norm ({dn:.3e})")
    u_probe = diff / dn
    tr_p_pr = (r_pos_tr @ u_probe).numpy()
    tr_n_pr = (r_neg_tr @ u_probe).numpy()
    selected.append(("linear_probe", f"L{layer_i} mean-diff", u_probe, _safe_cohens_d_arr(tr_p_pr, tr_n_pr), float(auroc(tr_p_pr, tr_n_pr))))

    # 2. native_mlp_neuron
    W_down64 = h.w_out(layer_i).detach().double().cpu()  # [d_model, d_mlp]
    mlp_norms = torch.linalg.vector_norm(W_down64, dim=0)
    mlp_live = (mlp_norms > 1e-12).numpy()
    if not bool(mlp_live.any()):
        raise ValueError(f"layer {layer_i} has no non-zero W_out columns for native_mlp_neuron basis")
    n_best, _, s_mlp = _best_feature_by_train_d(a_pos_tr.numpy(), a_neg_tr.numpy(), mlp_live)
    u_mlp = (float(s_mlp) * W_down64[:, n_best]) / mlp_norms[n_best]
    tr_p_m = (r_pos_tr @ u_mlp).numpy()
    tr_n_m = (r_neg_tr @ u_mlp).numpy()
    selected.append((
        "native_mlp_neuron",
        f"L{layer_i} N{n_best} {'+' if s_mlp > 0 else '-'}",
        u_mlp,
        _safe_cohens_d_arr(tr_p_m, tr_n_m),
        float(auroc(tr_p_m, tr_n_m)),
    ))

    # 3. fastica
    r_tr_all = torch.cat([r_pos_tr, r_neg_tr], dim=0).numpy()
    ica_seed = int(s_ica.generate_state(1)[0])
    ica = fit_fastica(r_tr_all, n_components=int(n_ica_components), seed=ica_seed)
    if not ica.converged:
        warnings.append(f"FastICA did not reach tol within {ica.n_iter} iterations (final_tol={ica.final_tol:.3e}).")
    s_pos_tr = ica.transform(r_pos_tr.numpy())
    s_neg_tr = ica.transform(r_neg_tr.numpy())
    ica_live = np.ones(ica.n_components, dtype=bool)
    c_best, _, s_ica_sign = _best_feature_by_train_d(s_pos_tr, s_neg_tr, ica_live)
    u_ica_raw = torch.from_numpy(float(s_ica_sign) * ica.components[c_best])
    u_ica = u_ica_raw / torch.linalg.vector_norm(u_ica_raw)
    tr_p_i = (r_pos_tr @ u_ica).numpy()
    tr_n_i = (r_neg_tr @ u_ica).numpy()
    selected.append((
        "fastica",
        f"IC{c_best} ({'+' if s_ica_sign > 0 else '-'}, m={ica.n_components})",
        u_ica,
        _safe_cohens_d_arr(tr_p_i, tr_n_i),
        float(auroc(tr_p_i, tr_n_i)),
    ))

    # 4. sae_feature (optional)
    if sae is not None:
        z_pos_tr = sae.encode(r_pos_tr).double().cpu().numpy()
        z_neg_tr = sae.encode(r_neg_tr).double().cpu().numpy()
        W_dec64 = sae.W_dec.detach().double().cpu()
        dec_norms = torch.linalg.vector_norm(W_dec64, dim=0)
        dec_live = (dec_norms > 1e-12).numpy()
        if not bool(dec_live.any()):
            raise ValueError("SAE has no non-zero decoder columns")
        f_best, _, s_sae = _best_feature_by_train_d(z_pos_tr, z_neg_tr, dec_live)
        u_sae = (float(s_sae) * W_dec64[:, f_best]) / dec_norms[f_best]
        tr_p_s = (r_pos_tr @ u_sae).numpy()
        tr_n_s = (r_neg_tr @ u_sae).numpy()
        selected.append((
            "sae_feature",
            f"L{layer_i} F{f_best} ({'+' if s_sae > 0 else '-'}, {sae.activation})",
            u_sae,
            _safe_cohens_d_arr(tr_p_s, tr_n_s),
            float(auroc(tr_p_s, tr_n_s)),
        ))

    # ---- Stage 2: Disjoint EVAL scoring for all bases on identical EVAL prompts & shared Haar steering controls
    r_pos_ev = _capture_resid_vecs(h, pos_ev, layer_i, position)
    r_neg_ev = _capture_resid_vecs(h, neg_ev, layer_i, position)
    eval_all = pos_ev + neg_ev
    ev_batch = h.model_inputs(eval_all)
    ev_sel = last_token_sel(ev_batch["attention_mask"])
    hs_clean = _hidden_with_resid_transform(h, ev_batch, ev_sel)

    haar_dirs = _haar_unit_directions(h.d_model, nc_i, np.random.default_rng(s_steer_haar))
    ctrl_steer_kls: list[float] = []
    for w_dir in haar_dirs:
        hs_wp = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, w_dir, scale=dose_f, units="resid")])
        hs_wn = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, w_dir, scale=-dose_f, units="resid")])
        kl_p = float(_chunked_kl_rows(h, hs_clean, hs_wp, chunk_rows=chunk_rows).mean())
        kl_n = float(_chunked_kl_rows(h, hs_clean, hs_wn, chunk_rows=chunk_rows).mean())
        ctrl_steer_kls.append(0.5 * (kl_p + kl_n))

    erase_seeds = s_erase_root.spawn(len(selected))
    raw_entries: list[dict[str, Any]] = []
    for idx_b, (b_name, sel_info, u_b, tr_d, tr_auc) in enumerate(selected):
        ev_p = (r_pos_ev @ u_b).numpy()
        ev_n = (r_neg_ev @ u_b).numpy()
        ho_auc = float(auroc(ev_p, ev_n))
        ho_d = _safe_cohens_d_arr(ev_p, ev_n)

        er = causal_erasure_test(
            h,
            u_b,
            layer=layer_i,
            target_texts=eval_all,
            collateral_texts=col_clean,
            n_controls=nc_i,
            strength=1.0,
            seed=int(erase_seeds[idx_b].generate_state(1)[0]),
            position=position,
            chunk_rows=chunk_rows,
        )
        for w in er.warnings:
            if w not in warnings:
                warnings.append(w)

        hs_bp = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_b, scale=dose_f, units="resid")])
        hs_bn = _hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_b, scale=-dose_f, units="resid")])
        kl_bp = float(_chunked_kl_rows(h, hs_clean, hs_bp, chunk_rows=chunk_rows).mean())
        kl_bn = float(_chunked_kl_rows(h, hs_clean, hs_bn, chunk_rows=chunk_rows).mean())
        st_kl = 0.5 * (kl_bp + kl_bn)
        _, p_st = empirical_p_upper(st_kl, ctrl_steer_kls)
        _check_finite(ho_auc, ho_d, st_kl, p_st)

        raw_entries.append({
            "basis": b_name,
            "selection_info": sel_info,
            "train_cohens_d": tr_d,
            "train_auroc": tr_auc,
            "heldout_auroc": ho_auc,
            "heldout_cohens_d": ho_d,
            "erasure_proj_drop": float(er.projection_drop_fraction),
            "erasure_target_kl": float(er.target_kl),
            "erasure_collateral_kl": float(er.collateral_kl),
            "erasure_selectivity": float(er.selectivity_ratio),
            "p_erasure_target": float(er.p_target_kl),
            "p_erasure_selectivity": float(er.p_selectivity),
            "steering_kl": st_kl,
            "p_steering_kl": float(p_st),
        })

    sel_holm = holm_bonferroni([e["p_erasure_selectivity"] for e in raw_entries])
    st_holm = holm_bonferroni([e["p_steering_kl"] for e in raw_entries])
    entries = [
        BasisScoreEntry(
            **e,
            p_erasure_selectivity_holm=float(sel_holm[i]),
            p_steering_kl_holm=float(st_holm[i]),
        )
        for i, e in enumerate(raw_entries)
    ]

    # Exact pairwise cosine matrix between all selected unit directions
    pairwise_cos: dict[str, dict[str, float]] = {}
    for name_i, _, u_i, _, _ in selected:
        row: dict[str, float] = {}
        for name_j, _, u_j, _, _ in selected:
            row[name_j] = 1.0 if name_i == name_j else float(max(-1.0, min(1.0, float(u_i @ u_j))))
        pairwise_cos[name_i] = row

    best_auc = max(entries, key=lambda e: (e.heldout_auroc, e.heldout_cohens_d)).basis
    best_er = max(entries, key=lambda e: (e.erasure_selectivity, e.erasure_target_kl)).basis
    best_st = max(entries, key=lambda e: e.steering_kl).basis

    summary_str = ", ".join(
        f"{e.basis}(AUROC={e.heldout_auroc:.2f}, er_sel={e.erasure_selectivity:.2g}, st_KL={e.steering_kl:.3g})"
        for e in entries
    )
    caveat = (
        f"Concept-basis showdown at L{layer_i} ({preset_name}, {position}, dose={dose_f:g} resid) over shared split "
        f"({len(pos_tr)}+{len(neg_tr)} TRAIN / {len(pos_ev)}+{len(neg_ev)} EVAL) on {h.name} ({h.dtype}). "
        f"Results: {summary_str}. {EXPLORATORY}"
    )

    return BasisShowdownResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        features_mode="compare",
        preset=preset_name,
        layer=layer_i,
        position=position,
        dose=dose_f,
        train_frac=float(train_frac),
        n_pos_train=len(pos_tr),
        n_neg_train=len(neg_tr),
        n_pos_eval=len(pos_ev),
        n_neg_eval=len(neg_ev),
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        n_ica_components=ica.n_components,
        ica_converged=ica.converged,
        has_sae=sae is not None,
        sae_source=None if sae is None else sae.source,
        bases=entries,
        pairwise_cosines=pairwise_cos,
        best_by_heldout_auroc=best_auc,
        best_by_erasure_selectivity=best_er,
        best_by_steering_kl=best_st,
        n_controls=nc_i,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
    )
