"""Pure-safetensors Sparse Autoencoder (SAE) I/O, causal ablation, and 5-axis feature falsification audit."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from assay.analysis.audit import EXPLORATORY, capture_activations, check_finite, heldout_passages
from assay.analysis.interactions import is_layernorm
from assay.analysis.oscilloscope import radial_unembed_stats, unembedding_gram
from assay.core.engine import UNEMBED_ROW_CHUNK, kl_rows, last_token_sel, next_token_sel, unembed_rows
from assay.core.hooks import ResidAdd, intervene, suspended
from assay.core.model import (
    ModelHandle,
    check_text,
    default_hub_cache,
    file_sha256,
    normalize_model_source,
    preflight_safetensors,
    read_json,
)
from assay.core.stats import bootstrap_ci, empirical_p_upper, holm_bonferroni, json_safe

__all__ = [
    "SAE_ACTIVATIONS",
    "SAEWeights",
    "load_sae",
    "save_sae",
    "tiny_sae",
    "sae_ablate_residual",
    "SAEFeatureAuditResult",
    "audit_sae_feature",
    "haar_unit_directions",
    "hidden_with_resid_transform",
    "chunked_kl_rows",
    "prompt_means_from_sel",
]

SAE_ACTIVATIONS: tuple[str, ...] = ("relu", "topk", "jumprelu")

_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_SAE_WEIGHT_CANDIDATES = ("sae_weights.safetensors", "params.safetensors", "model.safetensors", "weights.safetensors")
_SAE_CONFIG_CANDIDATES = ("cfg.json", "config.json")
_SAE_SUBFOLDER_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")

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


def _normalize_sae_subfolder(subfolder: str | os.PathLike[str] | None) -> str | None:
    """Validate an optional relative POSIX subfolder path (e.g. ``layer_12/width_16k/canonical``)."""
    if subfolder is None:
        return None
    raw = os.fspath(subfolder) if isinstance(subfolder, os.PathLike) else subfolder
    check_text(raw, "SAE subfolder")
    if len(raw) > 512:
        raise ValueError("SAE subfolder exceeds 512 characters")
    if raw != raw.strip() or any(ch in raw for ch in ("\\", ":", "?", "#")) or raw.startswith("/") or raw.endswith("/"):
        raise ValueError(f"invalid SAE subfolder {raw!r}; expected a relative POSIX path like 'layer_12/width_16k'")
    parts = raw.split("/")
    for seg in parts:
        if not seg or seg in (".", "..") or ".." in seg or _SAE_SUBFOLDER_SEG_RE.fullmatch(seg) is None:
            raise ValueError(f"invalid SAE subfolder segment {seg!r} in {raw!r}")
    return "/".join(parts)


def _hf_cache_blobs_dir(root: Path) -> Path | None:
    """If ``root`` is (or lies inside) a local HF Hub ``.../snapshots/<rev>`` directory, return its sibling ``blobs`` dir."""
    resolved = root.resolve()
    for cand in (resolved, *resolved.parents):
        parent = cand.parent
        if parent.name == "snapshots" and cand.name not in ("", ".", ".."):
            blobs_dir = (parent.parent / "blobs").resolve()
            if blobs_dir.is_dir():
                return blobs_dir
            return None
    return None


def _is_within_sae_roots(raw_file: Path, resolved_file: Path, root: Path, blobs_dir: Path | None) -> bool:
    if resolved_file.is_relative_to(root):
        return True
    if blobs_dir is not None and raw_file.is_symlink() and resolved_file.is_relative_to(blobs_dir):
        return True
    return False


def _resolve_sae_files(
    source: str | os.PathLike[str],
    *,
    subfolder: str | os.PathLike[str] | None = None,
    revision: str | None,
    cache_dir: str | None,
) -> tuple[Path, Path | None, str]:
    """Resolve ``(safetensors_path, optional_cfg_path, canonical_source)`` under Assay's security boundary."""
    src_str = os.fspath(source) if isinstance(source, os.PathLike) else source
    check_text(src_str, "SAE source")
    clean_sub = _normalize_sae_subfolder(subfolder)
    if src_str.startswith(("\\\\", "//")):
        raise ValueError("UNC network paths are refused")

    if "://" in src_str:
        repo_id, rev, _ = normalize_model_source(src_str, revision=revision)
        return _download_sae_from_hub(repo_id, rev, cache_dir, subfolder=clean_sub)

    p = Path(src_str).expanduser()
    if p.suffix.lower() in _PICKLE_SUFFIXES:
        raise ValueError("refusing pickled SAE weights (.bin/.pt/.pth/.ckpt/.pkl); only safetensors format is accepted")

    try:
        exists = p.exists()
    except OSError:
        exists = False

    if exists:
        if p.is_file():
            if clean_sub is not None:
                raise ValueError("subfolder cannot be combined with a single .safetensors file path")
            if p.suffix.lower() != ".safetensors":
                raise ValueError(f"unsupported SAE file {p.name!r}; expected a .safetensors file or directory")
            preflight_safetensors(p)
            cfg_p = None
            for cname in _SAE_CONFIG_CANDIDATES:
                cand = p.parent / cname
                if cand.exists() or cand.is_symlink():
                    cfg_p = cand
                    break
            return p.resolve(), cfg_p.resolve() if cfg_p is not None else None, str(p.resolve())

        if p.is_dir():
            resolved_dir, _, _ = normalize_model_source(str(p), revision=revision)
            root = Path(resolved_dir).resolve()
            blobs_dir = _hf_cache_blobs_dir(root)
            if clean_sub is not None:
                target_dir = (root / clean_sub).resolve()
                if not target_dir.is_relative_to(root):
                    raise ValueError(f"SAE subfolder {clean_sub!r} escapes directory {root}")
                if not target_dir.is_dir():
                    raise FileNotFoundError(f"SAE subfolder {clean_sub!r} not found in {root}")
            else:
                target_dir = root
            entries = sorted(target_dir.iterdir())
            st_files = [fp for fp in entries if fp.suffix.lower() == ".safetensors"]
            if not st_files:
                if any(fp.suffix.lower() in _PICKLE_SUFFIXES for fp in entries):
                    raise ValueError(
                        "refusing pickled SAE weights (.bin/.pt/.pth/.ckpt/.pkl); convert SAE to safetensors"
                    )
                raise FileNotFoundError(f"SAE directory {target_dir} contains no .safetensors weight file")
            wts_p: Path | None = None
            for wname in _SAE_WEIGHT_CANDIDATES:
                cand = target_dir / wname
                if cand.exists():
                    wts_p = cand
                    break
            if wts_p is None:
                if len(st_files) > 1:
                    raise ValueError(
                        f"SAE directory {target_dir} contains multiple .safetensors files "
                        f"({[f.name for f in st_files]}); pass the exact .safetensors file path"
                    )
                wts_p = st_files[0]
            wts_res = wts_p.resolve()
            if not _is_within_sae_roots(wts_p, wts_res, root, blobs_dir):
                raise ValueError(f"SAE weights file {wts_p.name!r} escapes directory {root}")
            preflight_safetensors(wts_res)
            cfg_p = None
            for cname in _SAE_CONFIG_CANDIDATES:
                cand = target_dir / cname
                if cand.exists() or cand.is_symlink():
                    cfg_p = cand
                    break
            cfg_res: Path | None = None
            if cfg_p is not None:
                cfg_res = cfg_p.resolve()
                if not _is_within_sae_roots(cfg_p, cfg_res, root, blobs_dir):
                    raise ValueError(f"SAE config file {cfg_p.name!r} escapes directory {root}")
            return wts_res, cfg_res, str(target_dir)

    # Not an existing local file or directory: enforce Assay's Hub/path allowlist
    repo_id, rev, _ = normalize_model_source(src_str, revision=revision)
    return _download_sae_from_hub(repo_id, rev, cache_dir, subfolder=clean_sub)


def _download_sae_from_hub(
    repo_id: str,
    rev: str | None,
    cache_dir: str | None,
    *,
    subfolder: str | None = None,
) -> tuple[Path, Path | None, str]:
    from huggingface_hub import hf_hub_download

    cdir = cache_dir or default_hub_cache()
    dl_kw: dict[str, Any] = {"revision": rev, "cache_dir": cdir}
    if subfolder is not None:
        dl_kw["subfolder"] = subfolder
    wts_p: Path | None = None
    last_err: Exception | None = None
    for wname in _SAE_WEIGHT_CANDIDATES:
        try:
            wts_p = Path(hf_hub_download(repo_id, wname, **dl_kw))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            if any("EntryNotFound" in c.__name__ for c in type(e).__mro__):
                continue
            raise
    if wts_p is None:
        sub_note = f" (subfolder={subfolder!r})" if subfolder else ""
        raise ValueError(
            f"SAE repo {repo_id!r}{sub_note} has none of {_SAE_WEIGHT_CANDIDATES}; refusing pickled SAE weights"
        ) from last_err
    preflight_safetensors(wts_p)

    cfg_p: Path | None = None
    for cname in _SAE_CONFIG_CANDIDATES:
        try:
            cfg_p = Path(hf_hub_download(repo_id, cname, **dl_kw))
            break
        except Exception as e:  # noqa: BLE001
            if any("EntryNotFound" in c.__name__ for c in type(e).__mro__):
                continue
            raise
    canon_src = f"{repo_id}/{subfolder}" if subfolder else repo_id
    return wts_p, cfg_p, canon_src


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
    subfolder: str | os.PathLike[str] | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    expected_sha256: str | None = None,
) -> SAEWeights:
    """Load an SAE in pure safetensors format under Assay's exact untrusted-source security boundary.

    Supports local files/directories and Hugging Face Hub repositories, including optional relative ``subfolder``
    paths (e.g. Gemma-Scope / Qwen-Scope layouts) and pinned ``revision`` refs. Enforces
    :func:`assay.core.model.normalize_model_source`, refuses pickled ``.bin``/``.pt`` files unconditionally,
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

    wts_path, cfg_path, canon_src = _resolve_sae_files(
        source, subfolder=subfolder, revision=revision, cache_dir=cache_dir
    )
    cfg = read_json(cfg_path, cfg_path.name) if cfg_path is not None else {}

    sha = file_sha256(wts_path)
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


def haar_unit_directions(d: int, n: int, rng: np.random.Generator) -> list[torch.Tensor]:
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


def hidden_with_resid_transform(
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


def chunked_kl_rows(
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


def prompt_means_from_sel(values: np.ndarray, sel: torch.Tensor) -> np.ndarray:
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



def _validate_sae_audit_inputs(
    h: ModelHandle,
    sae: SAEWeights,
    feature_idx: int,
    target_texts: Sequence[str],
    collateral_texts: Sequence[str] | None,
    dose: float,
    n_controls: int,
    n_mixtures: int,
    seed: int,
    position: str,
) -> tuple[int, list[str], list[str], int, int, int, float]:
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
    return f_idx, tgt, col, int(n_controls), int(n_mixtures), int(seed), float(dose)


def _sae_recon_and_siblings(
    h: ModelHandle,
    sae: SAEWeights,
    f_idx: int,
    tgt_batch: dict[str, torch.Tensor],
    tgt_sel: torch.Tensor,
    hs_tgt_clean: torch.Tensor,
    *,
    chunk_rows: int,
    warnings: list[str],
) -> dict[str, Any]:
    layer = sae.layer
    cap_tgt = capture_activations(h, tgt_batch, resid=[layer], clean=True)
    x_raw = cap_tgt["resid"][layer]
    mask_cpu = cap_tgt["mask"].bool().cpu()
    x_tokens = x_raw[mask_cpu].double()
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

    z_abl_full = z64.clone()
    z_abl_full[:, f_idx] = 0.0
    x_abl_full = sae.decode(z_abl_full).double() + (x_tokens - x_hat64)
    x_abl_fast = sae_ablate_residual(sae, x_tokens, f_idx).double()
    err_term_diff = float((x_abl_fast - x_abl_full).abs().max())
    check_finite(mean_l0, r2, firing_rate, mean_act, max_act, err_term_diff)

    def _recon_transform(hs: torch.Tensor) -> torch.Tensor:
        xh, _ = sae.forward(hs)
        return xh.to(dtype=hs.dtype)

    hs_tgt_recon = hidden_with_resid_transform(h, tgt_batch, tgt_sel, layer=layer, transform=_recon_transform)
    recon_kl = float(chunked_kl_rows(h, hs_tgt_clean, hs_tgt_recon, chunk_rows=chunk_rows).mean())

    W_dec64 = sae.W_dec.detach().double().cpu()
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

    return {
        "n_tok": n_tok,
        "z64": z64,
        "mean_l0": mean_l0,
        "r2": r2,
        "recon_kl": recon_kl,
        "firing_rate": firing_rate,
        "mean_act": mean_act,
        "max_act": max_act,
        "err_term_diff": err_term_diff,
        "u_f": u_f,
        "W_dec_unit": W_dec_unit,
        "other_idxs": other_idxs,
        "top_siblings": top_siblings,
        "max_sib_cos": max_sib_cos,
        "absorption_warn": absorption_warn,
    }


def _sae_ablation_axis(
    h: ModelHandle,
    sae: SAEWeights,
    f_idx: int,
    z64: torch.Tensor,
    tgt_batch: dict[str, torch.Tensor],
    tgt_sel: torch.Tensor,
    col_batch: dict[str, torch.Tensor],
    col_sel: torch.Tensor,
    hs_tgt_clean: torch.Tensor,
    hs_col_clean: torch.Tensor,
    *,
    nc_req: int,
    chunk_rows: int,
    s_abl_ctl: np.random.SeedSequence,
    s_boot_abl: np.random.SeedSequence,
    warnings: list[str],
) -> dict[str, Any]:
    layer = sae.layer

    def _eval_ablation(feat: int) -> tuple[np.ndarray, float]:
        def _abl_fn(hs: torch.Tensor) -> torch.Tensor:
            return sae_ablate_residual(sae, hs, feat)

        hs_t = hidden_with_resid_transform(h, tgt_batch, tgt_sel, layer=layer, transform=_abl_fn)
        hs_c = hidden_with_resid_transform(h, col_batch, col_sel, layer=layer, transform=_abl_fn)
        t_rows = chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows)
        c_kl = float(chunked_kl_rows(h, hs_col_clean, hs_c, chunk_rows=chunk_rows).mean())
        return t_rows, c_kl

    abl_t_rows, abl_col_kl = _eval_ablation(f_idx)
    abl_tgt_kl = float(abl_t_rows.mean())
    abl_sel = abl_tgt_kl / max(abl_col_kl, 1e-8)
    abl_prompt_kls = prompt_means_from_sel(abl_t_rows, tgt_sel)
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
    return {
        "abl_tgt_kl": abl_tgt_kl,
        "abl_col_kl": abl_col_kl,
        "abl_sel": abl_sel,
        "abl_ci": abl_ci,
        "ctrl_abl_tkl": ctrl_abl_tkl,
        "ctrl_abl_ckl": ctrl_abl_ckl,
        "ctrl_abl_sel": ctrl_abl_sel,
        "n_active_avail": n_active_avail,
        "nc_eff": nc_eff,
        "r_abl_kl": int(r_abl_kl),
        "p_abl_kl": float(p_abl_kl),
        "r_abl_sel": int(r_abl_sel),
        "p_abl_sel": float(p_abl_sel),
    }


def _sae_steering_axis(
    h: ModelHandle,
    layer: int,
    u_f: torch.Tensor,
    W_dec_unit: torch.Tensor,
    other_idxs: list[int],
    tgt_batch: dict[str, torch.Tensor],
    tgt_sel: torch.Tensor,
    col_batch: dict[str, torch.Tensor],
    col_sel: torch.Tensor,
    hs_tgt_clean: torch.Tensor,
    hs_col_clean: torch.Tensor,
    *,
    dose_f: float,
    nc_req: int,
    nm_req: int,
    chunk_rows: int,
    s_steer_ctl: np.random.SeedSequence,
    s_haar: np.random.SeedSequence,
    s_boot_steer: np.random.SeedSequence,
) -> dict[str, Any]:
    iv_f = ResidAdd(layer, u_f, scale=dose_f, units="resid")
    hs_t_f = hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv_f])
    hs_c_f = hidden_with_resid_transform(h, col_batch, col_sel, ivs=[iv_f])
    steer_t_rows = chunked_kl_rows(h, hs_tgt_clean, hs_t_f, chunk_rows=chunk_rows)
    steer_col_kl = float(chunked_kl_rows(h, hs_col_clean, hs_c_f, chunk_rows=chunk_rows).mean())
    steer_tgt_kl = float(steer_t_rows.mean())
    steer_sel = steer_tgt_kl / max(steer_col_kl, 1e-8)
    steer_prompt_kls = prompt_means_from_sel(steer_t_rows, tgt_sel)
    steer_ci = bootstrap_ci(steer_prompt_kls, seed=int(s_boot_steer.generate_state(1)[0]))

    rng_st = np.random.default_rng(s_steer_ctl)
    nc_st_eff = min(nc_req, len(other_idxs))
    steer_ctl_feats = (
        [int(x) for x in rng_st.choice(other_idxs, size=nc_st_eff, replace=False)] if nc_st_eff > 0 else []
    )
    ctrl_steer_feat_kls: list[float] = []
    for cf in steer_ctl_feats:
        iv = ResidAdd(layer, W_dec_unit[:, cf], scale=dose_f, units="resid")
        hs_t = hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv])
        ctrl_steer_feat_kls.append(float(chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows).mean()))

    haar_dirs = haar_unit_directions(h.d_model, nm_req, np.random.default_rng(s_haar))
    ctrl_steer_haar_kls: list[float] = []
    for w_dir in haar_dirs:
        iv = ResidAdd(layer, w_dir, scale=dose_f, units="resid")
        hs_t = hidden_with_resid_transform(h, tgt_batch, tgt_sel, ivs=[iv])
        ctrl_steer_haar_kls.append(float(chunked_kl_rows(h, hs_tgt_clean, hs_t, chunk_rows=chunk_rows).mean()))

    r_st_feat, p_st_feat = empirical_p_upper(steer_tgt_kl, ctrl_steer_feat_kls)
    r_st_haar, p_st_haar = empirical_p_upper(steer_tgt_kl, ctrl_steer_haar_kls)
    return {
        "steer_tgt_kl": steer_tgt_kl,
        "steer_col_kl": steer_col_kl,
        "steer_sel": steer_sel,
        "steer_ci": steer_ci,
        "ctrl_steer_feat_kls": ctrl_steer_feat_kls,
        "ctrl_steer_haar_kls": ctrl_steer_haar_kls,
        "r_st_feat": int(r_st_feat),
        "p_st_feat": float(p_st_feat),
        "r_st_haar": int(r_st_haar),
        "p_st_haar": float(p_st_haar),
    }


def _sae_native_alignment(h: ModelHandle, layer: int, u_f: torch.Tensor) -> tuple[list[dict[str, Any]], float, float, float, float]:
    W_down64 = h.w_out(layer).detach().double().cpu()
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
    u_stats = radial_unembed_stats(u_f, None, S_u, is_layernorm(h.adapter.final_norm()))
    eta_u = float(u_stats["eta_u"])
    return top_aligned, max_mlp_cos, float(u_f @ (S_u @ u_f)), eta_u, max(0.0, 1.0 - eta_u)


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
    f_idx, tgt, col, nc_req, nm_req, seed_i, dose_f = _validate_sae_audit_inputs(
        h, sae, feature_idx, target_texts, collateral_texts, dose, n_controls, n_mixtures, seed, position
    )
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

    hs_tgt_clean = hidden_with_resid_transform(h, tgt_batch, tgt_sel)
    hs_col_clean = hidden_with_resid_transform(h, col_batch, col_sel)

    rec = _sae_recon_and_siblings(
        h, sae, f_idx, tgt_batch, tgt_sel, hs_tgt_clean, chunk_rows=chunk_rows, warnings=warnings
    )
    abl = _sae_ablation_axis(
        h, sae, f_idx, rec["z64"], tgt_batch, tgt_sel, col_batch, col_sel, hs_tgt_clean, hs_col_clean,
        nc_req=nc_req, chunk_rows=chunk_rows, s_abl_ctl=s_abl_ctl, s_boot_abl=s_boot_abl, warnings=warnings,
    )
    st = _sae_steering_axis(
        h, layer, rec["u_f"], rec["W_dec_unit"], rec["other_idxs"], tgt_batch, tgt_sel, col_batch, col_sel,
        hs_tgt_clean, hs_col_clean, dose_f=dose_f, nc_req=nc_req, nm_req=nm_req, chunk_rows=chunk_rows,
        s_steer_ctl=s_steer_ctl, s_haar=s_haar, s_boot_steer=s_boot_steer,
    )
    p_abl_kl_h, p_abl_sel_h, p_st_feat_h, p_st_haar_h = holm_bonferroni(
        [abl["p_abl_kl"], abl["p_abl_sel"], st["p_st_feat"], st["p_st_haar"]]
    )
    top_aligned, max_mlp_cos, unembed_energy, eta_u, null_proxy = _sae_native_alignment(h, layer, rec["u_f"])
    check_finite(
        rec["recon_kl"], abl["abl_tgt_kl"], abl["abl_col_kl"], abl["abl_sel"],
        st["steer_tgt_kl"], st["steer_col_kl"], st["steer_sel"], max_mlp_cos, eta_u, unembed_energy,
    )

    caveat = (
        f"SAE feature audit for L{layer} F{f_idx} ({sae.activation}, d_sae={sae.d_sae}) on {h.name} ({h.dtype}). "
        f"Recon R^2={rec['r2']:+.3f}, mean L0={rec['mean_l0']:.2f}, recon KL={rec['recon_kl']:.4g}, "
        f"max sibling |cos|={rec['max_sib_cos']:.3f}. Error-term-preserving ablation (max identity diff "
        f"{rec['err_term_diff']:.2e}): target KL={abl['abl_tgt_kl']:.4g} (p={abl['p_abl_kl']:.3g}, "
        f"Holm={p_abl_kl_h:.3g}), selectivity={abl['abl_sel']:.3g} (p={abl['p_abl_sel']:.3g}). "
        f"Steering (dose={dose_f:g} resid): target KL={st['steer_tgt_kl']:.4g} "
        f"(p_sae={st['p_st_feat']:.3g}, p_haar={st['p_st_haar']:.3g}). "
        f"Max native MLP |cos|={max_mlp_cos:.3f}, eta_u={eta_u:.3f}. {EXPLORATORY}"
    )

    return SAEFeatureAuditResult(
        model=h.name, family=h.family, dtype=str(h.dtype).replace("torch.", ""), features_mode="sae",
        sae_source=sae.source, sae_sha256=sae.sha256, sae_activation=sae.activation, sae_d_sae=sae.d_sae,
        sae_d_model=sae.d_model, layer=layer, feature_idx=f_idx, position=position, dose=dose_f,
        n_target_texts=len(tgt), n_collateral_texts=len(col), n_target_tokens=rec["n_tok"],
        mean_l0=rec["mean_l0"], explained_variance_r2=rec["r2"], recon_kl=rec["recon_kl"],
        feature_firing_rate=rec["firing_rate"], feature_mean_activation=rec["mean_act"],
        feature_max_activation=rec["max_act"], top_siblings=rec["top_siblings"],
        max_sibling_cosine=rec["max_sib_cos"], absorption_warning=rec["absorption_warn"],
        error_term_identity_max_diff=rec["err_term_diff"], ablation_target_kl=abl["abl_tgt_kl"],
        ablation_collateral_kl=abl["abl_col_kl"], ablation_selectivity=abl["abl_sel"],
        ablation_target_kl_ci_95=abl["abl_ci"], control_ablation_target_kls=abl["ctrl_abl_tkl"],
        control_ablation_collateral_kls=abl["ctrl_abl_ckl"], control_ablation_selectivities=abl["ctrl_abl_sel"],
        n_active_controls_available=abl["n_active_avail"], rank_ablation_kl=abl["r_abl_kl"],
        p_ablation_kl=abl["p_abl_kl"], p_ablation_kl_holm=float(p_abl_kl_h),
        rank_ablation_selectivity=abl["r_abl_sel"], p_ablation_selectivity=abl["p_abl_sel"],
        p_ablation_selectivity_holm=float(p_abl_sel_h), steering_target_kl=st["steer_tgt_kl"],
        steering_collateral_kl=st["steer_col_kl"], steering_selectivity=st["steer_sel"],
        steering_target_kl_ci_95=st["steer_ci"], control_steer_feature_kls=st["ctrl_steer_feat_kls"],
        control_steer_haar_kls=st["ctrl_steer_haar_kls"], rank_steer_random_features=st["r_st_feat"],
        p_steer_random_features=st["p_st_feat"], p_steer_random_features_holm=float(p_st_feat_h),
        rank_steer_haar_directions=st["r_st_haar"], p_steer_haar_directions=st["p_st_haar"],
        p_steer_haar_directions_holm=float(p_st_haar_h), top_aligned_neurons=top_aligned,
        max_mlp_cosine=max_mlp_cos, unembed_energy=unembed_energy, eta_u=eta_u, null_space_proxy=null_proxy,
        n_controls=abl["nc_eff"], n_mixtures=nm_req, seed=seed_i, warnings=warnings, caveat=caveat,
        sae_config_sha256=sae.config_sha256, sae_provenance_sha256=sae.provenance_sha256,
    )
