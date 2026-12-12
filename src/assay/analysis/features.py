"""Sparse Autoencoder (SAE) loading, falsification auditing, LRH decomposition, FastICA, and concept-basis showdowns.

Zero-dependency pure-PyTorch + NumPy + safetensors implementation:
1. :class:`SAEWeights`, :func:`load_sae`, :func:`save_sae`, and :func:`tiny_sae`: pure-safetensors SAE weights supporting
   ReLU, TopK, and JumpReLU activations under Assay's exact security boundary (source allowlist, pickle refusal,
   2 MiB JSON cap, 100 MiB safetensors header preflight, SHA-256 integrity).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from assay.core.model import (
    ModelHandle,
    _check_text,
    _preflight_safetensors,
    _read_json,
    _sha256,
    default_hub_cache,
    normalize_model_source,
)

__all__ = [
    "SAE_ACTIVATIONS",
    "SAEWeights",
    "load_sae",
    "save_sae",
    "tiny_sae",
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
    raw_act = cfg.get("activation") or cfg.get("activation_fn") or cfg.get("architecture")
    k_val = cfg.get("k")
    if k_val is None:
        k_val = cfg.get("top_k")
    act_kw = cfg.get("activation_fn_kwargs")
    if k_val is None and isinstance(act_kw, dict):
        k_val = act_kw.get("k", act_kw.get("top_k"))
    k_int = int(k_val) if isinstance(k_val, int) and not isinstance(k_val, bool) else None

    if isinstance(raw_act, str):
        low = raw_act.strip().lower()
        if "jump" in low:
            return "jumprelu", k_int
        if "topk" in low or "top_k" in low or "top-k" in low:
            return "topk", k_int
        if "relu" in low or low in ("standard", "gated"):
            return "relu", k_int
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

    cfg_d_model = cfg.get("d_model", cfg.get("d_in"))
    cfg_d_sae = cfg.get("d_sae", cfg.get("dict_size", cfg.get("n_features")))
    layout = cfg.get("weight_layout") or cfg.get("convention")
    if isinstance(layout, str):
        layout = layout.strip().lower()

    if w_enc.shape[0] == w_enc.shape[1] and w_dec.shape[0] == w_dec.shape[1]:
        # Ambiguous square shape (d_sae == d_model): require an explicit convention
        if w_enc.shape[0] != w_dec.shape[0]:
            raise ValueError(f"incompatible square SAE weight shapes: {tuple(w_enc.shape)} vs {tuple(w_dec.shape)}")
        d_sae = d_model = int(w_enc.shape[0])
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
        d_sae_hint: int | None = (
            int(cfg_d_sae) if isinstance(cfg_d_sae, int) and not isinstance(cfg_d_sae, bool) else None
        )
        d_model_hint: int | None = (
            int(cfg_d_model) if isinstance(cfg_d_model, int) and not isinstance(cfg_d_model, bool) else None
        )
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

        dims_enc = {int(w_enc.shape[0]), int(w_enc.shape[1])}
        dims_dec = {int(w_dec.shape[0]), int(w_dec.shape[1])}
        if dims_enc != dims_dec:
            raise ValueError(f"W_enc shape {tuple(w_enc.shape)} and W_dec shape {tuple(w_dec.shape)} are incompatible")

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
) -> SAEWeights:
    """Load an SAE in pure safetensors format under Assay's exact untrusted-source security boundary.

    Enforces :func:`assay.core.model.normalize_model_source`, refuses pickled ``.bin``/``.pt`` files unconditionally,
    caps ``cfg.json``/``config.json`` at 2 MiB regular files, preflights the safetensors header against the 100 MiB
    limit, normalizes common weight naming and transpose conventions, and records the exact file SHA-256 digest.
    """
    from safetensors.torch import load_file

    wts_path, cfg_path, canon_src = _resolve_sae_files(source, revision=revision, cache_dir=cache_dir)
    cfg = _read_json(cfg_path, cfg_path.name) if cfg_path is not None else {}

    sha = _sha256(wts_path)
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
    eff_act = activation.strip().lower() if isinstance(activation, str) else cfg_act
    if eff_act not in SAE_ACTIVATIONS:
        raise ValueError(f"activation must be one of {SAE_ACTIVATIONS}, got {eff_act!r}")
    eff_k = k if k is not None else cfg_k
    if eff_act == "topk" and eff_k is None:
        raise ValueError("topk SAE requires k=... or 'k'/'top_k' in cfg.json")

    eff_layer = layer if layer is not None else _parse_layer_from_cfg(cfg)
    if eff_layer is None:
        raise ValueError("SAE layer could not be inferred from cfg.json; pass layer=... explicitly")

    apply_b_dec = bool(cfg.get("apply_b_dec_to_input", False))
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
        dtype=str(w_dec.dtype).replace("torch.", ""),
        apply_b_dec_to_input=apply_b_dec,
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
