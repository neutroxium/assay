"""Hybrid recurrent-state and multi-lane residual-stream causal auditing.

Supports hybrid models combining linear-recurrent / SSM state layers ``S_l`` (per-head log-decay ``g_t`` + write gate
``beta_t``) and attention layers, plus standalone SSM models, across Assay's :class:`HybridRecurrentCache`, Hugging Face
``transformers >= 5.2`` ``DynamicCache`` (with ``LinearAttentionLayer`` / ``LinearAttentionAndFullAttentionLayer`` as
used by Qwen3.5, Jamba, Falcon-H1, Mamba, and Mamba2), legacy HF ``HybridCache`` / ``HybridMambaAttentionDynamicCache``
/ ``MambaCache`` layouts, and plain ``dict[int, Tensor]`` state mappings, plus multi-lane residual models (``hc_count > 1`` exposing
``lane_gate`` modules):
  1. :func:`clone_recurrent_cache` / :func:`splice_recurrent_state` (reversible splicing with full recurrent + KV +
     conv SHA-256 restoration checks; never mutates caller caches in place).
  2. :func:`isolate_state_delta` (``S_after - exp(sum(log_decay)) * S_before`` with explicit ``head_axis``
     broadcasting and float64 parity check).
  3. :func:`audit_state_transfer` (donor state splice vs norm-matched scaled placebos & Haar state nulls, with
     explicit separation between the deterministic point-margin check ``beats_all_placebos_gap`` and null-calibrated
     Haar p-values).
  4. :func:`audit_residual_lanes` (multi-lane sufficiency & necessity knockout vs discrete & orthogonal nulls,
     honoring explicit ``layers`` filters without contaminating via the readout gate).
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from assay.analysis.transplant import full_weights_sha256
from assay.core.engine import kl_rows
from assay.core.hooks import count_hooks
from assay.core.model import ModelHandle
from assay.core.stats import assess_holm_power, bootstrap_ci, empirical_p_upper, holm_bonferroni, json_safe

__all__ = [
    "UnsupportedArchitectureError",
    "HYBRID_STATE_PRESET",
    "cache_state_sha256",
    "cache_kv_sha256",
    "cache_full_sha256",
    "clone_recurrent_cache",
    "RecurrentStateSplice",
    "splice_recurrent_state",
    "StateDeltaResult",
    "isolate_state_delta",
    "PlaceboScaleEntry",
    "StateTransferAuditResult",
    "audit_state_transfer",
    "LaneEntry",
    "ResidualLanesAuditResult",
    "audit_residual_lanes",
]


class UnsupportedArchitectureError(ValueError):
    """Raised when a model lacks an inspectable recurrent-state cache or multi-lane ``lane_gate`` modules."""


HYBRID_STATE_PRESET: tuple[dict[str, str], ...] = (
    {"clean": "Note: vault alpha code is cedar-nine. ", "donor": "Note: vault alpha code is amber-four. ",
     "neutral": "Log: clouds drifted across the bay. ", "suffix": "Vault alpha code:"},
    {"clean": "Record: flight 402 uses gate north-seven. ", "donor": "Record: flight 402 uses gate south-three. ",
     "neutral": "Log: catalogue updated every Tuesday. ", "suffix": "Flight 402 gate:"},
    {"clean": "Ledger: parcel 18 went to depot river. ", "donor": "Ledger: parcel 18 went to depot ridge. ",
     "neutral": "Log: lantern burned until dawn. ", "suffix": "Parcel 18 depot:"},
    {"clean": "Roster: lead engineer on unit B is Elena. ", "donor": "Roster: lead engineer on unit B is Marcus. ",
     "neutral": "Log: bridge painting ends next week. ", "suffix": "Unit B lead:"},
    {"clean": "Schedule: calibration opens on Monday. ", "donor": "Schedule: calibration opens on Friday. ",
     "neutral": "Log: boxes moved to shelf twelve. ", "suffix": "Calibration day:"},
    {"clean": "Inventory: rack 9 reads pressure in bars. ", "donor": "Inventory: rack 9 reads voltage in volts. ",
     "neutral": "Log: footpath work passes the creek. ", "suffix": "Rack 9 metric:"},
)


def _hf_layer_primary_state(layer_obj: Any) -> tuple[str, Any, torch.Tensor] | None:
    """Locate the primary recurrent/SSM state tensor inside one HF ``DynamicCache.layers[i]`` entry."""
    rec = getattr(layer_obj, "recurrent_states", None)
    if isinstance(rec, Mapping):
        for key in (0, *sorted(k for k in rec if k != 0)):
            val = rec.get(key)
            if torch.is_tensor(val) and val.numel() > 0:
                return "recurrent_states_map", key, val
    elif torch.is_tensor(rec) and rec.numel() > 0:
        return "recurrent_states_attr", None, rec
    ssm = getattr(layer_obj, "ssm_states", None)
    if isinstance(ssm, Mapping):
        for key in (0, *sorted(k for k in ssm if k != 0)):
            val = ssm.get(key)
            if torch.is_tensor(val) and val.numel() > 0:
                return "ssm_states_map", key, val
    elif torch.is_tensor(ssm) and ssm.numel() > 0:
        return "ssm_states_attr", None, ssm
    return None


def _get_state_mapping(cache: Any) -> dict[int, torch.Tensor]:
    if isinstance(cache, Mapping):
        out: dict[int, torch.Tensor] = {}
        for k, v in cache.items():
            if not isinstance(k, int) or isinstance(k, bool) or not torch.is_tensor(v):
                raise TypeError(
                    f"recurrent cache entries must map int -> torch.Tensor, got {type(k).__name__}: {type(v).__name__}"
                )
            out[int(k)] = v
        return out

    # 1. Assay HybridRecurrentCache or custom cache with .recurrent_states
    states = getattr(cache, "recurrent_states", None)
    if isinstance(states, Mapping):
        return {int(k): v for k, v in states.items() if torch.is_tensor(v)}
    if isinstance(states, list):
        return {i: v for i, v in enumerate(states) if torch.is_tensor(v)}

    # 2. transformers >= 5.2 DynamicCache (layers list with LinearAttentionLayer / LinearAttentionAndFullAttentionLayer)
    layers_attr = getattr(cache, "layers", None)
    if isinstance(layers_attr, list):
        out = {}
        for i, layer_obj in enumerate(layers_attr):
            found = _hf_layer_primary_state(layer_obj)
            if found is not None:
                out[i] = found[2]
        if out:
            return out
        raise UnsupportedArchitectureError(
            f"cache {type(cache).__name__} contains {len(layers_attr)} layer(s) but exposes no inspectable "
            "recurrent/SSM state tensors (attention-only KV caches do not support recurrent-state splicing)"
        )

    # 3. Legacy HF HybridMambaAttentionDynamicCache / MambaCache / HybridCache (.ssm_states)
    ssm = getattr(cache, "ssm_states", None)
    if isinstance(ssm, Mapping):
        out = {int(k): v for k, v in ssm.items() if torch.is_tensor(v) and v.numel() > 0}
        if out:
            return out
    elif isinstance(ssm, list):
        out = {i: v for i, v in enumerate(ssm) if torch.is_tensor(v) and v.numel() > 0}
        if out:
            return out
    elif torch.is_tensor(ssm) and ssm.ndim >= 2 and ssm.numel() > 0:
        return {i: ssm[i] for i in range(int(ssm.shape[0]))}

    raise UnsupportedArchitectureError(
        f"unsupported cache type {type(cache).__name__}; recurrent-state auditing requires a cache exposing "
        "inspectable recurrent/SSM state tensors (HybridRecurrentCache, HF DynamicCache with LinearAttentionLayer, "
        "legacy HybridCache/MambaCache with ssm_states, or dict[int, Tensor])"
    )


def _set_state_tensor(cache: Any, layer: int, tensor: torch.Tensor) -> None:
    if isinstance(cache, dict):
        cache[layer] = tensor
        return
    rec = getattr(cache, "recurrent_states", None)
    if isinstance(rec, (dict, list)):
        rec[layer] = tensor
        return
    layers_attr = getattr(cache, "layers", None)
    if isinstance(layers_attr, list) and 0 <= layer < len(layers_attr):
        layer_obj = layers_attr[layer]
        found = _hf_layer_primary_state(layer_obj)
        if found is not None:
            kind, key, _ = found
            if kind == "recurrent_states_map":
                layer_obj.recurrent_states[key] = tensor
                return
            if kind == "recurrent_states_attr":
                layer_obj.recurrent_states = tensor
                return
            if kind == "ssm_states_map":
                layer_obj.ssm_states[key] = tensor
                return
            if kind == "ssm_states_attr":
                layer_obj.ssm_states = tensor
                return
    ssm = getattr(cache, "ssm_states", None)
    if isinstance(ssm, (dict, list)):
        ssm[layer] = tensor
        return
    if torch.is_tensor(ssm) and ssm.ndim >= 2 and 0 <= layer < int(ssm.shape[0]):
        ssm[layer].copy_(tensor.to(device=ssm.device, dtype=ssm.dtype))
        return
    raise UnsupportedArchitectureError(f"cannot mutate recurrent state at layer {layer} on cache type {type(cache).__name__}")


def _hash_tensor(h: Any, tag: str, t: torch.Tensor) -> None:
    tc = t.detach().cpu().contiguous()
    raw = b"" if tc.numel() == 0 else tc.reshape(-1).view(torch.uint8).numpy().tobytes()
    h.update(f"{tag}:{tuple(tc.shape)}:{tc.dtype}:".encode() + raw)


def cache_state_sha256(cache: Any) -> str:
    """Deterministic SHA-256 over sorted ``(layer, shape, dtype, raw bytes)`` of all recurrent/SSM states."""
    states = _get_state_mapping(cache)
    h = hashlib.sha256()
    for layer in sorted(states):
        _hash_tensor(h, f"S{layer}", states[layer])
    return h.hexdigest()


_RECURRENT_STATE_ATTRS: frozenset[str] = frozenset({"recurrent_states", "ssm_states"})
_CACHE_EXCLUDED_KV_ATTRS: frozenset[str] = frozenset({"layers", "recurrent_states", "ssm_states"})


def _iter_slot_names(obj: Any) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            if s not in ("__dict__", "__weakref__") and s not in seen:
                seen.add(s)
                names.append(s)
    return names


def _hash_value(h: Any, tag: str, val: Any, *, depth: int = 0) -> None:
    if depth > 4:
        return
    if val is None:
        h.update(f"{tag}:None;".encode())
    elif isinstance(val, bool):
        h.update(f"{tag}:bool:{int(val)};".encode())
    elif isinstance(val, int):
        h.update(f"{tag}:int:{val};".encode())
    elif isinstance(val, float):
        h.update(f"{tag}:float:{val!r};".encode())
    elif isinstance(val, str):
        h.update(f"{tag}:str:".encode() + val.encode("utf-8") + b";")
    elif isinstance(val, bytes):
        h.update(f"{tag}:bytes:{len(val)}:".encode() + val + b";")
    elif torch.is_tensor(val):
        _hash_tensor(h, tag, val)
    elif isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        h.update(f"{tag}:np:{arr.shape}:{arr.dtype}:".encode() + arr.tobytes())
    elif isinstance(val, Mapping):
        h.update(f"{tag}:map:{len(val)};".encode())
        for k in sorted(val.keys(), key=lambda x: (type(x).__qualname__, repr(x))):
            _hash_value(h, f"{tag}[{k!r}]", val[k], depth=depth + 1)
    elif isinstance(val, (list, tuple)):
        h.update(f"{tag}:{type(val).__name__}:{len(val)};".encode())
        for idx, item in enumerate(val):
            _hash_value(h, f"{tag}[{idx}]", item, depth=depth + 1)


def _hash_obj_non_recurrent(h: Any, prefix: str, obj: Any, *, exclude: frozenset[str]) -> None:
    attrs: dict[str, Any] = {}
    if hasattr(obj, "__dict__"):
        for k, v in obj.__dict__.items():
            if k not in exclude:
                attrs[k] = v
    for s in _iter_slot_names(obj):
        if s not in exclude and s not in attrs and hasattr(obj, s):
            attrs[s] = getattr(obj, s)
    for k in sorted(attrs):
        _hash_value(h, f"{prefix}.{k}", attrs[k])


def cache_kv_sha256(cache: Any) -> str:
    """Deterministic SHA-256 over all KV cache tensors, conv states, and non-recurrent metadata in ``cache``."""
    h = hashlib.sha256()
    if isinstance(cache, Mapping):
        h.update(b"mapping_no_kv")
        return h.hexdigest()

    # 1. Top-level cache attributes (kv_cache, log_decays, write_gates, key_cache, value_cache, conv_states,
    #    seq_len, _seen_tokens, cumulative_length, and any custom/future transformers attributes).
    if hasattr(cache, "__dict__") or _iter_slot_names(cache):
        _hash_obj_non_recurrent(h, "C", cache, exclude=_CACHE_EXCLUDED_KV_ATTRS)
    else:
        for attr_name in ("kv_cache", "log_decays", "write_gates", "key_cache", "value_cache", "conv_states", "seq_len"):
            if hasattr(cache, attr_name):
                _hash_value(h, f"C.{attr_name}", getattr(cache, attr_name))

    # 2. Per-layer attributes on HF transformers >= 5.2 DynamicCache.layers
    layers_attr = getattr(cache, "layers", None)
    if isinstance(layers_attr, list):
        h.update(f"layers:{len(layers_attr)};".encode())
        for i, layer_obj in enumerate(layers_attr):
            _hash_obj_non_recurrent(h, f"L{i}", layer_obj, exclude=_RECURRENT_STATE_ATTRS)

    # 3. Sequence-length / seen-tokens metadata (via get_seq_length when exposed)
    seq_len: int | None = None
    if hasattr(cache, "seq_len") and isinstance(cache.seq_len, int) and not isinstance(cache.seq_len, bool):
        seq_len = int(cache.seq_len)
    elif callable(getattr(cache, "get_seq_length", None)):
        try:
            seq_len = int(cache.get_seq_length())
        except Exception:  # noqa: BLE001
            seq_len = None
    if seq_len is not None:
        h.update(f"seq_len:{seq_len}".encode())
    return h.hexdigest()


def cache_full_sha256(cache: Any) -> str:
    """Combined deterministic SHA-256 over BOTH recurrent/SSM states AND KV/conv cache tensors."""
    h = hashlib.sha256()
    h.update(cache_state_sha256(cache).encode("ascii"))
    h.update(b":")
    h.update(cache_kv_sha256(cache).encode("ascii"))
    return h.hexdigest()


def _clone_value(obj: Any, memo: dict[int, Any]) -> Any:
    """Detach-and-clone recursive deep copy safe for both leaf and non-leaf PyTorch tensors."""
    if (
        obj is None
        or isinstance(obj, (bool, int, float, str, bytes, torch.device, torch.dtype, torch.Size, type, torch.nn.Module))
        or inspect.isroutine(obj)
    ):
        return obj
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, np.ndarray):
        return obj.copy()
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    if isinstance(obj, dict):
        res: Any = {}
        memo[oid] = res
        for k, v in obj.items():
            res[_clone_value(k, memo)] = _clone_value(v, memo)
        return res
    if isinstance(obj, list):
        res = []
        memo[oid] = res
        for item in obj:
            res.append(_clone_value(item, memo))
        return res
    if isinstance(obj, tuple):
        res = tuple(_clone_value(item, memo) for item in obj)
        memo[oid] = res
        return res
    if isinstance(obj, set):
        res = {_clone_value(item, memo) for item in obj}
        memo[oid] = res
        return res
    # Generic object (e.g. HF DynamicCache, LinearAttentionLayer, DynamicLayer, HybridCache)
    cls = type(obj)
    slot_names = _iter_slot_names(obj)
    if hasattr(obj, "__dict__") or slot_names:
        try:
            inst = cls.__new__(cls)
        except TypeError:
            return obj
        memo[oid] = inst
        if hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                inst.__dict__[k] = _clone_value(v, memo)
        for s in slot_names:
            if hasattr(obj, s):
                setattr(inst, s, _clone_value(getattr(obj, s), memo))
        return inst
    return obj


def _snapshot_obj_state(obj: Any, memo: dict[int, Any], *, exclude: frozenset[str] = frozenset()) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if hasattr(obj, "__dict__"):
        out["dict"] = {k: _clone_value(v, memo) for k, v in obj.__dict__.items() if k not in exclude}
    slot_names = _iter_slot_names(obj)
    if slot_names:
        out["slots"] = {s: _clone_value(getattr(obj, s), memo) for s in slot_names if s not in exclude and hasattr(obj, s)}
    return out


def _restore_obj_state(
    obj: Any, state: Mapping[str, Any], memo: dict[int, Any], *, exclude: frozenset[str] = frozenset()
) -> None:
    if "dict" in state and hasattr(obj, "__dict__"):
        saved_dict = state["dict"]
        for k in list(obj.__dict__.keys()):
            if k not in exclude and k not in saved_dict:
                del obj.__dict__[k]
        for k, v in saved_dict.items():
            obj.__dict__[k] = _clone_value(v, memo)
    if "slots" in state:
        saved_slots = state["slots"]
        for s in _iter_slot_names(obj):
            if s in exclude:
                continue
            if s in saved_slots:
                setattr(obj, s, _clone_value(saved_slots[s], memo))
            elif hasattr(obj, s):
                delattr(obj, s)


def _snapshot_cache_kv_and_conv(cache: Any) -> dict[str, Any]:
    """Deep-clone full cache and per-layer ``__dict__`` / ``__slots__`` state so in-place mutations revert cleanly."""
    snap: dict[str, Any] = {}
    memo: dict[int, Any] = {}
    if isinstance(cache, Mapping):
        return snap
    layers_attr = getattr(cache, "layers", None)
    has_layers_list = isinstance(layers_attr, list)
    exclude = frozenset({"layers"}) if has_layers_list else frozenset()
    snap["_cache_state"] = _snapshot_obj_state(cache, memo, exclude=exclude)
    if has_layers_list:
        snap["_layers_list"] = list(layers_attr)
        snap["_layers_states"] = [_snapshot_obj_state(layer_obj, memo) for layer_obj in layers_attr]
    return snap


def _restore_cache_kv_and_conv(cache: Any, snap: dict[str, Any]) -> None:
    if not snap or isinstance(cache, Mapping):
        return
    memo: dict[int, Any] = {}
    has_layers = "_layers_list" in snap
    exclude = frozenset({"layers"}) if has_layers else frozenset()
    if "_cache_state" in snap:
        _restore_obj_state(cache, snap["_cache_state"], memo, exclude=exclude)
    if has_layers:
        orig_layers: list[Any] = snap["_layers_list"]
        layers_attr = getattr(cache, "layers", None)
        if isinstance(layers_attr, list):
            layers_attr[:] = orig_layers
        else:
            cache.layers = list(orig_layers)
        for layer_obj, l_state in zip(orig_layers, snap["_layers_states"]):
            _restore_obj_state(layer_obj, l_state, memo)


def clone_recurrent_cache(cache: Any) -> Any:
    """Deep-clone a recurrent/hybrid cache (both recurrent/SSM states AND KV/conv caches, zero aliasing)."""
    states = _get_state_mapping(cache)
    if any(not bool(torch.isfinite(t).all()) for t in states.values()):
        raise FloatingPointError("recurrent state contains NaN or Inf")
    if isinstance(cache, dict):
        return {int(k): v.detach().clone().to(dtype=torch.float32) for k, v in states.items()}
    if callable(getattr(cache, "clone", None)):
        return cache.clone()
    cloned = _clone_value(cache, {})
    # Preserve FP32 recurrent states on custom caches with top-level .recurrent_states
    c_states = getattr(cloned, "recurrent_states", None)
    if isinstance(c_states, dict):
        for k, v in list(c_states.items()):
            if torch.is_tensor(v):
                c_states[k] = v.detach().clone().to(dtype=torch.float32)
    elif isinstance(c_states, list):
        for i, v in enumerate(c_states):
            if torch.is_tensor(v):
                c_states[i] = v.detach().clone().to(dtype=torch.float32)
    return cloned


class RecurrentStateSplice:
    """Reversible context manager splicing per-layer recurrent states with full recurrent + KV SHA-256 restoration."""

    def __init__(
        self, clean_cache: Any, donor_cache: Any | None, *, layers: Sequence[int] | None = None,
        scale: float = 1.0, state_override: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
            raise ValueError(f"scale must be a finite float, got {scale!r}")
        self.clean_cache, self.donor_cache, self.scale = clean_cache, donor_cache, float(scale)
        clean_states = _get_state_mapping(clean_cache)
        if not clean_states:
            raise UnsupportedArchitectureError("clean_cache holds no recurrent state tensors")
        donor_states = (
            {int(k): v for k, v in state_override.items()} if state_override is not None else _get_state_mapping(donor_cache)
        )
        self.layers = sorted(set(clean_states) & set(donor_states)) if layers is None else [int(L) for L in layers]
        if not self.layers:
            raise ValueError("no recurrent state layers selected or shared between caches")
        self._replacements: dict[int, torch.Tensor] = {}
        for L in self.layers:
            if L not in clean_states or L not in donor_states:
                raise IndexError(f"layer {L} missing from clean_cache or donor_cache recurrent states")
            target_dtype = clean_states[L].dtype if clean_states[L].is_floating_point() else torch.float32
            src = donor_states[L].detach().to(device=clean_states[L].device, dtype=torch.float32)
            if tuple(src.shape) != tuple(clean_states[L].shape):
                raise ValueError(f"layer {L} state shape mismatch: {tuple(clean_states[L].shape)} vs {tuple(src.shape)}")
            rep = (src * self.scale).to(dtype=target_dtype).clone()
            if not bool(torch.isfinite(rep).all()):
                raise FloatingPointError(f"spliced recurrent state at layer {L} is non-finite")
            self._replacements[L] = rep
        self._saved: dict[int, torch.Tensor] = {}
        self._saved_kv: dict[str, Any] = {}
        self.sha256_before = self.sha256_spliced = self.sha256_after = ""
        self.kv_sha256_before = self.kv_sha256_after = ""
        self.full_sha256_before = self.full_sha256_after = ""
        self.kv_restored = False
        self.restored = False

    def __enter__(self) -> Any:
        clean_states = _get_state_mapping(self.clean_cache)
        self.sha256_before = cache_state_sha256(self.clean_cache)
        self.kv_sha256_before = cache_kv_sha256(self.clean_cache)
        self.full_sha256_before = cache_full_sha256(self.clean_cache)
        self._saved = {L: clean_states[L].detach().clone() for L in sorted(clean_states)}
        self._saved_kv = _snapshot_cache_kv_and_conv(self.clean_cache)
        for L, rep in self._replacements.items():
            _set_state_tensor(self.clean_cache, L, rep.clone())
        self.sha256_spliced = cache_state_sha256(self.clean_cache)
        self.kv_restored = False
        self.restored = False
        return self.clean_cache

    def __exit__(self, *exc: Any) -> None:
        _restore_cache_kv_and_conv(self.clean_cache, self._saved_kv)
        for L, orig in self._saved.items():
            _set_state_tensor(self.clean_cache, L, orig.detach().clone())
        self.sha256_after = cache_state_sha256(self.clean_cache)
        self.kv_sha256_after = cache_kv_sha256(self.clean_cache)
        self.full_sha256_after = cache_full_sha256(self.clean_cache)
        self.kv_restored = self.kv_sha256_before == self.kv_sha256_after
        self.restored = (
            self.sha256_before == self.sha256_after
            and self.kv_restored
            and self.full_sha256_before == self.full_sha256_after
        )

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "layers": self.layers, "scale": self.scale, "sha256_before": self.sha256_before,
            "sha256_spliced": self.sha256_spliced, "sha256_after": self.sha256_after,
            "kv_sha256_before": self.kv_sha256_before, "kv_sha256_after": self.kv_sha256_after,
            "full_sha256_before": self.full_sha256_before, "full_sha256_after": self.full_sha256_after,
            "kv_restored": self.kv_restored, "restored": self.restored,
        })


def splice_recurrent_state(
    clean_cache: Any, donor_cache: Any | None, *, layers: Sequence[int] | None = None,
    scale: float = 1.0, state_override: Mapping[int, torch.Tensor] | None = None,
) -> RecurrentStateSplice:
    """Return a reversible :class:`RecurrentStateSplice` context manager for per-layer state splicing."""
    return RecurrentStateSplice(clean_cache, donor_cache, layers=layers, scale=scale, state_override=state_override)


@dataclass
class StateDeltaResult:
    """Decay-isolated recurrent state write ``delta_S = S_after - exp(sum(log_decay)) * S_before``."""

    delta: torch.Tensor
    delta_f64: torch.Tensor
    shape: tuple[int, ...]
    max_abs_f64_diff: float
    rel_f64_diff: float
    f64_parity_ok: bool
    delta_frobenius_norm: float
    before_frobenius_norm: float
    after_frobenius_norm: float
    decay_factor_min: float
    decay_factor_max: float
    decay_factor_mean: float

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "shape": list(self.shape), "max_abs_f64_diff": self.max_abs_f64_diff,
            "rel_f64_diff": self.rel_f64_diff, "f64_parity_ok": self.f64_parity_ok,
            "delta_frobenius_norm": self.delta_frobenius_norm, "before_frobenius_norm": self.before_frobenius_norm,
            "after_frobenius_norm": self.after_frobenius_norm, "decay_factor_min": self.decay_factor_min,
            "decay_factor_max": self.decay_factor_max, "decay_factor_mean": self.decay_factor_mean,
        })


def isolate_state_delta(
    state_before: torch.Tensor,
    state_after: torch.Tensor,
    log_decay_sum: torch.Tensor | float,
    *,
    head_axis: int = 1,
    f64_rtol: float = 1e-5,
    f64_atol: float = 1e-6,
) -> StateDeltaResult:
    """Compute exact decay-isolated state write ``delta_S = S_after - exp(log_decay_sum) * S_before`` with FP64 check.

    A 1-D per-head ``log_decay_sum`` tensor is broadcast strictly along ``head_axis`` (default ``1``, matching
    ``[B, H, D_k, D_v]``), never inferred by matching an arbitrary dimension size (which would silently mis-align
    when ``n_heads == state_dim`` or ``batch == n_heads``). A 2-D ``[B, H]`` tensor broadcasts over trailing dims.
    """
    if not torch.is_tensor(state_before) or not torch.is_tensor(state_after):
        raise TypeError("state_before and state_after must be torch.Tensor objects")
    if tuple(state_before.shape) != tuple(state_after.shape):
        raise ValueError(f"state_before shape {tuple(state_before.shape)} != state_after {tuple(state_after.shape)}")
    if not bool(torch.isfinite(state_before).all()) or not bool(torch.isfinite(state_after).all()):
        raise FloatingPointError("state_before and state_after must be finite")
    if isinstance(head_axis, bool) or not isinstance(head_axis, int):
        raise ValueError(f"head_axis must be an integer, got {head_axis!r}")

    decay_t = (
        log_decay_sum.detach().to(device=state_before.device)
        if torch.is_tensor(log_decay_sum)
        else torch.tensor(float(log_decay_sum), device=state_before.device, dtype=torch.float64)
    )
    if not bool(torch.isfinite(decay_t).all()):
        raise FloatingPointError("log_decay_sum must be finite")

    shape = tuple(int(s) for s in state_before.shape)
    ndim = len(shape)
    if decay_t.ndim == 0:
        pass
    elif decay_t.ndim == 1 and ndim >= 2:
        ax = head_axis if head_axis >= 0 else ndim + head_axis
        if not 0 <= ax < ndim:
            raise IndexError(f"head_axis {head_axis} out of range for state ndim={ndim}")
        d0 = int(decay_t.shape[0])
        if d0 == shape[ax]:
            target_shape = [1] * ndim
            target_shape[ax] = d0
            decay_t = decay_t.reshape(*target_shape)
        elif d0 == 1:
            decay_t = decay_t.reshape(*([1] * ndim))
        else:
            raise ValueError(
                f"1-D log_decay_sum length {d0} does not match head_axis={ax} (size {shape[ax]}) of state shape {shape}"
            )
    elif decay_t.ndim < ndim:
        # Prefix broadcast (e.g. [B, H] -> [B, H, 1, 1]): never silently right-align intermediate-rank decay tensors
        prefix = shape[: decay_t.ndim]
        if all(int(a) in (1, int(b)) for a, b in zip(decay_t.shape, prefix)):
            decay_t = decay_t.reshape(*decay_t.shape, *([1] * (ndim - decay_t.ndim)))
        else:
            raise ValueError(
                f"log_decay_sum shape {tuple(decay_t.shape)} is not prefix-broadcastable to state shape {shape}"
            )
    try:
        torch.broadcast_shapes(tuple(decay_t.shape), shape)
    except RuntimeError as exc:
        raise ValueError(f"log_decay_sum shape {tuple(decay_t.shape)} not broadcastable to {shape}") from exc

    dec_f64, dec_f32 = torch.exp(decay_t.double()), torch.exp(decay_t.float())
    if not bool(torch.isfinite(dec_f64).all()) or not bool(torch.isfinite(dec_f32).all()):
        raise FloatingPointError("exp(log_decay_sum) overflowed")
    sb_f64, sa_f64 = state_before.detach().double(), state_after.detach().double()
    delta_f64 = sa_f64 - dec_f64 * sb_f64
    delta_f32 = state_after.detach().float() - dec_f32 * state_before.detach().float()
    if not bool(torch.isfinite(delta_f64).all()) or not bool(torch.isfinite(delta_f32).all()):
        raise FloatingPointError("isolate_state_delta produced non-finite values")
    diff = (delta_f32.double() - delta_f64).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    scale_ref = float(delta_f64.abs().max().item()) if delta_f64.numel() else 0.0
    return StateDeltaResult(
        delta=delta_f32, delta_f64=delta_f64, shape=shape, max_abs_f64_diff=max_abs,
        rel_f64_diff=max_abs / max(scale_ref, 1e-12),
        f64_parity_ok=bool(max_abs <= f64_atol + f64_rtol * max(scale_ref, 1.0)),
        delta_frobenius_norm=float(torch.linalg.vector_norm(delta_f64).item()),
        before_frobenius_norm=float(torch.linalg.vector_norm(sb_f64).item()),
        after_frobenius_norm=float(torch.linalg.vector_norm(sa_f64).item()),
        decay_factor_min=float(dec_f64.min().item()),
        decay_factor_max=float(dec_f64.max().item()),
        decay_factor_mean=float(dec_f64.mean().item()),
    )


def _extract_output_cache(out: Any) -> Any:
    """Read returned cache preferring ``.cache`` (transformers >= 5.24) over deprecated ``past_key_values`` / ``cache_params``."""
    cache = getattr(out, "cache", None)
    if cache is None:
        cache = getattr(out, "past_key_values", None)
    if cache is None:
        cache = getattr(out, "cache_params", None)
    return cache


def _prefill_cache(h: ModelHandle, text: str) -> Any:
    with torch.no_grad():
        out = h.model(**h.model_inputs([text]), use_cache=True)
    cache = _extract_output_cache(out)
    if cache is None:
        raise UnsupportedArchitectureError(
            f"model {h.name!r} did not return cache/past_key_values/cache_params with use_cache=True"
        )
    _get_state_mapping(cache)
    return cache


def _cache_forward_kwarg(model: Any) -> str:
    """Prefer ``'cache'`` whenever ``model.forward`` accepts it (transformers >= 5.24), else ``'past_key_values'`` / ``'cache_params'``."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    if "cache_params" in params:
        return "cache_params"
    return "past_key_values"


def _cache_has_kv_attention(cache: Any) -> bool:
    """Return True when ``cache`` holds at least one attention KV cache tensor (as opposed to pure SSM/recurrent states)."""
    kv_attr = getattr(cache, "kv_cache", None)
    if isinstance(kv_attr, Mapping) and len(kv_attr) > 0:
        return True
    if isinstance(kv_attr, (list, tuple)) and any(x is not None for x in kv_attr):
        return True
    key_cache = getattr(cache, "key_cache", None)
    if isinstance(key_cache, Mapping) and any(torch.is_tensor(x) and x.numel() > 0 for x in key_cache.values()):
        return True
    if isinstance(key_cache, (list, tuple)) and any(torch.is_tensor(x) and x.numel() > 0 for x in key_cache):
        return True
    layers_attr = getattr(cache, "layers", None)
    if isinstance(layers_attr, (list, tuple)):
        for layer_obj in layers_attr:
            keys = getattr(layer_obj, "keys", None)
            if torch.is_tensor(keys) and keys.numel() > 0:
                return True
    return False


def _score_suffix_last(h: ModelHandle, suffix: str, cache: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Score suffix next-token logits token-by-token on a deep clone of ``cache`` so caller caches stay untouched.

    Stepping token-by-token ensures hybrid SSM architectures whose HF implementations only read cached recurrent
    states on single-token decode steps (e.g., Jamba's ``seq_len == 1`` fast path) genuinely consume the spliced state.
    """
    work_cache = clone_recurrent_cache(cache)
    tok = getattr(h, "tokenizer", None)
    if callable(tok):
        try:
            raw = tok([suffix], return_tensors="pt", padding=False, add_special_tokens=False)
            enc = {k: v.to(h.device) for k, v in raw.items() if torch.is_tensor(v)}
        except TypeError:
            enc = h.model_inputs([suffix])
    else:
        enc = h.model_inputs([suffix])
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[1])
    if seq_len < 1:
        raise ValueError("suffix tokenized to 0 tokens")
    past_len = 0
    if callable(getattr(work_cache, "get_seq_length", None)):
        try:
            past_len = int(work_cache.get_seq_length())
        except Exception:  # noqa: BLE001
            past_len = 0
    elif isinstance(getattr(work_cache, "seq_len", None), int):
        past_len = int(work_cache.seq_len)

    has_kv_attention = _cache_has_kv_attention(work_cache)
    cache_kw = _cache_forward_kwarg(h.model)
    mask_full = enc.get("attention_mask")
    out: Any = None
    with torch.no_grad():
        for step in range(seq_len):
            step_ids = input_ids[:, step : step + 1]
            fwd_kw: dict[str, Any] = {
                "input_ids": step_ids,
                "use_cache": True,
                cache_kw: work_cache,
            }
            if mask_full is not None:
                if past_len > 0 and has_kv_attention:
                    step_mask = mask_full[:, : step + 1]
                    prefix_ones = torch.ones(
                        (step_mask.shape[0], past_len),
                        dtype=step_mask.dtype,
                        device=step_mask.device,
                    )
                    fwd_kw["attention_mask"] = torch.cat([prefix_ones, step_mask], dim=1)
                else:
                    # Pure SSM/recurrent caches (e.g. Mamba / Mamba2) have no attention KV length;
                    # keep attention_mask width aligned with the single-token step input [B, 1],
                    # even when transformers >= 5.27 reports non-zero linear cumulative_length.
                    fwd_kw["attention_mask"] = mask_full[:, step : step + 1]
            out = h.model(**fwd_kw)
            next_cache = _extract_output_cache(out)
            if next_cache is not None:
                work_cache = next_cache
    lg = out.logits[0, -1].detach().double().cpu()
    if not bool(torch.isfinite(lg).all()):
        raise FloatingPointError("model produced non-finite suffix logits")
    return lg, torch.log_softmax(lg, dim=-1)


def _norm_match_tensor(donor: torch.Tensor, template: torch.Tensor, scale: float) -> torch.Tensor:
    d_f64 = donor.detach().double()
    t_f64 = template.detach().to(device=donor.device, dtype=torch.float64)
    dims = tuple(range(2, d_f64.ndim)) if d_f64.ndim > 2 else ((1,) if d_f64.ndim == 2 else None)
    d_norm = torch.linalg.vector_norm(d_f64, dim=dims, keepdim=dims is not None)
    t_norm = torch.linalg.vector_norm(t_f64, dim=dims, keepdim=dims is not None).clamp_min(1e-12)
    return (t_f64 * (scale * d_norm / t_norm)).to(dtype=torch.float32)


@dataclass
class PlaceboScaleEntry:
    """Norm-matched scaled neutral-placebo recurrent-state splice metrics at one Frobenius scale."""

    scale: float
    logit_gap_recovery: float
    kl_from_clean: float
    greedy_flip_rate: float
    norm_ratio_mean: float


@dataclass
class StateTransferAuditResult:
    """Null-calibrated causal recurrent-state transfer audit result.

    ``beats_all_placebos_gap`` (and ``min_placebo_gap_margin``) is a deterministic point-margin check comparing donor
    gap recovery against the fixed scaled neutral-prefix placebos; statistical significance is calibrated strictly by
    the ``n_controls`` Haar-random state nulls (``p_gap_recovery_holm``, ``beats_haar_gap``).
    """

    kind: str
    hybrid_mode: str
    model: str
    family: str
    layers: list[int]
    n_prompts: int
    n_controls: int
    placebo_scales: list[float]
    alpha: float
    seed: int
    baseline_gap_mean: float
    baseline_kl_mean: float
    donor_logit_gap_recovery: float
    donor_logit_gap_recovery_ci_95: tuple[float, float]
    donor_kl_from_clean: float
    donor_kl_from_clean_ci_95: tuple[float, float]
    donor_kl_to_donor: float
    donor_greedy_flip_rate: float
    donor_greedy_flip_rate_ci_95: tuple[float, float]
    donor_target_match_rate: float
    placebo_results: list[PlaceboScaleEntry]
    haar_gap_recoveries: list[float]
    haar_kls: list[float]
    haar_flip_rates: list[float]
    rank_gap_recovery: int
    p_gap_recovery: float
    p_gap_recovery_holm: float
    rank_kl: int
    p_kl: float
    p_kl_holm: float
    rank_flip_rate: int
    p_flip_rate: float
    p_flip_rate_holm: float
    holm_p_values: dict[str, float]
    holm_power: dict[str, Any]
    min_attainable_p_holm: float
    power_sufficient: bool
    exploratory: bool
    beats_all_placebos_gap: bool
    beats_haar_gap: bool
    caches_restored: bool
    weights_restored: bool
    hooks_clean: bool
    restored: bool
    min_placebo_gap_margin: float = 0.0
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _resolve_transfer_prompts(
    donor_prefixes: Sequence[str] | None, clean_prefixes: Sequence[str] | None,
    suffixes: Sequence[str] | None, neutral_prefixes: Sequence[str] | None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    if donor_prefixes is None and clean_prefixes is None and suffixes is None:
        donors, cleans, suffs = ([r[k] for r in HYBRID_STATE_PRESET] for k in ("donor", "clean", "suffix"))
        neutrals = [r["neutral"] for r in HYBRID_STATE_PRESET] if neutral_prefixes is None else list(neutral_prefixes)
    else:
        if donor_prefixes is None or clean_prefixes is None or suffixes is None:
            raise ValueError("donor_prefixes, clean_prefixes, and suffixes must all be provided together")
        donors, cleans, suffs = list(donor_prefixes), list(clean_prefixes), list(suffixes)
        if not (len(donors) == len(cleans) == len(suffs)) or not donors:
            raise ValueError("donor_prefixes, clean_prefixes, and suffixes must be non-empty equal-length sequences")
        neutrals = (
            [HYBRID_STATE_PRESET[i % len(HYBRID_STATE_PRESET)]["neutral"] for i in range(len(donors))]
            if neutral_prefixes is None else list(neutral_prefixes)
        )
    if len(neutrals) != len(donors):
        raise ValueError(f"neutral_prefixes length ({len(neutrals)}) must equal donor_prefixes ({len(donors)})")
    return donors, cleans, suffs, neutrals


def _build_transfer_contexts(
    h: ModelHandle, donors: Sequence[str], cleans: Sequence[str], suffs: Sequence[str],
    neutrals: Sequence[str], layers: Sequence[int] | None,
) -> tuple[list[dict[str, Any]], list[int]]:
    contexts: list[dict[str, Any]] = []
    eff_layers: list[int] | None = None
    for d_txt, c_txt, s_txt, n_txt in zip(donors, cleans, suffs, neutrals):
        c_cache, d_cache, n_cache = _prefill_cache(h, c_txt), _prefill_cache(h, d_txt), _prefill_cache(h, n_txt)
        c_states, d_states, n_states = _get_state_mapping(c_cache), _get_state_mapping(d_cache), _get_state_mapping(n_cache)
        if eff_layers is None:
            eff_layers = sorted(c_states) if layers is None else [int(L) for L in layers]
            if not eff_layers or any(L not in c_states for L in eff_layers):
                raise IndexError(f"requested recurrent layers {eff_layers} not available in {sorted(c_states)}")
        c_full_sha = cache_full_sha256(c_cache)
        d_full_sha = cache_full_sha256(d_cache)
        # _score_suffix_last clones the cache internally so c_cache and d_cache stay bit-identical
        lg_c, lp_c = _score_suffix_last(h, s_txt, c_cache)
        lg_d, lp_d = _score_suffix_last(h, s_txt, d_cache)
        if cache_full_sha256(c_cache) != c_full_sha or cache_full_sha256(d_cache) != d_full_sha:
            raise RuntimeError("baseline suffix scoring unexpectedly mutated a cached recurrent/KV state")
        top1_c, top1_d = int(lg_c.argmax().item()), int(lg_d.argmax().item())
        tgt_id, foil_id = (top1_d, top1_c) if top1_d != top1_c else tuple(int(x) for x in torch.topk(lg_c, k=2).indices.tolist())
        gap_c, gap_d = float((lg_c[tgt_id] - lg_c[foil_id]).item()), float((lg_d[tgt_id] - lg_d[foil_id]).item())
        contexts.append({
            "clean_cache": c_cache, "donor_cache": d_cache, "donor_states": d_states, "neutral_states": n_states,
            "clean_full_sha": c_full_sha, "donor_full_sha": d_full_sha, "suffix": s_txt, "lp_c": lp_c, "lp_d": lp_d,
            "top1_c": top1_c, "top1_d": top1_d, "tgt_id": tgt_id, "foil_id": foil_id, "gap_c": gap_c,
            "base_gap": gap_d - gap_c, "base_kl": float(kl_rows(lp_c.unsqueeze(0), lp_d.unsqueeze(0)).item()),
        })
    assert eff_layers is not None
    return contexts, eff_layers


def _eval_splice_batch(
    h: ModelHandle, contexts: Sequence[dict[str, Any]], layers: Sequence[int],
    overrides: Sequence[dict[int, torch.Tensor] | None],
) -> tuple[dict[str, list[float]], bool]:
    shifts, kls_c, kls_d, flips, matches = [], [], [], [], []
    restored = True
    for p, ov in zip(contexts, overrides):
        # Always operate on a deep clone of clean_cache so caller KV & recurrent caches are NEVER mutated in place
        work_cache = clone_recurrent_cache(p["clean_cache"])
        ctx = splice_recurrent_state(work_cache, p["donor_cache"], layers=layers, state_override=ov)
        with ctx as sp:
            lg_s, lp_s = _score_suffix_last(h, p["suffix"], sp)
        restored = (
            restored
            and ctx.restored
            and (cache_full_sha256(p["clean_cache"]) == p["clean_full_sha"])
            and (cache_full_sha256(p["donor_cache"]) == p["donor_full_sha"])
        )
        shifts.append(float((lg_s[p["tgt_id"]] - lg_s[p["foil_id"]]).item()) - p["gap_c"])
        kls_c.append(float(kl_rows(p["lp_c"].unsqueeze(0), lp_s.unsqueeze(0)).item()))
        kls_d.append(float(kl_rows(p["lp_d"].unsqueeze(0), lp_s.unsqueeze(0)).item()))
        pred = int(lg_s.argmax().item())
        flips.append(1.0 if pred != p["top1_c"] else 0.0)
        matches.append(1.0 if pred == p["top1_d"] else 0.0)
    return {"shifts": shifts, "kls_c": kls_c, "kls_d": kls_d, "flips": flips, "matches": matches}, restored


def audit_state_transfer(
    h: ModelHandle, donor_prefixes: Sequence[str] | None = None, clean_prefixes: Sequence[str] | None = None,
    suffixes: Sequence[str] | None = None, *, neutral_prefixes: Sequence[str] | None = None,
    layers: Sequence[int] | None = None, placebo_scales: Sequence[float] = (1.0, 1.25, 1.5),
    n_controls: int = 19, alpha: float = 0.05, seed: int = 0,
) -> StateTransferAuditResult:
    """Null-calibrated causal recurrent-state transfer audit vs scaled neutral placebos and Haar state nulls."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    scales = [float(s) for s in placebo_scales]
    if not scales or any(not math.isfinite(s) or s <= 0.0 for s in scales):
        raise ValueError(f"placebo_scales must be positive finite floats, got {placebo_scales!r}")

    donors, cleans, suffs, neutrals = _resolve_transfer_prompts(
        donor_prefixes, clean_prefixes, suffixes, neutral_prefixes
    )
    hooks_before, w_before = count_hooks(h), full_weights_sha256(h)
    contexts, eff_layers = _build_transfer_contexts(h, donors, cleans, suffs, neutrals, layers)
    mean_base_gap = float(np.mean([p["base_gap"] for p in contexts]))
    gap_denom = mean_base_gap if abs(mean_base_gap) > 1e-12 else 1.0

    donor_ev, all_restored = _eval_splice_batch(h, contexts, eff_layers, [None] * len(contexts))
    donor_recs = [s / gap_denom for s in donor_ev["shifts"]]
    donor_gap_rec, donor_kl_c = float(np.mean(donor_recs)), float(np.mean(donor_ev["kls_c"]))
    donor_flip = float(np.mean(donor_ev["flips"]))

    placebos: list[PlaceboScaleEntry] = []
    for sc in scales:
        ovs, ratios = [], []
        for p in contexts:
            ov = {L: _norm_match_tensor(p["donor_states"][L], p["neutral_states"][L], sc) for L in eff_layers}
            for L, matched in ov.items():
                d_n = float(torch.linalg.vector_norm(p["donor_states"][L].double()).item())
                ratios.append(float(torch.linalg.vector_norm(matched.double()).item()) / max(d_n, 1e-12))
            ovs.append(ov)
        ev, ok_p = _eval_splice_batch(h, contexts, eff_layers, ovs)
        all_restored = all_restored and ok_p
        placebos.append(PlaceboScaleEntry(
            scale=sc, logit_gap_recovery=float(np.mean(ev["shifts"]) / gap_denom),
            kl_from_clean=float(np.mean(ev["kls_c"])), greedy_flip_rate=float(np.mean(ev["flips"])),
            norm_ratio_mean=float(np.mean(ratios)),
        ))

    gen = torch.Generator().manual_seed(seed)
    haar_recs, haar_kls, haar_flips = [], [], []
    for _ in range(n_controls):
        ovs = [
            {L: _norm_match_tensor(p["donor_states"][L], torch.randn(p["donor_states"][L].shape, generator=gen, dtype=torch.float64), 1.0)
             for L in eff_layers}
            for p in contexts
        ]
        ev, ok_h = _eval_splice_batch(h, contexts, eff_layers, ovs)
        all_restored = all_restored and ok_h
        haar_recs.append(float(np.mean(ev["shifts"]) / gap_denom))
        haar_kls.append(float(np.mean(ev["kls_c"])))
        haar_flips.append(float(np.mean(ev["flips"])))

    r_gap, p_gap = empirical_p_upper(donor_gap_rec, haar_recs)
    r_kl, p_kl = empirical_p_upper(donor_kl_c, haar_kls)
    r_fl, p_fl = empirical_p_upper(donor_flip, haar_flips)
    q_gap, q_kl, q_fl = holm_bonferroni([p_gap, p_kl, p_fl])
    hp = assess_holm_power(3, n_controls, alpha=alpha)
    warnings = ([str(hp["warning"])] if hp["warning"] else []) + (
        ["near-zero baseline donor-vs-clean logit gap; gap recovery ratio may be noisy"]
        if abs(mean_base_gap) <= 1e-6 else []
    )
    if (
        donor_kl_c == 0.0
        and max(haar_kls, default=0.0) == 0.0
        and max((e.kl_from_clean for e in placebos), default=0.0) == 0.0
    ):
        warnings.append(
            "ZERO_STATE_EFFECT: donor, placebo, and Haar recurrent-state splices produced 0.0 KL; "
            "verify the model consumes cached recurrent states during suffix scoring."
        )
    min_placebo_margin = float(donor_gap_rec - max(e.logit_gap_recovery for e in placebos))
    w_ok, h_ok = full_weights_sha256(h) == w_before, count_hooks(h) == hooks_before
    return StateTransferAuditResult(
        kind="hybrid", hybrid_mode="state_transfer", model=h.name, family=h.family, layers=eff_layers,
        n_prompts=len(contexts), n_controls=n_controls, placebo_scales=scales, alpha=float(alpha), seed=seed,
        baseline_gap_mean=mean_base_gap, baseline_kl_mean=float(np.mean([p["base_kl"] for p in contexts])),
        donor_logit_gap_recovery=donor_gap_rec, donor_logit_gap_recovery_ci_95=bootstrap_ci(donor_recs, seed=seed),
        donor_kl_from_clean=donor_kl_c, donor_kl_from_clean_ci_95=bootstrap_ci(donor_ev["kls_c"], seed=seed),
        donor_kl_to_donor=float(np.mean(donor_ev["kls_d"])), donor_greedy_flip_rate=donor_flip,
        donor_greedy_flip_rate_ci_95=bootstrap_ci(donor_ev["flips"], seed=seed),
        donor_target_match_rate=float(np.mean(donor_ev["matches"])), placebo_results=placebos,
        haar_gap_recoveries=haar_recs, haar_kls=haar_kls, haar_flip_rates=haar_flips,
        rank_gap_recovery=r_gap, p_gap_recovery=p_gap, p_gap_recovery_holm=q_gap,
        rank_kl=r_kl, p_kl=p_kl, p_kl_holm=q_kl, rank_flip_rate=r_fl, p_flip_rate=p_fl, p_flip_rate_holm=q_fl,
        holm_p_values={"gap_recovery": q_gap, "kl_from_clean": q_kl, "greedy_flip_rate": q_fl},
        holm_power=hp, min_attainable_p_holm=float(hp["min_attainable_p_holm"]),
        power_sufficient=bool(hp["power_sufficient"]), exploratory=not bool(hp["power_sufficient"]),
        beats_all_placebos_gap=bool(min_placebo_margin > 1e-12),
        beats_haar_gap=bool(q_gap <= alpha and hp["power_sufficient"]),
        caches_restored=bool(all_restored), weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(all_restored and w_ok and h_ok),
        min_placebo_gap_margin=min_placebo_margin,
        warnings=warnings,
        caveat=(
            "Recurrent-state transfer splices only linear-recurrent/SSM state tensors S_l on deep-cloned caches while "
            "verifying both recurrent and KV/conv cache SHA-256 integrity. beats_all_placebos_gap (and "
            "min_placebo_gap_margin) is a deterministic point-margin check against the fixed scaled neutral placebos, "
            "distinct from the null-calibrated Haar state p-values (p_gap_recovery_holm, beats_haar_gap)."
        ),
    )


@dataclass
class LaneEntry:
    """Single-lane necessity knockout and sufficiency (keep-only) metrics."""

    lane: int
    necessity_kl: float
    necessity_flip_rate: float
    sufficiency_kl_to_clean: float
    sufficiency_retention: float
    sufficiency_top1_agree: float


@dataclass
class ResidualLanesAuditResult:
    """Null-calibrated multi-lane residual-stream (``hc_count > 1``) sufficiency & necessity audit."""

    kind: str
    hybrid_mode: str
    model: str
    family: str
    hc_count: int
    target_lanes: list[int]
    layers: list[int]
    n_prompts: int
    n_controls: int
    alpha: float
    seed: int
    zero_all_kl: float
    lane_entries: list[LaneEntry]
    target_necessity_kl: float
    target_necessity_kl_ci_95: tuple[float, float]
    target_necessity_flip_rate: float
    target_sufficiency_kl_to_clean: float
    target_sufficiency_retention: float
    target_sufficiency_retention_ci_95: tuple[float, float]
    target_sufficiency_top1_agree: float
    discrete_subset_count: int
    rank_discrete_necessity: int
    p_discrete_necessity: float
    rank_discrete_sufficiency: int
    p_discrete_sufficiency: float
    null_necessity_kls: list[float]
    null_sufficiency_retentions: list[float]
    rank_necessity: int
    p_necessity: float
    p_necessity_holm: float
    rank_sufficiency: int
    p_sufficiency: float
    p_sufficiency_holm: float
    holm_p_values: dict[str, float]
    holm_power: dict[str, Any]
    min_attainable_p_holm: float
    power_sufficient: bool
    exploratory: bool
    clean_after_max_abs_diff: float
    weights_restored: bool
    hooks_clean: bool
    restored: bool
    include_readout: bool = True
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _lane_gate_modules(
    h: ModelHandle,
    layers: Sequence[int] | None,
    *,
    include_readout: bool | None = None,
) -> tuple[int, list[int], list[torch.nn.Module], bool]:
    hc = getattr(h.config, "hc_count", None)
    if hc is None:
        hc = h.meta.get("hc_count")
    if isinstance(hc, bool) or not isinstance(hc, int) or hc < 2:
        raise UnsupportedArchitectureError(
            f"audit_residual_lanes requires a multi-lane model with hc_count >= 2, got {hc!r}"
        )
    eff_layers = list(range(h.n_layers)) if layers is None else [int(L) for L in layers]
    if not eff_layers or any(not 0 <= L < h.n_layers for L in eff_layers):
        raise IndexError(f"layers {eff_layers} out of range [0, {h.n_layers})")
    mods = [g for L in eff_layers if (g := getattr(h.adapter.layer(L), "lane_gate", None)) is not None]
    # Only include the final readout gate when layers is None (all layers) or caller explicitly sets include_readout=True
    want_readout = (layers is None) if include_readout is None else bool(include_readout)
    readout_included = False
    if want_readout:
        readout = getattr(getattr(h.model, "model", h.model), "lane_readout", None)
        if readout is not None and getattr(readout, "lane_gate", None) is not None:
            mods.append(readout.lane_gate)
            readout_included = True
    if not mods:
        raise UnsupportedArchitectureError(
            f"model {h.name!r} exposes no hookable lane_gate modules on layers {eff_layers} for multi-lane auditing"
        )
    return hc, eff_layers, mods, readout_included


def _eval_lane_matrix(
    h: ModelHandle, batch: dict[str, torch.Tensor], last_idx: torch.Tensor,
    gate_mods: Sequence[torch.nn.Module], proj_matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _hook(_mod: torch.nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ij,btjd->btid", proj_matrix.to(device=output.device, dtype=output.dtype), output)

    handles = [m.register_forward_hook(_hook) for m in gate_mods]
    try:
        with torch.no_grad():
            out = h.model(**batch, use_cache=False).logits
    finally:
        for hd in handles:
            hd.remove()
    lg = out[torch.arange(out.shape[0], device=out.device), last_idx].detach().double().cpu()
    if not bool(torch.isfinite(lg).all()):
        raise FloatingPointError("lane intervention produced non-finite logits")
    return lg, torch.log_softmax(lg, dim=-1)


def _eval_lane_subset(
    h: ModelHandle, batch: dict[str, torch.Tensor], last_idx: torch.Tensor,
    gate_mods: Sequence[torch.nn.Module], hc: int, lanes_subset: Sequence[int],
    clean_lp: torch.Tensor, clean_top1: torch.Tensor, ret_denom: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    keep = torch.zeros(hc, dtype=torch.float64)
    for c in lanes_subset:
        keep[c] = 1.0
    lg_n, lp_n = _eval_lane_matrix(h, batch, last_idx, gate_mods, torch.diag(1.0 - keep))
    lg_s, lp_s = _eval_lane_matrix(h, batch, last_idx, gate_mods, torch.diag(keep))
    nec_kls, suf_kls = kl_rows(clean_lp, lp_n).numpy(), kl_rows(clean_lp, lp_s).numpy()
    return (
        nec_kls, float((lg_n.argmax(dim=-1) != clean_top1).double().mean().item()),
        suf_kls, 1.0 - (suf_kls / ret_denom), float((lg_s.argmax(dim=-1) == clean_top1).double().mean().item()),
    )


def _eval_orthogonal_lane_nulls(
    h: ModelHandle, batch: dict[str, torch.Tensor], last_idx: torch.Tensor,
    gate_mods: Sequence[torch.nn.Module], hc: int, k_sub: int, clean_lp: torch.Tensor,
    ret_denom: float, n_controls: int, seed: int,
) -> tuple[list[float], list[float]]:
    gen = torch.Generator().manual_seed(seed)
    base_keep = torch.zeros(hc, dtype=torch.float64)
    base_keep[:k_sub] = 1.0
    p_keep, p_drop = torch.diag(base_keep), torch.diag(1.0 - base_keep)
    null_necs, null_sufs = [], []
    for _ in range(n_controls):
        q, r = torch.linalg.qr(torch.randn((hc, hc), generator=gen, dtype=torch.float64))
        signs = torch.sign(torch.diag(r))
        q = q * torch.where(signs == 0, torch.ones_like(signs), signs).unsqueeze(0)
        _, lp_nq = _eval_lane_matrix(h, batch, last_idx, gate_mods, q @ p_drop @ q.t())
        _, lp_sq = _eval_lane_matrix(h, batch, last_idx, gate_mods, q @ p_keep @ q.t())
        null_necs.append(float(kl_rows(clean_lp, lp_nq).mean().item()))
        null_sufs.append(float((1.0 - kl_rows(clean_lp, lp_sq).numpy() / ret_denom).mean()))
    return null_necs, null_sufs


def audit_residual_lanes(
    h: ModelHandle,
    prompts: Sequence[str] | None = None,
    *,
    target_lanes: Sequence[int] | None = None,
    layers: Sequence[int] | None = None,
    include_readout: bool | None = None,
    n_controls: int = 19,
    alpha: float = 0.05,
    seed: int = 0,
) -> ResidualLanesAuditResult:
    """Audit multi-lane residual streams (``hc_count > 1``) for lane necessity & sufficiency against matched nulls."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    hc, eff_layers, gate_mods, readout_included = _lane_gate_modules(
        h, layers, include_readout=include_readout
    )
    t_lanes = [0] if target_lanes is None else sorted({int(c) for c in target_lanes})
    if not t_lanes or len(t_lanes) >= hc or any(not 0 <= c < hc for c in t_lanes):
        raise ValueError(f"target_lanes must be a non-empty proper subset of 0..{hc - 1}, got {target_lanes!r}")
    prompt_list = [r["clean"] + r["suffix"] for r in HYBRID_STATE_PRESET] if prompts is None else list(prompts)
    if not prompt_list or any(not isinstance(t, str) or not t.strip() for t in prompt_list):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")

    hooks_before, w_before = count_hooks(h), full_weights_sha256(h)
    batch = h.model_inputs(prompt_list)
    last_idx = batch["attention_mask"].long().sum(dim=1) - 1
    with torch.no_grad():
        clean_out = h.model(**batch, use_cache=False).logits
    b_idx = torch.arange(clean_out.shape[0], device=clean_out.device)
    clean_lg = clean_out[b_idx, last_idx].detach().double().cpu()
    clean_lp, clean_top1 = torch.log_softmax(clean_lg, dim=-1), clean_lg.argmax(dim=-1)

    _, lp_zero = _eval_lane_matrix(h, batch, last_idx, gate_mods, torch.zeros((hc, hc), dtype=torch.float64))
    zero_all_kl = float(kl_rows(clean_lp, lp_zero).mean().item())
    ret_denom = max(zero_all_kl, 1e-12)

    lane_entries: list[LaneEntry] = []
    for c in range(hc):
        nk, nf, sk, sr, sa = _eval_lane_subset(h, batch, last_idx, gate_mods, hc, [c], clean_lp, clean_top1, ret_denom)
        lane_entries.append(LaneEntry(c, float(nk.mean()), nf, float(sk.mean()), float(sr.mean()), sa))

    t_nk, t_nf, t_sk, t_sr, t_sa = _eval_lane_subset(
        h, batch, last_idx, gate_mods, hc, t_lanes, clean_lp, clean_top1, ret_denom
    )
    t_nec_mean, t_suf_ret_mean = float(t_nk.mean()), float(t_sr.mean())

    all_subsets = list(itertools.combinations(range(hc), len(t_lanes)))
    other_nec, other_suf = [], []
    for sub in all_subsets:
        if list(sub) != t_lanes:
            nk, _, _, sr, _ = _eval_lane_subset(h, batch, last_idx, gate_mods, hc, sub, clean_lp, clean_top1, ret_denom)
            other_nec.append(float(nk.mean()))
            other_suf.append(float(sr.mean()))
    r_d_nec, p_d_nec = empirical_p_upper(t_nec_mean, other_nec)
    r_d_suf, p_d_suf = empirical_p_upper(t_suf_ret_mean, other_suf)

    null_necs, null_sufs = _eval_orthogonal_lane_nulls(
        h, batch, last_idx, gate_mods, hc, len(t_lanes), clean_lp, ret_denom, n_controls, seed
    )
    r_nec, p_nec = empirical_p_upper(t_nec_mean, null_necs)
    r_suf, p_suf = empirical_p_upper(t_suf_ret_mean, null_sufs)
    q_nec, q_suf = holm_bonferroni([p_nec, p_suf])
    hp = assess_holm_power(2, n_controls, alpha=alpha)

    with torch.no_grad():
        after_lg = h.model(**batch, use_cache=False).logits[b_idx, last_idx].detach().double().cpu()
    max_diff = float((after_lg - clean_lg).abs().max().item())
    w_ok, h_ok = full_weights_sha256(h) == w_before, count_hooks(h) == hooks_before
    return ResidualLanesAuditResult(
        kind="hybrid", hybrid_mode="lanes", model=h.name, family=h.family, hc_count=hc, target_lanes=t_lanes,
        layers=eff_layers, n_prompts=len(prompt_list), n_controls=n_controls, alpha=float(alpha), seed=seed,
        zero_all_kl=zero_all_kl, lane_entries=lane_entries, target_necessity_kl=t_nec_mean,
        target_necessity_kl_ci_95=bootstrap_ci(t_nk, seed=seed), target_necessity_flip_rate=t_nf,
        target_sufficiency_kl_to_clean=float(t_sk.mean()), target_sufficiency_retention=t_suf_ret_mean,
        target_sufficiency_retention_ci_95=bootstrap_ci(t_sr, seed=seed), target_sufficiency_top1_agree=t_sa,
        discrete_subset_count=len(all_subsets), rank_discrete_necessity=r_d_nec, p_discrete_necessity=p_d_nec,
        rank_discrete_sufficiency=r_d_suf, p_discrete_sufficiency=p_d_suf,
        null_necessity_kls=null_necs, null_sufficiency_retentions=null_sufs,
        rank_necessity=r_nec, p_necessity=p_nec, p_necessity_holm=q_nec,
        rank_sufficiency=r_suf, p_sufficiency=p_suf, p_sufficiency_holm=q_suf,
        holm_p_values={"necessity_kl": q_nec, "sufficiency_retention": q_suf}, holm_power=hp,
        min_attainable_p_holm=float(hp["min_attainable_p_holm"]), power_sufficient=bool(hp["power_sufficient"]),
        exploratory=not bool(hp["power_sufficient"]), clean_after_max_abs_diff=max_diff,
        weights_restored=w_ok, hooks_clean=h_ok, restored=bool(max_diff == 0.0 and w_ok and h_ok),
        include_readout=readout_included,
        warnings=[str(hp["warning"])] if hp["warning"] else [],
        caveat=(
            "Lane knockouts test coordinate-axis lanes against both exhaustive discrete lane subsets and "
            "Haar-orthogonal rotated lane subspaces of equal dimension. When explicit layers are passed, only those "
            "layers' lane_gate modules are hooked (readout gate is included only when layers is None or "
            "include_readout=True). Small discrete lane counts floor the discrete permutation p-value at 1 / C(hc, k)."
        ),
    )
