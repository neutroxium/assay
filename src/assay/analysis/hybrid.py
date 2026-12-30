"""Hybrid recurrent-state and multi-lane residual-stream causal auditing.

Supports hybrid models combining linear-recurrent state layers ``S_l`` (per-head log-decay ``g_t`` + write gate
``beta_t``), sparse or full attention layers, and multi-lane residual streams (``hc_count > 1``):
  1. :func:`clone_recurrent_cache` / :func:`splice_recurrent_state` (reversible FP32 splicing with SHA-256 restore).
  2. :func:`isolate_state_delta` (``S_after - exp(sum(log_decay)) * S_before`` with float64 parity check).
  3. :func:`audit_state_transfer` (donor state splice vs norm-matched scaled placebos & Haar state nulls).
  4. :func:`audit_residual_lanes` (multi-lane sufficiency & necessity knockout vs discrete & orthogonal nulls).
"""

from __future__ import annotations

import copy
import hashlib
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
    "HYBRID_STATE_PRESET", "cache_state_sha256", "clone_recurrent_cache", "RecurrentStateSplice",
    "splice_recurrent_state", "StateDeltaResult", "isolate_state_delta", "PlaceboScaleEntry",
    "StateTransferAuditResult", "audit_state_transfer", "LaneEntry", "ResidualLanesAuditResult",
    "audit_residual_lanes",
]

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


def _get_state_mapping(cache: Any) -> dict[int, torch.Tensor]:
    if isinstance(cache, Mapping):
        out: dict[int, torch.Tensor] = {}
        for k, v in cache.items():
            if not isinstance(k, int) or isinstance(k, bool) or not torch.is_tensor(v):
                raise TypeError(f"recurrent cache entries must map int -> torch.Tensor, got {type(k).__name__}: {type(v).__name__}")
            out[int(k)] = v
        return out
    states = getattr(cache, "recurrent_states", None)
    if isinstance(states, Mapping):
        return {int(k): v for k, v in states.items() if torch.is_tensor(v)}
    if isinstance(states, list):
        return {i: v for i, v in enumerate(states) if torch.is_tensor(v)}
    raise TypeError(f"unsupported recurrent cache type {type(cache).__name__}; expected mapping or .recurrent_states")


def _set_state_tensor(cache: Any, layer: int, tensor: torch.Tensor) -> None:
    target = cache if isinstance(cache, dict) else getattr(cache, "recurrent_states", None)
    if isinstance(target, (dict, list)):
        target[layer] = tensor
        return
    raise TypeError(f"cannot mutate recurrent_states on cache type {type(cache).__name__}")


def cache_state_sha256(cache: Any) -> str:
    """Deterministic SHA-256 over sorted ``(layer, shape, dtype, raw bytes)`` of all recurrent states."""
    states = _get_state_mapping(cache)
    h = hashlib.sha256()
    for layer in sorted(states):
        t = states[layer].detach().cpu().contiguous()
        h.update(f"L{layer}:{tuple(t.shape)}:{t.dtype}:".encode() + t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def clone_recurrent_cache(cache: Any) -> Any:
    """Deep-clone a recurrent cache with exact FP32 recurrent-state tensors (no aliasing with the source)."""
    states = _get_state_mapping(cache)
    if any(not bool(torch.isfinite(t).all()) for t in states.values()):
        raise FloatingPointError("recurrent state contains NaN or Inf")
    if isinstance(cache, dict):
        return {int(k): v.detach().clone().to(dtype=torch.float32) for k, v in states.items()}
    if callable(getattr(cache, "clone", None)):
        return cache.clone()
    cloned = copy.deepcopy(cache)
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
    """Reversible context manager splicing per-layer FP32 recurrent states with SHA-256 restoration checks."""

    def __init__(
        self, clean_cache: Any, donor_cache: Any | None, *, layers: Sequence[int] | None = None,
        scale: float = 1.0, state_override: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
            raise ValueError(f"scale must be a finite float, got {scale!r}")
        self.clean_cache, self.donor_cache, self.scale = clean_cache, donor_cache, float(scale)
        clean_states = _get_state_mapping(clean_cache)
        if not clean_states:
            raise ValueError("clean_cache holds no recurrent state tensors")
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
            src = donor_states[L].detach().to(device=clean_states[L].device, dtype=torch.float32)
            if tuple(src.shape) != tuple(clean_states[L].shape):
                raise ValueError(f"layer {L} state shape mismatch: {tuple(clean_states[L].shape)} vs {tuple(src.shape)}")
            rep = (src * self.scale).clone()
            if not bool(torch.isfinite(rep).all()):
                raise FloatingPointError(f"spliced recurrent state at layer {L} is non-finite")
            self._replacements[L] = rep
        self._saved: dict[int, torch.Tensor] = {}
        self.sha256_before = self.sha256_spliced = self.sha256_after = ""
        self.restored = False

    def __enter__(self) -> Any:
        clean_states = _get_state_mapping(self.clean_cache)
        self.sha256_before = cache_state_sha256(self.clean_cache)
        self._saved = {L: clean_states[L].detach().clone() for L in self.layers}
        for L, rep in self._replacements.items():
            _set_state_tensor(self.clean_cache, L, rep.clone())
        self.sha256_spliced = cache_state_sha256(self.clean_cache)
        self.restored = False
        return self.clean_cache

    def __exit__(self, *exc: Any) -> None:
        for L, orig in self._saved.items():
            _set_state_tensor(self.clean_cache, L, orig)
        self.sha256_after = cache_state_sha256(self.clean_cache)
        self.restored = self.sha256_before == self.sha256_after

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "layers": self.layers, "scale": self.scale, "sha256_before": self.sha256_before,
            "sha256_spliced": self.sha256_spliced, "sha256_after": self.sha256_after, "restored": self.restored,
        })


def splice_recurrent_state(
    clean_cache: Any, donor_cache: Any | None, *, layers: Sequence[int] | None = None,
    scale: float = 1.0, state_override: Mapping[int, torch.Tensor] | None = None,
) -> RecurrentStateSplice:
    """Return a reversible :class:`RecurrentStateSplice` context manager for per-layer FP32 state splicing."""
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
    f64_rtol: float = 1e-5,
    f64_atol: float = 1e-6,
) -> StateDeltaResult:
    """Compute exact decay-isolated state write ``delta_S = S_after - exp(log_decay_sum) * S_before`` with FP64 check."""
    if not torch.is_tensor(state_before) or not torch.is_tensor(state_after):
        raise TypeError("state_before and state_after must be torch.Tensor objects")
    if tuple(state_before.shape) != tuple(state_after.shape):
        raise ValueError(f"state_before shape {tuple(state_before.shape)} != state_after {tuple(state_after.shape)}")
    if not bool(torch.isfinite(state_before).all()) or not bool(torch.isfinite(state_after).all()):
        raise FloatingPointError("state_before and state_after must be finite")
    decay_t = (
        log_decay_sum.detach().to(device=state_before.device)
        if torch.is_tensor(log_decay_sum)
        else torch.tensor(float(log_decay_sum), device=state_before.device, dtype=torch.float64)
    )
    if not bool(torch.isfinite(decay_t).all()):
        raise FloatingPointError("log_decay_sum must be finite")
    shape = tuple(int(s) for s in state_before.shape)
    if decay_t.ndim < len(shape) and tuple(decay_t.shape) == shape[: decay_t.ndim]:
        decay_t = decay_t.reshape(*decay_t.shape, *([1] * (len(shape) - decay_t.ndim)))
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


def _prefill_cache(h: ModelHandle, text: str) -> Any:
    with torch.no_grad():
        out = h.model(**h.model_inputs([text]), use_cache=True)
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        raise ValueError(f"model {h.name!r} did not return past_key_values with use_cache=True")
    _get_state_mapping(cache)
    return cache


def _score_suffix_last(h: ModelHandle, suffix: str, cache: Any) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        out = h.model(**h.model_inputs([suffix]), past_key_values=cache, use_cache=False)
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
    """Null-calibrated causal recurrent-state transfer audit result."""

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
        lg_c, lp_c = _score_suffix_last(h, s_txt, c_cache)
        lg_d, lp_d = _score_suffix_last(h, s_txt, d_cache)
        top1_c, top1_d = int(lg_c.argmax().item()), int(lg_d.argmax().item())
        tgt_id, foil_id = (top1_d, top1_c) if top1_d != top1_c else tuple(int(x) for x in torch.topk(lg_c, k=2).indices.tolist())
        gap_c, gap_d = float((lg_c[tgt_id] - lg_c[foil_id]).item()), float((lg_d[tgt_id] - lg_d[foil_id]).item())
        contexts.append({
            "clean_cache": c_cache, "donor_cache": d_cache, "donor_states": d_states, "neutral_states": n_states,
            "donor_sha": cache_state_sha256(d_cache), "suffix": s_txt, "lp_c": lp_c, "lp_d": lp_d,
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
        ctx = splice_recurrent_state(p["clean_cache"], p["donor_cache"], layers=layers, state_override=ov)
        with ctx as sp:
            lg_s, lp_s = _score_suffix_last(h, p["suffix"], sp)
        restored = restored and ctx.restored and (cache_state_sha256(p["donor_cache"]) == p["donor_sha"])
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
        beats_all_placebos_gap=bool(donor_gap_rec > max(e.logit_gap_recovery for e in placebos) + 1e-12),
        beats_haar_gap=bool(q_gap <= alpha and hp["power_sufficient"]),
        caches_restored=bool(all_restored), weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(all_restored and w_ok and h_ok), warnings=warnings,
        caveat=(
            "Recurrent-state transfer splices only linear-recurrent state tensors S_l while keeping clean KV caches "
            "intact. Beating norm-matched scaled placebos and Haar state nulls on a small prompt set does not by "
            "itself establish general out-of-distribution memory transfer."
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
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _lane_gate_modules(h: ModelHandle, layers: Sequence[int] | None) -> tuple[int, list[int], list[torch.nn.Module]]:
    hc = getattr(h.config, "hc_count", None)
    if hc is None:
        hc = h.meta.get("hc_count")
    if isinstance(hc, bool) or not isinstance(hc, int) or hc < 2:
        raise ValueError(f"audit_residual_lanes requires a multi-lane model with hc_count >= 2, got {hc!r}")
    eff_layers = list(range(h.n_layers)) if layers is None else [int(L) for L in layers]
    if not eff_layers or any(not 0 <= L < h.n_layers for L in eff_layers):
        raise IndexError(f"layers {eff_layers} out of range [0, {h.n_layers})")
    mods = [g for L in eff_layers if (g := getattr(h.adapter.layer(L), "lane_gate", None)) is not None]
    readout = getattr(getattr(h.model, "model", h.model), "lane_readout", None)
    if readout is not None and getattr(readout, "lane_gate", None) is not None:
        mods.append(readout.lane_gate)
    if not mods:
        raise ValueError(f"model {h.name!r} exposes no hookable lane_gate modules for multi-lane auditing")
    return hc, eff_layers, mods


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
    h: ModelHandle, prompts: Sequence[str] | None = None, *, target_lanes: Sequence[int] | None = None,
    layers: Sequence[int] | None = None, n_controls: int = 19, alpha: float = 0.05, seed: int = 0,
) -> ResidualLanesAuditResult:
    """Audit multi-lane residual streams (``hc_count > 1``) for lane necessity & sufficiency against matched nulls."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    hc, eff_layers, gate_mods = _lane_gate_modules(h, layers)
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
        warnings=[str(hp["warning"])] if hp["warning"] else [],
        caveat=(
            "Lane knockouts test coordinate-axis lanes against both exhaustive discrete lane subsets and "
            "Haar-orthogonal rotated lane subspaces of equal dimension. Small discrete lane counts (e.g. hc_count=4) "
            "floor the discrete permutation p-value at 1 / C(hc_count, k)."
        ),
    )
