"""First-class looped / recurrent-depth transformer auditing (visit traces, persistence, and steering geometry).

Works natively on recurrent-depth architectures (such as Ouro / ``tiny_looped_model()``) where physical decoder
layers ``0..n_layers-1`` execute for ``loop_steps`` recurrent passes:
  1. :func:`record_loop_visits`: visit-indexed ``(pass_idx, layer_idx, rem_vis)`` hidden-state capture.
  2. :func:`audit_loop_persistence`: single-visit injection persistence (KL, logit shift, residual L2, cosine
     retention) across passes ``p' >= p``, calibrated against matched Haar-orthogonal directions at the exact same
     visit site, with a pre-visit hook-isolation determinism sanity check (``causality_barrier_ok`` /
     ``causality_barrier_max_diff``), Holm-Bonferroni + power metadata (excluding degenerate same-visit residual
     retention metrics on final-pass injections), CIs, and restoration checks.
  3. :func:`compare_loop_steering_geometries`: null-calibrated Pareto comparison of exact per-token norm-matched
     Euclidean additive steering vs norm-preserving ``SO+(1, d)`` Lorentz-boost steering vs matched Haar-orthogonal
     controls across doses, scored on target/foil tokens chosen strictly independently of the steering vector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from assay.analysis.audit import heldout_passages
from assay.analysis.transplant import full_weights_sha256
from assay.core.engine import kl_rows
from assay.core.hooks import ResidAdd, count_hooks
from assay.core.model import ModelHandle
from assay.core.norms import residual_unit
from assay.core.stats import assess_holm_power, bootstrap_ci, empirical_p_upper, holm_bonferroni, json_safe

__all__ = [
    "LoopVisitEntry", "LoopVisitTrace", "record_loop_visits",
    "LoopVisitIntervention", "LoopPassPersistenceEntry", "LoopPersistenceResult", "audit_loop_persistence",
    "lorentz_boost_residual", "GeometryDoseEntry", "LoopGeometryComparisonResult", "compare_loop_steering_geometries",
]

MAX_LORENTZ_RAPIDITY = 15.0


def _resolve_loop_steps(h: ModelHandle, loop_steps: int | None) -> int:
    model_steps = int(h.adapter.loop_steps)
    if loop_steps is None:
        return model_steps
    if isinstance(loop_steps, bool) or not isinstance(loop_steps, int) or loop_steps < 1:
        raise ValueError(f"loop_steps must be an integer >= 1, got {loop_steps!r}")
    if loop_steps > model_steps:
        raise ValueError(f"requested loop_steps={loop_steps} exceeds model loop_steps={model_steps}")
    return int(loop_steps)


def _unit_direction(direction: torch.Tensor | np.ndarray | Sequence[float], d_model: int) -> torch.Tensor:
    raw = direction.detach().double().cpu() if torch.is_tensor(direction) else torch.as_tensor(np.asarray(direction, dtype=np.float64))
    if raw.ndim != 1 or int(raw.shape[0]) != d_model:
        raise ValueError(f"direction must be 1-D of length d_model={d_model}, got {tuple(raw.shape)}")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("direction must contain only finite values")
    norm = float(torch.linalg.vector_norm(raw).item())
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero L2 norm")
    return raw / norm


def _haar_orthogonal_directions(u_unit: torch.Tensor, n_controls: int, seed: int) -> list[torch.Tensor]:
    d = int(u_unit.shape[0])
    if d < 2:
        raise ValueError("Haar-orthogonal controls require d_model >= 2")
    gen = torch.Generator().manual_seed(seed)
    out: list[torch.Tensor] = []
    for _ in range(n_controls):
        for _attempt in range(32):
            z = torch.randn(d, generator=gen, dtype=torch.float64)
            z = z - torch.dot(z, u_unit) * u_unit
            n = float(torch.linalg.vector_norm(z).item())
            if n > 1e-9:
                out.append(z / n)
                break
        else:
            raise RuntimeError("failed to sample orthogonal unit direction")
    return out


def lorentz_boost_residual(
    x: torch.Tensor,
    u_unit: torch.Tensor,
    rapidity: float,
    *,
    normalize: bool = False,
) -> torch.Tensor:
    """Exact norm-preserving SO+(1, d) Lorentz/Möbius boost of residual ``x`` along unit ``u_unit`` by ``rapidity``.

    For each residual vector ``x = r * x_hat``, maps ``(1, x_hat)`` under a Lorentz boost of rapidity ``eta`` along
    ``u_unit`` and projects back to the unit sphere using a cancellation-free float64 formulation:
    ``t' = 0.5 * ((1 + c) * exp(eta) + (1 - c) * exp(-eta))``,
    ``p' = 0.5 * ((1 + c) * exp(eta) - (1 - c) * exp(-eta))``,
    where ``1 - c = 0.5 * ||x_hat - u||^2`` for ``c >= 0`` and ``1 + c = 0.5 * ||x_hat + u||^2`` for ``c < 0``,
    preserving ``||x'||_2 == ||x||_2`` tightly even for near-aligned and anti-aligned vectors.

    Raises ``ValueError`` if ``|rapidity| > 15.0`` (preventing hyperbolic overflow / cancellation) or if ``u_unit``
    is zero or non-unit (``| ||u||_2 - 1 | > 1e-3`` unless ``normalize=True``).
    """
    if isinstance(rapidity, bool) or not isinstance(rapidity, (int, float)) or not math.isfinite(float(rapidity)):
        raise ValueError(f"rapidity must be a finite float, got {rapidity!r}")
    eta = float(rapidity)
    if abs(eta) > MAX_LORENTZ_RAPIDITY:
        raise ValueError(
            f"rapidity |eta|={abs(eta):.6g} exceeds safe numerical bound {MAX_LORENTZ_RAPIDITY:g} "
            "(risk of hyperbolic overflow / catastrophic cancellation)"
        )
    if not torch.is_tensor(x) or not x.is_floating_point() or x.ndim < 1:
        raise TypeError("x must be a floating-point torch.Tensor with dim >= 1")
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError("x must contain only finite values")

    u64 = (
        u_unit.detach().to(device=x.device, dtype=torch.float64)
        if torch.is_tensor(u_unit)
        else torch.as_tensor(np.asarray(u_unit, dtype=np.float64), device=x.device)
    )
    if u64.ndim != 1 or int(u64.shape[0]) != int(x.shape[-1]):
        raise ValueError(f"u_unit must be 1-D of length {x.shape[-1]}, got {tuple(u64.shape)}")
    if not bool(torch.isfinite(u64).all()):
        raise FloatingPointError("u_unit must contain only finite values")
    u_norm = float(torch.linalg.vector_norm(u64).item())
    if u_norm <= 1e-12:
        raise ValueError("u_unit must have non-zero L2 norm")
    if not normalize and abs(u_norm - 1.0) > 1e-3:
        raise ValueError(
            f"u_unit must be a unit vector (||u||_2 = {u_norm:.6g}); normalize first or pass normalize=True"
        )
    u64 = u64 / u_norm

    if eta == 0.0:
        return x.clone()

    x64 = x.double()
    r = torch.linalg.vector_norm(x64, dim=-1, keepdim=True)
    safe_r = r.clamp_min(1e-12)
    x_hat = x64 / safe_r
    c = (x_hat * u64).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    x_perp = x_hat - c * u64

    # Cancellation-free (1 + c) and (1 - c) across the entire unit sphere, including exact anti-alignment
    diff_minus_sq = ((x_hat - u64) ** 2).sum(dim=-1, keepdim=True)
    diff_plus_sq = ((x_hat + u64) ** 2).sum(dim=-1, keepdim=True)
    one_plus_c = torch.where(c >= 0.0, 1.0 + c, 0.5 * diff_plus_sq)
    one_minus_c = torch.where(c >= 0.0, 0.5 * diff_minus_sq, 1.0 - c)

    ep = math.exp(eta)
    em = math.exp(-eta)
    term_pos = 0.5 * one_plus_c * ep
    term_neg = 0.5 * one_minus_c * em
    t_prime = (term_pos + term_neg).clamp_min(1e-300)
    p_prime = term_pos - term_neg
    boosted_hat = (p_prime * u64 + x_perp) / t_prime
    bh_norm = torch.linalg.vector_norm(boosted_hat, dim=-1, keepdim=True).clamp_min(1e-300)
    boosted_hat = boosted_hat / bh_norm
    out64 = torch.where(r > 1e-12, r * boosted_hat, x64)
    return out64.to(dtype=x.dtype)


@dataclass
class LoopVisitEntry:
    """Hidden-state capture at one ``(pass_idx, layer_idx)`` visit with remaining visits to readout."""

    visit_idx: int
    pass_idx: int
    layer_idx: int
    rem_vis: int
    hidden: torch.Tensor
    median_norm: float

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "visit_idx": self.visit_idx, "pass_idx": self.pass_idx, "layer_idx": self.layer_idx,
            "rem_vis": self.rem_vis, "shape": list(self.hidden.shape), "median_norm": self.median_norm,
        })


@dataclass
class LoopVisitTrace:
    """Complete visit-indexed hidden-state trace across all recurrent passes and layers."""

    model: str
    family: str
    n_layers: int
    loop_steps: int
    total_visits: int
    visits: list[LoopVisitEntry]
    by_visit: dict[tuple[int, int], torch.Tensor]
    mask: torch.Tensor
    logits: torch.Tensor

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "model": self.model, "family": self.family, "n_layers": self.n_layers,
            "loop_steps": self.loop_steps, "total_visits": self.total_visits,
            "visits": [v.to_dict() for v in self.visits],
        })


def _run_with_visit_capture(
    h: ModelHandle, batch: dict[str, torch.Tensor], steps: int, *,
    inject_visit: tuple[int, int] | None = None, inject_fn: Any = None,
) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor]:
    """Run one forward pass capturing ``(pass_idx, layer_idx) -> [B, T, d_model]`` (optionally editing one visit)."""
    n_l = h.n_layers
    mask_cpu = batch["attention_mask"].bool().cpu()
    seen = [0] * n_l
    captured: dict[tuple[int, int], torch.Tensor] = {}
    handles = []

    def _make_hook(layer_idx: int):
        def _post(_mod: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            pass_idx = seen[layer_idx]
            seen[layer_idx] = pass_idx + 1
            if pass_idx >= steps:
                return None
            is_tup = isinstance(output, tuple)
            hs = output[0] if is_tup else output
            modified = False
            if inject_visit == (pass_idx, layer_idx) and inject_fn is not None:
                hs = inject_fn(hs)
                modified = True
            t_cpu = hs.detach().float().cpu() * mask_cpu[:, :, None].to(dtype=torch.float32)
            captured[(pass_idx, layer_idx)] = t_cpu
            if modified:
                return (hs,) + tuple(output[1:]) if is_tup else hs
            return None

        return _post

    for L in range(n_l):
        handles.append(h.adapter.layer(L).register_forward_hook(_make_hook(L)))
    try:
        with torch.no_grad():
            out = h.model(**batch, use_cache=False).logits
    finally:
        for hd in handles:
            hd.remove()
    if steps < int(h.adapter.loop_steps) and (steps - 1, n_l - 1) in captured:
        hs_end = captured[(steps - 1, n_l - 1)].to(device=h.device, dtype=h.dtype)
        with torch.no_grad():
            logits_cpu = h.unembed(hs_end).detach().double().cpu()
    else:
        logits_cpu = out.detach().double().cpu()
    if not bool(torch.isfinite(logits_cpu).all()):
        raise FloatingPointError("looped forward pass produced non-finite logits")
    return captured, logits_cpu


def record_loop_visits(h: ModelHandle, texts: Sequence[str], *, loop_steps: int | None = None) -> LoopVisitTrace:
    """Capture visit-indexed ``(pass_idx, layer_idx, rem_vis)`` hidden states across all recurrent passes."""
    text_list = [texts] if isinstance(texts, str) else list(texts)
    if not text_list or any(not isinstance(t, str) or not t.strip() for t in text_list):
        raise ValueError("texts must be a non-empty sequence of non-empty strings")
    steps = _resolve_loop_steps(h, loop_steps)
    batch = h.model_inputs(text_list)
    mask_cpu = batch["attention_mask"].bool().cpu()
    captured, logits_cpu = _run_with_visit_capture(h, batch, steps)

    total_visits = steps * h.n_layers
    visits: list[LoopVisitEntry] = []
    for p in range(steps):
        for L in range(h.n_layers):
            key = (p, L)
            if key not in captured:
                raise RuntimeError(f"layer {L} was not visited on recurrent pass {p} (model loop_steps={h.adapter.loop_steps})")
            hs = captured[key]
            real = hs[mask_cpu]
            med = float(torch.linalg.vector_norm(real.double(), dim=-1).median().item()) if real.numel() else 0.0
            v_idx = p * h.n_layers + L
            visits.append(LoopVisitEntry(
                visit_idx=v_idx, pass_idx=p, layer_idx=L, rem_vis=(total_visits - 1) - v_idx,
                hidden=hs, median_norm=med,
            ))
    return LoopVisitTrace(
        model=h.name, family=h.family, n_layers=h.n_layers, loop_steps=steps,
        total_visits=total_visits, visits=visits, by_visit=captured, mask=mask_cpu, logits=logits_cpu,
    )


@dataclass(frozen=True)
class LoopVisitIntervention:
    """Single-visit residual-stream intervention at ``(pass_idx, layer_idx)``."""

    pass_idx: int
    layer_idx: int
    direction: torch.Tensor | np.ndarray | Sequence[float]
    dose: float = 1.0
    units: str = "resid"


def _parse_loop_intervention(
    h: ModelHandle, intervention: Any, steps: int
) -> tuple[int, int, torch.Tensor, float, str]:
    if isinstance(intervention, LoopVisitIntervention):
        p, L, d, dose, units = intervention.pass_idx, intervention.layer_idx, intervention.direction, intervention.dose, intervention.units
    elif isinstance(intervention, ResidAdd):
        p, L, d, dose, units = 0, intervention.layer, intervention.vector, intervention.scale, intervention.units
    elif isinstance(intervention, Mapping):
        p = int(intervention.get("pass_idx", 0))
        L = int(intervention["layer_idx"])
        d = intervention["direction"]
        dose = float(intervention.get("dose", 1.0))
        units = str(intervention.get("units", "resid"))
    elif isinstance(intervention, (tuple, list)) and len(intervention) in (3, 4):
        p, L, d = int(intervention[0]), int(intervention[1]), intervention[2]
        dose = float(intervention[3]) if len(intervention) == 4 else 1.0
        units = "resid"
    else:
        raise TypeError("intervention must be LoopVisitIntervention, ResidAdd, dict, or (pass_idx, layer_idx, direction[, dose])")
    if not 0 <= p < steps:
        raise IndexError(f"pass_idx {p} out of range [0, {steps})")
    if not 0 <= L < h.n_layers:
        raise IndexError(f"layer_idx {L} out of range [0, {h.n_layers})")
    if units not in ("resid", "raw"):
        raise ValueError(f"units must be 'resid' or 'raw', got {units!r}")
    if isinstance(dose, bool) or not math.isfinite(float(dose)) or float(dose) == 0.0:
        raise ValueError(f"dose must be a finite non-zero float, got {dose!r}")
    u_unit = _unit_direction(d, h.d_model)
    raw_norm = float(torch.linalg.vector_norm(torch.as_tensor(np.asarray(d, dtype=np.float64)) if not torch.is_tensor(d) else d.detach().double().cpu()).item())
    scale_mag = float(dose) * (float(residual_unit(h, L)) if units == "resid" else raw_norm)
    return p, L, u_unit, scale_mag, units


@dataclass
class LoopPassPersistenceEntry:
    """Persistence metrics at pass ``pass_idx >= inject_pass`` after a single-visit injection."""

    pass_idx: int
    layer_idx: int
    rem_vis: int
    kl: float
    logit_shift: float
    resid_l2: float
    norm_retention: float
    cosine_retention: float


@dataclass
class LoopPersistenceResult:
    """Null-calibrated causal intervention persistence across recurrent passes.

    Note: ``causality_barrier_ok`` and ``causality_barrier_max_diff`` (aliased as ``max_pre_visit_l2``) are
    hook-isolation and determinism sanity checks verifying that the injection hook did not perturb earlier visits;
    they are engineering checks, not empirical scientific claims.
    """

    kind: str
    loop_mode: str
    model: str
    family: str
    n_layers: int
    loop_steps: int
    inject_pass: int
    inject_layer: int
    inject_rem_vis: int
    inject_norm: float
    n_prompts: int
    n_controls: int
    alpha: float
    seed: int
    causality_barrier_ok: bool
    max_pre_visit_l2: float
    pass_metrics: list[LoopPassPersistenceEntry]
    final_kl: float
    final_kl_ci_95: tuple[float, float]
    final_logit_shift: float
    final_logit_shift_ci_95: tuple[float, float]
    final_resid_l2: float
    final_resid_l2_ci_95: tuple[float, float]
    final_cosine_retention: float
    final_cosine_retention_ci_95: tuple[float, float]
    control_final_kls: list[float]
    control_final_logit_shifts: list[float]
    control_final_resid_l2s: list[float]
    control_final_cosines: list[float]
    rank_final_kl: int
    p_final_kl: float
    p_final_kl_holm: float
    rank_final_logit_shift: int
    p_final_logit_shift: float
    p_final_logit_shift_holm: float
    rank_final_resid_l2: int | None
    p_final_resid_l2: float | None
    p_final_resid_l2_holm: float | None
    rank_final_cosine: int | None
    p_final_cosine: float | None
    p_final_cosine_holm: float | None
    holm_p_values: dict[str, float]
    holm_power: dict[str, Any]
    min_attainable_p_holm: float
    power_sufficient: bool
    exploratory: bool
    clean_after_max_abs_diff: float
    weights_restored: bool
    hooks_clean: bool
    restored: bool
    causality_barrier_max_diff: float = 0.0
    has_subsequent_pass: bool = True
    pass_layer_l2_matrix: list[list[float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _pass_readout_logits(
    h: ModelHandle, captured: Mapping[tuple[int, int], torch.Tensor], final_logits: torch.Tensor,
    pass_idx: int, steps: int, b_idx: torch.Tensor, last_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pass_idx == steps - 1:
        lg = final_logits[b_idx, last_idx]
    else:
        hs_end = captured[(pass_idx, h.n_layers - 1)][b_idx, last_idx].to(device=h.device, dtype=h.dtype)
        with torch.no_grad():
            lg = h.unembed(hs_end).detach().double().cpu()
    return lg, torch.log_softmax(lg, dim=-1)


def _score_persistence_run(
    h: ModelHandle, batch: dict[str, torch.Tensor], steps: int, p0: int, L0: int,
    clean_cap: Mapping[tuple[int, int], torch.Tensor], clean_pass_lg: Mapping[int, torch.Tensor],
    clean_pass_lp: Mapping[int, torch.Tensor], b_idx: torch.Tensor, last_idx: torch.Tensor,
    u_unit: torch.Tensor, scale_mag: float, *, compute_matrix: bool = False,
) -> tuple[list[LoopPassPersistenceEntry], dict[str, np.ndarray], float, list[list[float]]]:
    active_mask = batch["attention_mask"].bool()

    def _add_fn(hs: torch.Tensor) -> torch.Tensor:
        delta = (u_unit * scale_mag).to(device=hs.device, dtype=hs.dtype)
        m = active_mask.to(device=hs.device).unsqueeze(-1)
        return torch.where(m, hs + delta, hs)

    cap, logits = _run_with_visit_capture(h, batch, steps, inject_visit=(p0, L0), inject_fn=_add_fn)
    total_visits = steps * h.n_layers
    pre_max = 0.0
    l2_matrix: list[list[float]] = []
    for p in range(steps):
        row_l2: list[float] = []
        for L in range(h.n_layers):
            if (p, L) < (p0, L0):
                d_pre = (cap[(p, L)] - clean_cap[(p, L)]).double()
                pre_max = max(pre_max, float(torch.linalg.vector_norm(d_pre, dim=-1).max().item()))
            if compute_matrix:
                d_pl = (cap[(p, L)][b_idx, last_idx] - clean_cap[(p, L)][b_idx, last_idx]).double()
                row_l2.append(float(torch.linalg.vector_norm(d_pl, dim=-1).mean().item()))
        if compute_matrix:
            l2_matrix.append(row_l2)

    d0 = (cap[(p0, L0)][b_idx, last_idx] - clean_cap[(p0, L0)][b_idx, last_idx]).double()
    d0_norms = torch.linalg.vector_norm(d0, dim=-1)
    d0_mean = max(float(d0_norms.mean().item()), 1e-12)

    entries: list[LoopPassPersistenceEntry] = []
    final_vecs: dict[str, np.ndarray] = {}
    for p in range(p0, steps):
        dp = (cap[(p, L0)][b_idx, last_idx] - clean_cap[(p, L0)][b_idx, last_idx]).double()
        dp_norms = torch.linalg.vector_norm(dp, dim=-1)
        denom = (d0_norms * dp_norms).clamp_min(1e-12)
        cos_vec = ((dp * d0).sum(dim=-1) / denom).numpy()
        lg_p, lp_p = _pass_readout_logits(h, cap, logits, p, steps, b_idx, last_idx)
        kl_vec = kl_rows(clean_pass_lp[p], lp_p).numpy()
        sh_vec = torch.linalg.vector_norm(lg_p - clean_pass_lg[p], dim=-1).numpy()
        l2_vec = dp_norms.numpy()
        entries.append(LoopPassPersistenceEntry(
            pass_idx=p, layer_idx=L0, rem_vis=(total_visits - 1) - (p * h.n_layers + L0),
            kl=float(kl_vec.mean()), logit_shift=float(sh_vec.mean()), resid_l2=float(l2_vec.mean()),
            norm_retention=float(l2_vec.mean()) / d0_mean, cosine_retention=float(cos_vec.mean()),
        ))
        if p == steps - 1:
            final_vecs = {"kl": kl_vec, "shift": sh_vec, "l2": l2_vec, "cos": cos_vec}
    return entries, final_vecs, pre_max, l2_matrix


def audit_loop_persistence(
    h: ModelHandle, intervention: Any, prompts: Sequence[str] | None = None, *,
    loop_steps: int | None = None, n_controls: int = 19, alpha: float = 0.05, seed: int = 0,
) -> LoopPersistenceResult:
    """Audit causal persistence of a single-visit injection across passes vs matched Haar-orthogonal directions."""
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    steps = _resolve_loop_steps(h, loop_steps)
    p0, L0, u_unit, scale_mag, _ = _parse_loop_intervention(h, intervention, steps)
    prompt_list = heldout_passages(0)[:6] if prompts is None else list(prompts)
    if not prompt_list or any(not isinstance(t, str) or not t.strip() for t in prompt_list):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")

    hooks_before, w_before = count_hooks(h), full_weights_sha256(h)
    batch = h.model_inputs(prompt_list)
    last_idx, b_idx = batch["attention_mask"].long().sum(dim=1) - 1, torch.arange(len(prompt_list))
    clean_cap, clean_logits = _run_with_visit_capture(h, batch, steps)
    clean_pass_lg, clean_pass_lp = {}, {}
    for p in range(p0, steps):
        clean_pass_lg[p], clean_pass_lp[p] = _pass_readout_logits(h, clean_cap, clean_logits, p, steps, b_idx, last_idx)

    entries, fvecs, pre_max, l2_matrix = _score_persistence_run(
        h, batch, steps, p0, L0, clean_cap, clean_pass_lg, clean_pass_lp, b_idx, last_idx, u_unit, scale_mag,
        compute_matrix=True,
    )
    ctrl = {"kl": [], "shift": [], "l2": [], "cos": []}
    for u_c in _haar_orthogonal_directions(u_unit, n_controls, seed):
        _, c_vecs, c_pre, _ = _score_persistence_run(
            h, batch, steps, p0, L0, clean_cap, clean_pass_lg, clean_pass_lp, b_idx, last_idx, u_c, scale_mag
        )
        pre_max = max(pre_max, c_pre)
        for k in ctrl:
            ctrl[k].append(float(c_vecs[k].mean()))

    f_kl, f_sh = float(fvecs["kl"].mean()), float(fvecs["shift"].mean())
    f_l2, f_cos = float(fvecs["l2"].mean()), float(fvecs["cos"].mean())
    r_kl, p_kl = empirical_p_upper(f_kl, ctrl["kl"])
    r_sh, p_sh = empirical_p_upper(f_sh, ctrl["shift"])

    has_subsequent = bool(p0 < steps - 1)
    warns: list[str] = []
    if has_subsequent:
        r_l2: int | None
        p_l2: float | None
        q_l2: float | None
        r_co: int | None
        p_co: float | None
        q_co: float | None
        r_l2, p_l2 = empirical_p_upper(f_l2, ctrl["l2"])
        r_co, p_co = empirical_p_upper(f_cos, ctrl["cos"])
        q_kl, q_sh, q_l2, q_co = holm_bonferroni([p_kl, p_sh, p_l2, p_co])
        holm_map = {
            "final_kl": q_kl,
            "final_logit_shift": q_sh,
            "final_resid_l2": q_l2,
            "final_cosine_retention": q_co,
        }
        hp = assess_holm_power(4, n_controls, alpha=alpha)
    else:
        # Final pass (p0 == steps - 1): no subsequent recurrent pass exists, so same-visit resid_l2 == |scale_mag|
        # and cosine_retention == 1.0 are degenerate constants (differing only by float rounding) and MUST NOT enter Holm.
        r_l2 = p_l2 = q_l2 = None
        r_co = p_co = q_co = None
        q_kl, q_sh = holm_bonferroni([p_kl, p_sh])
        holm_map = {"final_kl": q_kl, "final_logit_shift": q_sh}
        hp = assess_holm_power(2, n_controls, alpha=alpha)
        warns.append(
            f"inject_pass={p0} is the final recurrent pass (loop_steps={steps}); no subsequent pass exists for "
            "same-layer residual propagation, so degenerate final_resid_l2 and final_cosine_retention are marked N/A "
            "and excluded from the Holm family (m=2)."
        )

    if hp["warning"]:
        warns.append(str(hp["warning"]))

    _, after_logits = _run_with_visit_capture(h, batch, steps)
    max_diff = float((after_logits[b_idx, last_idx] - clean_logits[b_idx, last_idx]).abs().max().item())
    w_ok, h_ok = full_weights_sha256(h) == w_before, count_hooks(h) == hooks_before
    return LoopPersistenceResult(
        kind="loop", loop_mode="persistence", model=h.name, family=h.family, n_layers=h.n_layers,
        loop_steps=steps, inject_pass=p0, inject_layer=L0,
        inject_rem_vis=(steps * h.n_layers - 1) - (p0 * h.n_layers + L0), inject_norm=abs(scale_mag),
        n_prompts=len(prompt_list), n_controls=n_controls, alpha=float(alpha), seed=seed,
        causality_barrier_ok=bool(pre_max == 0.0), max_pre_visit_l2=pre_max,
        causality_barrier_max_diff=pre_max, has_subsequent_pass=has_subsequent,
        pass_layer_l2_matrix=l2_matrix,
        pass_metrics=entries,
        final_kl=f_kl, final_kl_ci_95=bootstrap_ci(fvecs["kl"], seed=seed),
        final_logit_shift=f_sh, final_logit_shift_ci_95=bootstrap_ci(fvecs["shift"], seed=seed),
        final_resid_l2=f_l2, final_resid_l2_ci_95=bootstrap_ci(fvecs["l2"], seed=seed),
        final_cosine_retention=f_cos, final_cosine_retention_ci_95=bootstrap_ci(fvecs["cos"], seed=seed),
        control_final_kls=ctrl["kl"], control_final_logit_shifts=ctrl["shift"],
        control_final_resid_l2s=ctrl["l2"], control_final_cosines=ctrl["cos"],
        rank_final_kl=r_kl, p_final_kl=p_kl, p_final_kl_holm=q_kl,
        rank_final_logit_shift=r_sh, p_final_logit_shift=p_sh, p_final_logit_shift_holm=q_sh,
        rank_final_resid_l2=r_l2, p_final_resid_l2=p_l2, p_final_resid_l2_holm=q_l2,
        rank_final_cosine=r_co, p_final_cosine=p_co, p_final_cosine_holm=q_co,
        holm_p_values=holm_map,
        holm_power=hp, min_attainable_p_holm=float(hp["min_attainable_p_holm"]),
        power_sufficient=bool(hp["power_sufficient"]), exploratory=not bool(hp["power_sufficient"]),
        clean_after_max_abs_diff=max_diff, weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(max_diff == 0.0 and w_ok and h_ok),
        warnings=warns,
        caveat=(
            "Single-visit persistence injects strictly at (inject_pass, inject_layer). causality_barrier_ok and "
            "causality_barrier_max_diff are hook-isolation determinism checks confirming earlier visits were not "
            "perturbed (not empirical scientific claims). Final-pass metrics are ranked against matched "
            "Haar-orthogonal directions at the exact same visit site and L2 norm."
        ),
    )


@dataclass
class GeometryDoseEntry:
    """Matched-norm Pareto metrics for Euclidean additive vs Lorentz-boost steering at one dose."""

    dose: float
    matched_delta_norm: float
    lorentz_norm_preservation_err: float
    euclidean_norm_inflation_ratio: float
    lorentz_target_gain: float
    lorentz_target_gain_ci_95: tuple[float, float]
    lorentz_collateral_kl: float
    lorentz_pareto_efficiency: float
    euclidean_target_gain: float
    euclidean_target_gain_ci_95: tuple[float, float]
    euclidean_collateral_kl: float
    euclidean_pareto_efficiency: float
    lorentz_pareto_dominates: bool
    rank_lorentz_gain: int
    p_lorentz_gain: float
    p_lorentz_gain_holm: float
    rank_euclidean_gain: int
    p_euclidean_gain: float
    p_euclidean_gain_holm: float
    control_lorentz_gains: list[float]
    control_euclidean_gains: list[float]
    max_token_norm_mismatch: float = 0.0


@dataclass
class LoopGeometryComparisonResult:
    """Null-calibrated Pareto comparison of exact per-token norm-matched Euclidean vs Lorentz-boost steering."""

    kind: str
    loop_mode: str
    model: str
    family: str
    n_layers: int
    loop_steps: int
    visit_pass: int
    visit_layer: int
    visit_rem_vis: int
    target_token_id: int
    foil_token_id: int
    doses: list[float]
    n_prompts: int
    n_controls: int
    alpha: float
    seed: int
    dose_entries: list[GeometryDoseEntry]
    lorentz_dominates_count: int
    mean_lorentz_efficiency: float
    mean_euclidean_efficiency: float
    holm_power: dict[str, Any]
    min_attainable_p_holm: float
    power_sufficient: bool
    exploratory: bool
    clean_after_max_abs_diff: float
    weights_restored: bool
    hooks_clean: bool
    restored: bool
    max_token_norm_mismatch: float = 0.0
    target_token_source: str = "clean_top2_margin"
    warnings: list[str] = field(default_factory=list)
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _eval_geometry_point(
    h: ModelHandle, batch: dict[str, torch.Tensor], steps: int, visit: tuple[int, int],
    u_unit: torch.Tensor, dose: float, b_idx: torch.Tensor, last_idx: torch.Tensor,
    clean_lp: torch.Tensor, clean_gap: torch.Tensor, tgt_id: int, foil_id: int,
) -> dict[str, Any]:
    """Run Lorentz-boost at rapidity ``dose`` and exact per-token non-padding norm-matched Euclidean steering."""
    mask_cpu = batch["attention_mask"].bool().cpu()
    stats: dict[str, float] = {}
    saved: dict[str, torch.Tensor] = {}

    def _lorentz_fn(hs: torch.Tensor) -> torch.Tensor:
        active = mask_cpu.to(device=hs.device)
        boosted = lorentz_boost_residual(hs, u_unit, dose)
        out = torch.where(active.unsqueeze(-1), boosted, hs)
        delta_per_tok = torch.linalg.vector_norm((out - hs).double(), dim=-1)  # [B, T], 0 on padding
        saved["delta_per_tok"] = delta_per_tok
        r0 = torch.linalg.vector_norm(hs.double(), dim=-1)[active]
        r1 = torch.linalg.vector_norm(out.double(), dim=-1)[active]
        stats["lor_norm_err"] = float(((r1 - r0).abs() / r0.clamp_min(1e-12)).max().item()) if r0.numel() else 0.0
        stats["delta_norm"] = float(delta_per_tok[active].mean().item()) if active.any() else 0.0
        return out

    _, lg_lor = _run_with_visit_capture(h, batch, steps, inject_visit=visit, inject_fn=_lorentz_fn)
    delta_norm = stats["delta_norm"]

    def _euc_fn(hs: torch.Tensor) -> torch.Tensor:
        active = mask_cpu.to(device=hs.device)
        delta_per_tok = saved["delta_per_tok"].to(device=hs.device)  # [B, T], float64
        u64 = u_unit.to(device=hs.device, dtype=torch.float64)
        # Exact per-token push scaled to each non-padding token's realized Lorentz shift norm
        step = (delta_per_tok.unsqueeze(-1) * u64).to(dtype=hs.dtype)
        out = torch.where(active.unsqueeze(-1), hs + step, hs)
        euc_delta_per_tok = torch.linalg.vector_norm((out - hs).double(), dim=-1)
        abs_err = (euc_delta_per_tok[active] - delta_per_tok[active]).abs()
        stats["max_token_norm_mismatch"] = float(abs_err.max().item()) if abs_err.numel() else 0.0
        r0 = torch.linalg.vector_norm(hs.double(), dim=-1)[active].clamp_min(1e-12)
        r1 = torch.linalg.vector_norm(out.double(), dim=-1)[active]
        stats["euc_norm_ratio"] = float((r1 / r0).mean().item()) if r0.numel() else 1.0
        return out

    _, lg_euc = _run_with_visit_capture(h, batch, steps, inject_visit=visit, inject_fn=_euc_fn)
    lor_last, euc_last = lg_lor[b_idx, last_idx], lg_euc[b_idx, last_idx]
    lor_gain = ((lor_last[:, tgt_id] - lor_last[:, foil_id]) - clean_gap).numpy()
    euc_gain = ((euc_last[:, tgt_id] - euc_last[:, foil_id]) - clean_gap).numpy()
    lor_kl = float(kl_rows(clean_lp, torch.log_softmax(lor_last, dim=-1)).mean().item())
    euc_kl = float(kl_rows(clean_lp, torch.log_softmax(euc_last, dim=-1)).mean().item())
    return {
        "delta_norm": delta_norm,
        "lor_norm_err": stats["lor_norm_err"],
        "euc_norm_ratio": stats["euc_norm_ratio"],
        "max_token_norm_mismatch": stats["max_token_norm_mismatch"],
        "lor_gain": lor_gain,
        "euc_gain": euc_gain,
        "lor_kl": lor_kl,
        "euc_kl": euc_kl,
    }


def compare_loop_steering_geometries(
    h: ModelHandle,
    direction: torch.Tensor | np.ndarray | Sequence[float],
    prompts: Sequence[str] | None = None,
    *,
    visit: tuple[int, int] = (0, 0),
    doses: Sequence[float] = (0.5, 1.0, 2.0),
    loop_steps: int | None = None,
    n_controls: int = 19,
    alpha: float = 0.05,
    seed: int = 0,
    target_token_id: int | None = None,
    foil_token_id: int | None = None,
) -> LoopGeometryComparisonResult:
    """Compare exact per-token norm-matched Euclidean vs Lorentz-boost steering vs Haar-orthogonal controls.

    Target and foil tokens are NEVER derived from ``direction @ W_U`` (which would create circular double-dipping
    against orthogonal controls). Pass explicit ``target_token_id`` and ``foil_token_id`` from a prompt contrast,
    or omit both to score the clean forward pass's own mean next-token top-2 logit margin (independent of ``direction``).
    """
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if (target_token_id is None) != (foil_token_id is None):
        raise ValueError("target_token_id and foil_token_id must both be provided or both omitted")
    steps = _resolve_loop_steps(h, loop_steps)
    p0, L0 = int(visit[0]), int(visit[1])
    if not (0 <= p0 < steps and 0 <= L0 < h.n_layers):
        raise IndexError(f"visit {(p0, L0)} out of range for steps={steps}, n_layers={h.n_layers}")
    dose_list = [float(d) for d in doses]
    if not dose_list or any(not math.isfinite(d) or d <= 0.0 or d > MAX_LORENTZ_RAPIDITY for d in dose_list):
        raise ValueError(f"doses must be finite floats in (0, {MAX_LORENTZ_RAPIDITY:g}], got {doses!r}")

    u_unit = _unit_direction(direction, h.d_model)
    prompt_list = heldout_passages(0)[:6] if prompts is None else list(prompts)
    if not prompt_list or any(not isinstance(t, str) or not t.strip() for t in prompt_list):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")

    hooks_before, w_before = count_hooks(h), full_weights_sha256(h)
    batch = h.model_inputs(prompt_list)
    last_idx, b_idx = batch["attention_mask"].long().sum(dim=1) - 1, torch.arange(len(prompt_list))
    _, clean_logits = _run_with_visit_capture(h, batch, steps)
    clean_last = clean_logits[b_idx, last_idx]
    clean_lp = torch.log_softmax(clean_last, dim=-1)
    vocab_n = int(clean_last.shape[-1])

    if target_token_id is not None and foil_token_id is not None:
        if isinstance(target_token_id, bool) or not isinstance(target_token_id, int):
            raise ValueError(f"target_token_id must be an integer, got {target_token_id!r}")
        if isinstance(foil_token_id, bool) or not isinstance(foil_token_id, int):
            raise ValueError(f"foil_token_id must be an integer, got {foil_token_id!r}")
        if not (0 <= target_token_id < vocab_n) or not (0 <= foil_token_id < vocab_n):
            raise IndexError(f"token ids {(target_token_id, foil_token_id)} out of range [0, {vocab_n})")
        if target_token_id == foil_token_id:
            raise ValueError("target_token_id and foil_token_id must be distinct")
        tgt_id, foil_id = int(target_token_id), int(foil_token_id)
        tok_source = "caller"
    else:
        # Derive target/foil strictly from clean next-token top-2 logit margin (completely independent of direction u)
        mean_clean = clean_last.mean(dim=0)
        if vocab_n < 2:
            raise ValueError("model vocabulary must have at least 2 tokens")
        top2 = torch.topk(mean_clean, k=2).indices.tolist()
        tgt_id, foil_id = int(top2[0]), int(top2[1])
        tok_source = "clean_top2_margin"

    clean_gap = clean_last[:, tgt_id] - clean_last[:, foil_id]

    ctrl_dirs = _haar_orthogonal_directions(u_unit, n_controls, seed)
    raw_entries: list[dict[str, Any]] = []
    overall_max_mismatch = 0.0
    for d in dose_list:
        main_pt = _eval_geometry_point(h, batch, steps, (p0, L0), u_unit, d, b_idx, last_idx, clean_lp, clean_gap, tgt_id, foil_id)
        dose_max_mismatch = float(main_pt["max_token_norm_mismatch"])
        c_lor, c_euc = [], []
        for u_c in ctrl_dirs:
            cpt = _eval_geometry_point(h, batch, steps, (p0, L0), u_c, d, b_idx, last_idx, clean_lp, clean_gap, tgt_id, foil_id)
            dose_max_mismatch = max(dose_max_mismatch, float(cpt["max_token_norm_mismatch"]))
            c_lor.append(float(cpt["lor_gain"].mean()))
            c_euc.append(float(cpt["euc_gain"].mean()))
        overall_max_mismatch = max(overall_max_mismatch, dose_max_mismatch)
        lg_m, eg_m = float(main_pt["lor_gain"].mean()), float(main_pt["euc_gain"].mean())
        r_lg, p_lg = empirical_p_upper(lg_m, c_lor)
        r_eg, p_eg = empirical_p_upper(eg_m, c_euc)
        raw_entries.append({
            "dose": d, "pt": main_pt, "lg_m": lg_m, "eg_m": eg_m,
            "r_lg": r_lg, "p_lg": p_lg, "r_eg": r_eg, "p_eg": p_eg,
            "c_lor": c_lor, "c_euc": c_euc, "max_mismatch": dose_max_mismatch,
        })

    all_p = [e["p_lg"] for e in raw_entries] + [e["p_eg"] for e in raw_entries]
    all_q = holm_bonferroni(all_p)
    n_d = len(raw_entries)
    hp = assess_holm_power(2 * n_d, n_controls, alpha=alpha)

    dose_entries: list[GeometryDoseEntry] = []
    for idx, e in enumerate(raw_entries):
        pt = e["pt"]
        l_eff = e["lg_m"] / max(pt["lor_kl"], 1e-9)
        e_eff = e["eg_m"] / max(pt["euc_kl"], 1e-9)
        dom = bool(e["lg_m"] >= e["eg_m"] and pt["lor_kl"] <= pt["euc_kl"] and (e["lg_m"] > e["eg_m"] or pt["lor_kl"] < pt["euc_kl"]))
        dose_entries.append(GeometryDoseEntry(
            dose=e["dose"], matched_delta_norm=pt["delta_norm"],
            lorentz_norm_preservation_err=pt["lor_norm_err"], euclidean_norm_inflation_ratio=pt["euc_norm_ratio"],
            lorentz_target_gain=e["lg_m"], lorentz_target_gain_ci_95=bootstrap_ci(pt["lor_gain"], seed=seed),
            lorentz_collateral_kl=pt["lor_kl"], lorentz_pareto_efficiency=l_eff,
            euclidean_target_gain=e["eg_m"], euclidean_target_gain_ci_95=bootstrap_ci(pt["euc_gain"], seed=seed),
            euclidean_collateral_kl=pt["euc_kl"], euclidean_pareto_efficiency=e_eff,
            lorentz_pareto_dominates=dom,
            rank_lorentz_gain=e["r_lg"], p_lorentz_gain=e["p_lg"], p_lorentz_gain_holm=all_q[idx],
            rank_euclidean_gain=e["r_eg"], p_euclidean_gain=e["p_eg"], p_euclidean_gain_holm=all_q[n_d + idx],
            control_lorentz_gains=e["c_lor"], control_euclidean_gains=e["c_euc"],
            max_token_norm_mismatch=e["max_mismatch"],
        ))

    _, after_logits = _run_with_visit_capture(h, batch, steps)
    max_diff = float((after_logits[b_idx, last_idx] - clean_last).abs().max().item())
    w_ok, h_ok = full_weights_sha256(h) == w_before, count_hooks(h) == hooks_before
    warns: list[str] = [str(hp["warning"])] if hp["warning"] else []
    if overall_max_mismatch > 1e-3:
        warns.append(
            f"Per-token Euclidean/Lorentz norm mismatch reached {overall_max_mismatch:.4g} "
            f"(dtype={h.dtype}; low-precision quantization can limit exact norm matching)."
        )
    return LoopGeometryComparisonResult(
        kind="loop", loop_mode="geometry", model=h.name, family=h.family, n_layers=h.n_layers,
        loop_steps=steps, visit_pass=p0, visit_layer=L0,
        visit_rem_vis=(steps * h.n_layers - 1) - (p0 * h.n_layers + L0),
        target_token_id=tgt_id, foil_token_id=foil_id, doses=dose_list,
        n_prompts=len(prompt_list), n_controls=n_controls, alpha=float(alpha), seed=seed,
        dose_entries=dose_entries,
        lorentz_dominates_count=sum(1 for e in dose_entries if e.lorentz_pareto_dominates),
        mean_lorentz_efficiency=float(np.mean([e.lorentz_pareto_efficiency for e in dose_entries])),
        mean_euclidean_efficiency=float(np.mean([e.euclidean_pareto_efficiency for e in dose_entries])),
        holm_power=hp, min_attainable_p_holm=float(hp["min_attainable_p_holm"]),
        power_sufficient=bool(hp["power_sufficient"]), exploratory=not bool(hp["power_sufficient"]),
        clean_after_max_abs_diff=max_diff, weights_restored=w_ok, hooks_clean=h_ok,
        restored=bool(max_diff == 0.0 and w_ok and h_ok),
        max_token_norm_mismatch=overall_max_mismatch,
        target_token_source=tok_source,
        warnings=warns,
        caveat=(
            "At each dose and for every active (non-padding) token independently, Euclidean additive steering matches "
            "the exact per-token L2 perturbation norm ||h_lor - h||_2 of the norm-preserving SO+(1, d) Lorentz-boost "
            "operator at (visit_pass, visit_layer). Target and foil tokens are chosen independently of the tested "
            "steering direction, and both geometries are calibrated against matched Haar-orthogonal controls."
        ),
    )
