"""Representation geometry: debiased linear CKA, spectral anisotropy, Base x Target alignment, and Tuned Lens.

Zero-dependency pure-PyTorch + NumPy float64 implementation:
1. :func:`debiased_linear_cka`: exact Song et al. (2012) / Kornblith et al. (2019) unbiased HSIC linear CKA alongside
   biased linear CKA for finite-sample diagnostics.
2. :func:`layer_spectral_profile`: per-layer effective rank, stable rank, participation ratio, top-1 variance share,
   exact O(Nd) mean pairwise cosine (anisotropy), and median residual norm.
3. :func:`representation_alignment_matrix`: full ``[n_layers_base, n_layers_target]`` debiased CKA matrix with depth
   shift tracking, row-permutation diagonal nulls (Holm-Bonferroni adjusted), and optional held-out diagonal Procrustes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core._passages import calibration_passages
from assay.core.engine import UNEMBED_ROW_CHUNK, _check_chunk_rows, kl_rows
from assay.core.hooks import suspended
from assay.core.model import ModelHandle
from assay.core.stats import (
    assess_holm_power,
    bootstrap_ci,
    effective_rank,
    empirical_p_upper,
    holm_bonferroni,
    json_safe,
    stable_rank,
)

from .audit import EXPLORATORY, _check_finite, heldout_passages
from .procrustes import evaluate_procrustes

__all__ = [
    "CKAResult",
    "debiased_linear_cka",
    "LayerSpectralStats",
    "SpectralProfileResult",
    "layer_spectral_profile",
    "AlignmentMatrixResult",
    "representation_alignment_matrix",
    "TunedLensWeights",
    "TunedLensLayerStats",
    "TunedLensResult",
    "fit_tuned_lens",
    "evaluate_tuned_lens",
]


def _as_2d_finite_f64(x: Any, name: str) -> np.ndarray:
    arr = x.detach().double().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D array, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise FloatingPointError(f"{name} contains NaN or Inf values")
    return arr


def _unbiased_hsic_from_grams(K: np.ndarray, L: np.ndarray) -> float:
    """Exact Song et al. (2012) unbiased HSIC estimator from symmetric ``[n, n]`` Gram matrices (``n >= 4``)."""
    n = int(K.shape[0])
    k_t = K.copy()
    l_t = L.copy()
    np.fill_diagonal(k_t, 0.0)
    np.fill_diagonal(l_t, 0.0)
    tr_kl = float(np.sum(k_t * l_t))
    sum_k = float(k_t.sum())
    sum_l = float(l_t.sum())
    one_kl_one = float(np.dot(k_t.sum(axis=1), l_t.sum(axis=1)))
    num = tr_kl + (sum_k * sum_l) / float((n - 1) * (n - 2)) - 2.0 * one_kl_one / float(n - 2)
    return float(num / float(n * (n - 3)))


def _cka_from_centered_grams(
    K: np.ndarray,
    L: np.ndarray,
    *,
    hsic_xx: float | None = None,
    hsic_yy: float | None = None,
    biased_xx: float | None = None,
    biased_yy: float | None = None,
) -> tuple[float | None, float | None, float, float, float]:
    """Compute ``(debiased_cka, biased_cka, hsic_xy, hsic_xx, hsic_yy)`` from column-centered Gram matrices."""
    h_xy = _unbiased_hsic_from_grams(K, L)
    h_xx = _unbiased_hsic_from_grams(K, K) if hsic_xx is None else hsic_xx
    h_yy = _unbiased_hsic_from_grams(L, L) if hsic_yy is None else hsic_yy
    denom_u = math.sqrt(max(h_xx, 0.0) * max(h_yy, 0.0))
    deb: float | None = None if denom_u <= 1e-18 else float(h_xy / denom_u)

    b_xy = float(np.sum(K * L))
    b_xx = float(np.sum(K * K)) if biased_xx is None else biased_xx
    b_yy = float(np.sum(L * L)) if biased_yy is None else biased_yy
    denom_b = math.sqrt(max(b_xx, 0.0) * max(b_yy, 0.0))
    bia: float | None = None if denom_b <= 1e-18 else float(b_xy / denom_b)

    _check_finite(h_xy, h_xx, h_yy)
    if deb is not None:
        _check_finite(deb)
    if bia is not None:
        _check_finite(bia)
    return deb, bia, h_xy, h_xx, h_yy


@dataclass(frozen=True)
class CKAResult:
    """Exact debiased (Song et al. 2012) and biased (Kornblith et al. 2019) linear CKA summary."""

    debiased_cka: float | None
    biased_cka: float | None
    hsic_xy_unbiased: float
    hsic_xx_unbiased: float
    hsic_yy_unbiased: float
    n_samples: int
    d_x: int
    d_y: int

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def _normalize_centered_for_cka(A: np.ndarray, name: str) -> tuple[np.ndarray | None, float]:
    """Center rows of ``A`` and scale to unit Frobenius norm without overflow or underflow.

    Returns ``(A_unit, norm)`` with ``||A_unit||_F == 1`` when ``A`` has non-zero variance, or ``(None, 0.0)`` when
    ``A`` is constant / zero-variance (within floating-point mean-subtraction rounding).
    """
    ac = A - A.mean(axis=0, keepdims=True)
    if not bool(np.isfinite(ac).all()):
        raise FloatingPointError(f"centered {name} contains NaN or Inf values")
    max_abs = float(np.max(np.abs(ac)))
    if not math.isfinite(max_abs):
        raise FloatingPointError(f"centered {name} has non-finite magnitude")
    ref_scale = float(np.max(np.abs(A)))
    if max_abs == 0.0 or (ref_scale > 0.0 and max_abs <= 16.0 * np.finfo(np.float64).eps * ref_scale):
        return None, 0.0
    scaled = ac / max_abs
    norm_scaled = float(np.linalg.norm(scaled, ord="fro"))
    if not math.isfinite(norm_scaled) or norm_scaled == 0.0:
        return None, 0.0
    unit = scaled / norm_scaled
    if not bool(np.isfinite(unit).all()):
        raise FloatingPointError(f"normalized {name} contains NaN or Inf values")
    return unit, max_abs * norm_scaled


def debiased_linear_cka(
    X: np.ndarray | torch.Tensor,
    Y: np.ndarray | torch.Tensor,
) -> CKAResult:
    """Compute exact scale-invariant debiased (Song et al. 2012) and biased (Kornblith et al. 2019) linear CKA in float64.

    Requires ``N >= 4`` matching rows (``d_x`` and ``d_y`` may differ). Invariant to orthogonal transformations,
    isotropic scaling (across extreme magnitudes such as ``1e-6`` to ``1e70``), and translations; eliminates
    finite-sample upward bias when ``d >> N``. Returns ``None`` for ``debiased_cka`` / ``biased_cka`` when either
    input is constant / zero-variance or its self-HSIC denominator is ``<= 1e-18``.
    """
    ax = _as_2d_finite_f64(X, "X")
    ay = _as_2d_finite_f64(Y, "Y")
    if ax.shape[0] != ay.shape[0]:
        raise ValueError(f"X ({ax.shape[0]} rows) and Y ({ay.shape[0]} rows) must have equal sample count")
    n = int(ax.shape[0])
    if n < 4:
        raise ValueError(f"debiased_linear_cka requires N >= 4 samples, got {n}")

    # Center and unit-Frobenius-normalize BEFORE forming Gram matrices so CKA is invariant across arbitrary scales
    # without overflow (e.g. 1e70) or premature denominator underflow (e.g. 1e-6).
    xu, _ = _normalize_centered_for_cka(ax, "X")
    yu, _ = _normalize_centered_for_cka(ay, "Y")
    if xu is None or yu is None:
        return CKAResult(
            debiased_cka=None,
            biased_cka=None,
            hsic_xy_unbiased=0.0,
            hsic_xx_unbiased=0.0,
            hsic_yy_unbiased=0.0,
            n_samples=n,
            d_x=int(ax.shape[1]),
            d_y=int(ay.shape[1]),
        )
    K = xu @ xu.T
    L = yu @ yu.T
    deb, bia, h_xy, h_xx, h_yy = _cka_from_centered_grams(K, L)
    return CKAResult(
        debiased_cka=deb,
        biased_cka=bia,
        hsic_xy_unbiased=h_xy,
        hsic_xx_unbiased=h_xx,
        hsic_yy_unbiased=h_yy,
        n_samples=n,
        d_x=int(ax.shape[1]),
        d_y=int(ay.shape[1]),
    )


# ============================================================================ shared residual capture
def _resolve_bos_token_id(h: ModelHandle) -> int | None:
    bos_id = getattr(h.tokenizer, "bos_token_id", None)
    if bos_id is None or isinstance(bos_id, bool):
        return None
    if isinstance(bos_id, (int, np.integer)):
        return int(bos_id)
    return None


def _capture_all_layer_residuals_np(
    h: ModelHandle,
    texts: Sequence[str],
    *,
    skip_bos: bool = True,
) -> tuple[list[np.ndarray], list[int], list[list[int]], int]:
    """Capture float64 ``[N_tok, d_model]`` residuals for every layer ``0..h.n_layers-1``, per-text token counts,
    per-text captured token IDs, and the exact count of BOS tokens skipped."""
    if h.adapter.loop_steps > 1:
        raise ValueError(f"geometry analysis does not support looped models (loop_steps={h.adapter.loop_steps})")
    per_layer: list[list[np.ndarray]] = [[] for _ in range(h.n_layers)]
    text_counts: list[int] = []
    text_token_ids: list[list[int]] = []
    bos_id = _resolve_bos_token_id(h)
    bos_skipped = 0

    for txt in texts:
        batch = h.model_inputs([txt])
        mask = batch["attention_mask"].bool().cpu()[0]  # [T]
        ids = batch["input_ids"].cpu()[0]
        real_idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
        if skip_bos and real_idx.numel() > 1 and bos_id is not None and int(ids[int(real_idx[0])]) == bos_id:
            real_idx = real_idx[1:]
            bos_skipped += 1
        sel_idx = real_idx.tolist()
        if not sel_idx:
            text_counts.append(0)
            text_token_ids.append([])
            continue

        cap: dict[int, np.ndarray] = {}
        handles = []

        def _mk(layer_i: int, idx_list: list[int], dst: dict[int, np.ndarray]):
            def fn(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                dst[layer_i] = hs[0, idx_list].detach().double().cpu().numpy()

            return fn

        try:
            for L in range(h.n_layers):
                handles.append(h.adapter.layer(L).register_forward_hook(_mk(L, sel_idx, cap)))
            with suspended(h), torch.no_grad():
                h.model(**batch, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()

        for L in range(h.n_layers):
            per_layer[L].append(cap[L])
        text_counts.append(len(sel_idx))
        text_token_ids.append([int(ids[i]) for i in sel_idx])

    if sum(text_counts) == 0:
        raise ValueError("no tokens captured from provided texts")
    stacked = [np.concatenate(parts, axis=0) for parts in per_layer]
    return stacked, text_counts, text_token_ids, bos_skipped


# ============================================================================ Layer Spectral & Anisotropy Profile
@dataclass(frozen=True)
class LayerSpectralStats:
    """Spectral rank and directional anisotropy statistics for one decoder layer."""

    layer: int
    effective_rank: float
    stable_rank: float
    participation_ratio: float
    top1_variance_share: float
    mean_pairwise_cosine: float
    median_resid_norm: float
    n_tokens: int


@dataclass(frozen=True)
class SpectralProfileResult:
    """Layerwise spectral geometry and residual anisotropy profile."""

    model: str
    family: str
    dtype: str
    geometry_mode: str
    n_layers: int
    d_model: int
    n_passages: int
    n_tokens: int
    skip_bos: bool
    layers: list[LayerSpectralStats]
    warnings: list[str]
    caveat: str
    bos_tokens_skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "geometry"
        return d


def _mean_pairwise_cosine(X: np.ndarray) -> float:
    """Exact O(N d) mean off-diagonal cosine similarity across rows of ``X``."""
    norms = np.linalg.norm(X, axis=1)
    live = norms > 1e-12
    m = int(np.sum(live))
    if m < 2:
        return 0.0
    unit = X[live] / norms[live, None]
    sum_vec = unit.sum(axis=0)
    sq_sum = float(np.dot(sum_vec, sum_vec))
    val = (sq_sum - float(m)) / float(m * (m - 1))
    return float(max(-1.0, min(1.0, val)))


def layer_spectral_profile(
    h: ModelHandle,
    texts: Sequence[str] | str | None = None,
    *,
    skip_bos: bool = True,
) -> SpectralProfileResult:
    """Compute layerwise spectral rank, participation ratio, anisotropy, and residual norms across all layers."""
    if texts is None:
        txts = heldout_passages(0, max_chars=100)[:8]
    elif isinstance(texts, str):
        txts = [texts] if texts.strip() else []
    else:
        txts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("layer_spectral_profile requires at least one non-empty text")

    resids, counts, _, bos_skipped = _capture_all_layer_residuals_np(h, txts, skip_bos=bool(skip_bos))
    n_tok = int(sum(counts))
    warnings: list[str] = []
    if n_tok < 4:
        warnings.append(f"Only {n_tok} token(s) captured; spectral rank estimates are noisy on tiny token counts.")

    layer_rows: list[LayerSpectralStats] = []
    for L, R in enumerate(resids):
        if not bool(np.isfinite(R).all()):
            raise FloatingPointError(f"non-finite residuals captured at layer {L}")
        med_norm = float(np.median(np.linalg.norm(R, axis=1)))
        aniso = _mean_pairwise_cosine(R)
        rc = R - R.mean(axis=0, keepdims=True)
        s = np.linalg.svd(rc, full_matrices=False, compute_uv=False)
        lam = s * s
        sum_lam = float(lam.sum())
        if sum_lam <= 1e-18:
            er = sr = pr = top1 = 0.0
        else:
            er = effective_rank(s)
            sr = stable_rank(s)
            sum_lam2 = float(np.sum(lam * lam))
            pr = float((sum_lam * sum_lam) / sum_lam2) if sum_lam2 > 1e-36 else 0.0
            top1 = float(lam[0] / sum_lam)
        _check_finite(er, sr, pr, top1, aniso, med_norm)
        layer_rows.append(
            LayerSpectralStats(
                layer=L,
                effective_rank=er,
                stable_rank=sr,
                participation_ratio=pr,
                top1_variance_share=top1,
                mean_pairwise_cosine=aniso,
                median_resid_norm=med_norm,
                n_tokens=n_tok,
            )
        )

    caveat = (
        f"Layerwise spectral & anisotropy profile across {h.n_layers} layer(s) on {h.name} ({h.dtype}), "
        f"{len(txts)} passage(s) ({n_tok} tokens, skip_bos={bool(skip_bos)}). "
        f"Effective rank, stable rank, participation ratio, and top-1 variance share describe centered residual "
        f"geometry; mean_pairwise_cosine measures raw-vector anisotropy. {EXPLORATORY}"
    )
    return SpectralProfileResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        geometry_mode="spectrum",
        n_layers=h.n_layers,
        d_model=h.d_model,
        n_passages=len(txts),
        n_tokens=n_tok,
        skip_bos=bool(skip_bos),
        layers=layer_rows,
        warnings=warnings,
        caveat=caveat,
        bos_tokens_skipped=bos_skipped,
    )


# ============================================================================ Base x Target Representation Alignment
@dataclass(frozen=True)
class AlignmentMatrixResult:
    """Full Base x Target debiased CKA matrix with depth-shift detection, diagonal permutation nulls, and Procrustes."""

    model_base: str
    model_target: str
    family_base: str
    family_target: str
    dtype: str
    geometry_mode: str
    n_layers_base: int
    n_layers_target: int
    d_model_base: int
    d_model_target: int
    n_passages: int
    n_tokens: int
    skip_bos: bool
    debiased_cka_matrix: list[list[float | None]]
    biased_cka_matrix: list[list[float | None]]
    peak_target_layer: list[int | None]
    peak_debiased_cka: list[float | None]
    depth_shifts: list[int | None]
    diag_debiased_cka: list[float | None]
    diag_biased_cka: list[float | None]
    p_diag_cka: list[float | None]
    p_diag_cka_holm: list[float | None]
    diag_procrustes_r_rot: list[float | None] | None
    n_perm: int
    seed: int
    warnings: list[str]
    caveat: str
    bos_tokens_skipped: int = 0
    min_attainable_p_holm: float | None = None
    power_sufficient: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "geometry"
        return d


def representation_alignment_matrix(
    h_base: ModelHandle,
    h_target: ModelHandle,
    texts: Sequence[str] | str | None = None,
    *,
    n_perm: int = 19,
    seed: int = 0,
    skip_bos: bool = True,
    include_procrustes: bool = True,
    check_budget: Callable[[str], None] | None = None,
) -> AlignmentMatrixResult:
    """Compute the ``[n_layers_base, n_layers_target]`` debiased linear CKA matrix between ``h_base`` and ``h_target``.

    Detects peak-aligned target layers and depth shifts per base layer, calibrates diagonal debiased CKA against
    ``n_perm`` row-permutation nulls with Holm-Bonferroni FWER adjustment, and optionally computes diagonal held-out
    orthogonal Procrustes ``R_rot`` when ``d_model`` matches.
    """
    if check_budget is not None and not callable(check_budget):
        raise TypeError(f"check_budget must be callable or None, got {type(check_budget).__name__}")
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or int(n_perm) < 0:
        raise ValueError(f"n_perm must be an integer >= 0, got {n_perm!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if texts is None:
        txts = heldout_passages(0, max_chars=100)[:8]
    elif isinstance(texts, str):
        txts = [texts] if texts.strip() else []
    else:
        txts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("representation_alignment_matrix requires at least one non-empty text")

    res_b, counts_b, tok_ids_b, bos_skipped_b = _capture_all_layer_residuals_np(h_base, txts, skip_bos=bool(skip_bos))
    res_t, counts_t, tok_ids_t, bos_skipped_t = _capture_all_layer_residuals_np(h_target, txts, skip_bos=bool(skip_bos))
    if len(counts_b) != len(counts_t):
        raise ValueError(
            f"Base ({len(counts_b)} passages) and Target ({len(counts_t)} passages) captured different passage counts"
        )
    for p_idx, (cb, ct, ids_b, ids_t) in enumerate(zip(counts_b, counts_t, tok_ids_b, tok_ids_t)):
        if cb != ct:
            raise ValueError(
                f"Base and Target token counts differ at passage {p_idx}: Base produced {cb} token(s) vs "
                f"Target {ct} token(s) (per-passage counts {counts_b} vs {counts_t}); "
                "pass models with matching tokenizers or aligned texts"
            )
        if ids_b != ids_t:
            pos = next(i for i, (a, b) in enumerate(zip(ids_b, ids_t)) if a != b)
            raise ValueError(
                f"Base and Target token IDs diverge at passage {p_idx} (position {pos}: {ids_b[pos]} vs {ids_t[pos]}); "
                "pass models with matching tokenizers"
            )
    n_tok_b = int(sum(counts_b))
    if n_tok_b < 4:
        raise ValueError(f"representation_alignment_matrix requires at least 4 tokens, got {n_tok_b}")

    n_lb, n_lt = h_base.n_layers, h_target.n_layers
    np_i = int(n_perm)
    seed_i = int(seed)
    warnings: list[str] = []
    if bos_skipped_b != bos_skipped_t:
        warnings.append(
            f"Base skipped {bos_skipped_b} BOS token(s) while Target skipped {bos_skipped_t} BOS token(s); "
            "remaining per-passage token IDs aligned."
        )

    # Precompute scale-normalized centered Gram matrices and self-HSIC terms once per layer
    grams_b: list[np.ndarray] = []
    self_u_b: list[float] = []
    self_b_b: list[float] = []
    for L, R in enumerate(res_b):
        ru, _ = _normalize_centered_for_cka(R, f"base_layer_{L}")
        if ru is None:
            K = np.zeros((n_tok_b, n_tok_b), dtype=np.float64)
            grams_b.append(K)
            self_u_b.append(0.0)
            self_b_b.append(0.0)
        else:
            K = ru @ ru.T
            grams_b.append(K)
            self_u_b.append(_unbiased_hsic_from_grams(K, K))
            self_b_b.append(float(np.sum(K * K)))

    grams_t: list[np.ndarray] = []
    self_u_t: list[float] = []
    self_b_t: list[float] = []
    for L, R in enumerate(res_t):
        ru, _ = _normalize_centered_for_cka(R, f"target_layer_{L}")
        if ru is None:
            L_mat = np.zeros((n_tok_b, n_tok_b), dtype=np.float64)
            grams_t.append(L_mat)
            self_u_t.append(0.0)
            self_b_t.append(0.0)
        else:
            L_mat = ru @ ru.T
            grams_t.append(L_mat)
            self_u_t.append(_unbiased_hsic_from_grams(L_mat, L_mat))
            self_b_t.append(float(np.sum(L_mat * L_mat)))

    deb_mat: list[list[float | None]] = []
    bia_mat: list[list[float | None]] = []
    peak_tgt: list[int | None] = []
    peak_val: list[float | None] = []
    shifts: list[int | None] = []

    for i in range(n_lb):
        row_d: list[float | None] = []
        row_b: list[float | None] = []
        for j in range(n_lt):
            deb, bia, _, _, _ = _cka_from_centered_grams(
                grams_b[i],
                grams_t[j],
                hsic_xx=self_u_b[i],
                hsic_yy=self_u_t[j],
                biased_xx=self_b_b[i],
                biased_yy=self_b_t[j],
            )
            row_d.append(deb)
            row_b.append(bia)
        deb_mat.append(row_d)
        bia_mat.append(row_b)

        valid_j = [j for j, v in enumerate(row_d) if v is not None]
        if valid_j:
            best_j = max(valid_j, key=lambda j: (float(row_d[j]), -abs(j - i)))  # type: ignore[arg-type]
            peak_tgt.append(best_j)
            peak_val.append(row_d[best_j])
            shifts.append(best_j - i)
        else:
            peak_tgt.append(None)
            peak_val.append(None)
            shifts.append(None)

    # Diagonal debiased CKA + row-permutation null + Holm-Bonferroni
    n_diag = min(n_lb, n_lt)
    diag_deb = [deb_mat[L][L] for L in range(n_diag)]
    diag_bia = [bia_mat[L][L] for L in range(n_diag)]
    p_diag: list[float | None] = [None] * n_diag
    p_diag_holm: list[float | None] = [None] * n_diag
    valid_diag_layers: list[int] = []

    if np_i > 0:
        ss = np.random.SeedSequence(seed_i)
        rng = np.random.default_rng(ss)
        perms = [rng.permutation(n_tok_b) for _ in range(np_i)]
        valid_raw_ps: list[float] = []
        for L in range(n_diag):
            if check_budget is not None:
                check_budget(f"alignment.diag_cka.L{L}")
            obs = diag_deb[L]
            if obs is None:
                continue
            nulls: list[float] = []
            KL = grams_b[L]
            LL = grams_t[L]
            for perm in perms:
                L_perm = LL[np.ix_(perm, perm)]
                d_null, _, _, _, _ = _cka_from_centered_grams(
                    KL, L_perm, hsic_xx=self_u_b[L], hsic_yy=self_u_t[L], biased_xx=self_b_b[L], biased_yy=self_b_t[L]
                )
                nulls.append(0.0 if d_null is None else float(d_null))
            _, p_val = empirical_p_upper(obs, nulls)
            p_diag[L] = float(p_val)
            valid_diag_layers.append(L)
            valid_raw_ps.append(float(p_val))
        if valid_raw_ps:
            h_ps = holm_bonferroni(valid_raw_ps)
            for L, hp in zip(valid_diag_layers, h_ps):
                p_diag_holm[L] = float(hp)

    # Optional held-out diagonal Procrustes R_rot (split by passage when >= 2 passages, else 50/50 tokens)
    diag_proc: list[float | None] | None = None
    if include_procrustes:
        if h_base.d_model != h_target.d_model:
            warnings.append(
                f"Skipped diagonal Procrustes because d_model differs ({h_base.d_model} vs {h_target.d_model})."
            )
        else:
            if len(counts_b) >= 2:
                n_tr_pass = max(1, len(counts_b) // 2)
                split_tok = int(sum(counts_b[:n_tr_pass]))
            else:
                split_tok = n_tok_b // 2
            if split_tok >= 2 and (n_tok_b - split_tok) >= 2:
                diag_proc = []
                for L in range(n_diag):
                    if check_budget is not None:
                        check_budget(f"alignment.diag_procrustes.L{L}")
                    pe = evaluate_procrustes(
                        res_b[L][:split_tok],
                        res_t[L][:split_tok],
                        res_b[L][split_tok:],
                        res_t[L][split_tok:],
                        n_permutations=0,
                        seed=seed_i,
                    )
                    diag_proc.append(pe.heldout_r_rot)
            else:
                warnings.append("Skipped diagonal Procrustes because too few tokens exist for a train/test split.")

    m_align = len(valid_diag_layers) if (np_i > 0 and valid_diag_layers) else n_diag
    align_power = assess_holm_power(m_align, np_i, alpha=0.05) if m_align >= 1 else None
    if align_power is not None and align_power["warning"] is not None:
        warnings.append(align_power["warning"])

    valid_d = [v for v in diag_deb if v is not None]
    mean_diag = float(np.mean(valid_d)) if valid_d else 0.0
    caveat = (
        f"Base x Target representation alignment ({h_base.name} [{n_lb}L] x {h_target.name} [{n_lt}L]) over "
        f"{len(txts)} passage(s) ({n_tok_b} tokens, skip_bos={bool(skip_bos)}). Mean diagonal debiased CKA="
        f"{mean_diag:+.3f} ({np_i} row permutations, Holm-Bonferroni adjusted). CKA measures rotational/scaling "
        f"similarity of representations, not causal functional equivalence. {EXPLORATORY}"
    )

    return AlignmentMatrixResult(
        model_base=h_base.name,
        model_target=h_target.name,
        family_base=h_base.family,
        family_target=h_target.family,
        dtype=str(h_base.dtype).replace("torch.", ""),
        geometry_mode="align",
        n_layers_base=n_lb,
        n_layers_target=n_lt,
        d_model_base=h_base.d_model,
        d_model_target=h_target.d_model,
        n_passages=len(txts),
        n_tokens=n_tok_b,
        skip_bos=bool(skip_bos),
        debiased_cka_matrix=deb_mat,
        biased_cka_matrix=bia_mat,
        peak_target_layer=peak_tgt,
        peak_debiased_cka=peak_val,
        depth_shifts=shifts,
        diag_debiased_cka=diag_deb,
        diag_biased_cka=diag_bia,
        p_diag_cka=p_diag,
        p_diag_cka_holm=p_diag_holm,
        diag_procrustes_r_rot=diag_proc,
        n_perm=np_i,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
        bos_tokens_skipped=bos_skipped_b,
        min_attainable_p_holm=None if align_power is None else align_power["min_attainable_p_holm"],
        power_sufficient=None if align_power is None else align_power["power_sufficient"],
    )


# ============================================================================ Closed-Form Train/Eval Tuned Lens
def _texts_sha256(texts: Sequence[str]) -> str:
    blob = json.dumps(list(texts), ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _ridge_solve_f64(
    X_c: np.ndarray,
    Y_c: np.ndarray,
    alpha: float,
    *,
    force_mode: str | None = None,
) -> np.ndarray:
    """Exact closed-form float64 ridge regression ``argmin_W ||X_c W - Y_c||_F^2 + alpha ||W||_F^2``.

    Uses dual Woodbury solve ``X_c^T (X_c X_c^T + alpha I_N)^{-1} Y_c`` when ``N < d`` and primal solve
    ``(X_c^T X_c + alpha I_d)^{-1} X_c^T Y_c`` when ``N >= d``.
    """
    n, d = X_c.shape
    mode = force_mode if force_mode is not None else ("dual" if n < d else "primal")
    if mode not in ("primal", "dual"):
        raise ValueError(f"force_mode must be 'primal', 'dual', or None, got {force_mode!r}")

    if mode == "dual":
        gram = X_c @ X_c.T
        gram[np.diag_indices(n)] += alpha
        try:
            dual_coef = np.linalg.solve(gram, Y_c)
        except np.linalg.LinAlgError:
            dual_coef, _, _, _ = np.linalg.lstsq(gram, Y_c, rcond=None)
        W = X_c.T @ dual_coef
    else:
        cov = X_c.T @ X_c
        cov[np.diag_indices(d)] += alpha
        rhs = X_c.T @ Y_c
        try:
            W = np.linalg.solve(cov, rhs)
        except np.linalg.LinAlgError:
            W, _, _, _ = np.linalg.lstsq(cov, rhs, rcond=None)
    if not bool(np.isfinite(W).all()):
        raise FloatingPointError("closed-form ridge solve produced non-finite weights")
    return W


def _capture_next_token_residuals_np(
    h: ModelHandle,
    texts: Sequence[str],
    *,
    skip_bos: bool = True,
    layers: Sequence[int] | None = None,
) -> tuple[dict[int, np.ndarray], np.ndarray, list[int], int]:
    """Capture float64 residuals at next-token prediction positions for ``layers`` (default all layers), exact next
    token IDs, per-text counts, and exact count of BOS tokens skipped."""
    if h.adapter.loop_steps > 1:
        raise ValueError(f"tuned lens does not support looped models (loop_steps={h.adapter.loop_steps})")
    cap_layers = list(range(h.n_layers)) if layers is None else sorted({int(l) for l in layers})
    per_layer: dict[int, list[np.ndarray]] = {L: [] for L in cap_layers}
    nxt_parts: list[np.ndarray] = []
    text_counts: list[int] = []
    bos_id = _resolve_bos_token_id(h)
    bos_skipped = 0

    for txt in texts:
        batch = h.model_inputs([txt])
        mask = batch["attention_mask"].bool().cpu()[0]
        ids = batch["input_ids"].cpu()[0]
        real_idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
        if real_idx.numel() < 2:
            continue
        pred_pos = real_idx[:-1]
        next_pos = real_idx[1:]
        if skip_bos and pred_pos.numel() > 1 and bos_id is not None and int(ids[int(pred_pos[0])]) == bos_id:
            pred_pos = pred_pos[1:]
            next_pos = next_pos[1:]
            bos_skipped += 1
        sel_list = pred_pos.tolist()
        nxt_arr = ids[next_pos].numpy().astype(np.int64)

        cap: dict[int, np.ndarray] = {}
        handles = []

        def _mk(layer_i: int, idx_list: list[int], dst: dict[int, np.ndarray]):
            def fn(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                dst[layer_i] = hs[0, idx_list].detach().double().cpu().numpy()

            return fn

        try:
            for L in cap_layers:
                handles.append(h.adapter.layer(L).register_forward_hook(_mk(L, sel_list, cap)))
            with suspended(h), torch.no_grad():
                h.model(**batch, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()

        for L in cap_layers:
            per_layer[L].append(cap[L])
        nxt_parts.append(nxt_arr)
        text_counts.append(len(sel_list))

    if not text_counts:
        raise ValueError("no next-token positions captured from provided texts (texts too short)")
    stacked = {L: np.concatenate(parts, axis=0) for L, parts in per_layer.items()}
    nxt_all = np.concatenate(nxt_parts, axis=0)
    return stacked, nxt_all, text_counts, bos_skipped


@dataclass
class TunedLensWeights:
    """Closed-form per-layer affine residual translator ``T_L(h) = h + (h - mu_L) @ W_L + b_L``."""

    model: str
    family: str
    n_layers: int
    d_model: int
    ridge_alpha: float
    skip_bos: bool
    n_train_passages: int
    n_train_tokens: int
    train_split_sha256: str
    W: list[np.ndarray]  # [n_layers] of [d_model, d_model] float64
    b: list[np.ndarray]  # [n_layers] of [d_model] float64
    mu: list[np.ndarray]  # [n_layers] of [d_model] float64
    bos_tokens_skipped: int = 0

    def translate(self, layer: int, x: np.ndarray | torch.Tensor) -> np.ndarray:
        """Apply ``T_layer(x) = x + (x - mu_L) @ W_L + b_L`` in float64."""
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        arr = _as_2d_finite_f64(x, "x")
        if arr.shape[1] != self.d_model:
            raise ValueError(f"x width {arr.shape[1]} != d_model={self.d_model}")
        return arr + (arr - self.mu[layer][None, :]) @ self.W[layer] + self.b[layer][None, :]


def fit_tuned_lens(
    h: ModelHandle,
    train_texts: Sequence[str],
    *,
    ridge_alpha: float = 1.0,
    skip_bos: bool = True,
) -> TunedLensWeights:
    """Fit exact closed-form ridge Tuned Lens translators ``T_L(h) = h + (h - mu_L) W_L + b_L`` on ``train_texts``."""
    if isinstance(ridge_alpha, bool) or not (
        isinstance(ridge_alpha, (int, float, np.integer, np.floating)) and math.isfinite(ridge_alpha) and float(ridge_alpha) > 0.0
    ):
        raise ValueError(f"ridge_alpha must be a positive finite float, got {ridge_alpha!r}")
    if isinstance(train_texts, (str, bytes)):
        raise TypeError("train_texts must be a sequence of strings, not a bare string")
    tr_txts = [t for t in train_texts if isinstance(t, str) and t.strip()]
    if not tr_txts:
        raise ValueError("fit_tuned_lens requires at least one non-empty train text")

    alpha_f = float(ridge_alpha)
    res_tr, _, tr_counts, bos_skipped_tr = _capture_next_token_residuals_np(h, tr_txts, skip_bos=bool(skip_bos))
    n_tok = int(sum(tr_counts))
    last_l = h.n_layers - 1
    H_final = res_tr[last_l]
    mean_final = H_final.mean(axis=0)
    Y_final_c = H_final - mean_final[None, :]

    Ws: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    mus: list[np.ndarray] = []

    for L in range(h.n_layers):
        H_L = res_tr[L]
        mu_L = H_L.mean(axis=0)
        if L == last_l:
            W_L = np.zeros((h.d_model, h.d_model), dtype=np.float64)
            b_L = np.zeros(h.d_model, dtype=np.float64)
        else:
            X_c = H_L - mu_L[None, :]
            b_L = mean_final - mu_L
            Delta_c = Y_final_c - X_c
            W_L = _ridge_solve_f64(X_c, Delta_c, alpha_f)
        Ws.append(W_L)
        bs.append(b_L)
        mus.append(mu_L)

    return TunedLensWeights(
        model=h.name,
        family=h.family,
        n_layers=h.n_layers,
        d_model=h.d_model,
        ridge_alpha=alpha_f,
        skip_bos=bool(skip_bos),
        n_train_passages=len(tr_txts),
        n_train_tokens=n_tok,
        train_split_sha256=_texts_sha256(tr_txts),
        W=Ws,
        b=bs,
        mu=mus,
        bos_tokens_skipped=bos_skipped_tr,
    )


@dataclass(frozen=True)
class TunedLensLayerStats:
    """Held-out raw logit lens vs closed-form Tuned Lens evaluation for one decoder layer."""

    layer: int
    raw_kl_to_final: float
    tuned_kl_to_final: float
    kl_reduction: float
    kl_reduction_ci_95: tuple[float, float]
    raw_nll: float
    tuned_nll: float
    raw_top1_agree: float
    tuned_top1_agree: float
    translator_frob_norm: float
    rank_kl_reduction: int | None
    p_kl_reduction: float | None
    p_kl_reduction_holm: float | None


@dataclass(frozen=True)
class TunedLensResult:
    """Train/eval closed-form Tuned Lens evaluation with paired bootstrap CIs and row-shuffled target nulls."""

    model: str
    family: str
    dtype: str
    geometry_mode: str
    n_layers: int
    d_model: int
    ridge_alpha: float
    skip_bos: bool
    chunk_rows: int
    n_train_passages: int
    n_train_tokens: int
    n_eval_passages: int
    n_eval_tokens: int
    train_split_sha256: str
    eval_split_sha256: str
    n_perm: int
    seed: int
    layers: list[TunedLensLayerStats]
    mean_kl_reduction: float
    warnings: list[str]
    caveat: str
    bos_tokens_skipped: int = 0
    exploratory: bool = False
    passes: bool = False
    min_attainable_p_holm: float | None = None
    power_sufficient: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "geometry"
        return d


def _score_lens_chunked(
    h: ModelHandle,
    hs_eval: np.ndarray | torch.Tensor,
    lp_final_chunks: list[torch.Tensor],
    top_final_chunks: list[torch.Tensor],
    nxt_ids: torch.Tensor,
    chunk_rows: int,
    *,
    device_unembed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream unembedding of ``hs_eval[N, d]`` -> ``(per_tok_kl, per_tok_nll, per_tok_agree)`` float64 arrays.

    When ``device_unembed=True`` (CUDA fast-path), ``unembed``, ``log_softmax``, and ``kl_rows`` stay on the model's
    device in chunks without copying ``[chunk_rows, V]`` logits to CPU. On CPU, logits are upcast to exact float64.
    """
    n = int(hs_eval.shape[0])
    p_dev = next(h.model.parameters())
    dev = p_dev.device
    hs_t = (
        hs_eval.to(device=dev, dtype=p_dev.dtype)
        if torch.is_tensor(hs_eval)
        else torch.from_numpy(hs_eval).to(device=dev, dtype=p_dev.dtype)
    )

    if device_unembed:
        kl_dev = torch.empty(n, dtype=torch.float64, device=dev)
        nll_dev = torch.empty(n, dtype=torch.float64, device=dev)
        ag_dev = torch.empty(n, dtype=torch.float64, device=dev)
        with suspended(h), torch.no_grad():
            for c_idx, r0 in enumerate(range(0, n, chunk_rows)):
                r1 = min(r0 + chunk_rows, n)
                logits = h.adapter.unembed(hs_t[r0:r1]).detach()
                lp = torch.log_softmax(logits, dim=-1, dtype=torch.float64)
                lp_fin = lp_final_chunks[c_idx].double()
                top_fin = top_final_chunks[c_idx]
                nxt_c = nxt_ids[r0:r1]
                kl_dev[r0:r1] = kl_rows(lp_fin, lp)
                nll_dev[r0:r1] = -lp.gather(-1, nxt_c[:, None])[:, 0]
                ag_dev[r0:r1] = (lp.argmax(dim=-1) == top_fin).double()
        return kl_dev.cpu().numpy(), nll_dev.cpu().numpy(), ag_dev.cpu().numpy()

    kl_out = np.empty(n, dtype=np.float64)
    nll_out = np.empty(n, dtype=np.float64)
    ag_out = np.empty(n, dtype=np.float64)
    with suspended(h), torch.no_grad():
        for c_idx, r0 in enumerate(range(0, n, chunk_rows)):
            r1 = min(r0 + chunk_rows, n)
            logits = h.adapter.unembed(hs_t[r0:r1]).detach().double().cpu()
            lp = torch.log_softmax(logits, dim=-1)
            lp_fin = lp_final_chunks[c_idx]
            top_fin = top_final_chunks[c_idx]
            nxt_c = nxt_ids[r0:r1]
            kl_out[r0:r1] = kl_rows(lp_fin, lp).numpy()
            nll_out[r0:r1] = (-lp.gather(-1, nxt_c[:, None])[:, 0]).numpy()
            ag_out[r0:r1] = (lp.argmax(dim=-1) == top_fin).double().numpy()
    return kl_out, nll_out, ag_out


def _score_kl_only_chunked(
    h: ModelHandle,
    hs_eval: np.ndarray | torch.Tensor,
    lp_final_chunks: list[torch.Tensor],
    chunk_rows: int,
    *,
    device_unembed: bool = False,
) -> float:
    n = int(hs_eval.shape[0])
    p_dev = next(h.model.parameters())
    dev = p_dev.device
    hs_t = (
        hs_eval.to(device=dev, dtype=p_dev.dtype)
        if torch.is_tensor(hs_eval)
        else torch.from_numpy(hs_eval).to(device=dev, dtype=p_dev.dtype)
    )
    if device_unembed:
        tot_dev = torch.zeros((), dtype=torch.float64, device=dev)
        with suspended(h), torch.no_grad():
            for c_idx, r0 in enumerate(range(0, n, chunk_rows)):
                r1 = min(r0 + chunk_rows, n)
                logits = h.adapter.unembed(hs_t[r0:r1]).detach()
                lp = torch.log_softmax(logits, dim=-1, dtype=torch.float64)
                tot_dev = tot_dev + kl_rows(lp_final_chunks[c_idx].double(), lp).sum()
        return float(tot_dev.item()) / float(n)

    tot = 0.0
    with suspended(h), torch.no_grad():
        for c_idx, r0 in enumerate(range(0, n, chunk_rows)):
            r1 = min(r0 + chunk_rows, n)
            logits = h.adapter.unembed(hs_t[r0:r1]).detach().double().cpu()
            lp = torch.log_softmax(logits, dim=-1)
            tot += float(kl_rows(lp_final_chunks[c_idx], lp).sum())
    return tot / float(n)


def _group_prompt_means(values: np.ndarray, counts: Sequence[int]) -> np.ndarray:
    out: list[float] = []
    off = 0
    for c in counts:
        out.append(float(values[off : off + c].mean()))
        off += c
    return np.asarray(out, dtype=np.float64)


def evaluate_tuned_lens(
    h: ModelHandle,
    *,
    train_texts: Sequence[str] | None = None,
    eval_texts: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    ridge_alpha: float = 1.0,
    n_perm: int = 19,
    seed: int = 0,
    skip_bos: bool = True,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
    allow_overlap: bool = False,
    _force_device_unembed: bool = False,
) -> TunedLensResult:
    """Fit closed-form ridge Tuned Lens strictly on TRAIN and evaluate against raw logit lens on disjoint EVAL.

    Default splits use :func:`calibration_passages` (TRAIN) vs :func:`heldout_passages` (EVAL) with zero overlap.
    Rejects bare ``str``/``bytes`` inputs with ``TypeError`` and overlapping TRAIN/EVAL passages with ``ValueError``
    unless ``allow_overlap=True`` (which marks ``exploratory=True`` and forces ``passes=False``).
    Reports per-layer raw vs tuned KL to final, NLL, top-1 agreement, paired prompt-level 95% bootstrap CIs on
    ``raw_kl - tuned_kl``, and row-shuffled target permutation nulls with Holm-Bonferroni FWER adjustment.
    """
    cr = _check_chunk_rows(chunk_rows)
    if isinstance(ridge_alpha, bool) or not (
        isinstance(ridge_alpha, (int, float, np.integer, np.floating)) and math.isfinite(ridge_alpha) and float(ridge_alpha) > 0.0
    ):
        raise ValueError(f"ridge_alpha must be a positive finite float, got {ridge_alpha!r}")
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or int(n_perm) < 0:
        raise ValueError(f"n_perm must be an integer >= 0, got {n_perm!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(allow_overlap, bool):
        raise TypeError(f"allow_overlap must be a bool, got {type(allow_overlap).__name__}")
    if train_texts is not None and isinstance(train_texts, (str, bytes)):
        raise TypeError("train_texts must be a sequence of strings, not a bare string or bytes")
    if eval_texts is not None and isinstance(eval_texts, (str, bytes)):
        raise TypeError("eval_texts must be a sequence of strings, not a bare string or bytes")

    n_layers = h.n_layers
    last_l = n_layers - 1
    if layers is None:
        eval_layers = list(range(n_layers))
    else:
        if isinstance(layers, (str, bytes)):
            raise TypeError("layers must be a sequence of integer layer indices, not a string or bytes")
        eval_layers = []
        for raw_l in layers:
            if isinstance(raw_l, bool) or not isinstance(raw_l, (int, np.integer)):
                raise ValueError(f"layer index must be an integer, got {raw_l!r}")
            li = int(raw_l)
            if not 0 <= li < n_layers:
                raise ValueError(f"layer index {li} out of range [0, {n_layers})")
            if li not in eval_layers:
                eval_layers.append(li)
        if not eval_layers:
            raise ValueError("layers is empty")
    capture_layers = sorted(set(eval_layers) | {last_l})

    tr_txts = (
        calibration_passages(12)
        if train_texts is None
        else [t for t in train_texts if isinstance(t, str) and t.strip()]
    )
    ev_txts = (
        heldout_passages(0, max_chars=100)[:8]
        if eval_texts is None
        else [t for t in eval_texts if isinstance(t, str) and t.strip()]
    )
    if not tr_txts:
        raise ValueError("evaluate_tuned_lens requires at least one non-empty train text")
    if not ev_txts:
        raise ValueError("evaluate_tuned_lens requires at least one non-empty eval text")

    alpha_f = float(ridge_alpha)
    np_i = int(n_perm)
    seed_i = int(seed)
    warnings: list[str] = []
    overlap = {t.strip() for t in tr_txts} & {t.strip() for t in ev_txts}
    exploratory = False
    if overlap:
        if not allow_overlap:
            raise ValueError(
                f"train_texts and eval_texts share {len(overlap)} overlapping passage(s); "
                "use strictly disjoint splits for unbiased held-out Tuned Lens evaluation "
                "(or pass allow_overlap=True for exploratory scoring only)"
            )
        exploratory = True
        warnings.append(
            f"EXPLORATORY (allow_overlap=True): train_texts and eval_texts share {len(overlap)} overlapping "
            "passage(s); held-out KL reduction is in-sample biased and passes is forced False."
        )

    # Stage 1: Fit translators strictly on TRAIN (separate forwards, zero eval leakage)
    res_tr, _, tr_counts, bos_skipped_tr = _capture_next_token_residuals_np(
        h, tr_txts, skip_bos=bool(skip_bos), layers=capture_layers
    )
    n_tr_tok = int(sum(tr_counts))
    H_fin_tr = res_tr[last_l]
    mean_fin_tr = H_fin_tr.mean(axis=0)
    Y_fin_tr_c = H_fin_tr - mean_fin_tr[None, :]
    train_sha = _texts_sha256(tr_txts)

    # Precompute per-layer ridge operators on TRAIN (reused identically for real fit and permutation nulls!)
    d = h.d_model
    Ws: dict[int, np.ndarray] = {}
    bs: dict[int, np.ndarray] = {}
    mus: dict[int, np.ndarray] = {}
    # Dual/primal precomputed solvers for fast exact permutation refits
    dual_inv_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # L -> (X_c, (X_c X_c^T + alpha I)^{-1})
    primal_op_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # L -> (X_c, (X_c^T X_c + alpha I)^{-1} X_c^T)

    for L in eval_layers:
        H_L = res_tr[L]
        mu_L = H_L.mean(axis=0)
        mus[L] = mu_L
        if L == last_l:
            Ws[L] = np.zeros((d, d), dtype=np.float64)
            bs[L] = np.zeros(d, dtype=np.float64)
            continue
        X_c = H_L - mu_L[None, :]
        b_L = mean_fin_tr - mu_L
        Delta_c = Y_fin_tr_c - X_c
        bs[L] = b_L
        if n_tr_tok < d:
            gram = X_c @ X_c.T
            gram[np.diag_indices(n_tr_tok)] += alpha_f
            try:
                gram_inv = np.linalg.solve(gram, np.eye(n_tr_tok, dtype=np.float64))
            except np.linalg.LinAlgError:
                gram_inv = np.linalg.pinv(gram)
            W_L = X_c.T @ (gram_inv @ Delta_c)
            dual_inv_cache[L] = (X_c, gram_inv)
        else:
            cov = X_c.T @ X_c
            cov[np.diag_indices(d)] += alpha_f
            try:
                op = np.linalg.solve(cov, X_c.T)
            except np.linalg.LinAlgError:
                op = np.linalg.lstsq(cov, X_c.T, rcond=None)[0]
            W_L = op @ Delta_c
            primal_op_cache[L] = (X_c, op)
        Ws[L] = W_L

    # Stage 2: Disjoint EVAL capture & chunked unembedding
    res_ev, nxt_ev_np, ev_counts, bos_skipped_ev = _capture_next_token_residuals_np(
        h, ev_txts, skip_bos=bool(skip_bos), layers=capture_layers
    )
    n_ev_tok = int(sum(ev_counts))
    eval_sha = _texts_sha256(ev_txts)

    # Precompute final-layer log-probs in chunks once (kept on GPU when h.device.type == "cuda")
    p_dev = next(h.model.parameters())
    dev_fast = bool(_force_device_unembed or h.device.type == "cuda" or p_dev.device.type == "cuda")
    nxt_ev = torch.from_numpy(nxt_ev_np).to(device=p_dev.device if dev_fast else torch.device("cpu"), dtype=torch.long)
    fin_ev_t = torch.from_numpy(res_ev[last_l]).to(device=p_dev.device, dtype=p_dev.dtype)
    lp_final_chunks: list[torch.Tensor] = []
    top_final_chunks: list[torch.Tensor] = []
    store_lp_dtype = torch.float64 if p_dev.dtype == torch.float64 else torch.float32
    with suspended(h), torch.no_grad():
        for r0 in range(0, n_ev_tok, cr):
            r1 = min(r0 + cr, n_ev_tok)
            if dev_fast:
                logits_f = h.adapter.unembed(fin_ev_t[r0:r1]).detach()
                lp_f64 = torch.log_softmax(logits_f, dim=-1, dtype=torch.float64)
                top_final_chunks.append(lp_f64.argmax(dim=-1))
                lp_final_chunks.append(lp_f64.to(dtype=store_lp_dtype))
            else:
                logits_f = h.adapter.unembed(fin_ev_t[r0:r1]).detach().double().cpu()
                lp_f = torch.log_softmax(logits_f, dim=-1)
                lp_final_chunks.append(lp_f)
                top_final_chunks.append(lp_f.argmax(dim=-1))

    ss = np.random.SeedSequence(seed_i)
    s_perm, *s_boots = ss.spawn(1 + n_layers)
    rng_perm = np.random.default_rng(s_perm)
    perms = [rng_perm.permutation(n_tr_tok) for _ in range(np_i)]
    Y_fin_tr_c_dev = (
        torch.from_numpy(Y_fin_tr_c).to(device=p_dev.device, dtype=torch.float64) if (dev_fast and np_i > 0) else None
    )
    perms_dev = (
        [torch.from_numpy(p).to(device=p_dev.device, dtype=torch.long) for p in perms]
        if (dev_fast and np_i > 0)
        else []
    )

    raw_layer_data: list[dict[str, Any]] = []
    inter_layers: list[int] = []
    inter_ps: list[float] = []

    for L in eval_layers:
        H_ev = res_ev[L]
        if L == last_l:
            raw_kl = np.zeros(n_ev_tok, dtype=np.float64)
            tuned_kl = np.zeros(n_ev_tok, dtype=np.float64)
            _, raw_nll_arr, _ = _score_lens_chunked(
                h, H_ev, lp_final_chunks, top_final_chunks, nxt_ev, cr, device_unembed=dev_fast
            )
            tuned_nll_arr = raw_nll_arr
            raw_ag_arr = np.ones(n_ev_tok, dtype=np.float64)
            tuned_ag_arr = np.ones(n_ev_tok, dtype=np.float64)
            frob = 0.0
            rank_p: int | None = None
            p_val: float | None = None
        else:
            raw_kl, raw_nll_arr, raw_ag_arr = _score_lens_chunked(
                h, H_ev, lp_final_chunks, top_final_chunks, nxt_ev, cr, device_unembed=dev_fast
            )
            H_ev_c = H_ev - mus[L][None, :]
            H_tuned = H_ev + H_ev_c @ Ws[L] + bs[L][None, :]
            tuned_kl, tuned_nll_arr, tuned_ag_arr = _score_lens_chunked(
                h, H_tuned, lp_final_chunks, top_final_chunks, nxt_ev, cr, device_unembed=dev_fast
            )
            frob = float(np.linalg.norm(Ws[L], ord="fro"))

            obs_red = float(raw_kl.mean() - tuned_kl.mean())
            if np_i > 0:
                null_reds: list[float] = []
                raw_kl_mean = float(raw_kl.mean())
                if L in dual_inv_cache:
                    X_c, gram_inv = dual_inv_cache[L]
                    # Precompute H_ev_c @ X_c^T @ gram_inv -> [N_ev, N_tr] once per layer!
                    eval_dual_proj = (H_ev_c @ X_c.T) @ gram_inv
                    if dev_fast:
                        assert Y_fin_tr_c_dev is not None
                        with torch.no_grad():
                            H_ev_d = torch.from_numpy(H_ev).to(device=p_dev.device, dtype=torch.float64)
                            X_c_d = torch.from_numpy(X_c).to(device=p_dev.device, dtype=torch.float64)
                            proj_d = torch.from_numpy(eval_dual_proj).to(device=p_dev.device, dtype=torch.float64)
                            b_d = torch.from_numpy(bs[L][None, :]).to(device=p_dev.device, dtype=torch.float64)
                            for perm_d in perms_dev:
                                Delta_c_pd = Y_fin_tr_c_dev.index_select(0, perm_d) - X_c_d
                                H_null_d = H_ev_d + proj_d @ Delta_c_pd + b_d
                                null_kl = _score_kl_only_chunked(
                                    h, H_null_d, lp_final_chunks, cr, device_unembed=True
                                )
                                null_reds.append(raw_kl_mean - null_kl)
                    else:
                        for perm in perms:
                            Delta_c_p = Y_fin_tr_c[perm] - X_c
                            H_null = H_ev + eval_dual_proj @ Delta_c_p + bs[L][None, :]
                            null_kl = _score_kl_only_chunked(h, H_null, lp_final_chunks, cr, device_unembed=False)
                            null_reds.append(raw_kl_mean - null_kl)
                else:
                    X_c, op = primal_op_cache[L]
                    if dev_fast:
                        assert Y_fin_tr_c_dev is not None
                        with torch.no_grad():
                            H_ev_d = torch.from_numpy(H_ev).to(device=p_dev.device, dtype=torch.float64)
                            H_ev_c_d = torch.from_numpy(H_ev_c).to(device=p_dev.device, dtype=torch.float64)
                            X_c_d = torch.from_numpy(X_c).to(device=p_dev.device, dtype=torch.float64)
                            op_d = torch.from_numpy(op).to(device=p_dev.device, dtype=torch.float64)
                            b_d = torch.from_numpy(bs[L][None, :]).to(device=p_dev.device, dtype=torch.float64)
                            for perm_d in perms_dev:
                                Delta_c_pd = Y_fin_tr_c_dev.index_select(0, perm_d) - X_c_d
                                W_pd = op_d @ Delta_c_pd
                                H_null_d = H_ev_d + H_ev_c_d @ W_pd + b_d
                                null_kl = _score_kl_only_chunked(
                                    h, H_null_d, lp_final_chunks, cr, device_unembed=True
                                )
                                null_reds.append(raw_kl_mean - null_kl)
                    else:
                        for perm in perms:
                            Delta_c_p = Y_fin_tr_c[perm] - X_c
                            W_p = op @ Delta_c_p
                            H_null = H_ev + H_ev_c @ W_p + bs[L][None, :]
                            null_kl = _score_kl_only_chunked(h, H_null, lp_final_chunks, cr, device_unembed=False)
                            null_reds.append(raw_kl_mean - null_kl)
                r_l, p_l = empirical_p_upper(obs_red, null_reds)
                rank_p, p_val = int(r_l), float(p_l)
                inter_layers.append(L)
                inter_ps.append(float(p_l))
            else:
                rank_p = p_val = None

        prompt_reds = _group_prompt_means(raw_kl - tuned_kl, ev_counts)
        ci_l = bootstrap_ci(prompt_reds, seed=int(s_boots[L].generate_state(1)[0]))
        r_kl_m = float(raw_kl.mean())
        t_kl_m = float(tuned_kl.mean())
        red_m = r_kl_m - t_kl_m
        r_nll_m = float(raw_nll_arr.mean())
        t_nll_m = float(tuned_nll_arr.mean())
        r_ag_m = float(raw_ag_arr.mean())
        t_ag_m = float(tuned_ag_arr.mean())
        _check_finite(r_kl_m, t_kl_m, red_m, r_nll_m, t_nll_m, r_ag_m, t_ag_m, frob)

        raw_layer_data.append({
            "layer": L,
            "raw_kl_to_final": r_kl_m,
            "tuned_kl_to_final": t_kl_m,
            "kl_reduction": red_m,
            "kl_reduction_ci_95": ci_l,
            "raw_nll": r_nll_m,
            "tuned_nll": t_nll_m,
            "raw_top1_agree": r_ag_m,
            "tuned_top1_agree": t_ag_m,
            "translator_frob_norm": frob,
            "rank_kl_reduction": rank_p,
            "p_kl_reduction": p_val,
        })

    holm_map: dict[int, float] = {}
    if inter_ps:
        for L, hp in zip(inter_layers, holm_bonferroni(inter_ps)):
            holm_map[L] = float(hp)

    layer_stats = [
        TunedLensLayerStats(**row, p_kl_reduction_holm=holm_map.get(row["layer"]))
        for row in raw_layer_data
    ]
    inter_stats = [ls for ls in layer_stats if ls.layer != last_l]
    inter_reds = [ls.kl_reduction for ls in inter_stats]
    mean_red = float(np.mean(inter_reds)) if inter_reds else 0.0
    m_tl = len(inter_layers) if (np_i > 0 and inter_layers) else len(inter_stats)
    tl_power = assess_holm_power(m_tl, np_i, alpha=0.05) if m_tl >= 1 else None
    if tl_power is not None and tl_power["warning"] is not None:
        warnings.append(tl_power["warning"])
    passes = (
        False
        if exploratory or np_i == 0
        else any(
            ls.p_kl_reduction_holm is not None and ls.p_kl_reduction_holm <= 0.05 and ls.kl_reduction > 0.0
            for ls in inter_stats
        )
    )

    caveat = (
        f"Closed-form ridge Tuned Lens (alpha={alpha_f:g}) on {h.name} ({h.dtype}): fit strictly on "
        f"{len(tr_txts)} TRAIN passage(s) ({n_tr_tok} tokens) and scored on {len(ev_txts)} disjoint EVAL passage(s) "
        f"({n_ev_tok} tokens). Mean intermediate-layer KL reduction = {mean_red:+.4g} nats ({np_i} row-shuffled target "
        f"permutations, Holm-Bonferroni adjusted). {EXPLORATORY}"
    )

    return TunedLensResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        geometry_mode="tuned_lens",
        n_layers=n_layers,
        d_model=d,
        ridge_alpha=alpha_f,
        skip_bos=bool(skip_bos),
        chunk_rows=cr,
        n_train_passages=len(tr_txts),
        n_train_tokens=n_tr_tok,
        n_eval_passages=len(ev_txts),
        n_eval_tokens=n_ev_tok,
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        n_perm=np_i,
        seed=seed_i,
        layers=layer_stats,
        mean_kl_reduction=mean_red,
        warnings=warnings,
        caveat=caveat,
        bos_tokens_skipped=bos_skipped_tr + bos_skipped_ev,
        exploratory=exploratory,
        passes=passes,
        min_attainable_p_holm=None if tl_power is None else tl_power["min_attainable_p_holm"],
        power_sufficient=None if tl_power is None else tl_power["power_sufficient"],
    )
