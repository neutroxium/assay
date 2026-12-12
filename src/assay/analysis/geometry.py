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

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.hooks import suspended
from assay.core.model import ModelHandle
from assay.core.stats import (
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


def debiased_linear_cka(
    X: np.ndarray | torch.Tensor,
    Y: np.ndarray | torch.Tensor,
) -> CKAResult:
    """Compute exact debiased linear CKA (Song et al. 2012 / Kornblith et al. 2019) and biased linear CKA in float64.

    Requires ``N >= 4`` matching rows (``d_x`` and ``d_y`` may differ). Invariant to orthogonal transformations,
    isotropic scaling, and translations; eliminates finite-sample upward bias when ``d >> N``. Returns ``None`` for
    ``debiased_cka`` / ``biased_cka`` when either self-HSIC denominator is ``<= 1e-18``.
    """
    ax = _as_2d_finite_f64(X, "X")
    ay = _as_2d_finite_f64(Y, "Y")
    if ax.shape[0] != ay.shape[0]:
        raise ValueError(f"X ({ax.shape[0]} rows) and Y ({ay.shape[0]} rows) must have equal sample count")
    n = int(ax.shape[0])
    if n < 4:
        raise ValueError(f"debiased_linear_cka requires N >= 4 samples, got {n}")

    # Centering leaves unbiased HSIC algebraically identical while preventing catastrophic cancellation on large means.
    xc = ax - ax.mean(axis=0, keepdims=True)
    yc = ay - ay.mean(axis=0, keepdims=True)
    K = xc @ xc.T
    L = yc @ yc.T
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
def _capture_all_layer_residuals_np(
    h: ModelHandle,
    texts: Sequence[str],
    *,
    skip_bos: bool = True,
) -> tuple[list[np.ndarray], list[int]]:
    """Capture float64 ``[N_tok, d_model]`` residuals for every layer ``0..h.n_layers-1`` and per-text token counts."""
    if h.adapter.loop_steps > 1:
        raise ValueError(f"geometry analysis does not support looped models (loop_steps={h.adapter.loop_steps})")
    per_layer: list[list[np.ndarray]] = [[] for _ in range(h.n_layers)]
    text_counts: list[int] = []

    for txt in texts:
        batch = h.model_inputs([txt])
        mask = batch["attention_mask"].bool().cpu()[0]  # [T]
        real_idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
        if skip_bos and real_idx.numel() > 1:
            real_idx = real_idx[1:]
        sel_idx = real_idx.tolist()
        if not sel_idx:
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

    if not text_counts:
        raise ValueError("no tokens captured from provided texts")
    stacked = [np.concatenate(parts, axis=0) for parts in per_layer]
    return stacked, text_counts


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

    resids, counts = _capture_all_layer_residuals_np(h, txts, skip_bos=bool(skip_bos))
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
) -> AlignmentMatrixResult:
    """Compute the ``[n_layers_base, n_layers_target]`` debiased linear CKA matrix between ``h_base`` and ``h_target``.

    Detects peak-aligned target layers and depth shifts per base layer, calibrates diagonal debiased CKA against
    ``n_perm`` row-permutation nulls with Holm-Bonferroni FWER adjustment, and optionally computes diagonal held-out
    orthogonal Procrustes ``R_rot`` when ``d_model`` matches.
    """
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

    res_b, counts_b = _capture_all_layer_residuals_np(h_base, txts, skip_bos=bool(skip_bos))
    res_t, counts_t = _capture_all_layer_residuals_np(h_target, txts, skip_bos=bool(skip_bos))
    n_tok_b = int(sum(counts_b))
    n_tok_t = int(sum(counts_t))
    if n_tok_b != n_tok_t:
        raise ValueError(
            f"Base ({n_tok_b} tokens) and Target ({n_tok_t} tokens) produced different token counts; "
            "pass models with matching tokenizers or aligned texts"
        )
    if n_tok_b < 4:
        raise ValueError(f"representation_alignment_matrix requires at least 4 tokens, got {n_tok_b}")

    n_lb, n_lt = h_base.n_layers, h_target.n_layers
    np_i = int(n_perm)
    seed_i = int(seed)
    warnings: list[str] = []

    # Precompute centered Gram matrices and self-HSIC terms once per layer
    grams_b: list[np.ndarray] = []
    self_u_b: list[float] = []
    self_b_b: list[float] = []
    for R in res_b:
        rc = R - R.mean(axis=0, keepdims=True)
        K = rc @ rc.T
        grams_b.append(K)
        self_u_b.append(_unbiased_hsic_from_grams(K, K))
        self_b_b.append(float(np.sum(K * K)))

    grams_t: list[np.ndarray] = []
    self_u_t: list[float] = []
    self_b_t: list[float] = []
    for R in res_t:
        rc = R - R.mean(axis=0, keepdims=True)
        L = rc @ rc.T
        grams_t.append(L)
        self_u_t.append(_unbiased_hsic_from_grams(L, L))
        self_b_t.append(float(np.sum(L * L)))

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

    if np_i > 0:
        ss = np.random.SeedSequence(seed_i)
        rng = np.random.default_rng(ss)
        perms = [rng.permutation(n_tok_b) for _ in range(np_i)]
        valid_diag_layers: list[int] = []
        valid_raw_ps: list[float] = []
        for L in range(n_diag):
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
    )
