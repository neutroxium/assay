"""Tests for debiased linear CKA, spectral anisotropy, Base x Target alignment, and Tuned Lens."""

from __future__ import annotations

import json

import numpy as np
import pytest

from assay.analysis.geometry import (
    AlignmentMatrixResult,
    CKAResult,
    SpectralProfileResult,
    _mean_pairwise_cosine,
    debiased_linear_cka,
    layer_spectral_profile,
    representation_alignment_matrix,
)
from assay.core.hooks import count_hooks
from assay.core.testing import tiny_model, tiny_transplant_pair


def test_debiased_linear_cka_invariances_and_finite_sample_bias_elimination():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((24, 40))
    Q, _ = np.linalg.qr(rng.standard_normal((40, 40)))

    # Exact orthogonal invariance
    r_orth = debiased_linear_cka(X, X @ Q)
    assert isinstance(r_orth, CKAResult)
    assert r_orth.debiased_cka is not None and abs(r_orth.debiased_cka - 1.0) < 1e-12
    assert r_orth.biased_cka is not None and abs(r_orth.biased_cka - 1.0) < 1e-12

    # Exact isotropic scaling invariance
    r_scale = debiased_linear_cka(X, 7.5 * X)
    assert r_scale.debiased_cka is not None and abs(r_scale.debiased_cka - 1.0) < 1e-12
    assert r_scale.biased_cka is not None and abs(r_scale.biased_cka - 1.0) < 1e-12

    # Translation invariance even with large mean shift
    shift = rng.standard_normal((1, 40)) * 500.0
    r_shift = debiased_linear_cka(X, X @ Q + shift)
    assert r_shift.debiased_cka is not None and abs(r_shift.debiased_cka - 1.0) < 1e-10

    # Independent high-dimensional Gaussian (N=32, d=2048): biased CKA severely inflated (> 0.3), debiased ~ 0 (< 0.1)
    rng_hi = np.random.default_rng(123)
    A = rng_hi.standard_normal((32, 2048))
    B = rng_hi.standard_normal((32, 2048))
    r_ind = debiased_linear_cka(A, B)
    assert r_ind.biased_cka is not None and r_ind.biased_cka > 0.3
    assert r_ind.debiased_cka is not None and abs(r_ind.debiased_cka) < 0.1
    json.dumps(r_ind.to_dict(), allow_nan=False)

    # Constant / zero matrix -> denominator <= 1e-18 -> returns None cleanly (never NaN/Inf)
    r_zero = debiased_linear_cka(X, np.zeros_like(X))
    assert r_zero.debiased_cka is None and r_zero.biased_cka is None
    json.dumps(r_zero.to_dict(), allow_nan=False)

    # Rejects N < 4, mismatched row counts, and non-finite inputs
    with pytest.raises(ValueError, match="N >= 4"):
        debiased_linear_cka(X[:3], X[:3])
    with pytest.raises(ValueError, match="equal sample count"):
        debiased_linear_cka(X[:10], X[:12])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        debiased_linear_cka(bad, X)


def test_layer_spectral_profile_metrics_and_anisotropy_exactness():
    rng = np.random.default_rng(5)
    M = rng.standard_normal((18, 12)) + 1.5
    # Verify O(Nd) mean pairwise cosine matches explicit O(N^2) double loop to < 1e-12
    unit = M / np.linalg.norm(M, axis=1, keepdims=True)
    cos_mat = unit @ unit.T
    naive = float((cos_mat.sum() - np.trace(cos_mat)) / (18 * 17))
    assert abs(_mean_pairwise_cosine(M) - naive) < 1e-12

    h = tiny_model("qwen3", seed=3, n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    hooks_before = count_hooks(h)
    res = layer_spectral_profile(h, skip_bos=True)
    assert isinstance(res, SpectralProfileResult)
    assert count_hooks(h) == hooks_before
    assert res.geometry_mode == "spectrum" and res.n_layers == 3 and len(res.layers) == 3
    for row in res.layers:
        assert row.effective_rank > 0.0
        assert row.stable_rank > 0.0
        assert row.participation_ratio > 0.0
        assert 0.0 < row.top1_variance_share <= 1.0
        assert -1.0 <= row.mean_pairwise_cosine <= 1.0
        assert row.median_resid_norm > 0.0
        assert row.n_tokens == res.n_tokens
    d = res.to_dict()
    assert d["kind"] == "geometry"
    json.dumps(d, allow_nan=False)


def test_representation_alignment_matrix_self_pair_and_cross_dimension():
    h = tiny_model("qwen3", seed=4, n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    hooks_before = count_hooks(h)
    texts = [
        "The river rose over its banks during the storm.",
        "A wooden boat drifted past the silent lighthouse.",
        "She solved the differential equation on the board.",
        "Morning light spread across the misty valley.",
    ]

    # Self alignment -> exact diagonal 1.0, zero depth shifts, significant permutation p-values
    r_self = representation_alignment_matrix(h, h, texts=texts, n_perm=19, seed=0, include_procrustes=True)
    assert isinstance(r_self, AlignmentMatrixResult)
    assert count_hooks(h) == hooks_before
    assert r_self.geometry_mode == "align"
    assert len(r_self.debiased_cka_matrix) == 3 and len(r_self.debiased_cka_matrix[0]) == 3
    for L in range(3):
        assert r_self.diag_debiased_cka[L] is not None and abs(r_self.diag_debiased_cka[L] - 1.0) < 1e-12
        assert r_self.peak_target_layer[L] == L
        assert r_self.depth_shifts[L] == 0
        assert r_self.p_diag_cka[L] == pytest.approx(1.0 / 20.0, abs=1e-12)
        assert r_self.p_diag_cka_holm[L] is not None and r_self.p_diag_cka[L] <= r_self.p_diag_cka_holm[L] <= 1.0
    d = r_self.to_dict()
    assert d["kind"] == "geometry"
    json.dumps(d, allow_nan=False)

    # Base -> Target transplant pair with held-out Procrustes
    hb, ht = tiny_transplant_pair("qwen3", n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    r_pair = representation_alignment_matrix(hb, ht, texts=texts, n_perm=9, seed=1, include_procrustes=True)
    assert r_pair.diag_procrustes_r_rot is not None and len(r_pair.diag_procrustes_r_rot) == 3
    json.dumps(r_pair.to_dict(), allow_nan=False)

    # Cross-depth & cross-width CKA works seamlessly (skips Procrustes with warning)
    h_wide = tiny_model("qwen3", seed=9, n_layers=4, d_model=48, d_mlp=96, dtype="float64")
    r_cross = representation_alignment_matrix(h, h_wide, texts=texts, n_perm=5, seed=2, include_procrustes=True)
    assert r_cross.n_layers_base == 3 and r_cross.n_layers_target == 4
    assert len(r_cross.debiased_cka_matrix) == 3 and len(r_cross.debiased_cka_matrix[0]) == 4
    assert r_cross.diag_procrustes_r_rot is None
    assert any("d_model differs" in w for w in r_cross.warnings)
    json.dumps(r_cross.to_dict(), allow_nan=False)
