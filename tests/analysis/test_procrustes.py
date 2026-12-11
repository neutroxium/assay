"""Synthetic & model tests for :mod:`assay.analysis.procrustes` (minimum-norm polar nullspace completion)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from assay.analysis.procrustes import (
    evaluate_procrustes,
    fit_orthogonal_procrustes,
    layerwise_procrustes_profile,
)


def _random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def _subspace_rotation(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Orthogonal map acting non-trivially on a k-dim subspace and as identity on its complement."""
    B, _ = np.linalg.qr(rng.standard_normal((d, k)))
    Qk = _random_orthogonal(k, rng)
    return np.eye(d) + B @ (Qk - np.eye(k)) @ B.T


def test_minimum_norm_polar_completion_matches_full_svd_and_is_orthogonal_when_n_lt_d():
    rng = np.random.default_rng(0)
    N, d = 12, 48  # strictly underdetermined N < d
    X = rng.standard_normal((N, d))
    Q_true = _subspace_rotation(d, k=6, rng=rng)
    Y = X @ Q_true

    fit = fit_orthogonal_procrustes(X, Y, centered=False)
    Q = fit.matrix()
    # Exact orthogonality
    np.testing.assert_allclose(Q.T @ Q, np.eye(d), atol=1e-12, rtol=0)
    np.testing.assert_allclose(Q @ Q.T, np.eye(d), atol=1e-12, rtol=0)
    # apply() matches matrix() without materializing d x d
    X_new = rng.standard_normal((10, d))
    np.testing.assert_allclose(fit.apply(X_new), X_new @ Q, atol=1e-12, rtol=0)
    # Achieves exact global minimum of ||X Q - Y||_F
    assert float(np.linalg.norm(fit.apply(X) - Y, ord="fro")) < 1e-11
    # Matches direct full d x d SVD + polar nullspace completion W* = polar(U2^T V2)
    M = X.T @ Y
    U, s, Vt = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(s > 1e-10 * s[0]))
    U1, U2 = U[:, :r], U[:, r:]
    V1, V2 = Vt[:r, :].T, Vt[r:, :].T
    pl, _, prt = np.linalg.svd(U2.T @ V2, full_matrices=True)
    Q_direct = U1 @ V1.T + U2 @ (pl @ prt) @ V2.T
    np.testing.assert_allclose(Q, Q_direct, atol=1e-11, rtol=0)
    assert fit.distance_to_identity() == pytest.approx(float(np.linalg.norm(Q - np.eye(d), ord="fro")), abs=1e-12)
    # Closest to identity among all nullspace completions (strictly closer than a random nullspace rotation)
    W_rand = _random_orthogonal(d - r, rng)
    Q_rand = U1 @ V1.T + U2 @ W_rand @ V2.T
    assert float(np.linalg.norm(Q - np.eye(d), ord="fro")) < float(np.linalg.norm(Q_rand - np.eye(d), ord="fro"))


def test_identity_zero_diff_guard_and_exact_identity_recovery_n_lt_d():
    rng = np.random.default_rng(1)
    X_tr = rng.standard_normal((10, 64))
    X_te = rng.standard_normal((10, 64))

    fit = fit_orthogonal_procrustes(X_tr, X_tr)
    np.testing.assert_allclose(fit.matrix(), np.eye(64), atol=1e-12, rtol=0)
    assert fit.distance_to_identity() < 1e-12

    ev = evaluate_procrustes(X_tr, X_tr, X_te, X_te, n_permutations=9, seed=0)
    assert ev.in_sample_r_rot is None and ev.heldout_r_rot is None
    assert ev.in_sample_centered_r_rot is None and ev.heldout_centered_r_rot is None
    assert ev.heldout_mean_shift_r2 is None
    assert ev.p_heldout_r_rot is None and ev.p_heldout_centered_r_rot is None
    assert json.loads(json.dumps(ev.to_dict(), allow_nan=False)) == ev.to_dict()


def test_pure_rotation_beats_permutation_null_even_with_n_lt_d():
    rng = np.random.default_rng(2)
    d, k_sub = 64, 8
    # Representations live in a 10-dim low-rank manifold inside R^64 (like LLM residuals with N < d)
    basis, _ = np.linalg.qr(rng.standard_normal((d, 10)))
    X_tr = rng.standard_normal((24, 10)) @ basis.T
    X_te = rng.standard_normal((20, 10)) @ basis.T
    Q_true = _subspace_rotation(d, k=k_sub, rng=rng)
    Y_tr = X_tr @ Q_true
    Y_te = X_te @ Q_true

    ev = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=19, seed=7)
    assert ev.in_sample_r_rot == pytest.approx(1.0, abs=1e-10)
    assert ev.heldout_r_rot == pytest.approx(1.0, abs=1e-10)
    assert ev.heldout_centered_r_rot == pytest.approx(1.0, abs=1e-10)
    assert ev.rank_heldout_r_rot == 1 and ev.p_heldout_r_rot == pytest.approx(1 / 20)
    assert ev.rank_heldout_centered_r_rot == 1 and ev.p_heldout_centered_r_rot == pytest.approx(1 / 20)


def test_pure_noise_overfits_in_sample_but_fails_heldout_and_null():
    rng = np.random.default_rng(3)
    N, d = 16, 48
    X_tr = rng.standard_normal((N, d))
    X_te = rng.standard_normal((N, d))
    # Independent noise orthogonal to any rotation
    Y_tr = X_tr + 0.5 * rng.standard_normal((N, d))
    Y_te = X_te + 0.5 * rng.standard_normal((N, d))

    ev = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=19, seed=11)
    assert ev.in_sample_r_rot is not None and ev.in_sample_r_rot > 0.3  # in-sample overfits!
    assert ev.heldout_r_rot is not None and ev.heldout_r_rot < 0.15  # held-out exposes the overfitting
    assert ev.p_heldout_r_rot is not None and ev.p_heldout_r_rot > 0.05


def test_pure_mean_shift_separated_from_rotation():
    rng = np.random.default_rng(4)
    N, d = 20, 40
    X_tr = rng.standard_normal((N, d))
    X_te = rng.standard_normal((N, d))
    shift = rng.standard_normal(d) * 2.0
    Y_tr = X_tr + shift
    Y_te = X_te + shift

    ev = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=9, seed=0)
    assert ev.heldout_mean_shift_r2 == pytest.approx(1.0, abs=1e-12)
    assert ev.heldout_centered_e_raw < 1e-20
    assert ev.heldout_centered_r_rot is None  # zero residual variance left after mean shift!
    assert ev.centered_distance_to_identity < 1e-12

    # Combined mean shift + rotation: centered recovers exact rotation too
    basis, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    X_tr2 = rng.standard_normal((24, 8)) @ basis.T
    X_te2 = rng.standard_normal((24, 8)) @ basis.T
    Q_true = _subspace_rotation(d, k=6, rng=rng)
    Y_tr2 = X_tr2 @ Q_true + shift
    Y_te2 = X_te2 @ Q_true + shift
    ev2 = evaluate_procrustes(X_tr2, Y_tr2, X_te2, Y_te2, n_permutations=9, seed=0)
    assert ev2.heldout_centered_r_rot == pytest.approx(1.0, abs=1e-10)
    assert ev2.p_heldout_centered_r_rot == pytest.approx(0.1)


def test_procrustes_validation():
    x = np.ones((4, 8))
    with pytest.raises(ValueError, match="shapes differ"):
        fit_orthogonal_procrustes(x, np.ones((4, 6)))
    with pytest.raises(FloatingPointError):
        fit_orthogonal_procrustes(np.array([[1.0, float("nan")]]), np.ones((1, 2)))
    with pytest.raises(ValueError, match="n_permutations"):
        evaluate_procrustes(x, x, x, x, n_permutations=-1)


def test_layerwise_procrustes_profile_identical_and_perturbed_models():
    from assay.core.testing import tiny_model, tiny_transplant_pair

    tr = ["The quick brown fox jumps over the lazy dog.", "A quiet stream flows through green hills."]
    te = ["Software engineers write deterministic tests.", "Prime numbers grow sparser along the line."]

    # Identical models -> zero-diff None guard on every layer
    b_same = tiny_model("qwen3", seed=0, n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    t_same = tiny_model("qwen3", seed=0, n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    p_same = layerwise_procrustes_profile(b_same, t_same, train_texts=tr, test_texts=te, n_permutations=4, seed=0)
    assert len(p_same.layers) == 3
    assert all(lp.eval.heldout_r_rot is None and lp.p_heldout_r_rot_holm is None for lp in p_same.layers)
    assert json.loads(json.dumps(p_same.to_dict(), allow_nan=False)) == p_same.to_dict()

    # Perturbed pair -> finite non-None metrics and valid Holm-adjusted p-values on moved layers
    base, target = tiny_transplant_pair("qwen3", seed=0, n_layers=3, d_model=32, d_mlp=64, dtype="float64")
    prof = layerwise_procrustes_profile(base, target, train_texts=tr, test_texts=te, n_permutations=5, seed=2)
    assert len(prof.layers) == 3 and prof.n_train_tokens > 0 and prof.n_test_tokens > 0
    # Layer 0 has no edits in tiny_transplant_pair (middle layer 1 is edited), so L0 is zero-diff, L1 & L2 differ!
    assert prof.layers[0].eval.heldout_r_rot is None
    for lp in prof.layers[1:]:
        assert lp.eval.heldout_r_rot is not None
        assert lp.eval.p_heldout_r_rot is not None and 0.0 < lp.eval.p_heldout_r_rot <= 1.0
        assert lp.p_heldout_r_rot_holm is not None
        assert lp.eval.p_heldout_r_rot <= lp.p_heldout_r_rot_holm <= 1.0
    assert json.loads(json.dumps(prof.to_dict(), allow_nan=False)) == prof.to_dict()

    # Mismatched architectures rejected
    wrong = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    with pytest.raises(ValueError, match="n_layers"):
        layerwise_procrustes_profile(base, wrong, train_texts=tr, test_texts=te)
