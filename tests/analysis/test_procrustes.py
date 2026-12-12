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


def _brute_force_evaluate_procrustes(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    *,
    n_permutations: int,
    seed: int,
):
    """Reference oracle calling full [2N, d] fit_orthogonal_procrustes on every single permutation."""
    from assay.analysis.procrustes import ZERO_DIFF_FLOOR, ProcrustesEval, _r_rot, _sq_err
    from assay.core.stats import empirical_p_upper

    fit_u = fit_orthogonal_procrustes(X_train, Y_train, centered=False)
    fit_c = fit_orthogonal_procrustes(X_train, Y_train, centered=True)
    in_e_raw = _sq_err(Y_train, X_train)
    in_e_proc = _sq_err(Y_train, fit_u.apply(X_train))
    ho_e_raw = _sq_err(Y_test, X_test)
    ho_e_proc = _sq_err(Y_test, fit_u.apply(X_test))
    in_r = _r_rot(in_e_raw, in_e_proc, ZERO_DIFF_FLOOR)
    ho_r = _r_rot(ho_e_raw, ho_e_proc, ZERO_DIFF_FLOOR)

    assert fit_c.mean_x is not None and fit_c.mean_y is not None
    mean_shift = fit_c.mean_y - fit_c.mean_x
    in_c_e_raw = _sq_err(Y_train, X_train + mean_shift)
    in_c_e_proc = _sq_err(Y_train, fit_c.apply(X_train))
    ho_c_e_raw = _sq_err(Y_test, X_test + mean_shift)
    ho_c_e_proc = _sq_err(Y_test, fit_c.apply(X_test))
    in_c_r = _r_rot(in_c_e_raw, in_c_e_proc, ZERO_DIFF_FLOOR)
    ho_c_r = _r_rot(ho_c_e_raw, ho_c_e_proc, ZERO_DIFF_FLOOR)
    ho_ms_r2 = _r_rot(ho_e_raw, ho_c_e_raw, ZERO_DIFF_FLOOR)

    rng = np.random.default_rng(seed)
    delta_tr = Y_train - X_train
    delta_c_tr = delta_tr - mean_shift
    null_u: list[float] = []
    null_c: list[float] = []
    for _ in range(n_permutations):
        perm = rng.permutation(X_train.shape[0])
        if ho_r is not None:
            fu = fit_orthogonal_procrustes(X_train, X_train + delta_tr[perm], centered=False)
            eu = _sq_err(Y_test, fu.apply(X_test))
            ru = _r_rot(ho_e_raw, eu, ZERO_DIFF_FLOOR)
            assert ru is not None
            null_u.append(ru)
        if ho_c_r is not None:
            fc = fit_orthogonal_procrustes(X_train, X_train + mean_shift + delta_c_tr[perm], centered=True)
            ec = _sq_err(Y_test, fc.apply(X_test))
            rc = _r_rot(ho_c_e_raw, ec, ZERO_DIFF_FLOOR)
            assert rc is not None
            null_c.append(rc)
    rank_u, p_u = empirical_p_upper(ho_r, null_u) if ho_r is not None else (None, None)
    rank_c, p_c = empirical_p_upper(ho_c_r, null_c) if ho_c_r is not None else (None, None)
    return ProcrustesEval(
        n_train=int(X_train.shape[0]),
        n_test=int(X_test.shape[0]),
        d=int(X_train.shape[1]),
        subspace_dim=fit_u.subspace_dim,
        active_rank=fit_u.active_rank,
        distance_to_identity=fit_u.distance_to_identity(),
        centered_distance_to_identity=fit_c.distance_to_identity(),
        in_sample_e_raw=in_e_raw,
        in_sample_e_proc=in_e_proc,
        in_sample_r_rot=in_r,
        heldout_e_raw=ho_e_raw,
        heldout_e_proc=ho_e_proc,
        heldout_r_rot=ho_r,
        in_sample_centered_e_raw=in_c_e_raw,
        in_sample_centered_e_proc=in_c_e_proc,
        in_sample_centered_r_rot=in_c_r,
        heldout_centered_e_raw=ho_c_e_raw,
        heldout_centered_e_proc=ho_c_e_proc,
        heldout_centered_r_rot=ho_c_r,
        heldout_mean_shift_r2=ho_ms_r2,
        n_permutations=n_permutations,
        null_heldout_r_rot=null_u,
        rank_heldout_r_rot=rank_u,
        p_heldout_r_rot=p_u,
        null_heldout_centered_r_rot=null_c,
        rank_heldout_centered_r_rot=rank_c,
        p_heldout_centered_r_rot=p_c,
    )


@pytest.mark.parametrize("regime", ["full_row_rank", "rank_deficient", "zero_train_subspace"])
@pytest.mark.parametrize("use_torch", [False, True])
def test_subspace_accelerated_procrustes_matches_bruteforce_under_1e11(regime: str, use_torch: bool):
    rng = np.random.default_rng(2026)
    N, d = 50, 192
    if regime == "full_row_rank":
        X_tr = rng.standard_normal((N, d))
        Q_true = _subspace_rotation(d, k=24, rng=rng)
        Y_tr = 0.8 * (X_tr @ Q_true) + 0.35 * rng.standard_normal((N, d)) + rng.standard_normal(d) * 0.4
        X_te = rng.standard_normal((N, d))
        Y_te = 0.8 * (X_te @ Q_true) + 0.35 * rng.standard_normal((N, d)) + rng.standard_normal(d) * 0.4
    elif regime == "rank_deficient":
        Bx = rng.standard_normal((d, 16))
        By = rng.standard_normal((d, 16))
        shift = rng.standard_normal(d) * 0.75
        X_tr = rng.standard_normal((N, 16)) @ Bx.T
        Y_tr = rng.standard_normal((N, 16)) @ By.T + shift
        X_te = rng.standard_normal((N, 16)) @ Bx.T + 0.1 * rng.standard_normal((N, d))
        Y_te = rng.standard_normal((N, 16)) @ By.T + shift + 0.1 * rng.standard_normal((N, d))
    else:
        X_tr = np.zeros((N, d), dtype=np.float64)
        Y_tr = np.zeros((N, d), dtype=np.float64)
        X_te = rng.standard_normal((12, d))
        Y_te = rng.standard_normal((12, d))

    ref = _brute_force_evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=19, seed=13)
    fast = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=19, seed=13, _use_torch_svd=use_torch)

    assert fast.n_train == ref.n_train and fast.n_test == ref.n_test and fast.d == ref.d
    assert fast.subspace_dim == ref.subspace_dim and fast.active_rank == ref.active_rank
    assert fast.rank_heldout_r_rot == ref.rank_heldout_r_rot
    assert fast.rank_heldout_centered_r_rot == ref.rank_heldout_centered_r_rot

    scalar_fields = (
        "distance_to_identity",
        "centered_distance_to_identity",
        "in_sample_e_raw",
        "in_sample_e_proc",
        "in_sample_r_rot",
        "heldout_e_raw",
        "heldout_e_proc",
        "heldout_r_rot",
        "in_sample_centered_e_raw",
        "in_sample_centered_e_proc",
        "in_sample_centered_r_rot",
        "heldout_centered_e_raw",
        "heldout_centered_e_proc",
        "heldout_centered_r_rot",
        "heldout_mean_shift_r2",
        "p_heldout_r_rot",
        "p_heldout_centered_r_rot",
    )
    for fld in scalar_fields:
        va, vb = getattr(fast, fld), getattr(ref, fld)
        if vb is None:
            assert va is None, fld
        else:
            assert va is not None and abs(float(va) - float(vb)) < 1e-11, (fld, va, vb)

    assert len(fast.null_heldout_r_rot) == len(ref.null_heldout_r_rot) == 19
    assert len(fast.null_heldout_centered_r_rot) == len(ref.null_heldout_centered_r_rot) == 19
    max_diff_u = max(abs(a - b) for a, b in zip(fast.null_heldout_r_rot, ref.null_heldout_r_rot))
    max_diff_c = max(abs(a - b) for a, b in zip(fast.null_heldout_centered_r_rot, ref.null_heldout_centered_r_rot))
    assert max_diff_u < 1e-11, max_diff_u
    assert max_diff_c < 1e-11, max_diff_c


def test_procrustes_bos_free_tokenizer_token_count_matches_geometry():
    from assay.analysis.geometry import layer_spectral_profile, representation_alignment_matrix
    from assay.core.testing import ByteTokenizer, tiny_transplant_pair

    tr = ["Alpha beta", "Gamma delta"]
    te = ["Epsilon zeta", "Eta theta"]
    expected_tr = sum(len(t.encode("utf-8")) for t in tr)
    expected_te = sum(len(t.encode("utf-8")) for t in te)

    # 1. BOS-prepending tokenizer (bos_token_id=1, add_bos=True): both geometry and procrustes drop real BOS
    hb_bos, ht_bos = tiny_transplant_pair("qwen3", seed=3, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    prof_bos = layerwise_procrustes_profile(hb_bos, ht_bos, train_texts=tr, test_texts=te, n_permutations=3, skip_bos=True)
    spec_bos = layer_spectral_profile(hb_bos, texts=tr, skip_bos=True)
    align_bos = representation_alignment_matrix(hb_bos, ht_bos, texts=tr, n_perm=3, skip_bos=True)
    assert prof_bos.n_train_tokens == spec_bos.n_tokens == align_bos.n_tokens == expected_tr
    assert prof_bos.n_test_tokens == expected_te

    # 2. BOS-free tokenizer (bos_token_id=None, add_bos=False, like Qwen3): BOTH preserve token 0 identically!
    hb_nb, ht_nb = tiny_transplant_pair("qwen3", seed=3, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    tok_nb = ByteTokenizer(add_bos=False)
    tok_nb.bos_token_id = None  # type: ignore[assignment]
    hb_nb.tokenizer = tok_nb
    ht_nb.tokenizer = tok_nb

    prof_nb = layerwise_procrustes_profile(hb_nb, ht_nb, train_texts=tr, test_texts=te, n_permutations=3, skip_bos=True)
    prof_nb_keep = layerwise_procrustes_profile(hb_nb, ht_nb, train_texts=tr, test_texts=te, n_permutations=3, skip_bos=False)
    spec_nb = layer_spectral_profile(hb_nb, texts=tr, skip_bos=True)
    align_nb = representation_alignment_matrix(hb_nb, ht_nb, texts=tr, n_perm=3, skip_bos=True)

    assert prof_nb.n_train_tokens == prof_nb_keep.n_train_tokens == expected_tr
    assert prof_nb.n_train_tokens == spec_nb.n_tokens == align_nb.n_tokens == expected_tr
    assert prof_nb.n_test_tokens == prof_nb_keep.n_test_tokens == expected_te


def test_cuda_has_fast_fp64_datacenter_vs_1_over_64_gpus(monkeypatch: pytest.MonkeyPatch):
    import torch

    import assay.analysis.procrustes as proc_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert proc_mod._cuda_has_fast_fp64() is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    slow_gpus = [
        ("NVIDIA L4", (8, 9)),
        ("Tesla T4", (7, 5)),
        ("NVIDIA GeForce RTX 4090", (8, 9)),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0)),
        ("NVIDIA G4", (12, 0)),
        ("NVIDIA L40S", (8, 9)),
        ("NVIDIA A10G", (8, 6)),
    ]
    for name, cap in slow_gpus:
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0, _n=name: _n)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0, _c=cap: _c)
        assert proc_mod._cuda_has_fast_fp64() is False, (name, cap)

    fast_gpus = [
        ("NVIDIA A100-SXM4-40GB", (8, 0)),
        ("NVIDIA H100 80GB HBM3", (9, 0)),
        ("NVIDIA H200", (9, 0)),
        ("NVIDIA B200", (10, 0)),
        ("Tesla V100-SXM2-16GB", (7, 0)),
        ("NVIDIA GH200 480GB", (9, 0)),
    ]
    for name, cap in fast_gpus:
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0, _n=name: _n)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0, _c=cap: _c)
        assert proc_mod._cuda_has_fast_fp64() is True, (name, cap)

    # Verify evaluate_procrustes dispatches NVIDIA L4 to CPU LAPACK (never calling _solve_subspace_q_sub_torch)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "NVIDIA L4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (8, 9))
    monkeypatch.setattr(
        proc_mod,
        "_solve_subspace_q_sub_torch",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("L4 must not invoke CUDA FP64 torch SVD")),
    )
    rng = np.random.default_rng(77)
    X_tr = rng.standard_normal((16, 24))
    Y_tr = X_tr + 0.25 * rng.standard_normal((16, 24))
    X_te = rng.standard_normal((12, 24))
    Y_te = X_te + 0.25 * rng.standard_normal((12, 24))
    ev_l4 = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=5, seed=3)
    assert len(ev_l4.null_heldout_r_rot) == 5


def test_multithreaded_cpu_procrustes_permutations_match_single_threaded():
    rng = np.random.default_rng(909)
    n_train, n_test, d = 80, 40, 192  # joint train span m = 160 >= 128
    Q_true = _subspace_rotation(d, k=32, rng=rng)
    shift = rng.standard_normal(d) * 0.3
    X_tr = rng.standard_normal((n_train, d))
    Y_tr = 0.85 * (X_tr @ Q_true) + 0.25 * rng.standard_normal((n_train, d)) + shift
    X_te = rng.standard_normal((n_test, d))
    Y_te = 0.85 * (X_te @ Q_true) + 0.25 * rng.standard_normal((n_test, d)) + shift

    ev_single = evaluate_procrustes(
        X_tr, Y_tr, X_te, Y_te, n_permutations=24, seed=42, _use_torch_svd=False, _cpu_workers=1
    )
    ev_multi = evaluate_procrustes(
        X_tr, Y_tr, X_te, Y_te, n_permutations=24, seed=42, _use_torch_svd=False, _cpu_workers=4
    )
    ev_auto = evaluate_procrustes(X_tr, Y_tr, X_te, Y_te, n_permutations=24, seed=42, _use_torch_svd=False)

    assert ev_single.subspace_dim >= 128
    for cand in (ev_multi, ev_auto):
        assert cand.rank_heldout_r_rot == ev_single.rank_heldout_r_rot
        assert cand.rank_heldout_centered_r_rot == ev_single.rank_heldout_centered_r_rot
        assert cand.p_heldout_r_rot == ev_single.p_heldout_r_rot
        assert cand.p_heldout_centered_r_rot == ev_single.p_heldout_centered_r_rot
        assert len(cand.null_heldout_r_rot) == len(ev_single.null_heldout_r_rot) == 24
        assert len(cand.null_heldout_centered_r_rot) == len(ev_single.null_heldout_centered_r_rot) == 24
        max_u = max(abs(a - b) for a, b in zip(cand.null_heldout_r_rot, ev_single.null_heldout_r_rot))
        max_c = max(abs(a - b) for a, b in zip(cand.null_heldout_centered_r_rot, ev_single.null_heldout_centered_r_rot))
        assert max_u < 1e-13, max_u
        assert max_c < 1e-13, max_c
