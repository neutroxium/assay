"""Tests for debiased linear CKA, spectral anisotropy, Base x Target alignment, and Tuned Lens."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from assay.analysis.geometry import (
    AlignmentMatrixResult,
    CKAResult,
    SpectralProfileResult,
    TunedLensResult,
    TunedLensWeights,
    _mean_pairwise_cosine,
    _ridge_solve_f64,
    debiased_linear_cka,
    evaluate_tuned_lens,
    fit_tuned_lens,
    layer_spectral_profile,
    representation_alignment_matrix,
)
from assay.analysis.trajectory import trace_tuned_lens_trajectory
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

    # Constant / zero matrix -> returns None cleanly (never NaN/Inf)
    r_zero = debiased_linear_cka(X, np.zeros_like(X))
    assert r_zero.debiased_cka is None and r_zero.biased_cka is None
    json.dumps(r_zero.to_dict(), allow_nan=False)

    r_const = debiased_linear_cka(X, np.full_like(X, 0.1))
    assert r_const.debiased_cka is None and r_const.biased_cka is None
    json.dumps(r_const.to_dict(), allow_nan=False)

    # Extreme scale invariance: 1e-6 (no premature None) and 1e70 (no float64 Gram overflow)
    for sx, sy in ((1e-6, 1e-6), (1e70, 1e70), (1e-6, 1e70), (1e70, 1e-6)):
        r_ext = debiased_linear_cka(sx * X, sy * (X @ Q))
        assert r_ext.debiased_cka is not None and abs(r_ext.debiased_cka - 1.0) < 1e-12, (sx, sy, r_ext)
        assert r_ext.biased_cka is not None and abs(r_ext.biased_cka - 1.0) < 1e-12, (sx, sy, r_ext)
        json.dumps(r_ext.to_dict(), allow_nan=False)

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


def test_tuned_lens_primal_dual_ridge_identity_and_large_alpha_collapse():
    rng = np.random.default_rng(17)
    for n, d in ((12, 48), (48, 12), (24, 24)):
        X = rng.standard_normal((n, d))
        X = X - X.mean(axis=0, keepdims=True)
        Y = rng.standard_normal((n, d))
        Y = Y - Y.mean(axis=0, keepdims=True)
        W_primal = _ridge_solve_f64(X, Y, alpha=1.5, force_mode="primal")
        W_dual = _ridge_solve_f64(X, Y, alpha=1.5, force_mode="dual")
        assert float(np.max(np.abs(W_primal - W_dual))) < 1e-11, (n, d)

    # As alpha -> inf, W_L -> 0 continuously
    W_huge = _ridge_solve_f64(X, Y, alpha=1e12)
    assert float(np.linalg.norm(W_huge, ord="fro")) < 1e-8


def _make_planted_rotation_model():
    """Build a 3-layer qwen3 model where layer 2's SwiGLU MLP rotates coords 0..14 by an orthogonal Q != I.

    Uses the exact identity ``silu(x) - silu(-x) == x`` with a constant anchor coordinate ``x_15 = 20.0`` so RMSNorm
    is nearly linear on coords 0..14 while raw logit lens at layer 1 sees the unrotated basis (huge KL) and closed-form
    Tuned Lens recovers Q on held-out EVAL (near-zero KL).
    """
    h = tiny_model("qwen3", seed=31, n_layers=3, d_model=16, d_mlp=64, dtype="float64")
    rng = np.random.default_rng(99)
    # Orthogonal matrix on coords 0..14 far from identity (negated random orthogonal rotation)
    Q_sub, _ = np.linalg.qr(rng.standard_normal((15, 15)))
    Q = np.eye(16, dtype=np.float64)
    Q[:15, :15] = -Q_sub  # ensures large rotation distance from identity
    Q_minus_I = Q - np.eye(16, dtype=np.float64)

    with torch.no_grad():
        for p in h.model.parameters():
            p.zero_()
        emb = h.adapter.embed().weight
        g = torch.Generator().manual_seed(32)
        # Distinct token vectors in coords 0..14 (norm ~ 1.0) + constant anchor coord 15 = 20.0
        emb[:, :15] = torch.randn(emb.shape[0], 15, generator=g, dtype=torch.float64) * 0.35
        emb[:, 15] = 20.0

        # Layer 2 post_attention_layernorm & final_norm have unit weights
        h.adapter.layer(2).post_attention_layernorm.weight.fill_(1.0)
        h.adapter.final_norm().weight.fill_(1.0)

        # RMS(x) ~= sqrt(400 / 16) = 5.0 -> post-norm x_tilde_j ~= x_j / 5.0, x_tilde_15 ~= 4.0
        # Pair of SwiGLU neurons per coordinate j: (silu(x_tilde_j) - silu(-x_tilde_j)) * x_tilde_15 * (5/4) * (Q-I)[:, j]
        mlp2 = h.adapter.mlp(2)
        for j in range(15):
            col = torch.from_numpy(Q_minus_I[:, j]) * (5.0 / 4.0)
            mlp2.gate_proj.weight[2 * j, j] = 1.0
            mlp2.up_proj.weight[2 * j, 15] = 1.0
            mlp2.down_proj.weight[:, 2 * j] = col

            mlp2.gate_proj.weight[2 * j + 1, j] = -1.0
            mlp2.up_proj.weight[2 * j + 1, 15] = 1.0
            mlp2.down_proj.weight[:, 2 * j + 1] = -col

        lm = h.adapter.lm_head()
        if lm.weight.data_ptr() == emb.data_ptr():
            lm.weight = torch.nn.Parameter(lm.weight.detach().clone())
        lm.weight.zero_()
        # Strong sharp vocabulary readout on rotated coords 0..14
        lm.weight[:, :15] = torch.randn(lm.weight.shape[0], 15, generator=g, dtype=torch.float64) * 5.0
    return h


def test_tuned_lens_recovers_planted_layer_rotation_and_zero_eval_leakage():
    h = _make_planted_rotation_model()
    train_texts = [
        "The quick brown fox jumps over the lazy dog in the quiet valley.",
        "Bright stars shimmered above the dark mountain ridge at midnight.",
        "Engineers calibrated the optical interferometer before sunrise.",
        "Autumn wind carried golden leaves across the cobblestone square.",
        "Musicians tuned strings carefully inside the echoing concert hall.",
        "Sailors charted currents along the rocky northern archipelago.",
    ]
    eval_texts = [
        "Fresh snow blanketed the cedar forest beside the frozen stream.",
        "Scientists measured thermal conductivity across ceramic plates.",
        "Travelers crossed the stone aqueduct under clear summer skies.",
        "Bakers pulled crusty sourdough loaves from the brick oven.",
    ]

    hooks_before = count_hooks(h)
    res = evaluate_tuned_lens(
        h,
        train_texts=train_texts,
        eval_texts=eval_texts,
        ridge_alpha=1e-3,
        n_perm=19,
        seed=0,
        skip_bos=True,
        chunk_rows=16,
    )
    assert isinstance(res, TunedLensResult)
    assert count_hooks(h) == hooks_before
    assert res.geometry_mode == "tuned_lens"
    assert res.train_split_sha256 != res.eval_split_sha256
    assert len(res.layers) == 3

    # Intermediate layer 1 is rotated by Q relative to final layer 2 -> raw KL is huge, tuned KL collapses near 0!
    l1 = res.layers[1]
    assert l1.raw_kl_to_final > 0.5
    assert l1.tuned_kl_to_final < 0.05 * l1.raw_kl_to_final
    assert l1.kl_reduction > 0.5
    assert l1.kl_reduction_ci_95[0] > 0.0
    assert l1.tuned_top1_agree > 0.90 and l1.tuned_top1_agree > l1.raw_top1_agree
    assert l1.rank_kl_reduction == 1
    assert l1.p_kl_reduction == pytest.approx(1.0 / 20.0, abs=1e-12)
    assert l1.p_kl_reduction_holm is not None and l1.p_kl_reduction <= l1.p_kl_reduction_holm <= 1.0

    # Final layer has exact zero KL for both raw and tuned
    l2 = res.layers[2]
    assert l2.raw_kl_to_final == 0.0 and l2.tuned_kl_to_final == 0.0 and l2.p_kl_reduction is None

    # trajectory.py hook produces identical TunedLensResult
    res_hook = trace_tuned_lens_trajectory(
        h,
        eval_texts,
        train_texts=train_texts,
        ridge_alpha=1e-3,
        n_perm=19,
        seed=0,
        skip_bos=True,
        chunk_rows=16,
    )
    assert res_hook.to_dict() == res.to_dict()
    assert res.to_dict()["kind"] == "geometry"
    json.dumps(res.to_dict(), allow_nan=False)

    # Zero eval leakage: mutating eval texts leaves fitted weights bit-identical!
    w1 = fit_tuned_lens(h, train_texts, ridge_alpha=1e-3, skip_bos=True)
    assert isinstance(w1, TunedLensWeights)
    res_mut = evaluate_tuned_lens(
        h,
        train_texts=train_texts,
        eval_texts=["Completely different held-out passage alpha.", "Another disjoint passage beta."],
        ridge_alpha=1e-3,
        n_perm=5,
        seed=0,
        skip_bos=True,
    )
    w2 = fit_tuned_lens(h, train_texts, ridge_alpha=1e-3, skip_bos=True)
    assert res_mut.train_split_sha256 == res.train_split_sha256 == w1.train_split_sha256
    assert res_mut.eval_split_sha256 != res.eval_split_sha256
    for L in range(h.n_layers):
        assert np.array_equal(w1.W[L], w2.W[L])
        assert np.array_equal(w1.b[L], w2.b[L])
        assert np.array_equal(w1.mu[L], w2.mu[L])
        assert res_mut.layers[L].translator_frob_norm == res.layers[L].translator_frob_norm


def test_geometry_cli_all_modes_trajectory_hook_prereg_report_compare_and_exports(capsys, tmp_path):
    import assay
    import assay.analysis
    from assay import cli
    from assay.analysis.compare import compare_runs
    from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
    from assay.core.prereg import PreregSpec, infer_result_kind, verify_result_against_prereg

    # 1. Public lazy exports across assay and assay.analysis
    export_names = (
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
        "trace_tuned_lens_trajectory",
    )
    for name in export_names:
        assert name in assay.__all__ and name in assay.analysis.__all__
        assert getattr(assay, name) is getattr(assay.analysis, name)

    runs = [
        ("spectrum", ["geometry", "--tiny", "--mode", "spectrum"]),
        ("align", ["geometry", "--tiny", "--mode", "align", "--n-perm", "3", "--seed", "0"]),
        ("tuned_lens", ["geometry", "--tiny", "--mode", "tuned-lens", "--ridge-alpha", "1.0", "--n-perm", "3", "--seed", "0"]),
        ("traj_tuned", ["trajectory", "--tiny", "--tuned-lens", "--ridge-alpha", "1.0", "--n-perm", "3", "--seed", "0"]),
    ]
    saved: dict[str, dict] = {}
    for tag, argv in runs:
        out_p = tmp_path / f"geom_{tag}.json"
        rc = cli.main([*argv, "--json", "--out", str(out_p)])
        cap = capsys.readouterr()
        assert rc == 0, (tag, cap.err)
        assert "Traceback" not in cap.err
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        saved[tag] = payload
        exp_kind = "trajectory" if tag == "traj_tuned" else "geometry"
        assert payload["kind"] == exp_kind
        assert infer_result_kind(payload) == exp_kind
        assert detect_report_kind(payload) == exp_kind
        if tag == "traj_tuned":
            assert payload["trajectory_mode"] == "tuned_lens"
            assert "geometry_mode" not in payload

        # Markdown & HTML rendering
        md = render_markdown_report(out_p)
        html_doc = render_html_report(out_p)
        assert md.startswith(f"# Assay Report: {exp_kind}") and "| " in md, tag
        assert html_doc.startswith("<!DOCTYPE html>") and "<script" not in html_doc.lower(), tag

        # Prereg check (deterministic spectrum uses n_controls=0; align & tuned-lens use n_controls=3)
        model_name = payload.get("model") or payload["model_base"]
        req_nc = 0 if tag == "spectrum" else 3
        spec = PreregSpec(verb=exp_kind, model=model_name, n_controls=req_nc, seed=0)
        ver = verify_result_against_prereg(payload, spec)
        assert ver.passed is True, (tag, ver.deviations)

        # Human-readable output
        rc_txt = cli.main(argv)
        assert rc_txt == 0 and capsys.readouterr().out.strip()

    # Demanding controls on deterministic spectrum fails prereg cleanly
    spec_fail = verify_result_against_prereg(
        saved["spectrum"],
        PreregSpec(verb="geometry", model=saved["spectrum"]["model"], n_controls=3, seed=0),
    )
    assert spec_fail.passed is False

    # `assay trajectory --tuned-lens` produces identical Tuned Lens numerical results under kind='trajectory'
    assert saved["traj_tuned"]["layers"] == saved["tuned_lens"]["layers"]
    assert saved["traj_tuned"]["mean_kl_reduction"] == saved["tuned_lens"]["mean_kl_reduction"]
    c_traj_self = compare_runs(saved["traj_tuned"], saved["traj_tuned"])
    assert c_traj_self.exact_match is True and c_traj_self.numeric_match is True

    # compare_runs detects numerical drift & mode mismatch
    spec_mut = json.loads(json.dumps(saved["spectrum"]))
    spec_mut["layers"][0]["effective_rank"] += 1.5
    c_drift = compare_runs(saved["spectrum"], spec_mut)
    assert c_drift.exact_match is False and c_drift.numeric_match is False

    c_mode = compare_runs(saved["spectrum"], saved["tuned_lens"])
    assert c_mode.exact_match is False and any(s.field == "geometry_mode" for s in c_mode.setting_diffs)

    # Clean exit code 2 errors without tracebacks
    for bad_argv in (
        ["geometry", "--tiny", "--mode", "spectrum", "--target", "some/model"],
        ["geometry", "--tiny", "--mode", "tuned-lens", "--ridge-alpha", "-1"],
        ["trajectory", "--tiny", "--tuned-lens", "--token-grid"],
        ["trajectory", "--tiny", "--tuned-lens", "--recipe", "L1 N5 +1"],
    ):
        rc = cli.main(bad_argv)
        err = capsys.readouterr().err
        assert rc == 2 and "Traceback" not in err, (bad_argv, rc, err)


def test_geometry_real_bos_detection_preserves_token0_on_bos_free_tokenizers():
    from assay.core.testing import ByteTokenizer

    texts = ["Alpha beta", "Gamma delta"]
    # Default tiny_model has ByteTokenizer(add_bos=True, bos_token_id=1): skip_bos=True skips BOS
    h_bos = tiny_model("qwen3", seed=5, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    r_bos_skip = layer_spectral_profile(h_bos, texts=texts, skip_bos=True)
    r_bos_keep = layer_spectral_profile(h_bos, texts=texts, skip_bos=False)
    expected_bytes = sum(len(t.encode("utf-8")) for t in texts)
    assert r_bos_skip.bos_tokens_skipped == len(texts)
    assert r_bos_skip.n_tokens == expected_bytes
    assert r_bos_keep.bos_tokens_skipped == 0
    assert r_bos_keep.n_tokens == expected_bytes + len(texts)

    # BOS-free tokenizer (like Qwen3: bos_token_id=None, add_bos=False): skip_bos=True MUST preserve token 0!
    h_nobos = tiny_model("qwen3", seed=5, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    tok_nobos = ByteTokenizer(add_bos=False)
    tok_nobos.bos_token_id = None  # type: ignore[assignment]
    h_nobos.tokenizer = tok_nobos

    r_nb_skip = layer_spectral_profile(h_nobos, texts=texts, skip_bos=True)
    r_nb_keep = layer_spectral_profile(h_nobos, texts=texts, skip_bos=False)
    assert r_nb_skip.bos_tokens_skipped == 0
    assert r_nb_skip.n_tokens == expected_bytes == r_nb_keep.n_tokens

    r_al = representation_alignment_matrix(h_nobos, h_nobos, texts=texts, n_perm=3, seed=0, skip_bos=True)
    assert r_al.bos_tokens_skipped == 0
    assert r_al.n_tokens == expected_bytes

    tr = ["First training passage.", "Second training passage."]
    ev = ["First eval passage.", "Second eval passage."]
    w_nb = fit_tuned_lens(h_nobos, tr, skip_bos=True)
    assert w_nb.bos_tokens_skipped == 0
    assert w_nb.n_train_tokens == sum(len(t.encode("utf-8")) - 1 for t in tr)

    tl_nb = evaluate_tuned_lens(h_nobos, train_texts=tr, eval_texts=ev, n_perm=3, seed=0, skip_bos=True)
    assert tl_nb.bos_tokens_skipped == 0
    assert tl_nb.n_eval_tokens == sum(len(t.encode("utf-8")) - 1 for t in ev)

    tl_bos = evaluate_tuned_lens(h_bos, train_texts=tr, eval_texts=ev, n_perm=3, seed=0, skip_bos=True)
    assert tl_bos.bos_tokens_skipped == len(tr) + len(ev)


def test_representation_alignment_rejects_per_passage_count_and_token_id_mismatches():
    from assay.core.testing import ByteTokenizer

    class _MappedTokenizer(ByteTokenizer):
        def __init__(self, mapping: dict[str, list[int]]) -> None:
            super().__init__(add_bos=False)
            self.bos_token_id = None  # type: ignore[assignment]
            self._mapping = mapping

        def encode(self, text: str, add_special_tokens: bool = True, **kw):
            return list(self._mapping[text])

    # Equal total tokens (8 == 8) but per-passage counts [4, 4] vs [3, 5] -> MUST raise ValueError naming passage 0
    h_a = tiny_model("qwen3", seed=6, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    h_b = tiny_model("qwen3", seed=7, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    h_a.tokenizer = _MappedTokenizer({"p0": [10, 11, 12, 13], "p1": [20, 21, 22, 23]})
    h_b.tokenizer = _MappedTokenizer({"p0": [10, 11, 12], "p1": [20, 21, 22, 23, 24]})
    with pytest.raises(ValueError, match="passage 0"):
        representation_alignment_matrix(h_a, h_b, texts=["p0", "p1"], n_perm=0)

    # Identical per-passage counts [4, 4] vs [4, 4] but diverging token IDs on passage 1 -> MUST name passage 1
    h_b.tokenizer = _MappedTokenizer({"p0": [10, 11, 12, 13], "p1": [20, 21, 99, 23]})
    with pytest.raises(ValueError, match="passage 1"):
        representation_alignment_matrix(h_a, h_b, texts=["p0", "p1"], n_perm=0)


def test_tuned_lens_strict_input_validation_and_overlap_guard():
    h = tiny_model("qwen3", seed=8, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    tr = ["Alpha train passage one.", "Beta train passage two."]
    ev = ["Gamma eval passage one.", "Delta eval passage two."]

    # Bare str / bytes rejected with TypeError
    for bad in ("not a sequence of passages", b"bytes input"):
        with pytest.raises(TypeError):
            evaluate_tuned_lens(h, train_texts=bad, eval_texts=ev, n_perm=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            evaluate_tuned_lens(h, train_texts=tr, eval_texts=bad, n_perm=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fit_tuned_lens(h, bad)  # type: ignore[arg-type]

    # Overlapping train/eval rejected by default (even with surrounding whitespace)
    ev_overlap = ["  Alpha train passage one. ", "Delta eval passage two."]
    with pytest.raises(ValueError, match="overlapping"):
        evaluate_tuned_lens(h, train_texts=tr, eval_texts=ev_overlap, n_perm=3)

    # allow_overlap=True succeeds as exploratory with passes forced False
    res_ov = evaluate_tuned_lens(h, train_texts=tr, eval_texts=ev_overlap, n_perm=3, allow_overlap=True)
    assert res_ov.exploratory is True
    assert res_ov.passes is False
    assert any("EXPLORATORY" in w or "allow_overlap" in w for w in res_ov.warnings)
    json.dumps(res_ov.to_dict(), allow_nan=False)


def test_tuned_lens_subset_layers_and_device_accelerated_unembed_parity():
    h64 = _make_planted_rotation_model()  # 3 layers, d_model=16, float64
    tr = [
        "The quick brown fox jumps over the lazy dog in the quiet valley.",
        "Bright stars shimmered above the dark mountain ridge at midnight.",
        "Engineers calibrated the optical interferometer before sunrise.",
        "Autumn wind carried golden leaves across the cobblestone square.",
    ]
    ev = [
        "Fresh snow blanketed the cedar forest beside the frozen stream.",
        "Scientists measured thermal conductivity across ceramic plates.",
        "Travelers crossed the stone aqueduct under clear summer skies.",
    ]

    full_res = evaluate_tuned_lens(h64, train_texts=tr, eval_texts=ev, ridge_alpha=1e-3, n_perm=19, seed=0)
    sub_res = evaluate_tuned_lens(h64, train_texts=tr, eval_texts=ev, layers=[1], ridge_alpha=1e-3, n_perm=19, seed=0)
    assert [ls.layer for ls in sub_res.layers] == [1]
    assert sub_res.layers[0].kl_reduction == pytest.approx(full_res.layers[1].kl_reduction, abs=1e-12)
    assert sub_res.mean_kl_reduction == pytest.approx(sub_res.layers[0].kl_reduction, abs=1e-12)
    assert sub_res.passes is True
    for bad_layers, err_cls in (([], ValueError), ([3], ValueError), ([-1], ValueError), ([True], ValueError), ("1", TypeError)):
        with pytest.raises(err_cls):
            evaluate_tuned_lens(h64, train_texts=tr, eval_texts=ev, layers=bad_layers, n_perm=2)  # type: ignore[arg-type]

    # Verify GPU/device chunked unembedding fast-path matches exact float64 CPU path within < 1e-5
    # across bfloat16, float32, and float64 (and across both dual N_tr < d and primal N_tr >= d regimes)
    for dt, d_mod in (("bfloat16", 64), ("float32", 64), ("float32", 16), ("float64", 32)):
        hm = tiny_model("qwen3", seed=19, n_layers=3, d_model=d_mod, d_mlp=2 * d_mod, dtype=dt)
        cpu_r = evaluate_tuned_lens(
            hm, train_texts=tr[:2], eval_texts=ev[:2], ridge_alpha=1.0, n_perm=5, seed=3, chunk_rows=7,
            _force_device_unembed=False,
        )
        gpu_r = evaluate_tuned_lens(
            hm, train_texts=tr[:2], eval_texts=ev[:2], ridge_alpha=1.0, n_perm=5, seed=3, chunk_rows=7,
            _force_device_unembed=True,
        )
        assert abs(cpu_r.mean_kl_reduction - gpu_r.mean_kl_reduction) < 1e-5, (dt, d_mod)
        for lc, lg in zip(cpu_r.layers, gpu_r.layers):
            assert lc.layer == lg.layer
            assert abs(lc.raw_kl_to_final - lg.raw_kl_to_final) < 1e-5
            assert abs(lc.tuned_kl_to_final - lg.tuned_kl_to_final) < 1e-5
            assert abs(lc.kl_reduction - lg.kl_reduction) < 1e-5
            assert abs(lc.raw_nll - lg.raw_nll) < 1e-5
            assert abs(lc.tuned_nll - lg.tuned_nll) < 1e-5
            assert abs(lc.raw_top1_agree - lg.raw_top1_agree) < 1e-5
            assert abs(lc.tuned_top1_agree - lg.tuned_top1_agree) < 1e-5
            assert lc.p_kl_reduction == lg.p_kl_reduction
            assert lc.p_kl_reduction_holm == lg.p_kl_reduction_holm
