"""Offline unit tests for looped / recurrent-depth auditing (assay.analysis.looped + assay loop CLI)."""

from __future__ import annotations

import json

import pytest
import torch

import assay
from assay import cli
from assay.analysis import looped as LP
from assay.analysis.compare import compare_runs
from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
from assay.core.hooks import ResidAdd, count_hooks
from assay.core.prereg import PreregSpec, verify_result_against_prereg
from assay.core.testing import tiny_looped_model


def test_record_loop_visits_indexes_all_passes_and_rem_vis():
    h = tiny_looped_model(seed=0, total_ut_steps=3, n_layers=2)
    hooks_before = count_hooks(h)
    trace = LP.record_loop_visits(h, ["The quick brown fox.", "A second short prompt."])
    assert count_hooks(h) == hooks_before
    assert trace.loop_steps == 3
    assert trace.n_layers == 2
    assert trace.total_visits == 6
    assert len(trace.visits) == 6
    assert [(v.visit_idx, v.pass_idx, v.layer_idx, v.rem_vis) for v in trace.visits] == [
        (0, 0, 0, 5),
        (1, 0, 1, 4),
        (2, 1, 0, 3),
        (3, 1, 1, 2),
        (4, 2, 0, 1),
        (5, 2, 1, 0),
    ]
    # Different passes at the same physical layer produce distinct hidden states
    assert not torch.allclose(trace.by_visit[(0, 0)], trace.by_visit[(1, 0)])
    d = trace.to_dict()
    assert d["total_visits"] == 6 and len(d["visits"]) == 6

    # Truncated loop_steps < total_ut_steps works cleanly
    sub = LP.record_loop_visits(h, ["The quick brown fox."], loop_steps=2)
    assert sub.loop_steps == 2 and sub.total_visits == 4
    with pytest.raises(ValueError, match="exceeds model loop_steps"):
        LP.record_loop_visits(h, ["Hello."], loop_steps=4)


def test_lorentz_boost_preserves_norm_to_machine_precision():
    g = torch.Generator().manual_seed(7)
    x64 = torch.randn(4, 5, 32, generator=g, dtype=torch.float64) * 3.0
    u = torch.randn(32, generator=g, dtype=torch.float64)
    u = u / torch.linalg.vector_norm(u)
    assert torch.equal(LP.lorentz_boost_residual(x64, u, 0.0), x64)
    for eta in (-2.0, -0.5, 0.5, 1.5, 3.0):
        y = LP.lorentz_boost_residual(x64, u, eta)
        r0 = torch.linalg.vector_norm(x64, dim=-1)
        r1 = torch.linalg.vector_norm(y, dim=-1)
        assert float((r1 - r0).abs().max().item()) < 1e-12
        # Positive boost aligns more with +u; negative boost aligns more with -u
        cos0 = (x64 * u).sum(-1) / r0
        cos1 = (y * u).sum(-1) / r1
        if eta > 0:
            assert bool((cos1 > cos0).all())
        else:
            assert bool((cos1 < cos0).all())

    x32 = x64.float()
    y32 = LP.lorentz_boost_residual(x32, u, 1.25)
    assert y32.dtype == torch.float32
    r0_32 = torch.linalg.vector_norm(x32.double(), dim=-1)
    r1_32 = torch.linalg.vector_norm(y32.double(), dim=-1)
    assert float(((r1_32 - r0_32).abs() / r0_32).max().item()) < 1e-6


def test_audit_loop_persistence_causality_barrier_nulls_and_power():
    h = tiny_looped_model(seed=1, total_ut_steps=3, n_layers=2)
    direction = h.adapter.w_down(1)[:, 0].detach().float().cpu()
    # Inject strictly at pass=1, layer=1 -> visits (0,0), (0,1), (1,0) MUST be bit-for-bit unchanged
    iv = LP.LoopVisitIntervention(pass_idx=1, layer_idx=1, direction=direction, dose=1.2)
    res = LP.audit_loop_persistence(
        h, iv, prompts=["Alpha beta gamma.", "Delta epsilon zeta.", "One two three."], n_controls=5, seed=0
    )
    assert res.kind == "loop" and res.loop_mode == "persistence"
    assert res.causality_barrier_ok is True
    assert res.max_pre_visit_l2 == 0.0
    assert res.restored is True and res.weights_restored is True and res.hooks_clean is True
    assert res.inject_pass == 1 and res.inject_layer == 1 and res.inject_rem_vis == 2
    assert [m.pass_idx for m in res.pass_metrics] == [1, 2]
    assert res.pass_metrics[0].cosine_retention == pytest.approx(1.0, abs=1e-5)
    assert res.pass_metrics[0].norm_retention == pytest.approx(1.0, abs=1e-5)
    assert len(res.control_final_kls) == 5
    # With 4 Holm tests and n_controls=5, min_attainable_p_holm = 4 / 6 > 0.05 -> underpowered
    assert res.power_sufficient is False and res.exploratory is True
    assert res.warnings

    # ResidAdd and tuple inputs are also accepted
    res_ra = LP.audit_loop_persistence(
        h, ResidAdd(layer=0, vector=direction, scale=0.8), prompts=["Alpha beta."], n_controls=2, seed=0
    )
    assert res_ra.inject_pass == 0 and res_ra.inject_layer == 0 and len(res_ra.pass_metrics) == 3

    # Strict JSON serialization
    blob = json.dumps(res.to_dict(), allow_nan=False)
    assert json.loads(blob)["causality_barrier_ok"] is True


def test_compare_loop_steering_geometries_matched_norm_and_nulls():
    h = tiny_looped_model(seed=2, total_ut_steps=3, n_layers=2)
    direction = h.adapter.w_down(0)[:, 3].detach().float().cpu()
    res = LP.compare_loop_steering_geometries(
        h, direction, prompts=["The sky is blue.", "Two plus two is four.", "Winter brings snow."],
        visit=(0, 0), doses=(0.5, 1.5), n_controls=4, seed=1,
    )
    assert res.kind == "loop" and res.loop_mode == "geometry"
    assert res.restored is True and res.weights_restored is True and res.hooks_clean is True
    assert len(res.dose_entries) == 2
    for de in res.dose_entries:
        assert de.matched_delta_norm > 0.0
        # Lorentz preserves residual norm tightly while Euclidean inflates residual norm at high doses
        assert de.lorentz_norm_preservation_err < 1e-5
        assert len(de.control_lorentz_gains) == 4
        assert len(de.control_euclidean_gains) == 4
        assert 0.0 < de.p_lorentz_gain <= 1.0
        assert 0.0 < de.p_euclidean_gain <= 1.0
    assert res.dose_entries[-1].euclidean_norm_inflation_ratio > 1.0
    # Strict JSON
    parsed = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert parsed["loop_mode"] == "geometry"


def test_loop_cli_prereg_report_and_compare(capsys):
    rc1 = cli.main(["loop", "--mode", "persistence", "--tiny", "--pass-idx", "1", "--layer", "0",
                    "--dose", "1.0", "--n-controls", "3", "--seed", "0", "--json"])
    assert rc1 == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["kind"] == "loop" and d1["loop_mode"] == "persistence" and d1["restored"] is True
    assert d1["causality_barrier_ok"] is True

    rc2 = cli.main(["loop", "--mode", "geometry", "--tiny", "--pass-idx", "0", "--layer", "1",
                    "--doses", "0.5,1.0", "--n-controls", "3", "--seed", "0", "--json"])
    assert rc2 == 0
    d2 = json.loads(capsys.readouterr().out)
    assert d2["kind"] == "loop" and d2["loop_mode"] == "geometry" and d2["restored"] is True

    # Prereg check
    spec = PreregSpec(verb="loop", mode="persistence", model=d1["model"], n_controls=3, seed=0)
    ver = verify_result_against_prereg(d1, spec)
    assert ver.passed is True and ver.deviations == []

    # Report rendering (MD + HTML) for both modes
    for payload in (d1, d2):
        assert detect_report_kind(payload) == "loop"
        md = render_markdown_report(payload)
        assert "# Assay Report: loop" in md
        html_doc = render_html_report(payload)
        assert "<!DOCTYPE html>" in html_doc and "<script" not in html_doc.lower()

    # Compare reproducibility
    cmp = compare_runs(d1, d1)
    assert cmp.exact_match is True and cmp.compared_kind == "loop"

    # Bad arguments return exit code 2
    assert cli.main(["loop", "--mode", "persistence", "--doses", "0.5,1.0", "--tiny"]) == 2
    capsys.readouterr()
    assert cli.main(["loop", "--mode", "geometry", "--doses", "-0.5,1.0", "--tiny"]) == 2
    capsys.readouterr()
    assert cli.main(["loop", "--mode", "persistence", "--pass-idx", "9", "--tiny"]) == 2
    capsys.readouterr()


def test_loop_exports_visible_on_top_level_assay():
    for sym in (
        "record_loop_visits", "audit_loop_persistence", "compare_loop_steering_geometries",
        "lorentz_boost_residual", "LoopVisitIntervention", "LoopPersistenceResult", "LoopGeometryComparisonResult",
    ):
        assert hasattr(assay, sym)


def test_lorentz_boost_validation_and_extreme_alignment_stability():
    """Minor 2: Reject non-unit/zero direction and |eta| > 15; preserve norm tightly on anti-aligned vectors."""
    u = torch.zeros(16, dtype=torch.float64)
    u[0] = 1.0
    x = torch.randn(3, 4, 16, dtype=torch.float64)

    with pytest.raises(ValueError, match="non-zero"):
        LP.lorentz_boost_residual(x, torch.zeros(16, dtype=torch.float64), 1.0)
    with pytest.raises(ValueError, match="unit vector"):
        LP.lorentz_boost_residual(x, 2.5 * u, 1.0)
    # normalize=True explicitly accepts non-unit direction and matches unit direction
    torch.testing.assert_close(
        LP.lorentz_boost_residual(x, 2.5 * u, 1.0, normalize=True),
        LP.lorentz_boost_residual(x, u, 1.0),
        atol=1e-13,
        rtol=1e-13,
    )
    for bad_eta in (15.1, -16.0, 711.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="rapidity"):
            LP.lorentz_boost_residual(x, u, bad_eta)

    # Exact and near anti-alignment / near alignment at eta = +/-15.0 stay tightly norm-preserving
    v = torch.zeros(16, dtype=torch.float64)
    v[1] = 1.0
    probes = torch.stack([
        -3.0 * u,
        -3.0 * u + 1e-8 * v,
        -3.0 * u + 1e-4 * v,
        3.0 * u - 1e-8 * v,
        3.0 * u,
    ])
    for eta in (-15.0, 15.0):
        y = LP.lorentz_boost_residual(probes, u, eta)
        assert bool(torch.isfinite(y).all())
        r0 = torch.linalg.vector_norm(probes, dim=-1)
        r1 = torch.linalg.vector_norm(y, dim=-1)
        assert float((r1 - r0).abs().max().item()) < 1e-12


def test_geometry_per_token_non_padding_norm_matching_with_padding_and_sink():
    """B3: Exact per-token, non-padding norm parity holds under heavy padding and 100x first-token activation sinks."""
    h = tiny_looped_model(seed=4, total_ut_steps=3, n_layers=2)
    direction = h.adapter.w_down(0)[:, 2].detach().float().cpu()
    short_p = "Hi."
    long_p = "A much longer second prompt forcing extensive right-padding tokens on the short row."

    # 1. Adding a longer second prompt preserves exact per-token norm parity (padding never modified or averaged in)
    r_single = LP.compare_loop_steering_geometries(
        h, direction, prompts=[short_p], visit=(0, 0), doses=(1.0, 2.0), n_controls=3, seed=0,
        target_token_id=10, foil_token_id=20,
    )
    r_padded = LP.compare_loop_steering_geometries(
        h, direction, prompts=[short_p, long_p], visit=(0, 0), doses=(1.0, 2.0), n_controls=3, seed=0,
        target_token_id=10, foil_token_id=20,
    )
    assert r_single.max_token_norm_mismatch < 1e-5
    assert r_padded.max_token_norm_mismatch < 1e-5
    assert all(de.max_token_norm_mismatch < 1e-5 for de in r_padded.dose_entries)

    # 2. Simulate a 100x massive activation sink on token 0: per-token scaling keeps exact norm match on scored token
    def _sink_hook(_mod, _args, out):
        y = out.clone()
        y[:, 0, :] = y[:, 0, :] * 100.0
        return y

    hd = h.model.model.embed_tokens.register_forward_hook(_sink_hook)
    try:
        r_sink = LP.compare_loop_steering_geometries(
            h, direction, prompts=[short_p, long_p], visit=(0, 0), doses=(1.5,), n_controls=3, seed=0,
            target_token_id=10, foil_token_id=20,
        )
    finally:
        hd.remove()
    assert r_sink.max_token_norm_mismatch < 1e-4
    assert r_sink.dose_entries[0].lorentz_norm_preservation_err < 1e-5


def test_geometry_non_circularity_and_last_pass_persistence_holm():
    """M2 + Minor 3 + Minor 4: No circular u@W_U target selection, and last-pass persistence excludes degenerate metrics."""
    h = tiny_looped_model(seed=0, total_ut_steps=3, n_layers=2)
    prompts = ["Alpha beta.", "Gamma delta."]

    # 1. Default target/foil tokens are derived from clean top-2 margin (identical for any two orthogonal directions)
    d1 = torch.zeros(h.d_model)
    d1[0] = 1.0
    d2 = torch.zeros(h.d_model)
    d2[1] = 1.0
    r1 = LP.compare_loop_steering_geometries(h, d1, prompts=prompts, visit=(2, 1), doses=(1.0,), n_controls=4, seed=0)
    r2 = LP.compare_loop_steering_geometries(h, d2, prompts=prompts, visit=(2, 1), doses=(1.0,), n_controls=4, seed=0)
    assert r1.target_token_source == "clean_top2_margin" and r2.target_token_source == "clean_top2_margin"
    assert (r1.target_token_id, r1.foil_token_id) == (r2.target_token_id, r2.foil_token_id)

    # 2. Across 25 random directions on a random-weight model at visit (2, 1), minimal-p rate is calibrated (NOT 93%!)
    min_p_hits = 0
    n_trials = 25
    n_ctrl = 9
    for s in range(n_trials):
        g = torch.Generator().manual_seed(500 + s)
        rand_dir = torch.randn(h.d_model, generator=g)
        res = LP.compare_loop_steering_geometries(
            h, rand_dir, prompts=prompts, visit=(2, 1), doses=(1.0,), n_controls=n_ctrl, seed=s
        )
        if res.dose_entries[0].p_lorentz_gain <= 1.0 / (n_ctrl + 1) + 1e-12:
            min_p_hits += 1
    assert min_p_hits <= 9, f"circularity regression: {min_p_hits}/{n_trials} hit minimal p"

    # 3. Minor 3 + Minor 4: Final-pass injection excludes degenerate resid_l2 & cosine_retention from Holm (m=2)
    r_final = LP.audit_loop_persistence(
        h, LP.LoopVisitIntervention(pass_idx=2, layer_idx=1, direction=d1, dose=1.0),
        prompts=prompts, n_controls=5, seed=0,
    )
    assert r_final.has_subsequent_pass is False
    assert r_final.p_final_resid_l2 is None and r_final.p_final_resid_l2_holm is None
    assert r_final.p_final_cosine is None and r_final.p_final_cosine_holm is None
    assert set(r_final.holm_p_values) == {"final_kl", "final_logit_shift"}
    assert r_final.holm_power["m_tests"] == 2
    assert r_final.causality_barrier_ok is True and r_final.causality_barrier_max_diff == 0.0
    assert "hook-isolation" in r_final.caveat
    assert any("final recurrent pass" in w for w in r_final.warnings)

    # 4. N6: bfloat16 norm-matching mismatch (> 1e-3) emits explicit quantization warning
    h_bf16 = tiny_looped_model(seed=0, total_ut_steps=2, n_layers=2, d_model=32, d_mlp=64, dtype="bfloat16")
    r_bf16 = LP.compare_loop_steering_geometries(
        h_bf16, d1, prompts=["Alpha beta."], visit=(0, 0), doses=(2.0,), n_controls=3, seed=0
    )
    if r_bf16.max_token_norm_mismatch > 1e-3:
        assert any("norm mismatch" in w for w in r_bf16.warnings)


def test_loop_persistence_exposes_pass_layer_l2_matrix():
    h = tiny_looped_model(seed=1, total_ut_steps=3, n_layers=2)
    direction = h.adapter.w_down(1)[:, 0].detach().float().cpu()
    prompts = ["Alpha beta gamma.", "Delta epsilon zeta.", "One two three."]
    iv = LP.LoopVisitIntervention(pass_idx=1, layer_idx=1, direction=direction, dose=1.2)
    res = LP.audit_loop_persistence(h, iv, prompts=prompts, n_controls=3, seed=0)

    mat = res.pass_layer_l2_matrix
    assert len(mat) == res.loop_steps == 3
    assert all(len(row) == res.n_layers == 2 for row in mat)

    # Strict pre-visit zeros matching causality_barrier_max_diff == 0.0
    for p in range(res.loop_steps):
        for L in range(res.n_layers):
            if (p, L) < (res.inject_pass, res.inject_layer):
                assert mat[p][L] == 0.0
            else:
                assert mat[p][L] > 0.0

    # Exact match at injection visit and every pass_metrics entry
    assert mat[res.inject_pass][res.inject_layer] == pytest.approx(res.inject_norm, rel=1e-5)
    for pm in res.pass_metrics:
        assert mat[pm.pass_idx][pm.layer_idx] == pytest.approx(pm.resid_l2, abs=1e-12)

    # Verify against independent visit capture
    clean_trace = LP.record_loop_visits(h, prompts)
    assert len(clean_trace.visits) == res.loop_steps * res.n_layers
    parsed = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert parsed["pass_layer_l2_matrix"] == mat
