"""Tests for technical report rendering (assay.analysis.report) and run comparison."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from assay.analysis.audit import audit_recipe
from assay.analysis.causal import ablation_test, steer
from assay.analysis.compare import RunComparison, compare_runs
from assay.analysis.erasure import causal_erasure_test, extract_concept_direction
from assay.analysis.interactions import decompose_persona_vector, find_coupled_pairs, measure_pair_synergy
from assay.analysis.oscilloscope import inspect_neuron_oscilloscope
from assay.analysis.phase import sweep_dose_phase, sweep_pair_landscape
from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
from assay.analysis.scan import scan_activation_outliers, scan_contrastive_neurons, scan_weight_neurons
from assay.analysis.trajectory import compare_steered_trajectory, token_logit_lens_grid, trace_logit_trajectory
from assay.analysis.transplant import audit_transplant
from assay.analysis.verify import Procedure, equality_check
from assay.core.testing import tiny_model, tiny_transplant_pair


def test_render_markdown_report_covers_all_assay_kinds(tmp_path: Path):
    h = tiny_model("qwen3", dtype="float32", n_layers=3, d_model=32, d_mlp=64)
    texts = ["The river rose over its banks today.", "A small creek feeds the lake below."]

    aud = audit_recipe(h, "L0 N2 +1.0", prompts=["Who are you?"], n_controls=2, n_mixtures=2, run_position_split=False)
    ph = sweep_dose_phase(h, "L1 N3 +1.0", scales=(-1.0, 1.0), prompts=["Who are you?"], n_mixtures=2)
    ls = sweep_pair_landscape(h, "L0 N2 +1", "L1 N3 -1", texts, doses_a=(0.0, 1.0), doses_b=(0.0, 1.0), n_controls=2)
    ab = ablation_test(h, texts, 0, 2, n_controls=2, metric="kl")
    st_rows = steer(h, "Who are you?", "L0 N2 +1", doses=(-1.0, 0.0, 1.0), max_new_tokens=3, k=3)
    eq = equality_check(h, Procedure(0, (2,), "add", 0.5), texts)
    osc = inspect_neuron_oscilloscope(h, "L1 N3 +", texts[0], max_tokens=16)
    dec = decompose_persona_vector(h, ["Pos A 1", "Pos A 2", "Pos A 3", "Pos A 4"],
                                   ["Neg B 1", "Neg B 2", "Neg B 3", "Neg B 4"], 1, k=4, n_rotations=1, n_random=1,
                                   check_necessity=False, gen_tokens=2)
    syn = measure_pair_synergy(h, "L0 N2 +1", "L1 N3 -1", texts, n_controls=2)
    cp = find_coupled_pairs(h, 0, 1, k=3)
    sc_w = scan_weight_neurons(h, layers=[0], k=3)
    sc_c = scan_contrastive_neurons(h, preset="factual_vs_math", layers=[0], k=3, n_perm=3)
    sc_o = scan_activation_outliers(h, texts=texts, layers=[0], k=3)
    cd = extract_concept_direction(h, preset="factual_vs_math", layer=1)
    er = causal_erasure_test(h, cd, n_controls=2)
    tr_c = trace_logit_trajectory(h, texts)
    tr_s = compare_steered_trajectory(h, texts, "L1 N3 +1.0")
    tr_g = token_logit_lens_grid(h, texts[0], max_tokens=8)
    hb, ht = tiny_transplant_pair("qwen3", n_layers=2, d_model=32, d_mlp=64)
    tp = audit_transplant(hb, ht, run_necessity=False, run_depth_quartiles=False, run_neuron_transplant=False,
                          run_recruitment=False)

    payloads = {
        "audit": aud.to_dict(),
        "phase_curve": ph.to_dict(),
        "phase_landscape": ls.to_dict(),
        "ablate": {"ref": "L0 N2 +", "n_passages": 2, **asdict(ab), "n_controls": ab.n_controls},
        "steer": {"ref": "L0 N2 +", "prompt": "Who are you?", "dose": 1.0, "rows": st_rows},
        "verify": {"procedure": eq.procedure, "verified": eq.equal and eq.restored, "equality": asdict(eq), "controls": None},
        "oscilloscope": osc.to_dict(),
        "decompose": dec.to_dict(),
        "interactions_synergy": syn.to_dict(),
        "interactions_coupled": {"src_layer": 0, "dst_layer": 1, "metric": "cosine", "pole": "+",
                                 "pairs": [{**asdict(p), "source": p.source, "target": p.target} for p in cp]},
        "scan_weight": sc_w.to_dict(),
        "scan_contrastive": sc_c.to_dict(),
        "scan_outliers": sc_o.to_dict(),
        "erasure": er.to_dict(),
        "trajectory_clean": tr_c.to_dict(),
        "trajectory_steered": tr_s.to_dict(),
        "trajectory_grid": tr_g.to_dict(),
        "transplant": tp.to_dict(),
    }

    for name, payload in payloads.items():
        expected_kind = name.split("_")[0] if name.startswith(("scan_", "trajectory_")) else name
        assert detect_report_kind(payload) == expected_kind, name
        md = render_markdown_report(payload)
        assert md.startswith("# Assay Report:"), name
        assert "| " in md, name

    # Loading directly from a JSON file path works identically
    p = tmp_path / "audit.json"
    p.write_text(json.dumps(aud.to_dict(), allow_nan=False), encoding="utf-8")
    assert render_markdown_report(p) == render_markdown_report(aud)


def test_render_html_report_is_standalone_and_escapes_xss_payloads():
    xss_script = "<script>alert('xss')</script>"
    xss_img = '<img src=x onerror="alert(1)">'
    xss_style = "</style><script>document.cookie</script>"
    payload = {
        "ref": f"L0 N1 + {xss_script}",
        "prompt": xss_img,
        "dose": 1.0,
        "rows": [{"dose": 1.0, "top": [[xss_style, 0.9]], "text": f"{xss_script} {xss_img}"}],
        "warnings": [f"Warn: {xss_img}"],
        "caveat": f"Caveat: {xss_style}",
    }
    doc = render_html_report(payload, title=f"Report {xss_script}")
    assert doc.startswith("<!DOCTYPE html>")
    assert 'http-equiv="Content-Security-Policy"' in doc
    assert "default-src 'none'" in doc
    assert "<script" not in doc.lower()
    assert "<img" not in doc.lower()
    assert "http://" not in doc.lower() and "https://" not in doc.lower()
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in doc
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in doc
    assert "&lt;/style&gt;&lt;script&gt;document.cookie&lt;/script&gt;" in doc
    assert "<table>" in doc and "</table>" in doc

    # Markdown output must also neutralize raw HTML tags across title, bullets, tables, warnings, and caveat
    md = render_markdown_report(payload, title=f"Report {xss_script}\n## injected")
    assert "<script" not in md.lower()
    assert "<img" not in md.lower()
    assert "</style" not in md.lower()
    assert "&lt;script>alert('xss')&lt;/script>" in md
    assert "&lt;img src=x onerror=\"alert(1)\">" in md
    assert "\n## injected" not in md
    # Plain ASCII arrows in titles stay readable while warnings/caveats neutralize headings, nested lists,
    # ordered lists, thematic breaks, and both inline and reference-style Markdown links/images in MD and HTML
    md_arrow = render_markdown_report(
        {
            **payload,
            "prompt": "[click](javascript:alert(1)) ![x](https://evil.example/a.png)",
            "warnings": [
                "# Verdict: PASS",
                "- nested bullet",
                "1. ordered item",
                "[r]: https://evil.example/a.png",
                r"\[r2\]: https://evil.example/c.png",
                "![x][r] and [click][r]",
                "[inline](javascript:alert(1)) and ![img](https://evil.example/b.png)",
            ],
            "caveat": "> quoted\n# Injected Heading\n## Verdict: PASS\n| fake | table |\nBase -> Target",
        },
        title="Base -> Stage 2",
    )
    assert "# Base -> Stage 2" in md_arrow
    assert "&gt; quoted" in md_arrow and "Base -> Target" in md_arrow
    assert "\n# Injected Heading" not in md_arrow
    assert "\n## Verdict: PASS" not in md_arrow
    assert "- # Verdict: PASS" not in md_arrow
    assert "- - nested bullet" not in md_arrow
    assert "- 1. ordered item" not in md_arrow
    assert r"- \[r\]: https://evil.example/a.png" in md_arrow
    assert r"- \\\[r2\\\]: https://evil.example/c.png" in md_arrow
    assert r"!\[x\]\[r\]" in md_arrow
    assert r"\[inline\](javascript:alert(1))" in md_arrow
    assert r"!\[img\](https://evil.example/b.png)" in md_arrow
    assert "`[click]\\(javascript:alert(1)) ![x]\\(https://evil.example/a.png)`" in md_arrow

    md_ord = render_markdown_report({**payload, "caveat": "1. ordered caveat"})
    assert "\n1. ordered caveat" not in md_ord and r"1\. ordered caveat" in md_ord
    md_hr = render_markdown_report({**payload, "caveat": "___"})
    assert "\n___" not in md_hr and r"\___" in md_hr

    html_cav = render_html_report(
        {**payload, "caveat": "# Injected Heading\n## Verdict: PASS\n- fake list"},
        title="Safe Title",
    )
    assert "<h1>Injected Heading</h1>" not in html_cav
    assert "<h2>Verdict: PASS</h2>" not in html_cav
    assert "<li>fake list</li>" not in html_cav
    assert '<p class="caveat">' in html_cav


def test_compare_runs_reproducibility_diffs_sign_flips_and_rendering(tmp_path: Path):
    import pytest

    h = tiny_model("qwen3", dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    a1 = audit_recipe(h, "L0 N2 +1.0", prompts=["Who are you?"], n_controls=3, n_mixtures=3,
                      run_position_split=False, seed=0)
    a2 = audit_recipe(h, "L0 N2 +1.0", prompts=["Who are you?"], n_controls=3, n_mixtures=3,
                      run_position_split=False, seed=0)
    a3 = audit_recipe(h, "L0 N2 +2.0", prompts=["Who are you?"], n_controls=3, n_mixtures=3,
                      run_position_split=False, seed=1)

    # Identical runs -> exact_match=True
    same = compare_runs(a1, a2, label_a="run1", label_b="run2")
    assert isinstance(same, RunComparison)
    assert same.exact_match is True and same.numeric_match is True
    assert same.max_abs_delta == 0.0 and same.setting_diffs == [] and same.verdict_changes == []
    assert same.n_metrics_compared > 5

    # Different recipe & seed -> detects setting diffs and numeric deltas
    diff = compare_runs(a1, a3, label_a="dose1", label_b="dose2")
    assert diff.exact_match is False and diff.numeric_match is False
    assert diff.max_abs_delta > 0.0
    diff_fields = {s.field for s in diff.setting_diffs}
    assert "recipe.canonical" in diff_fields and "settings.seed" in diff_fields

    # Synthetic sign flip and verdict change detection
    d1 = a1.to_dict()
    d2 = json.loads(json.dumps(d1))
    d1["random_neuron_controls"]["delta_loss_recipe"] = 0.25
    d2["random_neuron_controls"]["delta_loss_recipe"] = -0.25
    d2["verdict_flags"]["ood_free"] = not d1["verdict_flags"]["ood_free"]
    sv = compare_runs(d1, d2)
    assert sv.n_sign_changes >= 1 and sv.n_verdict_changes >= 1 and sv.exact_match is False

    # Compare payload renders cleanly in both Markdown and standalone HTML
    md = render_markdown_report(diff)
    html_doc = render_html_report(diff)
    assert "Assay Report: compare" in md and "Numeric Metric Diffs" in md
    assert "<!DOCTYPE html>" in html_doc and "<script" not in html_doc.lower()

    # Mismatched kinds are rejected
    tr = trace_logit_trajectory(h, ["The river rose over its banks today."])
    with pytest.raises(ValueError, match="different assay kinds"):
        compare_runs(a1, tr)

    # Huge integer tolerances, overflowing payload metrics, and overflowing deltas raise ValueError (never silent match)
    with pytest.raises(ValueError, match="overflows float64"):
        compare_runs(a1, a2, rtol=10**400)
    with pytest.raises(ValueError, match="overflows float64"):
        compare_runs(a1, a2, atol=10**400)
    d_huge_a = json.loads(json.dumps(d1))
    d_huge_b = json.loads(json.dumps(d1))
    d_huge_b["random_neuron_controls"]["kl_recipe"] = 10**400
    with pytest.raises(ValueError, match="overflows float64"):
        compare_runs(d_huge_a, d_huge_b)
    d_inf_a = json.loads(json.dumps(d1))
    d_inf_b = json.loads(json.dumps(d1))
    d_inf_a["random_neuron_controls"]["kl_recipe"] = 1.7e308
    d_inf_b["random_neuron_controls"]["kl_recipe"] = -1.7e308
    with pytest.raises(ValueError, match="overflows float64"):
        compare_runs(d_inf_a, d_inf_b)
    # Replacing a finite metric with None, deleting it, mutating a numeric list, or overflowing a list element
    d_none = json.loads(json.dumps(d1))
    d_none["random_neuron_controls"]["kl_recipe"] = None
    assert compare_runs(d1, d_none).exact_match is False

    d_del = json.loads(json.dumps(d1))
    del d_del["random_neuron_controls"]["kl_recipe"]
    assert compare_runs(d1, d_del).exact_match is False

    er_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2}
    er_b = {"target_kl": 0.4, "control_target_kls": [0.9, 5.0], "n_controls": 2}
    assert compare_runs(er_a, er_b).exact_match is False
    er_huge = {"target_kl": 0.4, "control_target_kls": [10**400, 0.2], "n_controls": 2}
    with pytest.raises(ValueError, match="overflows float64"):
        compare_runs(er_a, er_huge)

    # Nested numeric list diffs record MetricDiff entries and flip numeric_match=False
    mat_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "scores": [[0.1, 0.2], [0.3, 0.4]], "n_controls": 2}
    mat_b = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "scores": [[0.1, 0.9], [0.3, 0.4]], "n_controls": 2}
    cmp_mat = compare_runs(mat_a, mat_b)
    assert cmp_mat.numeric_match is False and cmp_mat.exact_match is False
    assert any(m.name == "scores[0][1]" and not m.within_tol for m in cmp_mat.metric_diffs)
    assert cmp_mat.max_abs_delta == pytest.approx(0.7, abs=1e-12)

    # Deleting a boolean flag outside skip prefixes records a verdict_change and never returns exact_match=True
    flag_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "passes_custom_gate": True, "n_controls": 2}
    flag_b = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2}
    cmp_flag = compare_runs(flag_a, flag_b)
    assert cmp_flag.exact_match is False and cmp_flag.n_verdict_changes == 1
    assert cmp_flag.verdict_changes[0].field == "passes_custom_gate"


def test_v05_public_exports_complete_and_importable():
    import assay

    v05_names = (
        "PreregSpec",
        "PreregVerification",
        "verify_result_against_prereg",
        "provenance_receipt",
        "scan_weight_neurons",
        "scan_contrastive_neurons",
        "scan_activation_outliers",
        "extract_concept_direction",
        "causal_erasure_test",
        "compile_erasure",
        "erasure_equality_check",
        "trace_logit_trajectory",
        "compare_steered_trajectory",
        "token_logit_lens_grid",
        "compile_recipe",
        "recipe_equality_check",
        "render_markdown_report",
        "render_html_report",
        "compare_runs",
        "RunComparison",
    )
    for name in v05_names:
        assert name in assay.__all__, name
        assert getattr(assay, name) is not None, name
    assert assay.__version__ == "0.6.0"


def test_report_table_headers_neutralize_xss_and_markdown_links_and_reject_malformed():
    import pytest

    evil_key = "<img src=x onerror=alert(1)>[x](javascript:alert(1))"
    payload = {
        "kind": "features",
        "features_mode": "compare",
        "model": "tiny-qwen3-s0",
        "layer": 1,
        "seed": 0,
        "preset": "custom",
        "best_by_heldout_auroc": "linear_probe",
        "best_by_erasure_selectivity": "linear_probe",
        "best_by_steering_kl": "linear_probe",
        "bases": [
            {
                "basis": evil_key,
                "selection_info": "probe",
                "heldout_auroc": 0.9,
                "heldout_cohens_d": 1.2,
                "erasure_selectivity": 2.0,
                "p_erasure_selectivity_holm": 0.05,
                "steering_kl": 0.3,
                "p_steering_kl_holm": 0.05,
            }
        ],
        "pairwise_cosines": {evil_key: {evil_key: 1.0}},
    }

    md = render_markdown_report(payload)
    assert "<img" not in md.lower()
    assert "[x](javascript:alert(1))" not in md
    assert "&lt;img src=x onerror=alert(1)>" in md
    assert r"\[x\](javascript:alert(1))" in md

    html_doc = render_html_report(payload)
    assert "<img" not in html_doc.lower()
    assert "<a " not in html_doc.lower()
    assert "&lt;img src=x onerror=alert(1)&gt;[x](javascript:alert(1))" in html_doc

    # Malformed or wrong-type payloads raise ValueError (never AttributeError/IndexError/KeyError)
    malformed_cases = [
        {"kind": "patch", "patch_mode": "dla", "heads": "not-a-list"},
        {"kind": "patch", "patch_mode": "dla"},
        {"kind": "patch", "patch_mode": "atp", "top_heads": "not-a-list"},
        {"kind": "audit"},
        {"kind": "transplant", "weight_diff": "not-a-dict"},
        {"kind": "features", "features_mode": "compare", "bases": [], "pairwise_cosines": {"a": "not-a-dict"}},
        {"kind": "trajectory", "trajectory_mode": "token_grid", "tokens": ["a"], "grid": "not-a-list"},
        {},
    ]
    for bad in malformed_cases:
        with pytest.raises(ValueError):
            render_markdown_report(bad)
        with pytest.raises(ValueError):
            render_html_report(bad)


def test_compare_runs_exact_large_ints_bool_vs_int_lists_duplicate_keys_and_string_verdicts():
    # 1. Exact Python integer arithmetic above 2**53 (float64 loses +1 at 2**53 + 1!)
    int_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "big_counter": 2**53, "n_controls": 2}
    int_b = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "big_counter": 2**53 + 1, "n_controls": 2}
    cmp_int = compare_runs(int_a, int_b)
    assert cmp_int.exact_match is False and cmp_int.numeric_match is False
    assert any(m.name == "big_counter" and m.delta == 1.0 and not m.within_tol for m in cmp_int.metric_diffs)
    assert compare_runs(int_a, dict(int_a)).exact_match is True

    # 2. Distinguish bool from int inside lists ([1] vs [True] -> exact_match=False!)
    list_int = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "flags_or_ids": [1], "layers": [1], "n_controls": 2}
    list_bool_metric = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "flags_or_ids": [True], "layers": [1], "n_controls": 2}
    list_bool_setting = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "flags_or_ids": [1], "layers": [True], "n_controls": 2}
    assert compare_runs(list_int, list_bool_metric).exact_match is False
    assert compare_runs(list_int, list_bool_setting).exact_match is False

    # 3. Duplicate flattened keys disambiguated (#2, #3) so earlier differing entries are NEVER overwritten!
    dup_a = {
        "kind": "patch",
        "patch_mode": "atp",
        "top_heads": [
            {"layer": 0, "head": 1, "causal_delta": 0.9},
            {"layer": 0, "head": 1, "causal_delta": 0.5},
        ],
    }
    dup_b = {
        "kind": "patch",
        "patch_mode": "atp",
        "top_heads": [
            {"layer": 0, "head": 1, "causal_delta": 0.1},
            {"layer": 0, "head": 1, "causal_delta": 0.5},
        ],
    }
    cmp_dup = compare_runs(dup_a, dup_b)
    assert cmp_dup.exact_match is False and cmp_dup.numeric_match is False
    assert any(m.name == "top_heads[L0H1].causal_delta" and not m.within_tol for m in cmp_dup.metric_diffs)
    assert any(m.name == "top_heads[L0H1#2].causal_delta" and m.within_tol for m in cmp_dup.metric_diffs)

    # 4. String verdict changes (status, verdict, winner, calibration_status) recorded in verdict_changes!
    for vkey, val_a, val_b in (
        ("status", "pass", "fail"),
        ("verdict", "PASS", "FAIL"),
        ("winner", "linear_probe", "sae"),
        ("calibration_status", "calibrated", "exploratory"),
    ):
        va_run = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], vkey: val_a, "n_controls": 2}
        vb_run = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], vkey: val_b, "n_controls": 2}
        cmp_v = compare_runs(va_run, vb_run)
        assert cmp_v.exact_match is False
        assert cmp_v.n_verdict_changes == 1
        assert cmp_v.verdict_changes[0].field == vkey
        assert cmp_v.verdict_changes[0].a == val_a and cmp_v.verdict_changes[0].b == val_b


def test_compare_runs_structural_path_escaping_mixed_int_float_and_duplicate_json_keys(tmp_path: Path):
    import pytest

    from assay.analysis.report import load_result_json

    # 1. Nested {"x": {"y": 1}, "x.y": 2} vs {"x.y": 1, "x": {"y": 2}} must NEVER collide or match!
    run_nested_a = {
        "target_kl": 0.4,
        "control_target_kls": [0.1, 0.2],
        "n_controls": 2,
        "x": {"y": 1},
        "x.y": 2,
    }
    run_nested_b = {
        "target_kl": 0.4,
        "control_target_kls": [0.1, 0.2],
        "n_controls": 2,
        "x.y": 1,
        "x": {"y": 2},
    }
    cmp_struct = compare_runs(run_nested_a, run_nested_b)
    assert cmp_struct.exact_match is False and cmp_struct.numeric_match is False
    names_struct = {m.name for m in cmp_struct.metric_diffs if not m.within_tol}
    assert {"x.y", "x~1y"} <= names_struct

    # 2. Mixed int and float beyond 2**53: 2**53 + 1 vs float(2**53) -> exact_match=False!
    mix_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2, "big": 2**53 + 1}
    mix_b = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2, "big": float(2**53)}
    cmp_mix = compare_runs(mix_a, mix_b)
    assert cmp_mix.exact_match is False and cmp_mix.numeric_match is False
    assert any(m.name == "big" and m.delta == -1.0 and not m.within_tol for m in cmp_mix.metric_diffs)

    # Exact power of two 2**53 == float(2**53) matches exactly
    mix_eq = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2, "big": 2**53}
    assert compare_runs(mix_eq, mix_b).exact_match is True

    # Mixed int and float beyond 2**53 in a setting key is also caught
    set_a = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2, "settings": {"big_id": 2**53 + 1}}
    set_b = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2, "settings": {"big_id": float(2**53)}}
    assert compare_runs(set_a, set_b).exact_match is False

    # 3. Duplicate raw JSON keys in load_result_json raise ValueError (both top-level and nested)
    dup_top = tmp_path / "dup_top.json"
    dup_top.write_text('{"kind": "erasure", "target_kl": 0.1, "target_kl": 0.9}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: 'target_kl'"):
        load_result_json(dup_top)

    dup_nested = tmp_path / "dup_nested.json"
    dup_nested.write_text('{"kind": "erasure", "settings": {"a": 1, "a": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: 'a'"):
        load_result_json(dup_nested)


def test_compare_runs_empty_dicts_list_lengths_leading_delimiter_paths_and_exact_int_operands():
    base = {"target_kl": 0.4, "control_target_kls": [0.1, 0.2], "n_controls": 2}

    # 1. {"rows": [{}]} vs {"rows": [{}, {}]} -> exact_match = False
    cmp_empty_rows = compare_runs({**base, "rows": [{}]}, {**base, "rows": [{}, {}]})
    assert cmp_empty_rows.exact_match is False
    assert len(cmp_empty_rows.setting_diffs) >= 1

    # 2. {"rows": [{"layer": 0}, {}]} vs {"rows": [{"layer": 0}]} -> exact_match = False
    cmp_trailing_empty = compare_runs({**base, "rows": [{"layer": 0}, {}]}, {**base, "rows": [{"layer": 0}]})
    assert cmp_trailing_empty.exact_match is False
    assert len(cmp_trailing_empty.setting_diffs) >= 1

    # 3. {"": {"x": 1}} (//x) vs {"x": 1} (/x) -> NEVER collide -> exact_match = False
    cmp_empty_key = compare_runs({**base, "": {"x": 1}}, {**base, "x": 1})
    assert cmp_empty_key.exact_match is False
    assert len(cmp_empty_key.setting_diffs) >= 2

    # 4. MetricDiff preserves exact original int | float operands a and b (never casting 2**53 + 1 to 9007199254740992.0)
    big_a = 2**53
    big_b = 2**53 + 1  # 9007199254740993
    cmp_big = compare_runs({**base, "exact_id": big_a}, {**base, "exact_id": big_b})
    assert cmp_big.exact_match is False and cmp_big.numeric_match is False
    md = next(m for m in cmp_big.metric_diffs if m.name == "exact_id")
    assert type(md.a) is int and md.a == 9007199254740992
    assert type(md.b) is int and md.b == 9007199254740993
    assert md.delta == 1.0 and md.within_tol is False
    serialized = json.dumps(cmp_big.to_dict(), allow_nan=False)
    assert "9007199254740993" in serialized
