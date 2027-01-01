"""``assay`` CLI on the tiny model: JSON schemas, text reports and exit codes (2 bad arguments, 1 failed run)."""

import json

import pytest

from assay import cli

FAST_AUDIT = ["--n-controls", "3", "--n-mixtures", "3", "--gen-tokens", "4"]
FAST_DECOMP = ["--k", "10", "--n-rotations", "2", "--n-random", "2", "--gen-tokens", "4"]


def _json(capsys, argv: list[str]) -> dict:
    assert cli.main(argv) == 0
    return json.loads(capsys.readouterr().out)


def _fails(capsys, argv: list[str], match: str = "", code: int = 2) -> str:
    assert cli.main(argv) == code, argv
    err = capsys.readouterr().err
    assert err.strip() and match in err and "Traceback" not in err, err
    return err


def test_audit_tiny_json_and_out(capsys, tmp_path):
    out = tmp_path / "sub" / "audit.json"
    d = _json(capsys, ["audit", "L1N5+1.0 L2N9-0.5", "--tiny", "--json", "--out", str(out), *FAST_AUDIT])
    for key in ("model", "recipe", "dose_audit", "random_neuron_controls", "rotated_mixture_controls",
                "position_split", "warnings", "verdict_flags", "settings", "caveat"):
        assert key in d
    assert d["recipe"]["canonical"] == "L1N5+1 L2N9-0.5" and d["random_neuron_controls"]["n_controls"] == 3
    assert d["position_split"]["gen_tokens"] == 4 and "Exploratory" in d["caveat"]
    assert d["settings"]["chunk_rows"] == 64
    assert json.loads(out.read_text(encoding="utf-8")) == d


def test_audit_chunk_rows_flag_does_not_change_the_numbers(capsys):
    a = _json(capsys, ["audit", "L1N5+1.0", "--tiny", "--json", "--no-position-split", *FAST_AUDIT])
    b = _json(capsys, ["audit", "L1N5+1.0", "--tiny", "--json", "--no-position-split", "--chunk-rows", "3",
                       *FAST_AUDIT])
    assert b["settings"]["chunk_rows"] == 3
    for axis in ("random_neuron_controls", "rotated_mixture_controls"):
        for k, v in a[axis].items():
            if isinstance(v, float):
                assert abs(v - b[axis][k]) <= 1e-6 * max(1.0, abs(v)), (axis, k)


def test_audit_text_report_prompts_and_no_split(capsys):
    assert cli.main(["audit", "L1 N5 +1", "--tiny", "--no-position-split", "--prompt", "Who are you?",
                     "--prompt", "Tell me about yourself.", *FAST_AUDIT]) == 0
    out = capsys.readouterr().out
    assert "(a) natural range" in out and "(b) random neurons (3)" in out and "(c) rotated mixtures (3)" in out
    assert "(d) position split" not in out and "2 prompt(s)" in out


def test_audit_reads_local_neuronary_json_file(capsys, tmp_path):
    f = tmp_path / "recipe.json"
    f.write_text(json.dumps({"name": "two", "neurons": [{"layer": 1, "neuron": 5, "dose": 1.0},
                                                        {"layer": 2, "neuron": 9, "pole": "-", "dose": 0.5}]}))
    d = _json(capsys, ["audit", str(f), "--tiny", "--json", "--no-position-split", *FAST_AUDIT])
    assert d["recipe"]["canonical"] == "L1N5+1 L2N9-0.5" and d["recipe"]["name"] == "two"
    assert d["position_split"] is None


def test_audit_saved_neuronary_record_warns_on_model_mismatch(capsys, tmp_path):
    """A saved record (recipe string + neurons list + model) parses; a different model warns on stderr."""
    f = tmp_path / "record.json"
    f.write_text(json.dumps({"model": "Qwen3.5-4B", "recipe": "L1N5-0.7 L2N9+0.7", "method": "mean-diff",
                             "neurons": [{"layer": 1, "neuron": 5, "dose": -0.7}, {"layer": 2, "neuron": 9,
                                                                                    "dose": 0.7}]}))
    assert cli.main(["audit", str(f), "--tiny", "--json", "--no-position-split", *FAST_AUDIT]) == 0
    cap = capsys.readouterr()
    d = json.loads(cap.out)
    assert d["recipe"]["canonical"] == "L1N5-0.7 L2N9+0.7" and d["recipe"]["model"] == "Qwen3.5-4B"
    assert "warning: Recipe targets model 'Qwen3.5-4B'" in cap.err and "do not transfer" in cap.err
    assert any("Recipe targets model" in w for w in d["warnings"])
    assert cli.main(["audit", "L1N5+1", "--tiny", "--no-position-split", *FAST_AUDIT]) == 0
    assert "Recipe targets model" not in capsys.readouterr().err


def test_interactions_coupled_and_synergy(capsys):
    d = _json(capsys, ["interactions", "coupled", "--tiny", "--src-layer", "0", "--k", "5", "--json"])
    assert d["dst_layer"] == 1 and len(d["pairs"]) == 5
    assert {"source", "target", "cos_score", "z_score", "effect_type"} <= set(d["pairs"][0])
    d = _json(capsys, ["interactions", "coupled", "--tiny", "--src-layer", "0", "--dst-layer", "2", "--src-neurons",
                       "3-5", "--pole", "-", "--metric", "product", "--k", "4", "--json"])
    assert all(p["src_neuron"] in (3, 4, 5) and p["src_pole"] == "-" and p["dst_layer"] == 2 for p in d["pairs"])
    d = _json(capsys, ["interactions", "synergy", "L0 N3 +1.5", "L1 N7 +0.5", "--tiny", "--n-controls", "3",
                       "--json"])
    assert d["classification"] in ("additive", "indistinguishable_from_random", "synergistic", "antagonistic")
    assert d["neuron_a"] == "L0 N3 +1.5" and len(d["control_pairs"]) == 3 and d["p_interaction"] >= 0.25
    assert len(d["control_normalized_kl_interactions"]) == 3 and d["p_normalized_interaction"] >= 0.25
    assert {"normalized_kl_interaction", "rank_normalized_interaction", "kl_a", "kl_b"} <= set(d)
    assert cli.main(["interactions", "synergy", "L0 N3 +1.5", "L1 N7 +0.5", "--tiny", "--n-controls", "3",
                     "--focus", "last"]) == 0
    out = capsys.readouterr().out
    assert "raw p = " in out and "normalised p = " in out and "single-neuron KL A" in out


def test_decompose_preset_files_and_roles(capsys, tmp_path):
    d = _json(capsys, ["decompose", "--tiny", "--layer", "1", "--preset", "injection", "--json", *FAST_DECOMP])
    for key in ("vector_norm", "heldout_auroc", "mlp_proj_fraction", "rem_proj_fraction", "necessity_drop_fraction",
                "top_neurons", "conditions", "privileged_basis_gap", "caveat"):
        assert key in d
    assert set(d["conditions"]) == {"clean", "full_vector", "top_k_neurons", "rotated_top_k", "random_neurons"}
    assert d["k_used"] == 10 and d["scale"] == 1.0
    assert "attention and embeddings carry" in d["caveat"] and "final norm" in d["caveat"]

    from assay.analysis.interactions import INJECTION_A, INJECTION_B

    pos, neg = tmp_path / "pos.txt", tmp_path / "neg.txt"
    pos.write_text("\n".join(INJECTION_A) + "\n\n", encoding="utf-8")
    neg.write_text("\n".join(INJECTION_B), encoding="utf-8")
    d = _json(capsys, ["decompose", "--tiny", "--layer", "1", "--pos-file", str(pos), "--neg-file", str(neg),
                       "--scope", "single_layer", "--position", "mean", "--json", *FAST_DECOMP])
    assert d["scope"] == "single_layer" and d["position"] == "mean"

    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"injection": {"pos": INJECTION_A[:4], "neg": INJECTION_B[:4]},
                                 "injection_late": {"pos": INJECTION_A[4:], "neg": INJECTION_B[4:]}}))
    d = _json(capsys, ["decompose", "--tiny", "--layer", "1", "--roles-json", str(roles), "--json", *FAST_DECOMP])
    assert set(d["roles"]) == {"injection", "injection_late"}
    J = d["split"]["jaccard_matrix"]
    assert len(J) == 2 and J[0][0] == J[1][1] == 1.0 and J[0][1] == J[1][0]
    assert cli.main(["decompose", "--tiny", "--layer", "1", "--roles-json", str(roles), *FAST_DECOMP]) == 0
    assert "Shared across" in capsys.readouterr().out


def test_invalid_input_exits_2_with_a_one_line_message(capsys, tmp_path):
    _fails(capsys, ["audit", "garbage", "--tiny"], "cannot parse")
    _fails(capsys, ["audit", "L99N5+1", "--tiny"], "out of range")
    _fails(capsys, ["audit", "L0E2N3+0.6", "--tiny"], "routed MoE")
    _fails(capsys, ["audit", "L1N5+1", "--tiny", "--n-controls", "0"], "--n-controls")
    _fails(capsys, ["audit", "https://example.org/recipe.json", "--tiny"], "URLs are not fetched")
    _fails(capsys, ["audit", str(tmp_path / "missing.json"), "--tiny"], "no such local file")
    bad = tmp_path / "bad.json"
    bad.write_text('{"neurons": [{"layer": 1, "neuron": 5, "pole": "+", "dose": -1}]}')
    _fails(capsys, ["audit", str(bad), "--tiny"], "conflicting pole")
    _fails(capsys, ["audit", "L1N5+1", "--tiny", "--gen-tokens", "1"], "--gen-tokens")
    _fails(capsys, ["interactions", "coupled", "--tiny", "--src-layer", "9"], "out of range")
    _fails(capsys, ["interactions", "coupled", "--tiny", "--src-layer", "0", "--src-neurons", "x"], "--src-neurons")
    _fails(capsys, ["interactions", "synergy", "L0 N3 +1", "L0 x", "--tiny"], "neuron_b")
    _fails(capsys, ["phase", "landscape", "L0 N3 +1", "nonsense", "--tiny"], "neuron_b")
    _fails(capsys, ["oscilloscope", "L1 N", "--tiny"], "neuron reference")
    _fails(capsys, ["ablate", "L1", "--tiny"], "neuron reference")
    _fails(capsys, ["decompose", "--tiny", "--layer", "1"], "exactly one")
    _fails(capsys, ["decompose", "--tiny", "--layer", "1", "--preset", "injection", "--roles-json", "x"], "exactly one")
    _fails(capsys, ["decompose", "--tiny", "--layer", "1", "--pos-file", str(bad)], "go together")
    roles = tmp_path / "one_role.json"
    roles.write_text(json.dumps({"only": {"pos": ["a", "b"], "neg": ["c", "d"]}}))
    _fails(capsys, ["decompose", "--tiny", "--layer", "1", "--roles-json", str(roles)], "at least 2 role")
    for argv in (["decompose", "--tiny", "--preset", "injection"], ["interactions"], ["interactions", "coupled"],
                 ["audit"], ["interactions", "coupled", "--src-layer", "0", "--pole", "x"]):
        assert cli.main(argv) == 2  # argparse usage errors
    capsys.readouterr()


def test_parser_defaults():
    p = cli.build_parser()
    a = p.parse_args(["audit", "L1N5+1"])
    assert a.func is cli._cmd_audit and a.n_controls == 19 and a.gen_tokens == 24 and a.chunk_rows == 64
    assert a.model == "Qwen/Qwen3-0.6B" and a.dtype == "auto" and not a.trust_remote_code
    a = p.parse_args(["interactions", "coupled", "--src-layer", "2", "--pole", "-"])
    assert a.subaction == "coupled" and a.dst_layer is None and a.pole == "-" and a.k == 25
    a = p.parse_args(["decompose", "--layer", "3", "--preset", "injection"])
    assert (a.k, a.scale, a.scope, a.position, a.n_rotations, a.n_random, a.gen_tokens) == (
        50, 1.0, "up_to_layer", "last", 5, 5, 20)
    for dt in ("auto", "float32", "bfloat16", "float16", "float64"):
        assert p.parse_args(["verify", "L1 N2", "--dtype", dt]).dtype == dt
    with pytest.raises(SystemExit):
        p.parse_args(["verify", "L1 N2", "--dtype", "int8"])
    t_def = p.parse_args(["transplant", "--tiny"])
    assert not t_def.layer_profile and not t_def.procrustes and not t_def.synergy
    t_all = p.parse_args(["transplant", "--tiny", "--layer-profile", "--procrustes", "--synergy"])
    assert t_all.layer_profile and t_all.procrustes and t_all.synergy


def test_transplant_cli_extended_flags(capsys):
    d = _json(
        capsys,
        [
            "transplant", "--tiny", "--json", "--layer-profile", "--procrustes", "--synergy",
            "--no-neurons", "--no-quartiles", "--no-recruitment", "--n-controls", "2",
        ],
    )
    assert d["settings"]["run_layer_profile"] is True
    assert d["settings"]["run_procrustes"] is True
    assert d["settings"]["run_component_synergy"] is True
    assert d["settings"]["procrustes_permutations"] == 2
    assert len(d["layer_profile"]) == d["n_layers"]
    assert d["component_synergy"]["joint_components"] == ["attn_all", "mlp_all"]
    assert len(d["procrustes"]["layers"]) == d["n_layers"]
    assert d["integrity"]["base_restored_bit_for_bit"] and d["integrity"]["target_restored_bit_for_bit"]

    assert (
        cli.main(
            [
                "transplant", "--tiny", "--layer-profile", "--procrustes", "--synergy",
                "--no-necessity", "--no-neurons", "--no-quartiles", "--no-recruitment", "--n-controls", "2",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "Component synergy (attn_all + mlp_all)" in text
    assert "Per-layer transplant profile" in text
    assert "Procrustes residual geometry" in text


def test_prereg_create_and_check_cli_roundtrip_and_exit_codes(capsys, tmp_path):
    pre_path = tmp_path / "prereg.json"
    res_path = tmp_path / "audit.json"
    receipt_path = tmp_path / "receipt.json"

    # Run a tiny audit first to know exact tiny model name, then verify compliant prereg -> exit 0
    audit_d = _json(
        capsys,
        [
            "audit", "L1 N5 +1.0", "--tiny", "--json", "--out", str(res_path),
            "--no-position-split", "--prompt", "Who are you?", "--seed", "3", *FAST_AUDIT,
        ],
    )
    model_name = audit_d["model"]

    created = _json(
        capsys,
        [
            "prereg", "create", "--verb", "audit", "--model", model_name,
            "--recipe", "L1N5+1", "--prompt", "Who are you?",
            "--threshold", "ood_warn_ratio=1.0", "--n-controls", "3", "--seed", "3",
            "--created-utc", "2026-11-26T00:00:00Z", "--json", "--out", str(pre_path),
        ],
    )
    assert created["verb"] == "audit" and len(created["spec_sha256"]) == 64
    assert json.loads(pre_path.read_text(encoding="utf-8")) == created

    checked = _json(
        capsys,
        ["prereg", "check", str(pre_path), str(res_path), "--json", "--out", str(receipt_path)],
    )
    assert checked["passed"] is True and checked["deviations"] == []
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == checked

    # Deviation (seed mismatch in result) -> exit 1
    bad_res = tmp_path / "bad_audit.json"
    tampered = json.loads(res_path.read_text(encoding="utf-8"))
    tampered["settings"]["seed"] = 99
    tampered["random_neuron_controls"]["seed"] = 99
    bad_res.write_text(json.dumps(tampered, allow_nan=False), encoding="utf-8")
    assert cli.main(["prereg", "check", str(pre_path), str(bad_res), "--json"]) == 1
    cap = capsys.readouterr()
    dev_d = json.loads(cap.out)
    assert dev_d["passed"] is False and any("seed mismatch" in m for m in dev_d["deviations"])
    assert "deviation" in cap.err

    # Bad args -> exit 2
    _fails(capsys, ["prereg", "create", "--verb", "unknown", "--model", "m"], "unknown pre-registration verb", code=2)
    _fails(capsys, ["prereg", "create", "--verb", "audit", "--model", "m", "--threshold", "a=nan"], "finite", code=2)
    _fails(capsys, ["prereg", "check", str(tmp_path / "missing.json"), str(res_path)], "not found", code=2)


def test_scan_cli_all_modes_and_validation(capsys, tmp_path):
    dw = _json(capsys, ["scan", "--mode", "weight", "--layer", "0", "--layer", "1", "--k", "5", "--emit-recipe",
                        "--tiny", "--json"])
    assert dw["kind"] == "scan" and dw["scan_mode"] == "weight" and dw["layers"] == [0, 1]
    assert len(dw["entropy_null_candidates"]) == 5 and "emitted_recipe" in dw

    dc = _json(capsys, ["scan", "--mode", "contrastive", "--preset", "factual_vs_math", "--layer", "1",
                        "--k", "4", "--n-perm", "5", "--emit-recipe", "--recipe-k", "3", "--tiny", "--json"])
    assert dc["kind"] == "scan" and dc["scan_mode"] == "contrastive" and dc["preset"] == "factual_vs_math"
    assert len(dc["candidates"]) == 4 and len(dc["emitted_recipe"]["terms"]) == 3

    do = _json(capsys, ["scan", "--mode", "outliers", "--layer", "0", "--k", "4", "--text",
                        "The river rose over its banks today.", "--tiny", "--json"])
    assert do["kind"] == "scan" and do["scan_mode"] == "outliers" and len(do["heavy_tail"]) == 4

    # Human-readable text output
    assert cli.main(["scan", "--mode", "weight", "--layer", "0", "--k", "3", "--tiny"]) == 0
    assert "Weight-space neuron scan" in capsys.readouterr().out

    # Bad args -> exit 2
    _fails(capsys, ["scan", "--mode", "contrastive", "--tiny"], "either --preset or --pos-file/--neg-file", code=2)
    _fails(capsys, ["scan", "--mode", "weight", "--preset", "injection", "--tiny"], "only valid with --mode contrastive",
           code=2)
    _fails(capsys, ["scan", "--mode", "contrastive", "--preset", "injection", "--train-frac", "1.5", "--tiny"],
           "--train-frac", code=2)


def test_erase_cli_preset_compile_check_and_validation(capsys, tmp_path):
    d = _json(
        capsys,
        [
            "erase", "--layer", "1", "--preset", "factual_vs_math", "--n-controls", "3",
            "--compile-check", "--tiny", "--json",
        ],
    )
    assert d["kind"] == "erasure" and d["layer"] == 1 and d["n_controls"] == 3
    assert d["compile_check"] is not None
    assert d["compile_check"]["equal"] is True and d["compile_check"]["restored"] is True
    assert d["projection_drop_fraction"] == pytest.approx(1.0, abs=1e-5)

    assert cli.main(["erase", "--layer", "1", "--preset", "injection", "--n-controls", "2", "--tiny"]) == 0
    assert "Directional concept erasure" in capsys.readouterr().out

    # Bad args -> exit 2
    _fails(capsys, ["erase", "--layer", "1", "--tiny"], "either --preset or --pos-file/--neg-file", code=2)
    _fails(capsys, ["erase", "--layer", "99", "--preset", "injection", "--tiny"], "out of range", code=2)


def test_trajectory_cli_clean_steered_and_token_grid(capsys):
    dc = _json(capsys, ["trajectory", "--text", "The river rose over its banks today.", "--tiny", "--json"])
    assert dc["kind"] == "trajectory" and dc["trajectory_mode"] == "clean" and len(dc["layer_stats"]) == 4
    assert dc["layer_stats"][-1]["kl_to_final"] == 0.0

    ds = _json(capsys, ["trajectory", "--recipe", "L2 N5 +1.0", "--text", "The river rose over its banks today.",
                        "--tiny", "--json"])
    assert ds["kind"] == "trajectory" and ds["trajectory_mode"] == "steered"
    assert ds["causality_barrier_ok"] is True and ds["min_edited_layer"] == 2

    dg = _json(capsys, ["trajectory", "--token-grid", "--max-tokens", "10", "--text",
                        "The quick brown fox jumps over the lazy dog.", "--tiny", "--json"])
    assert dg["kind"] == "trajectory" and dg["trajectory_mode"] == "token_grid"
    assert dg["n_tokens"] == 10 and len(dg["grid"]) == 4

    assert cli.main(["trajectory", "--recipe", "L2 N5 +1.0", "--text", "The river rose.", "--tiny"]) == 0
    assert "causality barrier" in capsys.readouterr().out

    _fails(capsys, ["trajectory", "--recipe", "garbage", "--tiny"], "cannot parse", code=2)


def test_verify_cli_multi_layer_recipe_and_backwards_compatibility(capsys):
    # Multi-layer recipe string compiles all touched layers and runs matched multi-layer controls
    d = _json(
        capsys,
        [
            "verify", "L0 N3 +1 L2 N5 -0.5", "--n-controls", "3",
            "--text", "The river rose over its banks today.", "--tiny", "--json",
        ],
    )
    assert d["verified"] is True
    assert d["procedure"] == "L0N3+1 L2N5-0.5"
    assert d["recipe"]["canonical"] == "L0N3+1 L2N5-0.5"
    assert d["equality"]["equal"] is True and d["equality"]["restored"] is True
    assert d["controls"]["n_controls"] == 3 if "n_controls" in d["controls"] else len(d["controls"]["control_kl"]) == 3

    # Reject conflicting --mode / --value with multi-layer recipe
    _fails(capsys, ["verify", "L0 N3 +1 L2 N5 -0.5", "--mode", "mul", "--tiny"], "signed add doses", code=2)
    _fails(capsys, ["verify", "L0 N3 +1 L2 N5 -0.5", "--value", "2.0", "--tiny"], "signed add doses", code=2)

    # Classic single-layer selector syntax remains 100% compatible
    ds = _json(
        capsys,
        ["verify", "L1 N5,9", "--mode", "add", "--value", "0.5", "--n-controls", "0", "--tiny", "--json"],
    )
    assert ds["verified"] is True and ds["controls"] is None and "recipe" not in ds


def test_report_cli_markdown_and_standalone_html(capsys, tmp_path):
    res_json = tmp_path / "traj.json"
    _json(capsys, ["trajectory", "--text", "The river rose over its banks today.", "--tiny", "--json",
                   "--out", str(res_json)])

    # Markdown to stdout
    assert cli.main(["report", str(res_json), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert "# Assay Report: trajectory" in md and "| Layer" in md

    # Standalone HTML to file
    html_out = tmp_path / "report.html"
    assert cli.main(["report", str(res_json), "--format", "html", "--title", "Custom <Title>",
                     "--out", str(html_out)]) == 0
    assert "Saved" in capsys.readouterr().out
    html_text = html_out.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>") and "&lt;Title&gt;" in html_text
    assert "<script" not in html_text.lower()

    _fails(capsys, ["report", str(tmp_path / "missing.json")], "not found", code=2)


def test_compare_cli_identical_diff_and_kind_mismatch(capsys, tmp_path):
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p3 = tmp_path / "c.json"
    out = tmp_path / "cmp.json"

    _json(capsys, ["trajectory", "--text", "The river rose over its banks today.", "--tiny", "--json", "--out", str(p1)])
    _json(capsys, ["trajectory", "--text", "The river rose over its banks today.", "--tiny", "--json", "--out", str(p2)])
    _json(capsys, ["scan", "--mode", "weight", "--layer", "0", "--k", "3", "--tiny", "--json", "--out", str(p3)])

    d = _json(capsys, ["compare", str(p1), str(p2), "--json", "--out", str(out)])
    assert d["kind"] == "compare" and d["exact_match"] is True and d["max_abs_delta"] == 0.0
    assert json.loads(out.read_text(encoding="utf-8")) == d

    assert cli.main(["compare", str(p1), str(p2)]) == 0
    assert "exact_match: YES" in capsys.readouterr().out

    _fails(capsys, ["compare", str(p1), str(p3)], "different assay kinds", code=2)
    _fails(capsys, ["compare", str(tmp_path / "missing.json"), str(p2)], "not found", code=2)


def test_info_cli_tiny_families_and_list_families(capsys):
    d = _json(capsys, ["info", "--tiny", "--json"])
    assert d["kind"] == "info" and d["family"] == "qwen3" and d["n_layers"] == 4 and d["gated"] is True

    dg = _json(capsys, ["info", "--tiny", "--family", "gpt2", "--json"])
    assert dg["family"] == "gpt2" and dg["conv1d"] is True and dg["gated"] is False

    lf = _json(capsys, ["info", "--list-families", "--json"])
    names = {f["name"] for f in lf["families"]}
    assert {"qwen3", "llama", "gpt2", "gemma2", "olmo"} <= names

    assert cli.main(["info", "--tiny"]) == 0
    assert "Model info:" in capsys.readouterr().out

    _fails(capsys, ["info", "--tiny", "--family", "nonexistent_arch"], "unknown tiny family", code=2)


def test_doctor_and_cache_status_clear_cli(capsys, tmp_path, monkeypatch):
    cache_root = tmp_path / "isolated_cache"
    outside = tmp_path / "outside_keep.txt"
    outside.write_text("do not touch", encoding="utf-8")
    monkeypatch.setenv("ASSAY_CACHE_DIR", str(cache_root))

    doc = _json(capsys, ["doctor", "--json"])
    assert doc["kind"] == "doctor" and doc["ok"] is True
    assert doc["ram"]["budget_gb"] > 0 and doc["families"]["count"] >= 10
    assert doc["cache"]["assay_cache_dir"] == str(cache_root)
    assert cli.main(["doctor"]) == 0
    assert "Assay doctor:" in capsys.readouterr().out

    # Empty cache status
    st0 = _json(capsys, ["cache", "status", "--json"])
    assert st0["n_files"] == 0 and st0["total_bytes"] == 0

    # Populate cache subdirectories alongside unrelated user data (simulating misconfigured ASSAY_CACHE_DIR)
    (cache_root / "resid_norms").mkdir(parents=True)
    (cache_root / "resid_norms" / "a.json").write_text('{"norms": [1.0]}', encoding="utf-8")
    (cache_root / "corpus").mkdir(parents=True)
    (cache_root / "corpus" / "sample.txt").write_text("hello world", encoding="utf-8")
    unrelated_file = cache_root / "user_notes.txt"
    unrelated_file.write_text("important user file", encoding="utf-8")
    unrelated_dir = cache_root / "other_project"
    unrelated_dir.mkdir()
    (unrelated_dir / "keep.dat").write_text("keep me", encoding="utf-8")

    st1 = _json(capsys, ["cache", "status", "--json"])
    assert st1["exists"] is True and st1["n_files"] == 2 and st1["total_bytes"] > 0
    assert set(st1["subdirs"]) == {"resid_norms", "corpus"}

    # Refuse clear without --yes -> exit 2, files intact
    _fails(capsys, ["cache", "clear"], "--yes", code=2)
    assert (cache_root / "resid_norms" / "a.json").is_file()

    # Nested junction/symlink inside resid_norms must refuse atomically (exit 2) without clearing resid_norms or corpus
    import os

    if os.name == "nt":
        import subprocess

        ext_target = tmp_path / "ext_target"
        ext_target.mkdir()
        (ext_target / "secret.txt").write_text("external data", encoding="utf-8")
        nested_junc = cache_root / "resid_norms" / "junc_escape"
        mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(nested_junc), str(ext_target)],
                            capture_output=True, text=True)
        if mk.returncode == 0:
            try:
                _fails(capsys, ["cache", "clear", "--yes"], "symlink/junction", code=2)
                assert (cache_root / "resid_norms" / "a.json").is_file()
                assert (cache_root / "corpus" / "sample.txt").is_file()
                assert (ext_target / "secret.txt").read_text(encoding="utf-8") == "external data"
            finally:
                os.rmdir(nested_junc)

    # Clear with --yes removes ONLY Assay's known cache subdirs, preserving unrelated files inside and outside
    cl = _json(capsys, ["cache", "clear", "--yes", "--json"])
    assert cl["cleared"] is True and cl["removed_files"] == 2 and cl["removed_dirs"] == 2
    assert set(cl["cleared_subdirs"]) == {"resid_norms", "corpus"}
    assert outside.read_text(encoding="utf-8") == "do not touch"
    assert unrelated_file.read_text(encoding="utf-8") == "important user file"
    assert (unrelated_dir / "keep.dat").read_text(encoding="utf-8") == "keep me"
    st2 = _json(capsys, ["cache", "status", "--json"])
    assert st2["n_files"] == 0 and st2["total_bytes"] == 0


def test_version_is_in_sync_everywhere():
    import tomllib
    from pathlib import Path

    import assay

    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    cff = [ln.split(":", 1)[1].strip().strip('"') for ln in (root / "CITATION.cff").read_text(encoding="utf-8")
           .splitlines() if ln.startswith("version:")]
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert pyproject["name"] == "assay" and pyproject["scripts"] == {"assay": "assay.cli:main"}
    assert assay.__version__ == pyproject["version"] == cff[0] == "0.7.0" and len(cff) == 1
    assert "## [0.7.0] - 2026-12-30" in changelog


def test_python_m_assay_entrypoint_runs_offline():
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(repo / "src"), os.environ.get("PYTHONPATH", "")]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    pr = subprocess.run(
        [sys.executable, "-m", "assay", "doctor", "--json"],
        capture_output=True,
        text=True,
        env=env,
        encoding="utf-8",
        timeout=60,
    )
    assert pr.returncode == 0, pr.stderr
    data = json.loads(pr.stdout)
    assert data["kind"] == "doctor" and data["ok"] is True


def test_tiny_flag_visible_in_model_command_help(capsys):
    for cmd in ("audit", "moe", "hybrid", "loop"):
        assert cli.main([cmd, "--help"]) == 0
        out = " ".join(capsys.readouterr().out.split())
        assert "--tiny" in out and "deterministic tiny random-weight model" in out, (cmd, out)


def test_doctor_json_flat_schema_and_strict_rfc8259(capsys, tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import assay

    cache_root = tmp_path / "doc_cache"
    monkeypatch.setenv("ASSAY_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    assert cli.main(["doctor", "--json"]) == 0
    raw = capsys.readouterr().out
    doc = json.loads(raw, parse_constant=lambda c: pytest.fail(f"non-RFC 8259 constant {c!r}"))
    expected_keys = {
        "python", "platform", "torch", "transformers", "cuda_available",
        "ram_gb", "offline_env", "cache_dir", "version", "families_count", "ok",
    }
    assert expected_keys <= set(doc)
    assert doc["ok"] is True and doc["version"] == assay.__version__
    assert isinstance(doc["python"], str) and isinstance(doc["platform"], str)
    assert isinstance(doc["torch"], str) and isinstance(doc["transformers"], str)
    assert isinstance(doc["cuda_available"], bool)
    assert isinstance(doc["ram_gb"], (int, float)) and doc["ram_gb"] > 0
    assert doc["offline_env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert doc["cache_dir"] == str(cache_root)
    assert isinstance(doc["families_count"], int) and doc["families_count"] == doc["families"]["count"]

    # Default human-readable doctor output remains intact
    assert cli.main(["doctor"]) == 0
    text_out = capsys.readouterr().out
    assert "Assay doctor: OK" in text_out and "platform:" in text_out

    # Subprocess python -m assay doctor --json exits 0 with identical strict JSON schema
    repo = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(repo / "src"), os.environ.get("PYTHONPATH", "")]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    pr = subprocess.run(
        [sys.executable, "-m", "assay", "doctor", "--json"],
        capture_output=True, text=True, env=env, encoding="utf-8", timeout=60,
    )
    assert pr.returncode == 0, pr.stderr
    sub_doc = json.loads(pr.stdout, parse_constant=lambda c: pytest.fail(f"non-RFC 8259 constant {c!r}"))
    assert expected_keys <= set(sub_doc) and sub_doc["ok"] is True
