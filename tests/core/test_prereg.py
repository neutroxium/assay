"""Tests for pre-registration integrity digests and provenance receipts (assay.core.prereg)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from assay.analysis.audit import audit_recipe, parse_recipe
from assay.core.prereg import (
    PREREG_SCHEMA_VERSION,
    PreregSpec,
    PreregVerification,
    canonical_recipe_info,
    infer_result_kind,
    load_prereg,
    provenance_receipt,
    save_prereg,
    verify_result_against_prereg,
)
from assay.core.testing import tiny_model


def _sample_spec(**overrides) -> PreregSpec:
    base = dict(
        verb="audit",
        model="Qwen/Qwen3-0.6B",
        model_revision="main",
        recipe="L1 N5 +1.0 L2 N9 -0.5",
        prompts=("Who are you?", "Tell me about rivers."),
        thresholds={"alpha": 0.05, "ood_warn_ratio": 1.0},
        n_controls=19,
        seed=7,
        notes="Frozen prior to running held-out prompts.",
        created_utc="2026-11-26T12:00:00Z",
    )
    base.update(overrides)
    return PreregSpec(**base)


def test_prereg_spec_canonical_sha256_is_deterministic_and_sensitive():
    s1 = _sample_spec()
    s2 = _sample_spec(thresholds={"ood_warn_ratio": 1.0, "alpha": 0.05})  # different dict insertion order
    assert s1.spec_sha256() == s2.spec_sha256()
    assert len(s1.spec_sha256()) == 64

    # Mutating any frozen field changes the SHA-256 digest
    for field, val in (
        ("verb", "phase_curve"),
        ("model", "Qwen/Qwen3-1.7B"),
        ("model_revision", "rev2"),
        ("recipe", "L1 N5 +1.1 L2 N9 -0.5"),
        ("prompts", ("Who are you?",)),
        ("thresholds", {"alpha": 0.1, "ood_warn_ratio": 1.0}),
        ("n_controls", 20),
        ("seed", 8),
        ("notes", "edited after seeing data"),
        ("created_utc", "2026-11-26T12:00:01Z"),
    ):
        alt = _sample_spec(**{field: val})
        assert alt.spec_sha256() != s1.spec_sha256(), field


def test_prereg_canonical_recipe_matches_audit_parse_recipe():
    for text in (
        "L1 N5 +1.0 L2 N9 -0.5",
        "L2N9-0.5 L1N5+1.0",
        "L1 N5 +0.5 L1 N5 +0.5",
        "Qwen/Qwen3-0.6B L10/N7757-2.5",
        "L0 N3 +",
    ):
        spec = parse_recipe(text)
        info = canonical_recipe_info(text)
        assert info is not None
        assert info == (spec.canonical_str, spec.sha256)

    # Non-recipe verify selector returns None cleanly
    assert canonical_recipe_info("L10 N5,9,12-15") is None


def test_prereg_atomic_save_load_and_tamper_detection(tmp_path: Path):
    spec = _sample_spec()
    p = tmp_path / "nested" / "prereg.json"
    saved = save_prereg(spec, p)
    assert saved == p and p.is_file()
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["schema_version"] == PREREG_SCHEMA_VERSION
    assert raw["spec_sha256"] == spec.spec_sha256()
    assert raw["recipe_canonical"] == "L1N5+1 L2N9-0.5"
    assert raw["recipe_sha256"] == parse_recipe(spec.recipe).sha256

    loaded = load_prereg(p)
    assert loaded == spec
    assert loaded.spec_sha256() == spec.spec_sha256()

    # Post-hoc tampering with a saved file is caught on load
    raw["seed"] = 999
    p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity failure"):
        load_prereg(p)

    # Deleting spec_sha256 after tampering must NOT bypass verification
    no_hash = dict(raw)
    no_hash.pop("spec_sha256")
    p.write_text(json.dumps(no_hash, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required spec_sha256"):
        load_prereg(p)

    # Uppercased hash, unknown extra keys, and mismatched derived recipe fields are rejected
    good_raw = spec.to_dict()
    for mutator in (
        lambda d: d.__setitem__("spec_sha256", d["spec_sha256"].upper()),
        lambda d: d.__setitem__("injected", "evil"),
        lambda d: d.__setitem__("recipe_canonical", "L99N0+1"),
        lambda d: d.__setitem__("recipe_sha256", "0" * 64),
    ):
        bad = dict(good_raw)
        mutator(bad)
        p.write_text(json.dumps(bad, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="integrity failure"):
            load_prereg(p)


def test_prereg_strict_validation_rejects_non_finite_and_malformed(tmp_path: Path):
    with pytest.raises(ValueError, match="unknown pre-registration verb"):
        _sample_spec(verb="bogus_verb")
    with pytest.raises(ValueError, match="model"):
        _sample_spec(model="   ")
    with pytest.raises(TypeError, match="bare string"):
        _sample_spec(prompts="Who are you?")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        _sample_spec(thresholds={"alpha": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        _sample_spec(thresholds={"nested": [1.0, math.inf]})
    with pytest.raises(ValueError, match="n_controls"):
        _sample_spec(n_controls=-1)
    with pytest.raises(ValueError, match="n_controls"):
        _sample_spec(n_controls=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        _sample_spec(seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ISO-8601 UTC"):
        _sample_spec(created_utc="not-a-date")
    with pytest.raises(ValueError, match="routed MoE"):
        _sample_spec(recipe="L1E2N3+1.0")

    # Non-RFC8259 NaN literal in file is rejected
    bad = tmp_path / "nan.json"
    bad.write_text('{"verb": "audit", "model": "tiny-qwen3", "thresholds": {"a": NaN}}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_prereg(bad)


def test_prereg_core_does_not_import_analysis():
    import ast

    src = (Path(__file__).resolve().parents[2] / "src" / "assay" / "core" / "prereg.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("assay.analysis")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("assay.analysis")


def test_verify_result_against_prereg_passes_and_catches_every_deviation(tmp_path: Path):
    h = tiny_model("qwen3", n_layers=3, d_model=32, d_mlp=64, dtype="float32")
    prompts = ("Who are you?", "Explain a compass.")
    res = audit_recipe(
        h,
        "L0 N3 +1.0 L2 N7 -0.5",
        prompts=prompts,
        n_controls=5,
        n_mixtures=5,
        run_position_split=False,
        seed=4,
    ).to_dict()
    assert infer_result_kind(res) == "audit"

    spec = PreregSpec(
        verb="audit",
        model=h.name,
        recipe="L2 N7 -0.5 L0 N3 +1.0",  # different input order, same canonical recipe & sha256
        prompts=prompts,
        thresholds={"ood_warn_ratio": 1.0},
        n_controls=4,  # result ran 5 >= 4
        seed=4,
        created_utc="2026-11-26T12:00:00Z",
    )
    prereg_path = save_prereg(spec, tmp_path / "prereg.json")
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(res, allow_nan=False), encoding="utf-8")

    v = verify_result_against_prereg(result_path, prereg_path)
    assert isinstance(v, PreregVerification)
    assert v.passed is True
    assert v.deviations == []
    assert v.spec_sha256 == spec.spec_sha256()
    assert v.checks["verb_kind"] and v.checks["model"] and v.checks["recipe_canonical"]
    assert v.checks["recipe_sha256"] and v.checks["seed"] and v.checks["n_controls"]
    assert v.checks["prompt_count"] and v.checks["prompts_exact"] and v.checks["thresholds"]

    # Every individual tamper / deviation is caught cleanly
    cases = [
        ("verb", lambda d: d.pop("dose_audit"), "verb"),
        ("model", lambda d: d.__setitem__("model", "other-model"), "model mismatch"),
        ("recipe_canon", lambda d: d["recipe"].__setitem__("canonical", "L0N3+2"), "recipe canonical mismatch"),
        ("recipe_sha", lambda d: d["recipe"].__setitem__("sha256", "0" * 64), "recipe sha256 mismatch"),
        ("seed", lambda d: d["settings"].__setitem__("seed", 99) or d["random_neuron_controls"].__setitem__("seed", 99), "seed mismatch"),
        ("n_controls", lambda d: d["random_neuron_controls"].__setitem__("n_controls", 2), "n_controls below"),
        ("prompt_count", lambda d: d["settings"].__setitem__("prompts", ["Who are you?"]), "prompt count mismatch"),
        ("prompt_text", lambda d: d["settings"].__setitem__("prompts", ["Who are you?", "Different prompt."]), "prompt texts differ"),
        ("threshold", lambda d: d["settings"].__setitem__("ood_warn_ratio", 2.5), "threshold 'ood_warn_ratio' mismatch"),
        ("missing_threshold", lambda d: d["settings"].pop("ood_warn_ratio"), "threshold 'ood_warn_ratio' missing"),
    ]
    for label, mutator, expected_msg in cases:
        tampered = json.loads(json.dumps(res))
        mutator(tampered)
        vt = verify_result_against_prereg(tampered, spec)
        assert vt.passed is False, label
        assert any(expected_msg in msg for msg in vt.deviations), (label, vt.deviations)


def test_provenance_receipt_is_deterministic_and_binds_exact_files(tmp_path: Path):
    import hashlib

    h = tiny_model("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    res = audit_recipe(
        h,
        "L0 N2 +1.0",
        prompts=("Who are you?",),
        n_controls=3,
        n_mixtures=3,
        run_position_split=False,
        seed=1,
    ).to_dict()
    spec = PreregSpec(
        verb="audit",
        model=h.name,
        recipe="L0 N2 +1.0",
        prompts=("Who are you?",),
        n_controls=3,
        seed=1,
        created_utc="2026-11-26T12:00:00Z",
    )
    p_pre = save_prereg(spec, tmp_path / "frozen.json")
    p_res = tmp_path / "run.json"
    p_res.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    r1 = provenance_receipt(p_pre, p_res)
    r2 = provenance_receipt(p_pre, p_res)
    assert r1 == r2
    assert r1["passed"] is True
    assert len(r1["receipt_sha256"]) == 64
    assert r1["prereg_file_sha256"] == hashlib.sha256(p_pre.read_bytes()).hexdigest()
    assert r1["result_file_sha256"] == hashlib.sha256(p_res.read_bytes()).hexdigest()
    assert r1["spec_sha256"] == spec.spec_sha256()
    json.dumps(r1, allow_nan=False)

    # Modifying even a single byte of the result changes result_file_sha256 and receipt_sha256
    p_res.write_text(json.dumps(res, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    r3 = provenance_receipt(p_pre, p_res)
    assert r3["result_canonical_sha256"] == r1["result_canonical_sha256"]
    assert r3["result_file_sha256"] != r1["result_file_sha256"]
    assert r3["receipt_sha256"] != r1["receipt_sha256"]


def test_prereg_cli_catches_tampered_prereg_file_with_exit_1(capsys, tmp_path: Path):
    from assay import cli

    pre = tmp_path / "pre.json"
    res = tmp_path / "res.json"
    spec = _sample_spec(model="tiny-qwen3", model_revision=None, prompts=("Who are you?",), n_controls=3, seed=0)
    save_prereg(spec, pre)
    res.write_text(json.dumps({"model": "tiny-qwen3"}), encoding="utf-8")

    # Tamper with frozen prereg file without updating spec_sha256
    data = json.loads(pre.read_text(encoding="utf-8"))
    data["n_controls"] = 1
    pre.write_text(json.dumps(data), encoding="utf-8")

    code = cli.main(["prereg", "check", str(pre), str(res)])
    err = capsys.readouterr().err
    assert code == 1 and "integrity failure" in err and "Traceback" not in err


def test_prereg_public_exports():
    import assay
    import assay.core

    for name in ("PreregSpec", "PreregVerification", "verify_result_against_prereg", "provenance_receipt"):
        assert name in assay.__all__ and name in assay.core.__all__
        assert getattr(assay, name) is getattr(assay.core, name)
    for name in ("save_prereg", "load_prereg"):
        assert name in assay.core.__all__ and getattr(assay.core, name) is not None


def test_prereg_all_14_verbs_pass_end_to_end_via_cli(capsys, tmp_path: Path):
    """Every one of the 14 PREREG_VERBS passes prereg create + prereg check on an honest CLI run."""
    from assay import cli
    from assay.core.prereg import PREREG_VERBS

    cases: list[tuple[str, list[str], list[str]]] = [
        ("audit", ["audit", "L1 N5 +1.0", "--tiny", "--no-position-split", "--n-controls", "1", "--n-mixtures", "1",
                   "--seed", "0"], ["--recipe", "L1 N5 +1.0", "--n-controls", "1", "--seed", "0"]),
        ("ablate", ["ablate", "L1 N5 +", "--tiny", "--n-controls", "1", "--seed", "0"],
         ["--n-controls", "1", "--seed", "0"]),
        ("steer", ["steer", "L1 N5 +1.0", "--tiny", "--max-new-tokens", "2"], []),
        ("phase_curve", ["phase", "curve", "L1 N5 +1.0", "--tiny", "--scales", "0,1", "--n-mixtures", "1",
                         "--seed", "0"], ["--recipe", "L1 N5 +1.0", "--n-controls", "1", "--seed", "0"]),
        ("phase_landscape", ["phase", "landscape", "L0 N1 +1", "L1 N2 -1", "--tiny", "--doses-a", "0,1",
                             "--doses-b", "0,1", "--n-controls", "1", "--seed", "0"],
         ["--n-controls", "1", "--seed", "0"]),
        ("interactions_coupled", ["interactions", "coupled", "--tiny", "--src-layer", "0", "--k", "3"], []),
        ("interactions_synergy", ["interactions", "synergy", "L0 N1 +1", "L1 N2 -1", "--tiny", "--n-controls", "1",
                                  "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("decompose", ["decompose", "--tiny", "--layer", "1", "--preset", "injection", "--k", "4",
                       "--n-rotations", "1", "--n-random", "1", "--gen-tokens", "2", "--seed", "0"],
         ["--n-controls", "1", "--seed", "0"]),
        ("oscilloscope", ["oscilloscope", "L1 N5 +", "--tiny", "--max-tokens", "12"], ["--recipe", "L1 N5 +"]),
        ("verify", ["verify", "L1 N5", "--tiny", "--n-controls", "1", "--seed", "0"],
         ["--recipe", "L1 N5", "--n-controls", "1", "--seed", "0"]),
        ("transplant", ["transplant", "--tiny", "--no-necessity", "--no-quartiles", "--no-neurons", "--no-recruitment",
                        "--n-controls", "1", "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("scan", ["scan", "--tiny", "--mode", "contrastive", "--layer", "1", "--preset", "factual_vs_math",
                  "--k", "3", "--n-perm", "1", "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("erasure", ["erase", "--tiny", "--layer", "1", "--preset", "factual_vs_math", "--n-controls", "1",
                     "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("trajectory", ["trajectory", "--tiny", "--text", "The cat sat on the mat."], []),
        ("patch", ["patch", "--tiny", "--mode", "circuit", "--preset", "arithmetic", "--k-heads", "2",
                   "--n-controls", "1", "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("features", ["features", "--tiny", "--mode", "lrh", "--layer", "1", "--preset", "factual_vs_math",
                      "--n-controls", "1", "--n-perm", "5", "--seed", "0"], ["--n-controls", "1", "--seed", "0"]),
        ("geometry", ["geometry", "--tiny", "--mode", "tuned-lens", "--n-perm", "1", "--seed", "0"],
         ["--n-controls", "1", "--seed", "0"]),
        ("hybrid", ["hybrid", "--tiny", "--mode", "state-transfer", "--n-controls", "1", "--seed", "0"],
         ["--mode", "state_transfer", "--n-controls", "1", "--seed", "0"]),
        ("loop", ["loop", "--tiny", "--mode", "persistence", "--n-controls", "1", "--seed", "0"],
         ["--mode", "persistence", "--n-controls", "1", "--seed", "0"]),
        ("moe", ["moe", "--tiny", "--mode", "knockout", "--layer", "0", "--experts", "0",
                 "--n-controls", "1", "--seed", "0"],
         ["--mode", "knockout", "--n-controls", "1", "--seed", "0"]),
    ]
    assert {v for v, _, _ in cases} == set(PREREG_VERBS)

    # Also test weight-space and outlier scan modes (default n_controls=0!) plus verify --n-controls 0, patch dla,
    # patch mediators, features sae, and deterministic geometry spectrum
    extra_cases = [
        ("scan_weight", "scan", ["scan", "--tiny", "--mode", "weight", "--layer", "1", "--k", "3"], []),
        ("scan_outliers", "scan", ["scan", "--tiny", "--mode", "outliers", "--layer", "1", "--k", "3",
                                   "--text", "The quick brown fox jumps."], []),
        ("verify_zero_ctl", "verify", ["verify", "L1 N5", "--tiny", "--n-controls", "0", "--seed", "0"],
         ["--recipe", "L1 N5 add 1", "--n-controls", "0", "--seed", "0"]),
        ("patch_dla", "patch", ["patch", "--tiny", "--mode", "dla", "--preset", "arithmetic"], ["--mode", "dla"]),
        ("patch_mediators", "patch", ["patch", "--tiny", "--mode", "mediators", "--preset", "arithmetic",
                                      "--k-heads", "2", "--n-controls", "1", "--seed", "0"],
         ["--mode", "mediators", "--n-controls", "1", "--seed", "0"]),
        ("features_sae", "features", ["features", "--tiny", "--mode", "sae", "--layer", "1", "--sae", "tiny",
                                      "--feature-idx", "0", "--n-controls", "1", "--n-mixtures", "1", "--seed", "0"],
         ["--mode", "sae", "--n-controls", "1", "--seed", "0"]),
        ("geometry_spectrum", "geometry", ["geometry", "--tiny", "--mode", "spectrum"], ["--mode", "spectrum"]),
        ("loop_geometry", "loop", ["loop", "--tiny", "--mode", "geometry", "--doses", "0.5,1.0",
                                   "--n-controls", "1", "--seed", "0"],
         ["--mode", "geometry", "--n-controls", "1", "--seed", "0"]),
        ("moe_routing", "moe", ["moe", "--tiny", "--mode", "routing"], ["--mode", "routing"]),
    ]

    for tag, verb, run_argv, pre_extra in [(v, v, a, e) for v, a, e in cases] + extra_cases:
        res_p = tmp_path / f"{tag}_res.json"
        pre_p = tmp_path / f"{tag}_pre.json"
        assert cli.main([*run_argv, "--json", "--out", str(res_p)]) == 0, tag
        capsys.readouterr()
        data = json.loads(res_p.read_text(encoding="utf-8"))
        model = data.get("model") or data.get("model_base")
        assert isinstance(model, str) and model, (tag, list(data.keys()))
        assert cli.main(["prereg", "create", "--verb", verb, "--model", model, *pre_extra, "--out", str(pre_p)]) == 0
        capsys.readouterr()
        rc = cli.main(["prereg", "check", str(pre_p), str(res_p), "--json"])
        out_txt = capsys.readouterr()
        assert rc == 0, (tag, out_txt.out, out_txt.err)
        rec = json.loads(out_txt.out)
        assert rec["passed"] is True and rec["deviations"] == [], (tag, rec)

    # Demanding n_controls > 0 on a deterministic null-free verb still fails cleanly (exit 1)
    bad_pre = tmp_path / "traj_bad_pre.json"
    traj_res = tmp_path / "trajectory_res.json"
    assert cli.main(["prereg", "create", "--verb", "trajectory", "--model", "tiny-qwen3-s0",
                     "--n-controls", "5", "--out", str(bad_pre)]) == 0
    capsys.readouterr()
    assert cli.main(["prereg", "check", str(bad_pre), str(traj_res)]) == 1
    capsys.readouterr()

    # Oscilloscope and verify catch wrong neuron selectors cleanly
    osc_wrong = tmp_path / "osc_wrong.json"
    assert cli.main(["prereg", "create", "--verb", "oscilloscope", "--model", "tiny-qwen3-s0",
                     "--recipe", "L1 N6 +", "--out", str(osc_wrong)]) == 0
    capsys.readouterr()
    assert cli.main(["prereg", "check", str(osc_wrong), str(tmp_path / "oscilloscope_res.json")]) == 1
    capsys.readouterr()

    # Oscilloscope missing or invalid pole must fail instead of defaulting to '+'
    osc_data = json.loads((tmp_path / "oscilloscope_res.json").read_text(encoding="utf-8"))
    osc_spec = PreregSpec(verb="oscilloscope", model=osc_data["model"], recipe="L1 N5 +", n_controls=0, seed=0)
    for bad_pole in (None, "neg"):
        bad_osc = dict(osc_data)
        if bad_pole is None:
            bad_osc.pop("pole", None)
        else:
            bad_osc["pole"] = bad_pole
        assert verify_result_against_prereg(bad_osc, osc_spec).passed is False

    ver_wrong = tmp_path / "ver_wrong.json"
    assert cli.main(["prereg", "create", "--verb", "verify", "--model", "tiny-qwen3-s0",
                     "--recipe", "L1 N6", "--n-controls", "1", "--seed", "0", "--out", str(ver_wrong)]) == 0
    capsys.readouterr()
    assert cli.main(["prereg", "check", str(ver_wrong), str(tmp_path / "verify_res.json")]) == 1
    capsys.readouterr()

    # Full verify procedure normalizes float formatting ('1.0' == '1')
    ver_data = json.loads((tmp_path / "verify_res.json").read_text(encoding="utf-8"))
    assert ver_data["mode"] == "add" and ver_data["value"] == 1.0
    ver_float_spec = PreregSpec(verb="verify", model=ver_data["model"], recipe="L1 N5 add 1.0", n_controls=1, seed=0)
    assert verify_result_against_prereg(ver_data, ver_float_spec).passed is True

    # Full-precision float64 verify value: ':g' rounding ('1.0000001' -> '1') must NOT hide value mismatches
    ver_prec_p = tmp_path / "verify_prec.json"
    assert cli.main(["verify", "L1 N5", "--tiny", "--mode", "add", "--value", "1.0000001", "--n-controls", "0",
                     "--seed", "0", "--json", "--out", str(ver_prec_p)]) == 0
    capsys.readouterr()
    ver_prec = json.loads(ver_prec_p.read_text(encoding="utf-8"))
    assert ver_prec["mode"] == "add" and ver_prec["value"] == pytest.approx(1.0000001, rel=0.0, abs=1e-15)
    assert verify_result_against_prereg(
        ver_prec,
        PreregSpec(verb="verify", model=ver_prec["model"], recipe="L1 N5 add 1.0000001", n_controls=0, seed=0),
    ).passed is True
    assert verify_result_against_prereg(
        ver_prec,
        PreregSpec(verb="verify", model=ver_prec["model"], recipe="L1 N5 add 1", n_controls=0, seed=0),
    ).passed is False
    assert verify_result_against_prereg(
        ver_data,
        PreregSpec(verb="verify", model=ver_data["model"], recipe="L1 N5 add 1.0000001", n_controls=1, seed=0),
    ).passed is False

    # Mean verify procedure records mode='mean', value=None
    ver_mean_p = tmp_path / "verify_mean.json"
    assert cli.main(["verify", "L1 N5", "--tiny", "--mode", "mean", "--n-controls", "0", "--seed", "0",
                     "--json", "--out", str(ver_mean_p)]) == 0
    capsys.readouterr()
    ver_mean = json.loads(ver_mean_p.read_text(encoding="utf-8"))
    assert ver_mean["mode"] == "mean" and ver_mean["value"] is None
    assert verify_result_against_prereg(
        ver_mean,
        PreregSpec(verb="verify", model=ver_mean["model"], recipe="L1 N5 mean", n_controls=0, seed=0),
    ).passed is True
    assert verify_result_against_prereg(
        ver_mean,
        PreregSpec(verb="verify", model=ver_mean["model"], recipe="L1 N5 add 1", n_controls=0, seed=0),
    ).passed is False

    # Oscilloscope always derives ref from (layer, neuron, pole) first, ignoring any hand-injected 'ref'
    for bad_pole in ("-", "neg", None):
        spoofed = dict(osc_data)
        spoofed["ref"] = "L1 N5 +"
        if bad_pole is None:
            spoofed.pop("pole", None)
        else:
            spoofed["pole"] = bad_pole
        assert verify_result_against_prereg(spoofed, osc_spec).passed is False, bad_pole

    # Audit n_mixtures below frozen n_controls floor is caught as a deviation
    audit_res_dict = json.loads((tmp_path / "audit_res.json").read_text(encoding="utf-8"))
    audit_res_dict["random_neuron_controls"]["n_controls"] = 19
    audit_res_dict["rotated_mixture_controls"]["n_mixtures"] = 1
    audit_spec = PreregSpec(verb="audit", model=audit_res_dict["model"], recipe="L1 N5 +1.0", n_controls=19, seed=0)
    chk_mix = verify_result_against_prereg(audit_res_dict, audit_spec)
    assert chk_mix.passed is False and any("n_controls below" in d for d in chk_mix.deviations)

    # 400-digit integer threshold in spec raises ValueError; in result JSON reports clean deviation (no OverflowError)
    with pytest.raises(ValueError, match="overflows float64"):
        PreregSpec(verb="audit", model="tiny-qwen3-s0", thresholds={"alpha": 10**400})
    spec_ok = PreregSpec(verb="audit", model=audit_res_dict["model"], recipe="L1 N5 +1.0",
                         n_controls=1, seed=0, thresholds={"alpha": 0.05})
    audit_huge = json.loads((tmp_path / "audit_res.json").read_text(encoding="utf-8"))
    audit_huge["alpha"] = 10**400
    chk_huge = verify_result_against_prereg(audit_huge, spec_ok)
    assert chk_huge.passed is False and any("threshold 'alpha' mismatch" in d for d in chk_huge.deviations)


def test_prereg_mode_binding_trajectory_tuned_lens_extract_prompts_and_default_n_controls(capsys, tmp_path: Path):
    import hashlib

    from assay import cli
    from assay.core.prereg import _extract_prompts

    # 1. `assay trajectory --tuned-lens` stamps kind="trajectory", trajectory_mode="tuned_lens"
    # and passes `assay prereg check` against `assay prereg create --verb trajectory` with 0 deviations!
    traj_tl_res = tmp_path / "traj_tl_res.json"
    traj_tl_pre = tmp_path / "traj_tl_pre.json"
    assert cli.main(["trajectory", "--tiny", "--tuned-lens", "--n-perm", "2", "--seed", "0",
                     "--json", "--out", str(traj_tl_res)]) == 0
    capsys.readouterr()
    traj_payload = json.loads(traj_tl_res.read_text(encoding="utf-8"))
    assert traj_payload["kind"] == "trajectory"
    assert traj_payload["trajectory_mode"] == "tuned_lens"
    assert cli.main(["prereg", "create", "--verb", "trajectory", "--model", traj_payload["model"],
                     "--out", str(traj_tl_pre)]) == 0
    capsys.readouterr()
    assert cli.main(["prereg", "check", str(traj_tl_pre), str(traj_tl_res), "--json"]) == 0
    rec_tl = json.loads(capsys.readouterr().out)
    assert rec_tl["passed"] is True and rec_tl["deviations"] == []

    # 2. Optional `mode` field on PreregSpec: omitted when None so existing spec_sha256 hashes stay bit-identical;
    # when set, `dla` spec passes on `dla` result and rejects `atp` result!
    legacy_spec = _sample_spec()
    assert legacy_spec.mode is None
    assert "mode" not in legacy_spec.canonical_payload()
    assert "mode" not in legacy_spec.to_dict()
    expected_legacy_json = json.dumps(
        {
            "schema_version": PREREG_SCHEMA_VERSION,
            "verb": legacy_spec.verb,
            "model": legacy_spec.model,
            "model_revision": legacy_spec.model_revision,
            "recipe": legacy_spec.recipe,
            "prompts": list(legacy_spec.prompts),
            "thresholds": legacy_spec.thresholds,
            "n_controls": legacy_spec.n_controls,
            "seed": legacy_spec.seed,
            "notes": legacy_spec.notes,
            "created_utc": legacy_spec.created_utc,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    assert legacy_spec.spec_sha256() == hashlib.sha256(expected_legacy_json.encode("utf-8")).hexdigest()

    dla_res_p = tmp_path / "patch_dla_mode.json"
    atp_res_p = tmp_path / "patch_atp_mode.json"
    dla_pre_p = tmp_path / "patch_dla_pre.json"
    assert cli.main(["patch", "--tiny", "--mode", "dla", "--preset", "arithmetic", "--json", "--out", str(dla_res_p)]) == 0
    capsys.readouterr()
    assert cli.main(["patch", "--tiny", "--mode", "atp", "--preset", "arithmetic", "--verify-top-k", "2",
                     "--n-controls", "1", "--seed", "0", "--json", "--out", str(atp_res_p)]) == 0
    capsys.readouterr()
    dla_data = json.loads(dla_res_p.read_text(encoding="utf-8"))
    atp_data = json.loads(atp_res_p.read_text(encoding="utf-8"))

    assert cli.main(["prereg", "create", "--verb", "patch", "--mode", "dla", "--model", dla_data["model"],
                     "--out", str(dla_pre_p)]) == 0
    capsys.readouterr()
    loaded_dla_spec = load_prereg(dla_pre_p)
    assert loaded_dla_spec.mode == "dla" and loaded_dla_spec.n_controls == 0
    assert verify_result_against_prereg(dla_data, loaded_dla_spec).passed is True
    v_atp_vs_dla = verify_result_against_prereg(atp_data, loaded_dla_spec)
    assert v_atp_vs_dla.passed is False
    assert v_atp_vs_dla.checks["mode"] is False
    assert any("mode mismatch" in d for d in v_atp_vs_dla.deviations)

    # 3. `_extract_prompts` recognizes n_target_texts, n_pos_eval + n_neg_eval (+ n_pos_train + n_neg_train), and n_eval_passages
    assert _extract_prompts({"n_target_texts": 5}) == (None, 5)
    assert _extract_prompts({"n_pos_eval": 3, "n_neg_eval": 4}) == (None, 7)
    assert _extract_prompts({"n_pos_train": 2, "n_neg_train": 2, "n_pos_eval": 3, "n_neg_eval": 3}) == (None, 10)
    assert _extract_prompts({"n_train_passages": 12, "n_eval_passages": 4}) == (None, 4)

    # Verify prompt-count checking through verify_result_against_prereg on those schemas
    sae_like = {"kind": "features", "features_mode": "sae", "model": "tiny-qwen3-s0", "n_controls": 2,
                "n_mixtures": 2, "seed": 0, "n_target_texts": 2}
    assert verify_result_against_prereg(
        sae_like, PreregSpec(verb="features", mode="sae", model="tiny-qwen3-s0", prompts=("p1", "p2"), n_controls=2, seed=0)
    ).passed is True
    assert verify_result_against_prereg(
        sae_like, PreregSpec(verb="features", mode="sae", model="tiny-qwen3-s0", prompts=("p1",), n_controls=2, seed=0)
    ).passed is False

    lrh_like = {"kind": "features", "features_mode": "lrh", "model": "tiny-qwen3-s0", "n_controls": 2, "n_perm": 5,
                "seed": 0, "n_pos_train": 2, "n_neg_train": 2, "n_pos_eval": 2, "n_neg_eval": 2}
    assert verify_result_against_prereg(
        lrh_like, PreregSpec(verb="features", mode="lrh", model="tiny-qwen3-s0",
                             prompts=tuple(f"p{i}" for i in range(8)), n_controls=2, seed=0)
    ).passed is True
    assert verify_result_against_prereg(
        lrh_like, PreregSpec(verb="features", mode="lrh", model="tiny-qwen3-s0",
                             prompts=tuple(f"e{i}" for i in range(4)), n_controls=2, seed=0)
    ).passed is True
    assert verify_result_against_prereg(
        lrh_like, PreregSpec(verb="features", mode="lrh", model="tiny-qwen3-s0",
                             prompts=tuple(f"bad{i}" for i in range(5)), n_controls=2, seed=0)
    ).passed is False

    assert verify_result_against_prereg(
        traj_payload,
        PreregSpec(verb="trajectory", mode="tuned-lens", model=traj_payload["model"],
                   prompts=tuple(f"ev{i}" for i in range(traj_payload["n_eval_passages"])), n_controls=2, seed=0),
    ).passed is True

    # 4. CLI default n_controls: patch & geometry default to 19 unless --mode is dla or spectrum (which default to 0)
    for verb, mode_arg, expected_nc in (
        ("patch", [], 19),
        ("patch", ["--mode", "circuit"], 19),
        ("patch", ["--mode", "atp"], 19),
        ("patch", ["--mode", "dla"], 0),
        ("geometry", [], 19),
        ("geometry", ["--mode", "align"], 19),
        ("geometry", ["--mode", "tuned-lens"], 19),
        ("geometry", ["--mode", "spectrum"], 0),
        ("trajectory", [], 0),
        ("trajectory", ["--mode", "tuned_lens"], 19),
        ("trajectory", ["--mode", "tuned-lens"], 19),
    ):
        assert cli.main(["prereg", "create", "--verb", verb, "--model", "tiny-qwen3-s0", *mode_arg, "--json"]) == 0
        created = json.loads(capsys.readouterr().out)
        assert created["n_controls"] == expected_nc, (verb, mode_arg, created)
        if mode_arg == ["--mode", "tuned-lens"]:
            assert created["mode"] == "tuned_lens"


def test_prereg_strict_value_equal_stochastic_seed_and_lrh_cli_defaults(capsys, tmp_path: Path):
    from assay import cli
    from assay.core.prereg import _strict_value_equal

    # 1. Recursive _strict_value_equal: bool != int, huge int != huge int + 1, huge int + 1 != float(huge int)
    assert _strict_value_equal(True, 1) is False
    assert _strict_value_equal(False, 0) is False
    assert _strict_value_equal([True], [1]) is False
    assert _strict_value_equal({"flag": True}, {"flag": 1}) is False
    assert _strict_value_equal(2**53, 2**53 + 1) is False
    assert _strict_value_equal(2**53 + 1, float(2**53)) is False
    assert _strict_value_equal(float(2**53), 2**53 + 1) is False
    assert _strict_value_equal(2**53, float(2**53)) is True
    assert _strict_value_equal([0.05, 1], [0.05, 1.0]) is True

    spec_thr = PreregSpec(
        verb="erasure",
        model="tiny-qwen3-s0",
        n_controls=2,
        seed=0,
        thresholds={"flag": True, "nested": [1], "big": 2**53 + 1},
    )
    base_res = {
        "kind": "erasure",
        "model": "tiny-qwen3-s0",
        "target_kl": 0.2,
        "control_target_kls": [0.1, 0.1],
        "n_controls": 2,
        "seed": 0,
        "flag": True,
        "nested": [1],
        "big": 2**53 + 1,
    }
    assert verify_result_against_prereg(base_res, spec_thr).passed is True
    for bad_patch in (
        {"flag": 1},
        {"nested": [True]},
        {"big": 2**53},
        {"big": float(2**53)},
    ):
        assert verify_result_against_prereg({**base_res, **bad_patch}, spec_thr).passed is False, bad_patch

    # 2. Stochastic modes must ALWAYS record seed (even when spec.seed is None or n_perm == 0) and n_perm/n_controls
    stochastic_payloads = [
        ("trajectory", "tuned_lens", {"kind": "trajectory", "trajectory_mode": "tuned_lens", "model": "m", "n_perm": 5}),
        ("features", "lrh", {"kind": "features", "features_mode": "lrh", "model": "m", "n_controls": 5, "n_perm": 5}),
        ("features", "compare", {"kind": "features", "features_mode": "compare", "model": "m", "n_controls": 5}),
        ("patch", "circuit", {"kind": "patch", "patch_mode": "circuit", "model": "m", "n_controls": 5}),
        ("patch", "mediators", {"kind": "patch", "patch_mode": "mediators", "model": "m", "n_controls": 5}),
        ("patch", "denoise", {"kind": "patch", "patch_mode": "denoise", "model": "m", "n_controls": 5}),
        ("patch", "noise", {"kind": "patch", "patch_mode": "noise", "model": "m", "n_controls": 5}),
        ("patch", "atp", {"kind": "patch", "patch_mode": "atp", "model": "m", "n_controls": 5}),
        ("geometry", "align", {"kind": "geometry", "geometry_mode": "align", "model_base": "m", "n_perm": 5}),
    ]
    for verb, mode, payload_no_seed in stochastic_payloads:
        sp = PreregSpec(verb=verb, mode=mode, model="m", n_controls=5, seed=None)
        v_no_seed = verify_result_against_prereg(payload_no_seed, sp)
        assert v_no_seed.passed is False and v_no_seed.checks["seed"] is False, (verb, mode)
        v_with_seed = verify_result_against_prereg({**payload_no_seed, "seed": 0}, sp)
        assert v_with_seed.passed is True, (verb, mode, v_with_seed.deviations)

    # LRH missing n_perm or trajectory tuned_lens missing n_perm fails n_controls check
    sp_lrh = PreregSpec(verb="features", mode="lrh", model="m", n_controls=5, seed=0)
    assert verify_result_against_prereg(
        {"kind": "features", "features_mode": "lrh", "model": "m", "n_controls": 5, "seed": 0},
        sp_lrh,
    ).passed is False
    sp_tl = PreregSpec(verb="trajectory", mode="tuned_lens", model="m", n_controls=5, seed=0)
    assert verify_result_against_prereg(
        {"kind": "trajectory", "trajectory_mode": "tuned_lens", "model": "m", "seed": 0},
        sp_tl,
    ).passed is False

    # 3. CLI default LRH budgets: omitting --n-controls and --n-perm runs 79 / 99 -> power_sufficient == True!
    assert cli.main(["features", "--tiny", "--mode", "lrh", "--preset", "factual_vs_math", "--layer", "1", "--json"]) == 0
    lrh_out = json.loads(capsys.readouterr().out)
    assert lrh_out["n_controls"] == 79 and lrh_out["n_perm"] == 99
    assert lrh_out["power_sufficient"] is True

    # Duplicate JSON key in prereg file is rejected cleanly
    dup_pre = tmp_path / "dup_prereg.json"
    dup_pre.write_text('{"verb": "steer", "verb": "audit", "model": "m"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_prereg(dup_pre)


def test_prereg_verifies_realized_control_counts_and_rejects_collapsed_pools_and_duplicate_threshold_keys(
    capsys, tmp_path: Path
):
    from assay import cli
    from assay.analysis.patching import discover_and_verify_circuit, get_patching_preset, mediator_interaction_audit

    # 2 layers x 4 heads = 8 total attention heads
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    ioi = get_patching_preset("ioi")
    clean = ioi["clean_prompts"][:8]
    corrupt = ioi["corrupt_prompts"][:8]
    targets = ioi["targets"][:8]
    foils = ioi["foils"][:8]

    spec_39 = PreregSpec(verb="patch", mode="circuit", model=h.name, n_controls=39, seed=0)

    # 1. Exhausted pool case: k_heads=8, n_controls=39 -> selects all 8 heads -> n_unique_null_circuits == 0 -> False!
    cir_all = discover_and_verify_circuit(
        h, clean, corrupt, targets, foils, k_heads=8, train_frac=0.5, n_controls=39, seed=0
    )
    assert cir_all.n_unique_null_circuits == 0
    assert cir_all.n_controls == 0 and cir_all.n_controls_requested == 39
    v_all = verify_result_against_prereg(cir_all.to_dict(), spec_39)
    assert v_all.passed is False and v_all.checks["n_controls"] is False
    # Even if a legacy/spoofed JSON payload left n_controls=39 while n_unique_null_circuits=0, verification still fails!
    spoofed_all = {**cir_all.to_dict(), "n_controls": 39}
    assert verify_result_against_prereg(spoofed_all, spec_39).passed is False

    # 2. Collapsed pool case: k_heads=1 on 4-head layer -> pool=3 < n_controls=39 -> False!
    cir_pool3 = discover_and_verify_circuit(
        h, clean, corrupt, targets, foils, k_heads=1, train_frac=0.5, n_controls=39, seed=0
    )
    assert cir_pool3.n_unique_null_circuits == 3
    assert cir_pool3.n_controls == 3 and cir_pool3.n_controls_requested == 39
    v_pool3 = verify_result_against_prereg(cir_pool3.to_dict(), spec_39)
    assert v_pool3.passed is False and v_pool3.checks["n_controls"] is False
    assert verify_result_against_prereg({**cir_pool3.to_dict(), "n_controls": 39}, spec_39).passed is False
    # Honest spec with n_controls=3 passes cleanly
    spec_3 = PreregSpec(verb="patch", mode="circuit", model=h.name, n_controls=3, seed=0)
    assert verify_result_against_prereg(cir_pool3.to_dict(), spec_3).passed is True

    # 3. Mediators collapsed pool (k_heads=8, n_controls=39 -> n_unique_null_circuits == 0) also fails prereg
    med_all = mediator_interaction_audit(
        h, clean, corrupt, targets, foils, heads=None, k_heads=8, train_frac=0.5, n_controls=39, seed=0
    )
    assert med_all.n_unique_null_circuits == 0 and med_all.n_controls == 0
    spec_med_39 = PreregSpec(verb="patch", mode="mediators", model=h.name, n_controls=39, seed=0)
    assert verify_result_against_prereg(med_all.to_dict(), spec_med_39).passed is False
    assert verify_result_against_prereg({**med_all.to_dict(), "n_controls": 39}, spec_med_39).passed is False

    # 4. Exploratory / degraded payloads (exploratory=True or all-None p_diag_cka) report 0 realized controls
    assert (
        verify_result_against_prereg(
            {"kind": "features", "features_mode": "lrh", "model": "m", "n_controls": 79, "n_perm": 99,
             "seed": 0, "exploratory": True},
            PreregSpec(verb="features", mode="lrh", model="m", n_controls=1, seed=0),
        ).passed
        is False
    )
    assert (
        verify_result_against_prereg(
            {"kind": "geometry", "geometry_mode": "align", "model_base": "m", "n_perm": 19, "seed": 0,
             "p_diag_cka": [None, None]},
            PreregSpec(verb="geometry", mode="align", model="m", n_controls=1, seed=0),
        ).passed
        is False
    )

    # 5. CLI --thresholds-json and --threshold reject duplicate JSON keys with non-zero exit (code 2)
    out_pre = tmp_path / "should_not_exist.json"
    rc_dup = cli.main([
        "prereg",
        "create",
        "--verb",
        "audit",
        "--model",
        "tiny-qwen3-s0",
        "--thresholds-json",
        '{"limits":{"a":0.05,"a":0.9}}',
        "--out",
        str(out_pre),
    ])
    err_dup = capsys.readouterr().err
    assert rc_dup != 0 and "duplicate JSON key" in err_dup and not out_pre.exists()

    rc_dup_item = cli.main([
        "prereg",
        "create",
        "--verb",
        "audit",
        "--model",
        "tiny-qwen3-s0",
        "--threshold",
        'limits={"a":0.05,"a":0.9}',
    ])
    err_item = capsys.readouterr().err
    assert rc_dup_item != 0 and "duplicate JSON key" in err_item


def test_prereg_moe_knockout_rejects_missing_nan_and_empty_freq_controls():
    from assay.analysis.moe import audit_moe_experts
    from assay.core.testing import tiny_moe_model

    # 1. Genuine 8-expert run (finite combinatorial pool C(8,1)-1 = 7 < n_controls=19) passes prereg cleanly
    h8 = tiny_moe_model(seed=0, n_layers=1, d_model=16, d_expert=32, num_experts=8, top_k=2)
    r8 = audit_moe_experts(h8, layer=0, experts=0, prompts=["Alpha beta.", "Gamma delta."], n_controls=19, seed=0)
    d8 = r8.to_dict()
    spec8 = PreregSpec(verb="moe", mode="knockout", model=d8["model"], n_controls=19, seed=0)
    assert verify_result_against_prereg(d8, spec8).passed is True

    # 2. Genuine 64-expert run (pool C(64,1)-1 = 63 >= n_controls=19) passes prereg cleanly
    h64 = tiny_moe_model(seed=0, n_layers=1, d_model=16, d_expert=16, num_experts=64, top_k=2)
    r64 = audit_moe_experts(h64, layer=0, experts=0, prompts=["Alpha beta.", "Gamma delta."], n_controls=19, seed=0)
    d64 = r64.to_dict()
    spec64 = PreregSpec(verb="moe", mode="knockout", model=d64["model"], n_controls=19, seed=0)
    assert len(d64["control_random_kls"]) == 19
    assert verify_result_against_prereg(d64, spec64).passed is True

    # 3. Missing control_random_kls rejected
    d_missing = dict(d64)
    d_missing.pop("control_random_kls")
    assert verify_result_against_prereg(d_missing, spec64).passed is False

    # 4. NaN / "nan" / bool-padded control_random_kls rejected
    for bad_val in (float("nan"), float("inf"), "nan", True, None):
        d_bad_r = dict(d64)
        d_bad_r["control_random_kls"] = [0.1] * 18 + [bad_val]
        assert verify_result_against_prereg(d_bad_r, spec64).passed is False, bad_val

    # 5. Mismatched n_unique_random_controls vs len(control_random_kls) rejected
    d_mismatch = {**d64, "n_unique_random_controls": 18}
    assert verify_result_against_prereg(d_mismatch, spec64).passed is False

    # 6. Emptied or truncated control_freq_kls when freq_pool_size > 0 and non-redundant rejected
    d_nonred = {
        **d64,
        "freq_pool_size": 10,
        "freq_null_redundant_with_random": False,
        "n_unique_freq_controls": 10,
        "control_freq_kls": [0.1] * 10,
    }
    assert verify_result_against_prereg(d_nonred, spec64).passed is True

    d_empty_freq = {**d_nonred, "n_unique_freq_controls": 0, "control_freq_kls": []}
    assert verify_result_against_prereg(d_empty_freq, spec64).passed is False

    d_trunc_freq = {**d_nonred, "n_unique_freq_controls": 4, "control_freq_kls": [0.1] * 4}
    assert verify_result_against_prereg(d_trunc_freq, spec64).passed is False

    d_nan_freq = {**d_nonred, "control_freq_kls": [0.1] * 9 + [float("nan")]}
    assert verify_result_against_prereg(d_nan_freq, spec64).passed is False
