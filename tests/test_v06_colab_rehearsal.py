"""Offline rehearsal, BF16 parity, wheel staging, and provenance tests for Assay v0.6.0 Colab suite."""

from __future__ import annotations

import ast
import base64
import gc
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import weakref
import zipfile
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import assay
from assay.core.prereg import PreregSpec

REPO = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = REPO / "scripts" / "v06_colab_study.py"
BUILDER_SCRIPT = REPO / "scripts" / "build_v06_colab_notebook.py"
NOTEBOOK_PATH = REPO / "notebooks" / "assay_v06_real_models_colab.ipynb"
PREREG_DOC = REPO / "docs" / "PREREG_V06_EMPIRICAL_BENCHMARK.md"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fast_compliant_runners(study_mod: Any, counter: dict[str, int] | None = None) -> dict[str, Any]:
    """Fast synthetic runners returning schema-compliant payloads matching prospective PreregSpec."""

    def _bump(name: str) -> None:
        if counter is not None:
            counter[name] = counter.get(name, 0) + 1

    def r1(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        _bump("study1_patching_circuits")
        if check_budget is not None:
            check_budget("s1.step")
        p = study_mod._resolve_study_params(
            "study1_patching_circuits",
            n_layers=h_target.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        return (
            {
                "kind": "patch",
                "patch_mode": "circuit",
                "model": h_target.name,
                "k_heads": p["k_heads"],
                "train_frac": p["train_frac"],
                "n_controls": p["n_controls"],
                "seed": seed,
                "p_sufficiency": 0.025,
                "p_necessity": 0.025,
                "compile_check": {"equal": True, "restored": True},
            },
            {"down_proj_compile_check": {"equal": True, "restored": True}, "presets": {}},
        )

    def r2(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        _bump("study2_lrh_4axis")
        if check_budget is not None:
            check_budget("s2.step")
        p = study_mod._resolve_study_params(
            "study2_lrh_4axis",
            n_layers=h_target.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        return (
            {
                "kind": "features",
                "features_mode": "lrh",
                "model": h_target.name,
                "layer": p["layers"][0],
                "dose": p["dose"],
                "train_frac": p["train_frac"],
                "alpha": p["alpha"],
                "n_controls": p["n_controls"],
                "n_perm": p["n_perm"],
                "seed": seed,
                "read_auroc": 0.91,
                "p_read_holm": 0.04,
                "p_erase_holm": 0.5,
                "p_steer_holm": 0.5,
                "p_cross_template_holm": 0.04,
                "lrh_dissociation": True,
            },
            {"layers": p["layers"], "presets": p["presets"], "grid": {}},
        )

    def r3(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        _bump("study3_basis_showdown")
        if check_budget is not None:
            check_budget("s3.step")
        p = study_mod._resolve_study_params(
            "study3_basis_showdown",
            n_layers=h_target.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        return (
            {
                "kind": "features",
                "features_mode": "compare",
                "model": h_target.name,
                "layer": p["layer"],
                "dose": p["dose"],
                "train_frac": p["train_frac"],
                "n_controls": p["n_controls"],
                "seed": seed,
                "best_by_heldout_auroc": "linear_probe",
                "best_by_erasure_selectivity": "linear_probe",
                "best_by_steering_kl": "native_mlp_neuron",
                "bases": [],
            },
            {"layer": p["layer"], "presets": p["presets"], "by_preset": {}},
        )

    def r4(h_base: Any, h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        _bump("study4_transplant_geometry")
        if check_budget is not None:
            check_budget("s4.step")
        p = study_mod._resolve_study_params(
            "study4_transplant_geometry",
            n_layers=h_base.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        return (
            {
                "kind": "transplant",
                "model_base": h_base.name,
                "model_target": h_target.name,
                "reference": {"kl_base_to_target": 0.42},
                "weight_diff": {},
                "components": {},
                "integrity": {"base_restored_bit_for_bit": True, "target_restored_bit_for_bit": True},
                "neuron_transplants": [],
                "settings": {
                    "k_fracs": p["k_fracs"],
                    "n_controls": p["n_controls"],
                    "run_layer_profile": p["run_layer_profile"],
                    "run_component_synergy": p["run_component_synergy"],
                    "run_procrustes": p["run_procrustes"],
                    "procrustes_layers": p["procrustes_layers"],
                    "procrustes_permutations": p["procrustes_permutations"],
                    "seed": seed,
                },
            },
            {"alignment_matrix": {"diag_debiased_cka": [0.95], "p_diag_cka_holm": [0.02]}},
        )

    def r5(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        _bump("study5_tuned_lens")
        if check_budget is not None:
            check_budget("s5.step")
        p = study_mod._resolve_study_params(
            "study5_tuned_lens",
            n_layers=h_target.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        return (
            {
                "kind": "geometry",
                "geometry_mode": "tuned_lens",
                "model": h_target.name,
                "ridge_alpha": p["ridge_alpha"],
                "n_perm": p["n_perm"],
                "seed": seed,
                "mean_kl_reduction": 0.15,
                "passes": True,
                "layers": [],
            },
            {"spectral_profile": {"layers": []}},
        )

    return {
        "study1_patching_circuits": r1,
        "study2_lrh_4axis": r2,
        "study3_basis_showdown": r3,
        "study4_transplant_geometry": r4,
        "study5_tuned_lens": r5,
    }


def test_v06_colab_rehearsal_all_5_studies_and_resume_bit_for_bit(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study")

    # 1. Full offline rehearsal runs all 5 real studies and verifies every provenance_receipt passes
    manifest = study.run_all(tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32")
    assert manifest["status"] == "ok"
    assert manifest["mode"] == "tiny_rehearsal"
    assert manifest["budget"]["cap_cu"] == 0.0
    assert manifest["budget"]["stop_cu"] == 0.0
    assert manifest["budget"]["rate_cu_per_hr"] == 0.0
    assert manifest["budget"]["max_wall_s"] == 300.0
    assert manifest["hardware"]["min_vram_gb"] == 20.0
    assert manifest["hardware"]["min_disk_gb"] == 25.0
    assert "free_out_disk_gb" in manifest["hardware"]
    assert "free_hub_cache_disk_gb" in manifest["hardware"]
    assert manifest["n_studies_completed"] == 5
    assert manifest["n_studies_failed"] == 0
    assert manifest["n_studies_resumed"] == 0
    assert len(manifest["studies"]) == 5
    assert all(row["status"] == "ok" and row["receipt_passed"] is True for row in manifest["studies"])
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "benchmark_report.md").is_file()
    assert (tmp_path / "manifest.json").is_file()

    report_md = (tmp_path / "benchmark_report.md").read_text(encoding="utf-8")
    assert "Key Empirical Metrics & Null Outcomes" in report_md
    assert "AUROC=" in report_md and "mean_KL_red=" in report_md

    before_hashes: dict[str, str] = {}
    for sname in study.STUDY_ORDER:
        run_id = f"tiny_qwen3__{sname}"
        for suffix in ("prereg", "result", "extras", "receipt"):
            fp = tmp_path / f"{run_id}_{suffix}.json"
            assert fp.is_file(), fp
            before_hashes[fp.name] = hashlib.sha256(fp.read_bytes()).hexdigest()
        receipt = json.loads((tmp_path / f"{run_id}_receipt.json").read_text(encoding="utf-8"))
        assert receipt["passed"] is True and receipt["deviations"] == []
        assert len(receipt["receipt_sha256"]) == 64
        assert receipt["extras_sha256"] == before_hashes[f"{run_id}_extras.json"]
        assert len(receipt["config_sha256"]) == 64
        assert isinstance(receipt["study_config"], dict)
        assert receipt["prospective_prereg_saved_utc"].endswith("Z")

    s1_res = json.loads((tmp_path / "tiny_qwen3__study1_patching_circuits_result.json").read_text(encoding="utf-8"))
    s1_ext = json.loads((tmp_path / "tiny_qwen3__study1_patching_circuits_extras.json").read_text(encoding="utf-8"))
    assert s1_res["compile_check"]["equal"] is True and s1_res["compile_check"]["restored"] is True
    assert s1_ext["down_proj_compile_check"]["equal"] is True and s1_ext["down_proj_compile_check"]["restored"] is True

    from assay import cli

    for sname in study.STUDY_ORDER:
        run_id = f"tiny_qwen3__{sname}"
        assert (
            cli.main([
                "prereg",
                "check",
                str(tmp_path / f"{run_id}_prereg.json"),
                str(tmp_path / f"{run_id}_result.json"),
                "--json",
            ])
            == 0
        )

    # 2. Identical parameters resume all 5 studies without modifying any study file bit-for-bit
    resumed = study.run_all(tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32")
    assert resumed["status"] == "ok"
    assert resumed["n_studies_completed"] == 5
    assert resumed["n_studies_resumed"] == 5
    assert all(row["status"] == "resumed" and row["receipt_passed"] is True for row in resumed["studies"])
    for fname, old_sha in before_hashes.items():
        assert hashlib.sha256((tmp_path / fname).read_bytes()).hexdigest() == old_sha, fname


def test_v06_bf16_tiny_model_parity_rehearsal_study1_and_study5():
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_bf16")
    h_base, h_target = assay.tiny_transplant_pair(
        "qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="bfloat16", seed=0
    )
    try:
        assert h_target.dtype == torch.bfloat16

        s1_primary, s1_extras = study._run_study1_patching_circuits(
            h_target, canary=True, tiny_rehearsal=True, seed=0
        )
        study._assert_no_nonfinite(s1_primary, "bf16_study1.primary")
        study._assert_no_nonfinite(s1_extras, "bf16_study1.extras")
        assert s1_primary["compile_check"]["equal"] is True
        assert s1_primary["compile_check"]["restored"] is True
        assert s1_extras["down_proj_compile_check"]["equal"] is True
        assert s1_extras["down_proj_compile_check"]["restored"] is True
        dla = s1_extras["presets"]["ioi"]["dla"]
        assert dla["reconstruction_max_abs_err"] >= 0.0

        s5_primary, s5_extras = study._run_study5_tuned_lens(
            h_target, canary=True, tiny_rehearsal=True, seed=0
        )
        study._assert_no_nonfinite(s5_primary, "bf16_study5.primary")
        study._assert_no_nonfinite(s5_extras, "bf16_study5.extras")
        assert s5_primary["dtype"] == "bfloat16"
        assert len(s5_extras["spectral_profile"]["layers"]) == 4
    finally:
        h_base.close()
        h_target.close()


def test_v06_notebook_env_prelude_compilation_and_fail_closed_pins():
    builder = _load_module(BUILDER_SCRIPT, "_build_v06_colab_notebook")
    assert NOTEBOOK_PATH.is_file(), NOTEBOOK_PATH
    assert PREREG_DOC.is_file(), PREREG_DOC

    raw = NOTEBOOK_PATH.read_bytes()
    rebuilt = builder.render_notebook_bytes(STUDY_SCRIPT)
    assert raw == rebuilt, "notebooks/assay_v06_real_models_colab.ipynb drifted from build_v06_colab_notebook.py"
    assert b"\r" not in raw, "CR bytes found in notebook"

    nb = json.loads(raw.decode("utf-8"))
    assert nb["nbformat"] == 4
    env_prelude = "import os\nos.environ['CANARY'] = '0'\n"
    code_sources: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        cell_src = "".join(cell["source"])
        assert "from __future__" not in cell_src, f"cell {idx} contains forbidden `from __future__`"
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], f"cell {idx} has non-empty outputs"
            assert cell["execution_count"] is None, f"cell {idx} has non-null execution_count"
            ast.parse(cell_src, filename=f"cell[{idx}]")
            compile(env_prelude + cell_src, f"cell[{idx}]+env_prelude", "exec")
            code_sources.append(cell_src)

    assert len(code_sources) == 5
    full_nb_code = "\n".join(code_sources)
    study_code = STUDY_SCRIPT.read_text(encoding="utf-8")
    expected_study_sha = hashlib.sha256(STUDY_SCRIPT.read_bytes()).hexdigest()
    expected_wheel_sha = hashlib.sha256(builder.build_wheel_bytes()).hexdigest()
    expected_src_sha = builder.compute_src_inventory_sha256()

    assert expected_study_sha in full_nb_code, "PINNED_STUDY_SHA256 missing from notebook"
    assert expected_wheel_sha in full_nb_code, "PINNED_WHEEL_SHA256 missing from notebook"
    assert expected_src_sha in full_nb_code, "PINNED_SRC_INVENTORY_SHA256 missing from notebook"
    assert "CAP_CU" in full_nb_code and "STOP_CU" in full_nb_code
    assert "git clone" not in full_nb_code, "unpinned git clone fallback must not appear in notebook"
    assert "google.colab.userdata" not in full_nb_code
    assert "google.colab.userdata" not in study_code
    assert "userdata.get" not in full_nb_code
    assert "userdata.get" not in study_code


def test_v06_deterministic_pep427_wheel_build_and_cli_emit(tmp_path: Path):
    builder = _load_module(BUILDER_SCRIPT, "_build_v06_colab_notebook_whl")
    w1 = builder.build_wheel_bytes()
    w2 = builder.build_wheel_bytes()
    assert w1 == w2, "build_wheel_bytes() must be strictly deterministic across invocations"

    wheel_sha = hashlib.sha256(w1).hexdigest()
    assert wheel_sha in NOTEBOOK_PATH.read_text(encoding="utf-8")

    staged_whl = tmp_path / "assay-0.6.0-py3-none-any.whl"
    assert builder.main(["--emit-wheel", str(staged_whl), "--check"]) == 0
    assert staged_whl.read_bytes() == w1

    expected_pkg_files = {
        fp.relative_to(REPO / "src").as_posix(): fp.read_bytes()
        for fp in (REPO / "src" / "assay").rglob("*")
        if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix.lower() not in (".pyc", ".pyo")
    }
    assert len(expected_pkg_files) >= 35

    with zipfile.ZipFile(io.BytesIO(w1), "r") as zf:
        names = set(zf.namelist())
        dist_info = "assay-0.6.0.dist-info"
        for req in ("METADATA", "WHEEL", "entry_points.txt", "RECORD"):
            assert f"{dist_info}/{req}" in names

        for zinfo in zf.infolist():
            assert zinfo.date_time == (2026, 1, 1, 0, 0, 0)
            assert zinfo.external_attr == (0o644 << 16)

        for rel_posix, disk_bytes in expected_pkg_files.items():
            assert rel_posix in names, f"missing package file in wheel: {rel_posix}"
            assert zf.read(rel_posix) == disk_bytes

        wheel_meta = zf.read(f"{dist_info}/WHEEL").decode("utf-8")
        assert "Wheel-Version: 1.0" in wheel_meta
        assert "Root-Is-Purelib: true" in wheel_meta
        assert "Tag: py3-none-any" in wheel_meta

        ep_txt = zf.read(f"{dist_info}/entry_points.txt").decode("utf-8")
        assert "assay = assay.cli:main" in ep_txt

        record_lines = zf.read(f"{dist_info}/RECORD").decode("utf-8").strip().splitlines()
        assert len(record_lines) == len(names)
        for line in record_lines:
            arc, digest_col, size_col = line.split(",")
            if arc == f"{dist_info}/RECORD":
                assert digest_col == "" and size_col == ""
            else:
                payload = zf.read(arc)
                exp_b64 = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
                assert digest_col == f"sha256={exp_b64}"
                assert int(size_col) == len(payload)


def test_v06_model_handle_close_and_release_models_weakref_gc(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_gc")

    # 1. Direct weakref test proving _release_models breaks ModelHandle._state_hook cycles
    h_base, h_target = assay.tiny_transplant_pair("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    _ = h_base.forward(["Alpha beta"])
    _ = h_target.forward(["Gamma delta"])
    ref_base = weakref.ref(h_base.model)
    ref_target = weakref.ref(h_target.model)
    assert ref_base() is not None and ref_target() is not None

    study._release_models(h_base, h_target)
    h_base = None
    h_target = None
    gc.collect()
    assert ref_base() is None, "Base nn.Module leaked after _release_models"
    assert ref_target() is None, "Target nn.Module leaked after _release_models"

    # 2. Prove run_all closes & frees h_base immediately after Study 4 before Study 5 executes
    runners = _make_fast_compliant_runners(study)
    captured: dict[str, Any] = {}
    orig_r4 = runners["study4_transplant_geometry"]
    orig_r5 = runners["study5_tuned_lens"]

    def spy_r4(hb: Any, ht: Any, **kw: Any):
        captured["base_ref"] = weakref.ref(hb.model)
        return orig_r4(hb, ht, **kw)

    def spy_r5(ht: Any, **kw: Any):
        gc.collect()
        captured["base_alive_in_study5"] = captured["base_ref"]() is not None
        return orig_r5(ht, **kw)

    runners["study4_transplant_geometry"] = spy_r4
    runners["study5_tuned_lens"] = spy_r5
    manifest = study.run_all(
        tmp_path,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        study_runners=runners,
    )
    assert manifest["status"] == "ok"
    assert captured["base_alive_in_study5"] is False


def test_v06_genuine_prospective_prereg_frozen_before_runner_executes(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_prospective")
    base_runners = _make_fast_compliant_runners(study)
    pre_exec_hashes: dict[str, str] = {}

    def _wrap(sname: str, fn: Any):
        def _spy(*args: Any, **kw: Any):
            run_id = f"tiny_qwen3__{sname}"
            prereg_p = tmp_path / f"{run_id}_prereg.json"
            result_p = tmp_path / f"{run_id}_result.json"
            assert prereg_p.is_file(), f"{prereg_p} was NOT prospectively saved before {sname} ran!"
            assert not result_p.is_file(), f"{result_p} should not exist before {sname} returns!"
            loaded = PreregSpec.load(prereg_p)
            assert len(loaded.spec_sha256()) == 64
            pre_exec_hashes[sname] = hashlib.sha256(prereg_p.read_bytes()).hexdigest()
            return fn(*args, **kw)

        return _spy

    spy_runners = {sname: _wrap(sname, fn) for sname, fn in base_runners.items()}
    manifest = study.run_all(
        tmp_path,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        study_runners=spy_runners,
    )
    assert manifest["status"] == "ok"
    assert len(pre_exec_hashes) == 5
    for sname, pre_sha in pre_exec_hashes.items():
        post_sha = hashlib.sha256((tmp_path / f"tiny_qwen3__{sname}_prereg.json").read_bytes()).hexdigest()
        assert post_sha == pre_sha, f"{sname} overwrote prospective prereg.json post-hoc!"


def test_v06_parameter_bound_resume_invalidation_and_clean_reexecution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_resume")
    counts: dict[str, int] = {}
    runners = _make_fast_compliant_runners(study, counts)

    # 1. Initial run (seed=0, canary=True)
    m1 = study.run_all(
        tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    assert m1["status"] == "ok" and m1["n_studies_resumed"] == 0
    assert sum(counts.values()) == 5

    # 2. Identical config resumes cleanly without executing any runner
    counts.clear()
    m2 = study.run_all(
        tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    assert m2["status"] == "ok" and m2["n_studies_resumed"] == 5
    assert sum(counts.values()) == 0

    # 3. Changing seed (0 -> 1) invalidates resume and re-executes all 5 studies cleanly
    counts.clear()
    m3 = study.run_all(
        tmp_path, canary=True, tiny_rehearsal=True, seed=1, dtype="float32", study_runners=runners
    )
    assert m3["status"] == "ok" and m3["n_studies_resumed"] == 0 and m3["n_studies_completed"] == 5
    assert sum(counts.values()) == 5

    # 4. Changing mode (canary=True -> canary=False) invalidates resume and re-executes all 5 studies
    counts.clear()
    m4 = study.run_all(
        tmp_path, canary=False, tiny_rehearsal=True, seed=1, dtype="float32", study_runners=runners
    )
    assert m4["status"] == "ok" and m4["n_studies_resumed"] == 0 and m4["n_studies_completed"] == 5
    assert sum(counts.values()) == 5

    # 5. Deleting extras.json invalidates ONLY that study while resuming the other 4
    counts.clear()
    (tmp_path / "tiny_qwen3__study2_lrh_4axis_extras.json").unlink()
    m5 = study.run_all(
        tmp_path, canary=False, tiny_rehearsal=True, seed=1, dtype="float32", study_runners=runners
    )
    assert m5["status"] == "ok" and m5["n_studies_resumed"] == 4 and m5["n_studies_completed"] == 5
    assert counts == {"study2_lrh_4axis": 1}

    # 6. HF commit SHA drift invalidates live-mode resume
    live_dir = tmp_path / "live_rev_drift"
    sha_state = {"rev": "a" * 40}
    monkeypatch.setattr(study, "preflight_hardware", lambda *a, **k: {"cuda_available": True, "vram_gb": 24.0})
    monkeypatch.setattr(study, "resolve_hf_sha", lambda repo_id: sha_state["rev"])

    def _fake_load(repo_id: str, **kw: Any):
        b, t = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=32, d_mlp=64, dtype="float32", seed=0)
        if "Base" in repo_id:
            t.close()
            b.name = repo_id
            return b
        b.close()
        t.name = repo_id
        return t

    monkeypatch.setattr(assay, "load_model", _fake_load)
    counts.clear()
    ml1 = study.run_all(
        live_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        dtype="float32",
        clear_hf_cache_between_pairs=False,
        study_runners=runners,
    )
    assert ml1["status"] == "ok" and ml1["n_studies_resumed"] == 0 and sum(counts.values()) == 5

    counts.clear()
    ml2 = study.run_all(
        live_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        dtype="float32",
        clear_hf_cache_between_pairs=False,
        study_runners=runners,
    )
    assert ml2["status"] == "ok" and ml2["n_studies_resumed"] == 5 and sum(counts.values()) == 0

    sha_state["rev"] = "b" * 40
    counts.clear()
    ml3 = study.run_all(
        live_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        dtype="float32",
        clear_hf_cache_between_pairs=False,
        study_runners=runners,
    )
    assert ml3["status"] == "ok" and ml3["n_studies_resumed"] == 0 and sum(counts.values()) == 5


def test_v06_colab_error_isolation_and_load_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_err")

    # 1. Mid-suite study failure preserves all other 4 studies
    runners = _make_fast_compliant_runners(study)

    def boom(*args: Any, **kwargs: Any):
        raise RuntimeError("planted failure in study3")

    runners["study3_basis_showdown"] = boom
    manifest = study.run_all(
        tmp_path / "study_boom",
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        study_runners=runners,
    )
    assert manifest["status"] == "partial_error"
    assert manifest["n_studies_completed"] == 4
    assert manifest["n_studies_failed"] == 1
    assert manifest["errors"][0]["study"] == "study3_basis_showdown"
    for sname in ("study1_patching_circuits", "study2_lrh_4axis", "study4_transplant_geometry", "study5_tuned_lens"):
        rec = json.loads(
            (tmp_path / "study_boom" / f"tiny_qwen3__{sname}_receipt.json").read_text(encoding="utf-8")
        )
        assert rec["passed"] is True

    # 2. Pair-level resolve_hf_sha failure is isolated and emits summary, report, and manifest
    monkeypatch.setattr(study, "preflight_hardware", lambda *a, **k: {"cuda_available": True, "vram_gb": 24.0})
    monkeypatch.setattr(
        study, "resolve_hf_sha", lambda repo_id: (_ for _ in ()).throw(ConnectionError("hub offline"))
    )
    sha_dir = tmp_path / "sha_fail"
    m_sha = study.run_all(
        sha_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        clear_hf_cache_between_pairs=False,
        study_runners=_make_fast_compliant_runners(study),
    )
    assert m_sha["status"] == "partial_error"
    assert m_sha["n_studies_failed"] == 5
    assert m_sha["errors"][0]["study"] == "resolve_hf_sha"
    assert (sha_dir / "summary.json").is_file()
    assert (sha_dir / "benchmark_report.md").is_file()
    assert (sha_dir / "manifest.json").is_file()

    # 3. Target model load OOM is isolated and emits summary, report, and manifest
    monkeypatch.setattr(study, "resolve_hf_sha", lambda repo_id: "c" * 40)
    monkeypatch.setattr(
        assay, "load_model", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory target"))
    )
    tgt_dir = tmp_path / "target_oom"
    m_tgt = study.run_all(
        tgt_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        clear_hf_cache_between_pairs=False,
        study_runners=_make_fast_compliant_runners(study),
    )
    assert m_tgt["status"] == "partial_error"
    assert m_tgt["n_studies_failed"] == 5
    assert m_tgt["errors"][0]["study"] == "load_target"
    assert (tgt_dir / "summary.json").is_file()
    assert (tgt_dir / "benchmark_report.md").is_file()
    assert (tgt_dir / "manifest.json").is_file()

    # 4. Study-4 Base model load OOM fails ONLY Study 4 while Studies 1, 2, 3 AND Study 5 succeed!
    def _load_target_ok_base_oom(repo_id: str, **kw: Any):
        if "Base" in repo_id:
            raise RuntimeError("CUDA out of memory loading h_base")
        b, t = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=32, d_mlp=64, dtype="float32", seed=0)
        b.close()
        t.name = repo_id
        return t

    monkeypatch.setattr(assay, "load_model", _load_target_ok_base_oom)
    base_oom_dir = tmp_path / "base_oom"
    m_base = study.run_all(
        base_oom_dir,
        canary=True,
        tiny_rehearsal=False,
        seed=0,
        dtype="float32",
        clear_hf_cache_between_pairs=False,
        study_runners=_make_fast_compliant_runners(study),
    )
    assert m_base["status"] == "partial_error"
    assert m_base["n_studies_completed"] == 4
    assert m_base["n_studies_failed"] == 1
    statuses = {row["study"]: row["status"] for row in m_base["studies"]}
    assert statuses == {
        "study1_patching_circuits": "ok",
        "study2_lrh_4axis": "ok",
        "study3_basis_showdown": "ok",
        "study4_transplant_geometry": "error",
        "study5_tuned_lens": "ok",
    }
    assert (base_oom_dir / "summary.json").is_file()
    assert (base_oom_dir / "benchmark_report.md").is_file()
    assert (base_oom_dir / "manifest.json").is_file()


def test_v06_colab_budget_enforcement_mid_study_and_final_overrun(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_budget")

    # 1. Inter-study budget stop after Study 1 completes
    now_a = {"t": 0.0}
    runners_a = _make_fast_compliant_runners(study)
    orig_a1 = runners_a["study1_patching_circuits"]

    def a1_then_jump(*args: Any, **kw: Any):
        res = orig_a1(*args, **kw)
        now_a["t"] = 360.0  # 1.5 CU at 15 CU/hr >= stop_cu=0.8
        return res

    runners_a["study1_patching_circuits"] = a1_then_jump
    m_inter = study.run_all(
        tmp_path / "inter_stop",
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        stop_cu=0.8,
        cap_cu=1.0,
        rate_cu_per_hr=15.0,
        clock=lambda: now_a["t"],
        study_runners=runners_a,
    )
    assert m_inter["status"] == "stopped_budget"
    assert m_inter["n_studies_completed"] == 1
    assert m_inter["n_studies_skipped_budget"] == 4

    # 2. Mid-study check_budget abort inside Study 2 raises _BudgetExceededError cleanly
    now_b = {"t": 0.0}
    runners_b = _make_fast_compliant_runners(study)

    def s2_mid_abort(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        check_budget("s2.phase1")
        now_b["t"] = 250.0  # 250/3600 * 15 = 1.0417 CU >= stop_cu=0.8
        check_budget("s2.phase2_must_abort")
        raise AssertionError("check_budget should have raised _BudgetExceededError")

    runners_b["study2_lrh_4axis"] = s2_mid_abort
    mid_dir = tmp_path / "mid_stop"
    m_mid = study.run_all(
        mid_dir,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        stop_cu=0.8,
        cap_cu=1.0,
        rate_cu_per_hr=15.0,
        clock=lambda: now_b["t"],
        study_runners=runners_b,
    )
    assert m_mid["status"] == "stopped_budget"
    assert m_mid["n_studies_completed"] == 1
    assert m_mid["n_studies_failed"] == 0
    assert m_mid["n_studies_skipped_budget"] == 4
    assert not (mid_dir / "tiny_qwen3__study2_lrh_4axis_prereg.json").exists()

    # 3. Final-study overrun past cap_cu / max_wall_s reconciles final status to "stopped_budget" (never "ok")
    now_c = {"t": 0.0}
    runners_c = _make_fast_compliant_runners(study)
    orig_c5 = runners_c["study5_tuned_lens"]

    def s5_overrun_tail(*args: Any, **kw: Any):
        res = orig_c5(*args, **kw)
        now_c["t"] = 310.0  # > max_wall_s=300.0 and > cap_cu=1.0 at 15 CU/hr
        return res

    runners_c["study5_tuned_lens"] = s5_overrun_tail
    fin_dir = tmp_path / "final_overrun"
    m_fin = study.run_all(
        fin_dir,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        stop_cu=0.8,
        cap_cu=1.0,
        max_wall_s=300.0,
        rate_cu_per_hr=15.0,
        clock=lambda: now_c["t"],
        study_runners=runners_c,
    )
    assert m_fin["status"] == "stopped_budget"
    assert m_fin["n_studies_completed"] == 5
    disk_summary = json.loads((fin_dir / "summary.json").read_text(encoding="utf-8"))
    disk_manifest = json.loads((fin_dir / "manifest.json").read_text(encoding="utf-8"))
    assert disk_summary["status"] == "stopped_budget"
    assert disk_manifest["status"] == "stopped_budget"


def test_v06_preflight_hardware_vram_and_dual_disk_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_hw")
    du_tuple = namedtuple("usage", ["total", "used", "free"])
    gb = int(1024 ** 3)

    # Mock CUDA GPU: 15 GB T4 MUST be blocked by MIN_VRAM_GB = 20.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="Tesla T4", total_memory=15 * gb),
    )
    with pytest.raises(RuntimeError, match="MIN_VRAM_GB=20.0"):
        study.preflight_hardware(tmp_path / "out_t4", require_gpu=True)

    # Mock 24 GB L4 GPU, then test low disk on HF_HUB_CACHE even when out_dir has 100 GB free
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA L4", total_memory=24 * gb),
    )
    fake_hub = tmp_path / "hf_hub_low_disk"
    fake_hub.mkdir(parents=True)
    out_ok = tmp_path / "out_ plenty"
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hub))
    monkeypatch.delenv("ASSAY_HF_HOME", raising=False)

    def _fake_disk_usage(p: Any):
        ps = str(Path(p).resolve())
        if str(fake_hub.resolve()) in ps:
            return du_tuple(100 * gb, 90 * gb, 10 * gb)
        return du_tuple(100 * gb, 20 * gb, 80 * gb)

    monkeypatch.setattr(shutil, "disk_usage", _fake_disk_usage)
    with pytest.raises(RuntimeError, match="HF hub cache"):
        study.preflight_hardware(out_ok, require_gpu=True)


def test_v06_holm_statistical_reachability_invariants_full_mode_28_layers():
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_holm")

    assert study.MIN_VRAM_GB == 20.0
    assert study.MIN_DISK_GB == 25.0
    assert study.RATE_CU_PER_HR == {
        "L4": 4.8,
        "A100": 7.5,
        "G4": 16.84,
        "B200": 16.84,
        "BLACKWELL": 16.84,
        "DEFAULT": 15.0,
    }
    assert study._anchor_layers(28, 7) == [0, 4, 9, 14, 18, 22, 27]
    assert study._anchor_layers(27, 7) == [0, 4, 9, 13, 17, 22, 26]
    assert len(study._anchor_layers(28, 7)) == 7
    assert len(study._anchor_layers(27, 7)) == 7

    n_layers = 28
    alpha = 0.05

    # Study 1: circuit discovery (m=1 primary, or m=2 co-primary sufficiency+necessity)
    p1 = study._resolve_study_params(
        "study1_patching_circuits", n_layers=n_layers, canary=False, tiny_rehearsal=False
    )
    assert p1["k_heads"] == 4 and p1["k_heads_mediators"] == 3 and p1["verify_top_k"] == 6
    assert p1["n_controls"] == 39
    assert 1 / (p1["n_controls"] + 1) <= alpha
    assert 2 / (p1["n_controls"] + 1) <= alpha

    # Study 2: 4-axis LRH (m=4 across READ, ERASE, STEER, CROSS-TEMPLATE)
    p2 = study._resolve_study_params(
        "study2_lrh_4axis", n_layers=n_layers, canary=False, tiny_rehearsal=False
    )
    assert p2["n_perm"] == 99 and p2["n_controls"] == 79
    assert 4 / (p2["n_perm"] + 1) <= alpha
    assert 4 / (p2["n_controls"] + 1) <= alpha

    # Study 3: 3-way basis showdown (m=3 across linear_probe, native_mlp_neuron, fastica)
    p3 = study._resolve_study_params(
        "study3_basis_showdown", n_layers=n_layers, canary=False, tiny_rehearsal=False
    )
    assert p3["n_controls"] == 59 and p3["n_ica"] == 8
    assert 3 / (p3["n_controls"] + 1) <= alpha

    # Study 4: 4 neuron-transplant fractions + 7 Procrustes anchors + 28-layer diagonal CKA
    p4 = study._resolve_study_params(
        "study4_transplant_geometry", n_layers=n_layers, canary=False, tiny_rehearsal=False
    )
    assert len(p4["k_fracs"]) == 4 and p4["n_controls"] == 79
    assert len(p4["k_fracs"]) / (p4["n_controls"] + 1) <= alpha
    assert len(p4["procrustes_layers"]) == 7 and p4["procrustes_permutations"] == 139
    assert len(p4["procrustes_layers"]) / (p4["procrustes_permutations"] + 1) <= alpha
    assert p4["n_perm_cka"] == 599
    assert n_layers / (p4["n_perm_cka"] + 1) <= alpha

    # Study 5: 7 intermediate Tuned Lens anchors + all 28 spectral layers
    p5 = study._resolve_study_params(
        "study5_tuned_lens", n_layers=n_layers, canary=False, tiny_rehearsal=False
    )
    assert len(p5["tuned_lens_layers"]) == 7 and p5["n_perm"] == 139
    assert len(p5["tuned_lens_layers"]) / (p5["n_perm"] + 1) <= alpha
    assert len(p5["spectral_layers"]) == n_layers


def test_v06_notebook_cell2_runtime_fail_closed_on_tampered_or_missing_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell1_src, cell2_src = code_cells[0], code_cells[1]

    empty_cwd = tmp_path / "isolated_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    monkeypatch.setenv("ASSAY_REPO_DIR", str(tmp_path / "no_repo"))

    # 1. Tampered study driver fails closed immediately
    bad_driver = tmp_path / "bad_study.py"
    bad_driver.write_text("# tampered\n", encoding="utf-8")
    monkeypatch.setenv("ASSAY_STUDY_PATH", str(bad_driver))
    monkeypatch.delenv("ASSAY_WHEEL_PATH", raising=False)
    ns1: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns1)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED SHA-256 MISMATCH"):
        exec(compile(cell2_src, "cell2", "exec"), ns1)

    # 2. Valid driver + tampered wheel fails closed before pip runs
    monkeypatch.setenv("ASSAY_STUDY_PATH", str(STUDY_SCRIPT))
    bad_whl = tmp_path / "assay-0.6.0-py3-none-any.whl"
    bad_whl.write_bytes(b"tampered-wheel-bytes")
    monkeypatch.setenv("ASSAY_WHEEL_PATH", str(bad_whl))
    ns2: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns2)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED WHEEL SHA-256 MISMATCH"):
        exec(compile(cell2_src, "cell2", "exec"), ns2)

    # 3. Valid driver + missing wheel + missing local checkout fails closed (no remote clone)
    monkeypatch.delenv("ASSAY_WHEEL_PATH", raising=False)
    ns3: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns3)
    with pytest.raises(RuntimeError, match="Immutable Assay v0.6.0 package missing"):
        exec(compile(cell2_src, "cell2", "exec"), ns3)
