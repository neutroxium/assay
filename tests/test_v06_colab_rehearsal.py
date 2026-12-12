"""Offline rehearsal and integrity tests for the Assay v0.6.0 Colab GPU benchmark suite."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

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


def test_v06_colab_rehearsal_all_5_studies_and_resume_bit_for_bit(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study")

    # 1. Full offline rehearsal runs all 5 studies and verifies every provenance_receipt passes
    manifest = study.run_all(tmp_path, canary=True, tiny_rehearsal=True, seed=0)
    assert manifest["status"] == "ok"
    assert manifest["mode"] == "tiny_rehearsal"
    assert manifest["n_studies_completed"] == 5
    assert manifest["n_studies_failed"] == 0
    assert manifest["n_studies_resumed"] == 0
    assert len(manifest["studies"]) == 5
    assert all(row["status"] == "ok" and row["receipt_passed"] is True for row in manifest["studies"])
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "benchmark_report.md").is_file()
    assert (tmp_path / "manifest.json").is_file()

    # Check every study emitted prereg, result, extras, and a passing provenance receipt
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

    # Study 1 verified both o_proj and down_proj compiled parity + bit-for-bit restoration
    s1_res = json.loads((tmp_path / "tiny_qwen3__study1_patching_circuits_result.json").read_text(encoding="utf-8"))
    s1_ext = json.loads((tmp_path / "tiny_qwen3__study1_patching_circuits_extras.json").read_text(encoding="utf-8"))
    assert s1_res["compile_check"]["equal"] is True and s1_res["compile_check"]["restored"] is True
    assert s1_ext["down_proj_compile_check"]["equal"] is True and s1_ext["down_proj_compile_check"]["restored"] is True

    # CLI `assay prereg check` also returns 0 on every emitted (prereg, result) pair
    from assay import cli

    for sname in study.STUDY_ORDER:
        run_id = f"tiny_qwen3__{sname}"
        assert cli.main([
            "prereg", "check",
            str(tmp_path / f"{run_id}_prereg.json"),
            str(tmp_path / f"{run_id}_result.json"),
            "--json",
        ]) == 0

    # 2. Resume skips every completed study without modifying any study file bit-for-bit
    resumed = study.run_all(tmp_path, canary=True, tiny_rehearsal=True, seed=0)
    assert resumed["status"] == "ok"
    assert resumed["n_studies_completed"] == 5
    assert resumed["n_studies_resumed"] == 5
    assert all(row["status"] == "resumed" and row["receipt_passed"] is True for row in resumed["studies"])
    for fname, old_sha in before_hashes.items():
        assert hashlib.sha256((tmp_path / fname).read_bytes()).hexdigest() == old_sha, fname


def test_v06_colab_error_isolation_preserves_other_4_studies(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_err")

    def boom(*args, **kwargs):
        raise RuntimeError("planted failure in study3")

    manifest = study.run_all(
        tmp_path,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        study_runners={"study3_basis_showdown": boom},
    )
    assert manifest["status"] == "partial_error"
    assert manifest["n_studies_completed"] == 4
    assert manifest["n_studies_failed"] == 1
    assert len(manifest["errors"]) == 1
    assert manifest["errors"][0]["study"] == "study3_basis_showdown"
    assert "planted failure" in manifest["errors"][0]["message"]

    statuses = {row["study"]: row["status"] for row in manifest["studies"]}
    assert statuses == {
        "study1_patching_circuits": "ok",
        "study2_lrh_4axis": "ok",
        "study3_basis_showdown": "error",
        "study4_transplant_geometry": "ok",
        "study5_tuned_lens": "ok",
    }
    # All 4 surviving studies have valid passing provenance receipts on disk
    for sname in ("study1_patching_circuits", "study2_lrh_4axis", "study4_transplant_geometry", "study5_tuned_lens"):
        rec = json.loads((tmp_path / f"tiny_qwen3__{sname}_receipt.json").read_text(encoding="utf-8"))
        assert rec["passed"] is True
    assert (tmp_path / "manifest.json").is_file()
    disk_manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["status"] == "partial_error"


def test_v06_colab_stop_cu_budget_guard_writes_partial_manifest(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_budget")

    # Deterministic synthetic clock: starts at 0s, jumps to 360s after study 1 so cu_spent = 1.5 >= stop_cu=0.8
    calls = {"n": 0}

    def fake_clock() -> float:
        calls["n"] += 1
        # t_start, pre-pair check, pre-study1 check, study1 step_t0 -> 0.0; after study1 completes -> 360.0s
        return 0.0 if calls["n"] <= 4 else 360.0

    manifest = study.run_all(
        tmp_path,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        stop_cu=0.8,
        cap_cu=1.0,
        rate_cu_per_hr=15.0,
        clock=fake_clock,
    )
    assert manifest["status"] == "stopped_budget"
    assert manifest["n_studies_completed"] == 1
    assert manifest["n_studies_skipped_budget"] == 4
    assert manifest["estimated_cu_spent"] >= 0.8
    statuses = {row["study"]: row["status"] for row in manifest["studies"]}
    assert statuses["study1_patching_circuits"] == "ok"
    for skipped in ("study2_lrh_4axis", "study3_basis_showdown", "study4_transplant_geometry", "study5_tuned_lens"):
        assert statuses[skipped] == "stopped_budget"
    disk_manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["status"] == "stopped_budget"


def test_v06_colab_notebook_builder_reproducibility_hygiene_and_pin():
    builder = _load_module(BUILDER_SCRIPT, "_build_v06_colab_notebook")
    assert NOTEBOOK_PATH.is_file(), NOTEBOOK_PATH
    assert PREREG_DOC.is_file(), PREREG_DOC

    raw = NOTEBOOK_PATH.read_bytes()
    rebuilt = builder.render_notebook_bytes(STUDY_SCRIPT)
    assert raw == rebuilt, "notebooks/assay_v06_real_models_colab.ipynb drifted from build_v06_colab_notebook.py"
    assert b"\r" not in raw, "CR bytes found in notebook"

    nb = json.loads(raw.decode("utf-8"))
    assert nb["nbformat"] == 4
    code_sources: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], f"cell {idx} has non-empty outputs"
            assert cell["execution_count"] is None, f"cell {idx} has non-null execution_count"
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell[{idx}]")
            code_sources.append(src)

    full_nb_code = "\n".join(code_sources)
    study_code = STUDY_SCRIPT.read_text(encoding="utf-8")
    expected_sha = hashlib.sha256(STUDY_SCRIPT.read_bytes()).hexdigest()
    assert expected_sha in full_nb_code, "pinned scripts/v06_colab_study.py SHA-256 missing from notebook"
    assert "CAP_CU" in full_nb_code and "STOP_CU" in full_nb_code
    assert "google.colab.userdata" not in full_nb_code
    assert "google.colab.userdata" not in study_code
    assert "userdata.get" not in full_nb_code
    assert "userdata.get" not in study_code
