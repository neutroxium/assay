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
        primary = {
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
        }
        preset_map = {
            pname: {
                "dla": {"exact_logit_diff": 1.0},
                "atp": {"faithfulness_spearman_rho": 0.85},
                "circuit": primary,
                "mediators": {"p_interaction": 0.1, "n_backup_pairs": 0},
            }
            for pname in p["presets"]
        }
        return (
            primary,
            {
                "primary_preset": p["presets"][0],
                "down_proj_compile_check": {"equal": True, "restored": True},
                "presets": preset_map,
            },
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
        primary = {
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
        }
        grid = {f"L{ly}_{pr}": primary for ly in p["layers"] for pr in p["presets"]}
        return (
            primary,
            {"layers": p["layers"], "presets": p["presets"], "grid": grid},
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
        primary = {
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
        }
        return (
            primary,
            {
                "layer": p["layer"],
                "presets": p["presets"],
                "by_preset": {pr: primary for pr in p["presets"]},
            },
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
        assert len(receipt["extended_receipt_sha256"]) == 64
        assert receipt["result_sha256"] == before_hashes[f"{run_id}_result.json"]
        assert receipt["extras_sha256"] == before_hashes[f"{run_id}_extras.json"]
        assert isinstance(receipt["base_receipt"], dict) and receipt["base_receipt"]["passed"] is True
        assert set(receipt["library_versions"].keys()) == {
            "assay",
            "torch",
            "transformers",
            "numpy",
            "cuda",
            "gpu_name",
        }
        assert len(receipt["config_sha256"]) == 64
        assert isinstance(receipt["study_config"], dict)
        assert receipt["study_config"]["library_versions"] == receipt["library_versions"]
        assert receipt["prospective_prereg_saved_utc"].endswith("Z")
    assert set(manifest["library_versions"].keys()) == {
        "assay",
        "torch",
        "transformers",
        "numpy",
        "cuda",
        "gpu_name",
    }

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

    staged_whl = tmp_path / builder.WHEEL_FILENAME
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
        dist_info = f"assay-{builder.PKG_VERSION}.dist-info"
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
    # Failed study MUST preserve its prospectively frozen *_prereg.json as permanent evidence
    failed_prereg = tmp_path / "study_boom" / "tiny_qwen3__study3_basis_showdown_prereg.json"
    assert failed_prereg.is_file()
    assert len(PreregSpec.load(failed_prereg).spec_sha256()) == 64
    assert "tiny_qwen3__study3_basis_showdown_prereg.json" in manifest["files"]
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
    # Budget-stopped study MUST preserve its prospectively frozen *_prereg.json on disk
    stopped_prereg = mid_dir / "tiny_qwen3__study2_lrh_4axis_prereg.json"
    assert stopped_prereg.is_file()
    assert len(PreregSpec.load(stopped_prereg).spec_sha256()) == 64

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

    # 4. Final-study overrun hitting STOP_CU (stop_cu <= est_cu < cap_cu and elapsed < max_wall_s)
    #    MUST also reconcile final status to "stopped_budget" (tail budget-reconciliation guard)
    now_d = {"t": 0.0}
    runners_d = _make_fast_compliant_runners(study)
    orig_d5 = runners_d["study5_tuned_lens"]

    def s5_stop_cu_only_tail(*args: Any, **kw: Any):
        res = orig_d5(*args, **kw)
        now_d["t"] = 2500.0  # 2500/3600 * 11.8 = 8.194 CU: >= stop_cu=8.0, < cap_cu=9.5, < max_wall_s=4200
        return res

    runners_d["study5_tuned_lens"] = s5_stop_cu_only_tail
    stop_only_dir = tmp_path / "final_stop_cu_only"
    m_stop_only = study.run_all(
        stop_only_dir,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        stop_cu=8.0,
        cap_cu=9.5,
        max_wall_s=4200.0,
        rate_cu_per_hr=11.8,
        clock=lambda: now_d["t"],
        study_runners=runners_d,
    )
    assert 8.0 <= m_stop_only["estimated_cu_spent"] < 9.5
    assert m_stop_only["elapsed_seconds"] < 4200.0
    assert m_stop_only["status"] == "stopped_budget"
    assert json.loads((stop_only_dir / "summary.json").read_text(encoding="utf-8"))["status"] == "stopped_budget"
    assert json.loads((stop_only_dir / "manifest.json").read_text(encoding="utf-8"))["status"] == "stopped_budget"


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
    assert study.FULL_CAP_CU == 9.5
    assert study.FULL_STOP_CU == 8.0
    assert study.FULL_MAX_WALL_S == 4200.0
    assert study.RATE_CU_PER_HR == {
        "L4": 4.8,
        "A100": 11.8,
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
    import assay

    monkeypatch.setenv("ASSAY_STUDY_PATH", str(STUDY_SCRIPT))
    bad_whl = tmp_path / f"assay-{assay.__version__}-py3-none-any.whl"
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
    with pytest.raises(RuntimeError, match=f"Immutable Assay v{assay.__version__} package missing"):
        exec(compile(cell2_src, "cell2", "exec"), ns3)


def test_v06_strict_boolean_env_parsing_rejects_typos_and_empty_fail_closed(monkeypatch: pytest.MonkeyPatch):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_env")
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell1_src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")

    # Unset defaults: CANARY=True (CAP_CU=1.0), TINY_REHEARSAL=False
    monkeypatch.delenv("CANARY", raising=False)
    monkeypatch.delenv("TINY_REHEARSAL", raising=False)
    monkeypatch.delenv("ASSAY_SEED", raising=False)
    monkeypatch.delenv("ASSAY_DTYPE", raising=False)
    assert study._env_flag("CANARY", True) is True
    assert study._env_flag("TINY_REHEARSAL", False) is False
    ns_default: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns_default)
    assert ns_default["CANARY"] is True and ns_default["TINY_REHEARSAL"] is False
    assert ns_default["CAP_CU"] == 1.0 and ns_default["STOP_CU"] == 0.8

    for truthy in ("1", "true", "TRUE", " yes "):
        monkeypatch.setenv("CANARY", truthy)
        assert study._env_flag("CANARY", False) is True
        ns_t: dict[str, Any] = {}
        exec(compile(cell1_src, "cell1", "exec"), ns_t)
        assert ns_t["CANARY"] is True

    for falsy in ("0", "false", "FALSE", " no "):
        monkeypatch.setenv("CANARY", falsy)
        assert study._env_flag("CANARY", True) is False
        ns_f: dict[str, Any] = {}
        exec(compile(cell1_src, "cell1", "exec"), ns_f)
        assert ns_f["CANARY"] is False
        assert ns_f["CAP_CU"] == 9.5 and ns_f["STOP_CU"] == 8.0 and ns_f["MAX_WALL_S"] == 4200.0

    # Unrecognized or empty explicitly-set values MUST raise ValueError (never fail-open to full mode!)
    for bad in ("typo", "off", "on", "", "   ", "2"):
        for var_name in ("CANARY", "TINY_REHEARSAL"):
            monkeypatch.delenv("CANARY", raising=False)
            monkeypatch.delenv("TINY_REHEARSAL", raising=False)
            monkeypatch.setenv(var_name, bad)
            with pytest.raises(ValueError, match=var_name):
                study._env_flag(var_name, True)
            with pytest.raises(ValueError, match=var_name):
                study.main(["--help"])
            with pytest.raises(ValueError, match=var_name):
                exec(compile(cell1_src, "cell1", "exec"), {})


def test_v06_extended_receipt_cryptographic_binding_rejects_tampering(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_tamper")
    counts: dict[str, int] = {}
    runners = _make_fast_compliant_runners(study, counts)

    m0 = study.run_all(
        tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    assert m0["status"] == "ok" and sum(counts.values()) == 5

    run_id = "tiny_qwen3__study1_patching_circuits"
    paths = study._study_paths(tmp_path, run_id)
    orig_receipt = json.loads(paths["receipt"].read_text(encoding="utf-8"))
    exp_cfg_sha = orig_receipt["config_sha256"]
    ok0, _ = study._has_valid_completed_study(paths, exp_cfg_sha)
    assert ok0 is True

    # (a) Tamper with study_config.seed while leaving config_sha256 untouched (and even if ext sha is recomputed)
    tampered_seed = json.loads(json.dumps(orig_receipt))
    tampered_seed["study_config"]["seed"] = 999
    paths["receipt"].write_text(json.dumps(tampered_seed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert study._has_valid_completed_study(paths, exp_cfg_sha) == (False, None)
    no_ext = {k: v for k, v in tampered_seed.items() if k != "extended_receipt_sha256"}
    tampered_seed["extended_receipt_sha256"] = study._canonical_json_sha256(no_ext)
    paths["receipt"].write_text(json.dumps(tampered_seed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert study._has_valid_completed_study(paths, exp_cfg_sha) == (False, None)

    # (b) Tamper with passed (False or non-bool 1), even if extended_receipt_sha256 is recomputed
    for bad_passed in (False, 1):
        tampered_pass = json.loads(json.dumps(orig_receipt))
        tampered_pass["passed"] = bad_passed
        no_ext = {k: v for k, v in tampered_pass.items() if k != "extended_receipt_sha256"}
        tampered_pass["extended_receipt_sha256"] = study._canonical_json_sha256(no_ext)
        paths["receipt"].write_text(json.dumps(tampered_pass, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        assert study._has_valid_completed_study(paths, exp_cfg_sha) == (False, None)

    # (c) Delete or blank prospective_prereg_saved_utc, even if extended_receipt_sha256 is recomputed
    for bad_ts in ("", "   ", None):
        tampered_ts = json.loads(json.dumps(orig_receipt))
        if bad_ts is None:
            tampered_ts.pop("prospective_prereg_saved_utc", None)
        else:
            tampered_ts["prospective_prereg_saved_utc"] = bad_ts
        no_ext = {k: v for k, v in tampered_ts.items() if k != "extended_receipt_sha256"}
        tampered_ts["extended_receipt_sha256"] = study._canonical_json_sha256(no_ext)
        paths["receipt"].write_text(json.dumps(tampered_ts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        assert study._has_valid_completed_study(paths, exp_cfg_sha) == (False, None)

    # (d) Swap extras.json AND update extras_sha256 + extras_bytes without updating extended_receipt_sha256
    orig_extras_bytes = paths["extras"].read_bytes()
    new_extras_sha = study._write_json_atomic(
        paths["extras"],
        {"primary_preset": "ioi", "down_proj_compile_check": {"equal": False, "restored": False}, "presets": {}},
    )
    tampered_ext = json.loads(json.dumps(orig_receipt))
    tampered_ext["extras_sha256"] = new_extras_sha
    tampered_ext["extras_bytes"] = paths["extras"].stat().st_size
    paths["receipt"].write_text(json.dumps(tampered_ext, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert study._has_valid_completed_study(paths, exp_cfg_sha) == (False, None)

    # Resume invalidates ONLY tampered Study 1, re-executes it cleanly, and resumes Studies 2..5
    counts.clear()
    m1 = study.run_all(
        tmp_path, canary=True, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    assert m1["status"] == "ok"
    assert m1["n_studies_resumed"] == 4 and m1["n_studies_completed"] == 5
    assert counts == {"study1_patching_circuits": 1}
    assert paths["extras"].read_bytes() == orig_extras_bytes


def test_v06_study1_preset_stable_highlights_across_sorted_json_resume(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_s1_hl")
    runners = _make_fast_compliant_runners(study)

    def r1_multi(h_target: Any, *, canary: bool, tiny_rehearsal: bool, seed: int, check_budget: Any = None):
        p = study._resolve_study_params(
            "study1_patching_circuits",
            n_layers=h_target.n_layers,
            canary=canary,
            tiny_rehearsal=tiny_rehearsal,
        )
        primary = {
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
        }
        # Note: "factual" sorts BEFORE "ioi" in sort_keys=True JSON on disk!
        extras = {
            "primary_preset": "ioi",
            "down_proj_compile_check": {"equal": True, "restored": True},
            "presets": {
                "ioi": {
                    "dla": {"exact_logit_diff": 1.0},
                    "atp": {"faithfulness_spearman_rho": 0.88},
                    "circuit": primary,
                    "mediators": {"p_interaction": 0.04, "n_backup_pairs": 2},
                },
                "factual": {
                    "dla": {"exact_logit_diff": 0.5},
                    "atp": {"faithfulness_spearman_rho": 0.11},
                    "circuit": primary,
                    "mediators": {"p_interaction": 0.75, "n_backup_pairs": 0},
                },
                "syntax": {
                    "dla": {"exact_logit_diff": 0.4},
                    "atp": {"faithfulness_spearman_rho": 0.22},
                    "circuit": primary,
                    "mediators": {"p_interaction": 0.65, "n_backup_pairs": 0},
                },
            },
        }
        return primary, extras

    runners["study1_patching_circuits"] = r1_multi
    m_fresh = study.run_all(
        tmp_path, canary=False, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    fresh_hl = m_fresh["studies"][0]["highlights"]
    assert "AtP_rho=+0.88" in fresh_hl and "backup=2" in fresh_hl

    # On-disk JSON has sorted keys ("factual" first), yet resume highlights MUST remain identical to fresh run
    raw_extras_txt = (tmp_path / "tiny_qwen3__study1_patching_circuits_extras.json").read_text(encoding="utf-8")
    assert raw_extras_txt.index('"factual"') < raw_extras_txt.index('"ioi"')

    m_resumed = study.run_all(
        tmp_path, canary=False, tiny_rehearsal=True, seed=0, dtype="float32", study_runners=runners
    )
    assert m_resumed["n_studies_resumed"] == 5
    assert m_resumed["studies"][0]["highlights"] == fresh_hl


def test_v06_study4_check_budget_wiring_and_simulated_cuda_no_device_mismatch():
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode

    from assay.analysis import transplant as T

    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_s4_cuda")

    # 1. Verify Study 4 wires check_budget into BOTH audit_transplant and representation_alignment_matrix
    hb_cpu, ht_cpu = assay.tiny_transplant_pair("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="float32", seed=0)
    try:
        seen_labels: list[str] = []
        tr_d, ext_d = study._run_study4_transplant_geometry(
            hb_cpu,
            ht_cpu,
            canary=True,
            tiny_rehearsal=True,
            seed=0,
            check_budget=seen_labels.append,
        )
        assert tr_d["integrity"]["base_restored_bit_for_bit"] is True
        assert len(ext_d["alignment_matrix"]["diag_debiased_cka"]) == 2
        assert any(lbl.startswith("transplant.neurons.") for lbl in seen_labels), seen_labels
        assert any(lbl.startswith("procrustes.L") for lbl in seen_labels), seen_labels
        assert any(lbl.startswith("alignment.diag_cka.") for lbl in seen_labels), seen_labels
    finally:
        hb_cpu.close()
        ht_cpu.close()

    # 2. Simulated CUDA FakeTensorMode check on Study 4's weight-diff path (cuda:0 bfloat16, 0 GPU hardware needed)
    class _CudaHostShim(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None):
            kwargs = {} if kwargs is None else kwargs
            if func is torch.Tensor.numpy:
                t = args[0]
                if t.device.type != "cpu":
                    raise TypeError(f"can't convert {t.device} device type tensor to numpy.")
                return np.ones(tuple(int(s) for s in t.shape), dtype=np.float64)
            if func is torch.Tensor.data_ptr:
                return id(args[0].untyped_storage())
            if func in (torch.Tensor.item, torch.Tensor.__float__):
                return 1.0
            if func is torch.Tensor.__int__:
                return 1
            if func is torch.Tensor.__bool__:
                return True
            return func(*args, **kwargs)

    assert torch.cuda.is_initialized() is False
    hb, ht = assay.tiny_transplant_pair("qwen3", n_layers=2, d_model=32, d_mlp=64, dtype="bfloat16", seed=0)
    try:
        layouts = []
        for h in (hb, ht):
            mod_specs = []
            for mod in h.model.modules():
                p_specs = [
                    (k, p.data_ptr(), tuple(int(s) for s in p.shape), p.dtype, bool(p.requires_grad))
                    for k, p in list(mod._parameters.items())
                    if p is not None
                ]
                b_specs = [
                    (k, tuple(int(s) for s in b.shape), b.dtype)
                    for k, b in list(mod._buffers.items())
                    if b is not None
                ]
                mod_specs.append((mod, p_specs, b_specs))
            layouts.append(mod_specs)

        with FakeTensorMode(allow_fallback_kernels=False), _CudaHostShim():
            for h, layout, val in ((hb, layouts[0], 0.0), (ht, layouts[1], 1.0)):
                by_ptr: dict[int, torch.nn.Parameter] = {}
                for mod, p_specs, b_specs in layout:
                    for k, ptr, shape, dt, rg in p_specs:
                        if ptr not in by_ptr:
                            by_ptr[ptr] = torch.nn.Parameter(
                                torch.full(shape, val, dtype=dt, device="cuda:0"),
                                requires_grad=rg,
                            )
                        mod._parameters[k] = by_ptr[ptr]
                    for k, shape, dt in b_specs:
                        mod._buffers[k] = torch.zeros(shape, dtype=dt, device="cuda:0")
                h.device = torch.device("cuda:0")

            wd = T.summarize_weight_diff(hb, ht, compute_spectral=True, seed=0)
            assert len(wd.layers) == 2 and wd.neuron_diff_norms.shape == (2, 64)
            diag = T.bf16_grid_diff_diagnostic(hb, ht)
            assert len(diag["per_component"]) > 0
    finally:
        hb.close()
        ht.close()
    assert torch.cuda.is_initialized() is False


def test_v06_full_mode_rejects_nondefault_seed_or_dtype_in_cell1_and_run_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_lock")
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell1_src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")

    monkeypatch.setenv("CANARY", "0")
    monkeypatch.setenv("TINY_REHEARSAL", "0")
    monkeypatch.delenv("ASSAY_SEED", raising=False)
    monkeypatch.delenv("ASSAY_DTYPE", raising=False)
    ns_ok: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns_ok)
    assert ns_ok["SEED"] == 0 and ns_ok["DTYPE"] == "bfloat16"

    # Cell 1 rejects ASSAY_SEED=7 or ASSAY_DTYPE=float32 in Full confirmatory mode
    monkeypatch.setenv("ASSAY_SEED", "7")
    monkeypatch.setenv("ASSAY_DTYPE", "bfloat16")
    with pytest.raises(ValueError, match="ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16"):
        exec(compile(cell1_src, "cell1", "exec"), {})

    monkeypatch.setenv("ASSAY_SEED", "0")
    monkeypatch.setenv("ASSAY_DTYPE", "float32")
    with pytest.raises(ValueError, match="ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16"):
        exec(compile(cell1_src, "cell1", "exec"), {})

    # Exploratory Canary and Tiny Rehearsal still allow custom seed/dtype in Cell 1
    monkeypatch.setenv("CANARY", "1")
    monkeypatch.setenv("ASSAY_SEED", "7")
    monkeypatch.setenv("ASSAY_DTYPE", "float32")
    ns_canary: dict[str, Any] = {}
    exec(compile(cell1_src, "cell1", "exec"), ns_canary)
    assert ns_canary["SEED"] == 7 and ns_canary["DTYPE"] == "float32"

    # run_all rejects seed != 0, non-int seed (0.5, 0.9, 0.0, False, True), or dtype != "bfloat16" in Full mode
    for bad_seed in (7, 0.5, 0.9, 0.0, False, True, "0"):
        with pytest.raises(ValueError, match="ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16"):
            study.run_all(tmp_path / "bad_seed", canary=False, tiny_rehearsal=False, seed=bad_seed, dtype="bfloat16")
    for bad_dtype in ("float32", "float16", None, 123):
        with pytest.raises(ValueError, match="ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16"):
            study.run_all(tmp_path / "bad_dtype", canary=False, tiny_rehearsal=False, seed=0, dtype=bad_dtype)


def test_v06_study4_compact_procrustes_corpus_and_study_config_binding():
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_s4_compact")

    for canary_flag, tiny_flag in ((False, False), (True, False), (True, True)):
        p4 = study._resolve_study_params(
            "study4_transplant_geometry", n_layers=28, canary=canary_flag, tiny_rehearsal=tiny_flag
        )
        assert p4["procrustes_n_passages"] == 6
        assert p4["procrustes_max_chars"] == 140

    _, study_cfg, cfg_sha = study._study_protocol(
        "study4_transplant_geometry",
        mode="full",
        canary=False,
        tiny_rehearsal=False,
        pair=study.MODEL_PAIRS[0],
        prereg_model_name=study.MODEL_PAIRS[0]["base"],
        prereg_model_revision="a" * 40,
        base_rev_cfg="a" * 40,
        target_rev_cfg="b" * 40,
        n_layers=28,
        dtype="bfloat16",
        seed=0,
        driver_sha256="d" * 64,
    )
    assert study_cfg["procrustes_n_passages"] == 6
    assert study_cfg["procrustes_max_chars"] == 140
    assert len(cfg_sha) == 64

    hb, ht = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=32, d_mlp=64, dtype="float32", seed=0)
    try:
        tr_d, _ = study._run_study4_transplant_geometry(hb, ht, canary=True, tiny_rehearsal=True, seed=0)
        proc_d = tr_d["procrustes"]
        assert proc_d["n_train_passages"] == 6
        assert proc_d["n_test_passages"] == 6
        assert proc_d["n_train_tokens"] <= 6 * 140
        assert proc_d["n_test_tokens"] <= 6 * 140
    finally:
        hb.close()
        ht.close()


def test_v06_study1_bf16_down_proj_distribution_equal_gate_and_fp32_strictness(monkeypatch: pytest.MonkeyPatch):
    from dataclasses import replace

    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_s1_bf16_gate")
    orig_eq_check = assay.erasure_equality_check

    # 1. BF16 tiny model passes when equal=False and distribution_equal=True with restored=True
    _, h_bf16 = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="bfloat16", seed=0)
    try:
        def _bf16_ulp_drift(h: Any, layer: int, direction: Any, *a: Any, **kw: Any):
            real_eq = orig_eq_check(h, layer, direction, *a, **kw)
            return replace(
                real_eq,
                mlp_hook_max_abs_diff=0.28125,
                mlp_hook_kl=8.06e-4,
                mlp_hook_top1_agree=1.0,
                equal=False,
                distribution_equal=True,
                restored=True,
            )

        monkeypatch.setattr(assay, "erasure_equality_check", _bf16_ulp_drift)
        primary, extras = study._run_study1_patching_circuits(h_bf16, canary=True, tiny_rehearsal=True, seed=0)
        assert primary["compile_check"]["equal"] is True and primary["compile_check"]["restored"] is True
        dp = extras["down_proj_compile_check"]
        assert dp["equal"] is False and dp["distribution_equal"] is True and dp["restored"] is True
        assert dp["mlp_hook_kl"] == pytest.approx(8.06e-4)
        assert dp["mlp_hook_top1_agree"] == 1.0

        # BF16 MUST still fail closed if distribution_equal is False (or restored is False)
        monkeypatch.setattr(
            assay,
            "erasure_equality_check",
            lambda h, layer, direction, *a, **kw: replace(
                orig_eq_check(h, layer, direction, *a, **kw),
                equal=False,
                distribution_equal=False,
                mlp_hook_kl=0.05,
                restored=True,
            ),
        )
        with pytest.raises(RuntimeError, match="down_proj erasure compile_check failed"):
            study._run_study1_patching_circuits(h_bf16, canary=True, tiny_rehearsal=True, seed=0)
    finally:
        h_bf16.close()

    # 2. FP32 model MUST remain strictly gated on equal=True (distribution_equal=True alone is NOT accepted on FP32)
    _, h_fp32 = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32", seed=0)
    try:
        monkeypatch.setattr(
            assay,
            "erasure_equality_check",
            lambda h, layer, direction, *a, **kw: replace(
                orig_eq_check(h, layer, direction, *a, **kw),
                mlp_hook_max_abs_diff=1e-2,
                equal=False,
                distribution_equal=True,
                restored=True,
            ),
        )
        with pytest.raises(RuntimeError, match="down_proj erasure compile_check failed"):
            study._run_study1_patching_circuits(h_fp32, canary=True, tiny_rehearsal=True, seed=0)
    finally:
        h_fp32.close()


def test_v06_intermediate_vs_final_manifest_stop_cu_float_boundary_and_semantic_resume_guards(tmp_path: Path):
    study = _load_module(STUDY_SCRIPT, "_v06_colab_study_wave10")

    # 1. Intermediate per-study checkpoint writes MUST have status="in_progress" and final=False (never "ok"),
    #    and final write MUST have final=True, status="ok", and expected_studies matching all 5 studies.
    intermediate_snapshots: list[dict[str, Any]] = []
    runners = _make_fast_compliant_runners(study)
    for idx, sname in enumerate(study.STUDY_ORDER):
        orig_fn = runners[sname]
        if idx == 0:
            continue

        def _spy_runner(*args: Any, _orig: Any = orig_fn, **kwargs: Any):
            m_disk = json.loads((tmp_path / "run_prog" / "manifest.json").read_text(encoding="utf-8"))
            s_disk = json.loads((tmp_path / "run_prog" / "summary.json").read_text(encoding="utf-8"))
            intermediate_snapshots.append({"manifest": m_disk, "summary": s_disk})
            return _orig(*args, **kwargs)

        runners[sname] = _spy_runner

    final_manifest = study.run_all(
        tmp_path / "run_prog",
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        study_runners=runners,
    )
    assert len(intermediate_snapshots) == 4
    expected_ids = [f"tiny_qwen3__{s}" for s in study.STUDY_ORDER]
    for snap_i, snap in enumerate(intermediate_snapshots, start=1):
        assert snap["manifest"]["final"] is False
        assert snap["manifest"]["status"] == "in_progress"
        assert snap["manifest"]["expected_studies"] == expected_ids
        assert snap["manifest"]["n_studies_completed"] == snap_i
        assert snap["summary"]["final"] is False
        assert snap["summary"]["status"] == "in_progress"

    assert final_manifest["final"] is True
    assert final_manifest["status"] == "ok"
    assert final_manifest["expected_studies"] == expected_ids
    assert final_manifest["n_studies_completed"] == len(expected_ids)
    disk_final = json.loads((tmp_path / "run_prog" / "manifest.json").read_text(encoding="utf-8"))
    assert disk_final["final"] is True and disk_final["status"] == "ok"

    # 2. Exact float-boundary STOP_CU trigger: 600 s * 4.8 CU/hr / 3600 = 0.7999999999999999 triggers STOP_CU = 0.8!
    now_l4 = {"t": 0.0}
    runners_l4 = _make_fast_compliant_runners(study)
    orig_s1 = runners_l4["study1_patching_circuits"]

    def s1_600s(*args: Any, **kw: Any):
        out = orig_s1(*args, **kw)
        now_l4["t"] = 600.0  # 600 * 4.8 / 3600 == 0.7999999999999999 in IEEE-754 float64!
        return out

    runners_l4["study1_patching_circuits"] = s1_600s
    m_l4 = study.run_all(
        tmp_path / "l4_boundary",
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        stop_cu=0.8,
        cap_cu=1.0,
        max_wall_s=4200.0,
        rate_cu_per_hr=4.8,
        clock=lambda: now_l4["t"],
        study_runners=runners_l4,
    )
    assert m_l4["final"] is True
    assert m_l4["status"] == "stopped_budget"
    assert m_l4["n_studies_completed"] == 1
    assert m_l4["n_studies_skipped_budget"] == 4

    # 3. Semantic resume validation rejects "garbage" / naive timestamps AND "{}" extras even when ALL hashes are recomputed!
    sem_dir = tmp_path / "sem_resume"
    m_sem = study.run_all(
        sem_dir,
        canary=True,
        tiny_rehearsal=True,
        seed=0,
        dtype="float32",
        study_runners=_make_fast_compliant_runners(study),
    )
    assert m_sem["status"] == "ok" and m_sem["final"] is True

    # (a) "garbage" and naive ISO timestamp in prospective_prereg_saved_utc with recomputed extended_receipt_sha256
    s1_paths = study._study_paths(sem_dir, "tiny_qwen3__study1_patching_circuits")
    s1_orig_rec = json.loads(s1_paths["receipt"].read_text(encoding="utf-8"))
    s1_cfg_sha = s1_orig_rec["config_sha256"]
    assert study._has_valid_completed_study(s1_paths, s1_cfg_sha, "study1_patching_circuits")[0] is True

    for bad_ts in ("garbage", "2026-99-99T00:00:00Z", "2026-12-12T12:00:00"):
        rec_bad_ts = json.loads(json.dumps(s1_orig_rec))
        rec_bad_ts["prospective_prereg_saved_utc"] = bad_ts
        no_ext = {k: v for k, v in rec_bad_ts.items() if k != "extended_receipt_sha256"}
        rec_bad_ts["extended_receipt_sha256"] = study._canonical_json_sha256(no_ext)
        s1_paths["receipt"].write_text(json.dumps(rec_bad_ts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        assert study._has_valid_completed_study(s1_paths, s1_cfg_sha, "study1_patching_circuits") == (False, None), bad_ts

    # Restore valid receipt before testing empty extras across ALL 5 studies
    s1_paths["receipt"].write_text(json.dumps(s1_orig_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert study._has_valid_completed_study(s1_paths, s1_cfg_sha, "study1_patching_circuits")[0] is True

    # (b) Replacing extras.json with {} AND recomputing extras_sha256 + extras_bytes + extended_receipt_sha256
    #     MUST fail _has_valid_completed_study across every study!
    for sname in study.STUDY_ORDER:
        spaths = study._study_paths(sem_dir, f"tiny_qwen3__{sname}")
        orig_ext_bytes = spaths["extras"].read_bytes()
        orig_rec_obj = json.loads(spaths["receipt"].read_text(encoding="utf-8"))
        cfg_sha = orig_rec_obj["config_sha256"]

        empty_sha = study._write_json_atomic(spaths["extras"], {})
        forged_rec = json.loads(json.dumps(orig_rec_obj))
        forged_rec["extras_sha256"] = empty_sha
        forged_rec["extras_bytes"] = spaths["extras"].stat().st_size
        no_ext = {k: v for k, v in forged_rec.items() if k != "extended_receipt_sha256"}
        forged_rec["extended_receipt_sha256"] = study._canonical_json_sha256(no_ext)
        spaths["receipt"].write_text(json.dumps(forged_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        assert study._has_valid_completed_study(spaths, cfg_sha, sname) == (False, None), sname

        # Restore original valid files
        spaths["extras"].write_bytes(orig_ext_bytes)
        spaths["receipt"].write_text(json.dumps(orig_rec_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        assert study._has_valid_completed_study(spaths, cfg_sha, sname)[0] is True, sname


def test_v06_notebook_builder_is_os_independent_under_crlf_checkout(tmp_path: Path):
    """Simulates a Windows core.autocrlf=true checkout: hashes, wheel bytes, and notebook pins must stay identical."""
    builder = _load_module(BUILDER_SCRIPT, "_build_v06_colab_notebook_crlf")
    crlf_repo = tmp_path / "crlf_repo"
    shutil.copytree(REPO / "src", crlf_repo / "src")
    (crlf_repo / "scripts").mkdir(parents=True)
    shutil.copy2(STUDY_SCRIPT, crlf_repo / "scripts" / "v06_colab_study.py")
    shutil.copy2(REPO / "pyproject.toml", crlf_repo / "pyproject.toml")

    # Convert every text file in the copied repo to CRLF
    for fp in crlf_repo.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in builder._TEXT_SUFFIXES:
            raw = fp.read_bytes().replace(b"\r\n", b"\n")
            fp.write_bytes(raw.replace(b"\n", b"\r\n"))

    assert builder.compute_src_inventory_sha256(crlf_repo) == builder.compute_src_inventory_sha256(REPO)
    assert builder.build_wheel_bytes(crlf_repo) == builder.build_wheel_bytes(REPO)
    crlf_nb = builder.render_notebook_bytes(crlf_repo / "scripts" / "v06_colab_study.py", crlf_repo)
    assert crlf_nb == builder.render_notebook_bytes(STUDY_SCRIPT, REPO)
    assert b"\r" not in crlf_nb

    # --check accepts a CRLF-checked-out notebook whose LF-normalized content matches rebuilt bytes
    crlf_out = tmp_path / "checked_out_crlf.ipynb"
    crlf_out.write_bytes(crlf_nb.replace(b"\n", b"\r\n"))
    assert builder.main(["--out", str(crlf_out), "--check"]) == 0
