"""Offline smoke tests verifying every runnable script under ``examples/``."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


def _load_example(filename: str):
    path = EXAMPLES / filename
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_example_01_prereg_and_audit(tmp_path, capsys):
    mod = _load_example("01_prereg_and_audit.py")
    code = mod.main(["--out-dir", str(tmp_path), "--n-controls", "3", "--seed", "0"])
    out = capsys.readouterr().out
    assert code == 0
    assert "COMPLIANT" in out and "receipt_sha256:" in out
    receipt = json.loads((tmp_path / "provenance_receipt.json").read_text(encoding="utf-8"))
    assert receipt["passed"] is True and len(receipt["receipt_sha256"]) == 64
    assert (tmp_path / "prereg.json").is_file() and (tmp_path / "audit_result.json").is_file()


def test_example_02_transplant_procrustes_chain(tmp_path, capsys):
    mod = _load_example("02_transplant_procrustes_chain.py")
    code = mod.main(["--out-dir", str(tmp_path), "--n-controls", "2", "--seed", "0"])
    out = capsys.readouterr().out
    assert code == 0
    assert "All stages restored: YES" in out and "Cumulative synergy:" in out and "Procrustes layers:" in out
    data = json.loads((tmp_path / "transplant_chain.json").read_text(encoding="utf-8"))
    assert data["restored"] is True and len(data["transitions"]) == 2
    assert len(data["cumulative"]["layer_profile"]) == 4
    assert len(data["cumulative"]["procrustes"]["layers"]) == 4
    md = (tmp_path / "cumulative_report.md").read_text(encoding="utf-8")
    assert "# Base -> Stage 2 Cumulative Transplant Report" in md and "## Components" in md


def test_example_03_scan_and_erase(tmp_path, capsys):
    mod = _load_example("03_scan_and_erase.py")
    code = mod.main(["--out-dir", str(tmp_path), "--n-controls", "3", "--seed", "0"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Emitted recipe:" in out and "equal=YES" in out and "restored=YES" in out
    data = json.loads((tmp_path / "scan_and_erase.json").read_text(encoding="utf-8"))
    assert len(data["emitted_recipe"]["terms"]) == 3
    assert data["compile_check"]["equal"] is True and data["compile_check"]["restored"] is True


def test_example_04_trajectory_and_multilayer_verify(tmp_path, capsys):
    mod = _load_example("04_trajectory_and_multilayer_verify.py")
    code = mod.main(["--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Causality barrier:  PASS" in out and "equal=YES" in out and "restored=YES" in out
    data = json.loads((tmp_path / "trajectory_and_verify.json").read_text(encoding="utf-8"))
    assert data["steered_trajectory"]["causality_barrier_ok"] is True
    assert data["steered_trajectory"]["max_pre_edit_kl"] == 0.0
    assert data["multilayer_verify"]["equal"] is True and data["multilayer_verify"]["restored"] is True


def test_readme_python_api_workflow_offline(tmp_path):
    """Execute the exact README Python API sequence offline on tiny fixtures."""
    import assay

    h = assay.tiny_model("qwen3", dtype="float64", n_layers=3, d_model=32, d_mlp=64)
    spec = assay.PreregSpec(verb="audit", model=h.name, recipe="L1 N5 +1.3", prompts=("Who are you?",),
                            n_controls=3, seed=0)
    prereg_path = tmp_path / "prereg.json"
    spec.save(prereg_path)
    loaded = assay.PreregSpec.load(prereg_path)

    res = assay.audit_recipe(h, "L1 N5 +1.3", prompts=["Who are you?"], n_controls=3, n_mixtures=3, seed=0)
    check = assay.verify_result_against_prereg(res.to_dict(), loaded)
    assert check.passed is True
    assert len(res.prompt_kl_ci_95) == 2 and res.holm_p_values

    scan = assay.scan_contrastive_neurons(h, layers=[0, 1], preset="factual_vs_math", k=4, n_perm=5, seed=0)
    recipe = scan.to_recipe(k=3, dose=1.0)
    eq = assay.recipe_equality_check(h, recipe, ["The quick brown fox jumps over the lazy dog."])
    assert eq.equal and eq.restored

    base, tuned = assay.tiny_transplant_pair("qwen3", n_layers=2, d_model=32, d_mlp=64)
    tr = assay.audit_transplant(base, tuned, n_controls=2, run_layer_profile=True, run_component_synergy=True,
                                run_procrustes=True)
    markdown = assay.render_markdown_report(tr)
    assert "# Assay Report: transplant" in markdown and base.name in markdown
