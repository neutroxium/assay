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
