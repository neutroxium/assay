"""Offline tests for the committed v0.6.0 L4 benchmark bundle and its verifier script."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO / "scripts" / "verify_v06_benchmark_bundle.py"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("_verify_v06_bundle", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_v06_l4_benchmark_bundle_verifies_offline(capsys):
    mod = _load_verifier()
    code = mod.main(["--json"])
    out = capsys.readouterr().out
    assert code == 0
    report = json.loads(out)
    assert report["ok"] is True
    assert report["total_bundle_files"] == 43
    assert report["files_verified"] == 42 and report["files_expected"] == 42
    assert report["receipts_verified"] == 10 and report["receipts_expected"] == 10
    assert report["manifest_copy_match"] is True
    assert report["summary_copy_match"] is True
    assert report["errors"] == []


def test_v06_benchmark_bundle_verifier_detects_tampering(tmp_path):
    mod = _load_verifier()
    bundle_copy = tmp_path / "v06_l4"
    shutil.copytree(REPO / "benchmarks" / "v06_l4", bundle_copy)
    manifest_copy = tmp_path / "v06_l4_manifest.json"
    summary_copy = tmp_path / "v06_l4_summary.json"
    shutil.copy2(REPO / "benchmarks" / "v06_l4_manifest.json", manifest_copy)
    shutil.copy2(REPO / "benchmarks" / "v06_l4_summary.json", summary_copy)

    # Clean copy passes
    ok_rep = mod.verify_bundle(bundle_copy, manifest_copy=manifest_copy, summary_copy=summary_copy)
    assert ok_rep["ok"] is True

    # 1. Tampering a result artifact breaks SHA-256 and provenance_receipt
    res_file = bundle_copy / "qwen3_0.6b__study1_patching_circuits_result.json"
    orig_bytes = res_file.read_bytes()
    res_file.write_bytes(orig_bytes + b"\n")
    bad_res = mod.verify_bundle(bundle_copy, manifest_copy=manifest_copy, summary_copy=summary_copy)
    assert bad_res["ok"] is False
    assert any("sha256 mismatch" in e or "byte size mismatch" in e for e in bad_res["errors"])
    assert any("receipt_sha256" in e or "result_sha256" in e for e in bad_res["errors"])
    res_file.write_bytes(orig_bytes)

    # 2. Tampering a receipt's extended_receipt_sha256 is caught
    rec_file = bundle_copy / "qwen3_0.6b__study1_patching_circuits_receipt.json"
    orig_rec = rec_file.read_bytes()
    rec_obj = json.loads(orig_rec.decode("utf-8"))
    rec_obj["extended_receipt_sha256"] = "0" * 64
    rec_file.write_text(json.dumps(rec_obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    bad_rec = mod.verify_bundle(bundle_copy, manifest_copy=manifest_copy, summary_copy=summary_copy)
    assert bad_rec["ok"] is False
    assert any("extended_receipt_sha256" in e for e in bad_rec["errors"])
    rec_file.write_bytes(orig_rec)

    # 3. Diverging top-level summary copy is caught
    summary_copy.write_bytes(summary_copy.read_bytes() + b" ")
    bad_sum = mod.verify_bundle(bundle_copy, manifest_copy=manifest_copy, summary_copy=summary_copy)
    assert bad_sum["ok"] is False
    assert bad_sum["summary_copy_match"] is False
