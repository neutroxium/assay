"""Offline cryptographic verifier for the committed v0.6.0 NVIDIA L4 benchmark bundle.

Verifies without network access:
  1. All 42/42 artifact SHA-256 digests and byte sizes recorded in ``benchmarks/v06_l4/manifest.json``
     match the on-disk files in ``benchmarks/v06_l4/`` (and checks directory inventory completeness).
  2. ``benchmarks/v06_l4/manifest.json`` is byte-identical to ``benchmarks/v06_l4_manifest.json``,
     and ``benchmarks/v06_l4/summary.json`` is byte-identical to ``benchmarks/v06_l4_summary.json``.
  3. Fresh ``assay.provenance_receipt(prereg, result)`` re-verification passes (``passed == True``)
     for all 10 studies, matching ``receipt_sha256``, ``spec_sha256``, ``base_receipt``, ``extras_sha256``,
     ``config_sha256``, and recomputed ``extended_receipt_sha256`` in every ``<run_id>_receipt.json``
     and ``manifest.json`` entry.

Usage:
    python scripts/verify_v06_benchmark_bundle.py
    python scripts/verify_v06_benchmark_bundle.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if "--use-installed" not in sys.argv and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_BUNDLE_DIR = REPO_ROOT / "benchmarks" / "v06_l4"
DEFAULT_MANIFEST_COPY = REPO_ROOT / "benchmarks" / "v06_l4_manifest.json"
DEFAULT_SUMMARY_COPY = REPO_ROOT / "benchmarks" / "v06_l4_summary.json"


def _load_assay_deps(*, use_installed: bool = False):
    """Import ``assay`` helpers, avoiding ``REPO_ROOT/src`` shadowing when ``use_installed=True``."""
    src_str = str(REPO_ROOT / "src")
    if use_installed:
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != (REPO_ROOT / "src").resolve()]
    elif src_str not in sys.path:
        sys.path.insert(0, src_str)
    import assay
    from assay.core.prereg import no_duplicate_object_pairs
    from assay.core.stats import json_safe

    if use_installed and getattr(assay, "__file__", None):
        assay_path = Path(assay.__file__).resolve()
        if assay_path.is_relative_to((REPO_ROOT / "src").resolve()):
            raise RuntimeError(f"--use-installed requested, but assay resolved inside repo src: {assay_path}")
    return assay, no_duplicate_object_pairs, json_safe


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_sha256(payload: Mapping[str, Any], json_safe_fn: Any) -> str:
    safe = json_safe_fn(dict(payload))
    blob = json.dumps(safe, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _load_json_strict(path: Path, pairs_hook: Any) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw, object_pairs_hook=pairs_hook)
    if not isinstance(obj, dict):
        raise ValueError(f"{path} did not decode to a JSON object")
    return obj


def verify_bundle(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    *,
    manifest_copy: Path | None = DEFAULT_MANIFEST_COPY,
    summary_copy: Path | None = DEFAULT_SUMMARY_COPY,
    use_installed: bool = False,
) -> dict[str, Any]:
    """Verify all bundle hashes, top-level manifest/summary byte equality, and all 10 study receipts."""
    assay, no_duplicate_object_pairs, json_safe = _load_assay_deps(use_installed=use_installed)
    bundle_dir = Path(bundle_dir)
    errors: list[str] = []

    manifest_path = bundle_dir / "manifest.json"
    summary_path = bundle_dir / "summary.json"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "bundle_dir": str(bundle_dir),
            "files_verified": 0,
            "files_expected": 0,
            "receipts_verified": 0,
            "receipts_expected": 0,
            "manifest_copy_match": False,
            "summary_copy_match": False,
            "errors": [f"missing manifest.json at {manifest_path}"],
        }

    manifest_bytes = manifest_path.read_bytes()
    manifest = _load_json_strict(manifest_path, no_duplicate_object_pairs)

    manifest_copy_match = True
    if manifest_copy is not None:
        manifest_copy = Path(manifest_copy)
        if not manifest_copy.is_file():
            manifest_copy_match = False
            errors.append(f"missing top-level manifest copy: {manifest_copy}")
        elif manifest_copy.read_bytes() != manifest_bytes:
            manifest_copy_match = False
            errors.append(f"byte mismatch between {manifest_path} and {manifest_copy}")

    summary_copy_match = True
    if summary_copy is not None:
        summary_copy = Path(summary_copy)
        if not summary_path.is_file():
            summary_copy_match = False
            errors.append(f"missing bundle summary.json: {summary_path}")
        elif not summary_copy.is_file():
            summary_copy_match = False
            errors.append(f"missing top-level summary copy: {summary_copy}")
        elif summary_copy.read_bytes() != summary_path.read_bytes():
            summary_copy_match = False
            errors.append(f"byte mismatch between {summary_path} and {summary_copy}")

    # 1. Verify all 42/42 artifact SHA-256 digests and byte sizes
    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict) or not files_meta:
        errors.append("manifest.json missing non-empty 'files' mapping")
        files_meta = {}

    files_expected = len(files_meta)
    files_verified = 0
    for rel_name, meta in sorted(files_meta.items()):
        fp = bundle_dir / rel_name
        if not fp.is_file():
            errors.append(f"missing artifact file: {rel_name}")
            continue
        raw = fp.read_bytes()
        exp_bytes = meta.get("bytes")
        exp_sha = meta.get("sha256")
        got_sha = _sha256_bytes(raw)
        if len(raw) != exp_bytes:
            errors.append(f"byte size mismatch for {rel_name}: got {len(raw)}, expected {exp_bytes}")
            continue
        if got_sha != exp_sha:
            errors.append(f"sha256 mismatch for {rel_name}: got {got_sha}, expected {exp_sha}")
            continue
        files_verified += 1

    on_disk = {p.name for p in bundle_dir.iterdir() if p.is_file()}
    expected_on_disk = set(files_meta) | {"manifest.json"}
    unexpected = sorted(on_disk - expected_on_disk)
    if unexpected:
        errors.append(f"unexpected file(s) in {bundle_dir}: {unexpected}")

    # 2. Fresh cryptographic provenance_receipt verification on all 10 studies
    studies = manifest.get("studies")
    expected_studies = manifest.get("expected_studies")
    if not isinstance(studies, list) or not studies:
        errors.append("manifest.json missing non-empty 'studies' list")
        studies = []
    if isinstance(expected_studies, list):
        got_ids = [row.get("run_id") for row in studies if isinstance(row, dict)]
        if got_ids != expected_studies:
            errors.append(f"studies run_ids {got_ids} != expected_studies {expected_studies}")

    receipts_expected = len(studies)
    receipts_verified = 0
    study_results: list[dict[str, Any]] = []

    for row in studies:
        run_id = str(row["run_id"])
        prereg_path = bundle_dir / f"{run_id}_prereg.json"
        result_path = bundle_dir / f"{run_id}_result.json"
        extras_path = bundle_dir / f"{run_id}_extras.json"
        receipt_path = bundle_dir / f"{run_id}_receipt.json"

        missing = [p.name for p in (prereg_path, result_path, extras_path, receipt_path) if not p.is_file()]
        if missing:
            errors.append(f"{run_id}: missing file(s): {missing}")
            continue

        study_ok = True
        try:
            fresh = assay.provenance_receipt(prereg_path, result_path)
            stored = _load_json_strict(receipt_path, no_duplicate_object_pairs)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{run_id}: failed reading/verifying receipt: {exc}")
            continue

        if fresh.get("passed") is not True:
            study_ok = False
            errors.append(f"{run_id}: fresh provenance_receipt failed (deviations={fresh.get('deviations')})")
        if stored.get("passed") is not True:
            study_ok = False
            errors.append(f"{run_id}: stored receipt passed != True")
        if fresh.get("receipt_sha256") != stored.get("receipt_sha256"):
            study_ok = False
            errors.append(
                f"{run_id}: fresh receipt_sha256 ({fresh.get('receipt_sha256')}) "
                f"!= stored ({stored.get('receipt_sha256')})"
            )
        if fresh.get("receipt_sha256") != row.get("receipt_sha256"):
            study_ok = False
            errors.append(
                f"{run_id}: fresh receipt_sha256 ({fresh.get('receipt_sha256')}) "
                f"!= manifest ({row.get('receipt_sha256')})"
            )
        if fresh.get("spec_sha256") != stored.get("spec_sha256") or fresh.get("spec_sha256") != row.get("spec_sha256"):
            study_ok = False
            errors.append(f"{run_id}: spec_sha256 mismatch across fresh/stored/manifest")
        if stored.get("base_receipt") != fresh:
            study_ok = False
            errors.append(f"{run_id}: stored base_receipt does not match fresh provenance_receipt")

        got_result_sha = _sha256_file(result_path)
        got_extras_sha = _sha256_file(extras_path)
        if stored.get("result_sha256") != got_result_sha:
            study_ok = False
            errors.append(f"{run_id}: stored result_sha256 mismatch")
        if stored.get("extras_sha256") != got_extras_sha or row.get("extras_sha256") != got_extras_sha:
            study_ok = False
            errors.append(f"{run_id}: extras_sha256 mismatch")

        stored_cfg = stored.get("study_config")
        if not isinstance(stored_cfg, Mapping):
            study_ok = False
            errors.append(f"{run_id}: missing study_config in stored receipt")
        else:
            got_cfg_sha = _canonical_json_sha256(stored_cfg, json_safe)
            if stored.get("config_sha256") != got_cfg_sha or row.get("config_sha256") != got_cfg_sha:
                study_ok = False
                errors.append(f"{run_id}: config_sha256 mismatch")

        payload_without_ext = {k: v for k, v in stored.items() if k != "extended_receipt_sha256"}
        got_ext_sha = _canonical_json_sha256(payload_without_ext, json_safe)
        if stored.get("extended_receipt_sha256") != got_ext_sha:
            study_ok = False
            errors.append(
                f"{run_id}: recomputed extended_receipt_sha256 ({got_ext_sha}) "
                f"!= stored ({stored.get('extended_receipt_sha256')})"
            )
        if row.get("extended_receipt_sha256") != got_ext_sha:
            study_ok = False
            errors.append(
                f"{run_id}: recomputed extended_receipt_sha256 ({got_ext_sha}) "
                f"!= manifest ({row.get('extended_receipt_sha256')})"
            )

        if study_ok:
            receipts_verified += 1
        study_results.append({
            "run_id": run_id,
            "ok": study_ok,
            "receipt_sha256": fresh.get("receipt_sha256"),
            "extended_receipt_sha256": got_ext_sha,
            "spec_sha256": fresh.get("spec_sha256"),
        })

    ok = (
        not errors
        and files_expected > 0
        and files_verified == files_expected
        and receipts_expected > 0
        and receipts_verified == receipts_expected
        and manifest_copy_match
        and summary_copy_match
    )
    return {
        "ok": ok,
        "bundle_dir": str(bundle_dir),
        "total_bundle_files": len(on_disk),
        "files_verified": files_verified,
        "files_expected": files_expected,
        "receipts_verified": receipts_verified,
        "receipts_expected": receipts_expected,
        "manifest_copy_match": manifest_copy_match,
        "summary_copy_match": summary_copy_match,
        "studies": study_results,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 digests, manifest/summary parity, and cryptographic receipts for the v0.6.0 L4 bundle."
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR, help="Path to benchmarks/v06_l4 directory")
    parser.add_argument(
        "--manifest-copy",
        type=Path,
        default=DEFAULT_MANIFEST_COPY,
        help="Path to top-level benchmarks/v06_l4_manifest.json copy",
    )
    parser.add_argument(
        "--summary-copy",
        type=Path,
        default=DEFAULT_SUMMARY_COPY,
        help="Path to top-level benchmarks/v06_l4_summary.json copy",
    )
    parser.add_argument("--no-copy-check", action="store_true", help="Skip comparing against top-level manifest/summary copies")
    parser.add_argument(
        "--use-installed",
        action="store_true",
        help="Verify against the installed assay package without inserting repo src/ onto sys.path",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON verification output")
    args = parser.parse_args(argv)

    report = verify_bundle(
        args.bundle_dir,
        manifest_copy=None if args.no_copy_check else args.manifest_copy,
        summary_copy=None if args.no_copy_check else args.summary_copy,
        use_installed=args.use_installed,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    elif report["ok"]:
        print(
            f"OK: verified {report['files_verified']}/{report['files_expected']} artifact SHA-256 hashes "
            f"({report['total_bundle_files']} bundle files), manifest/summary byte-identical, "
            f"and {report['receipts_verified']}/{report['receipts_expected']} cryptographic provenance receipts."
        )
    else:
        print(
            f"FAILED: {report['files_verified']}/{report['files_expected']} hashes, "
            f"{report['receipts_verified']}/{report['receipts_expected']} receipts; "
            f"{len(report['errors'])} error(s):",
            file=sys.stderr,
        )
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
