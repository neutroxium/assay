"""Deterministically build ``notebooks/assay_v06_real_models_colab.ipynb`` (nbformat 4, LF only, 0 outputs).

    python scripts/build_v06_colab_notebook.py
    python scripts/build_v06_colab_notebook.py --check

Pins the exact SHA-256 of ``scripts/v06_colab_study.py`` inside the notebook and fails closed if the
driver script changes. Rebuilding twice produces byte-identical output with zero CR bytes and zero outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = REPO / "scripts" / "v06_colab_study.py"
DEFAULT_OUT = REPO / "notebooks" / "assay_v06_real_models_colab.ipynb"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lines(src: str) -> list[str]:
    clean = src.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    raw = clean.split("\n")
    return [ln + "\n" for ln in raw[:-1]] + [raw[-1]]


def _md_cell(cell_id: str, text: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(cell_id: str, code: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def build_notebook_dict(study_sha256: str) -> dict[str, object]:
    """Construct the canonical nbformat-4 notebook dictionary."""
    cells = [
        _md_cell(
            "cell-title",
            """# Assay v0.6.0 — Pre-Registered Real-Model GPU Benchmark

Self-contained, leak-proof, audit-hardened Google Colab benchmark running all 5 pre-registered
Assay v0.6.0 studies on public, ungated Qwen3 pairs (`Qwen/Qwen3-0.6B-Base -> Qwen/Qwen3-0.6B`
and `Qwen/Qwen3-1.7B-Base -> Qwen/Qwen3-1.7B`).

- **Default safe mode:** `CANARY = True` (`CAP_CU = 1.0`, `STOP_CU = 0.8`, `MAX_WALL_S = 300`, Qwen3-0.6B only).
- **Full pre-registered mode:** set `CANARY = False` (`CAP_CU = 12.0`, `STOP_CU = 9.5`, `MAX_WALL_S = 2400`).
- **Offline rehearsal:** set `TINY_REHEARSAL = True` (runs all 5 studies on `tiny_model` at 0.00 CU).
- **Zero `userdata`:** optional `HF_TOKEN` is read only from `os.environ`.
- **Fail-closed provenance:** pins exact SHA-256 of `scripts/v06_colab_study.py` and verifies every study via `assay.provenance_receipt`.
""",
        ),
        _code_cell(
            "cell-config",
            f'''"""Cell 1: Pre-registered execution flags, budget ceilings, and driver SHA-256 pin."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# Execution mode (safe Canary by default!)
CANARY = os.environ.get("CANARY", "1").strip().lower() in ("1", "true", "yes")
TINY_REHEARSAL = os.environ.get("TINY_REHEARSAL", "0").strip().lower() in ("1", "true", "yes")

# Explicit compute-unit & wall-clock ceilings (enforced by v06_colab_study.py and Tier-0 preflight)
CAP_CU = 1.0 if (CANARY or TINY_REHEARSAL) else 12.0
STOP_CU = 0.8 if (CANARY or TINY_REHEARSAL) else 9.5
MAX_WALL_S = 300.0 if (CANARY or TINY_REHEARSAL) else 2400.0

SEED = int(os.environ.get("ASSAY_SEED", "0"))
DTYPE = os.environ.get("ASSAY_DTYPE", "bfloat16")
OUT_DIR = Path(os.environ.get("ASSAY_OUT_DIR", "/content/assay_v06_results"))
REPO_DIR = Path(os.environ.get("ASSAY_REPO_DIR", "/content/assay"))
REPO_URL = os.environ.get("ASSAY_REPO_URL", "https://github.com/neutroxium/assay.git")

# Fail-closed SHA-256 pin for scripts/v06_colab_study.py
PINNED_STUDY_SHA256 = "{study_sha256}"

print(f"Mode: CANARY={{CANARY}} TINY_REHEARSAL={{TINY_REHEARSAL}} | CAP_CU={{CAP_CU}} STOP_CU={{STOP_CU}} MAX_WALL_S={{MAX_WALL_S}}")
print(f"Pinned driver SHA-256: {{PINNED_STUDY_SHA256}}")
''',
        ),
        _code_cell(
            "cell-install",
            '''"""Cell 2: Locate or clone Assay, install without mutating Colab CUDA PyTorch, and verify SHA-256."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

if not REPO_DIR.is_dir():
    cwd_cand = Path.cwd()
    if (cwd_cand / "scripts" / "v06_colab_study.py").is_file():
        REPO_DIR = cwd_cand
    elif (cwd_cand.parent / "scripts" / "v06_colab_study.py").is_file():
        REPO_DIR = cwd_cand.parent
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)

study_path = REPO_DIR / "scripts" / "v06_colab_study.py"
if not study_path.is_file():
    raise FileNotFoundError(f"Study driver not found: {study_path}")

actual_sha = hashlib.sha256(study_path.read_bytes()).hexdigest()
if actual_sha != PINNED_STUDY_SHA256:
    raise RuntimeError(
        f"FAIL-CLOSED SHA-256 MISMATCH for {study_path}: expected {PINNED_STUDY_SHA256}, got {actual_sha}"
    )
print(f"Driver SHA-256 verified: {actual_sha}")

# Install only missing lightweight deps without touching Colab's preinstalled CUDA PyTorch!
missing_pkgs = []
for mod_name, spec in (("transformers", "transformers>=5.2"), ("safetensors", "safetensors"),
                       ("huggingface_hub", "huggingface_hub>=0.24")):
    if importlib.util.find_spec(mod_name) is None:
        missing_pkgs.append(spec)
if missing_pkgs:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO_DIR)], check=True)

if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))
if str(REPO_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "scripts"))
''',
        ),
        _code_cell(
            "cell-verify-env",
            '''"""Cell 3: Verify GPU availability, Assay v0.6.0 version, and hardware preflight."""

from __future__ import annotations

import torch
import assay

assert assay.__version__ == "0.6.0", f"expected assay 0.6.0, got {assay.__version__!r}"
print(f"assay={assay.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / (1024 ** 3):.2f} GB VRAM)")
elif not TINY_REHEARSAL:
    raise RuntimeError("CUDA GPU required for live run; attach an L4 / A100 / G4 runtime or set TINY_REHEARSAL=1")
''',
        ),
        _code_cell(
            "cell-run",
            '''"""Cell 4: Execute all 5 pre-registered studies with budget guard, resume, and error isolation."""

from __future__ import annotations

import json
import v06_colab_study

manifest = v06_colab_study.run_all(
    OUT_DIR,
    canary=CANARY,
    tiny_rehearsal=TINY_REHEARSAL,
    seed=SEED,
    dtype=DTYPE,
    cap_cu=CAP_CU,
    stop_cu=STOP_CU,
    max_wall_s=MAX_WALL_S,
)

print("=== ASSAY v0.6.0 BENCHMARK MANIFEST ===")
print(f"status:          {manifest['status']}")
print(f"mode:            {manifest['mode']}")
print(f"completed:       {manifest['n_studies_completed']} (resumed: {manifest['n_studies_resumed']})")
print(f"failed:          {manifest['n_studies_failed']}")
print(f"budget_skipped:  {manifest['n_studies_skipped_budget']}")
print(f"elapsed_seconds: {manifest['elapsed_seconds']}")
print(f"estimated_cu:    {manifest['estimated_cu_spent']}")
print(f"manifest_sha256: {manifest['manifest_sha256']}")
print(f"out_dir:         {OUT_DIR}")
if manifest.get("full_run_extrapolation"):
    print("extrapolation:  ", json.dumps(manifest["full_run_extrapolation"], sort_keys=True))
''',
        ),
        _code_cell(
            "cell-report",
            '''"""Cell 5: Print rendered benchmark report & artifact SHA-256 inventory (exits 0 cleanly)."""

from __future__ import annotations

report_path = OUT_DIR / "benchmark_report.md"
if report_path.is_file():
    print(report_path.read_text(encoding="utf-8"))

manifest_path = OUT_DIR / "manifest.json"
if manifest_path.is_file():
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"Emitted {len(data.get('files', {}))} artifact files in {OUT_DIR}:")
    for name, info in sorted(data.get("files", {}).items()):
        print(f"  {name:<52} {info['bytes']:>10,} B  sha256={info['sha256'][:16]}")
''',
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render_notebook_bytes(study_script: Path = STUDY_SCRIPT) -> bytes:
    sha = _sha256_file(study_script)
    nb = build_notebook_dict(sha)
    text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    raw = text.encode("utf-8")
    assert b"\r" not in raw
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check notebooks/assay_v06_real_models_colab.ipynb.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output .ipynb path")
    parser.add_argument("--check", action="store_true", help="verify existing notebook matches rebuilt bytes exactly")
    args = parser.parse_args(argv)

    rebuilt = render_notebook_bytes()
    if args.check:
        if not args.out.is_file():
            print(f"missing notebook: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_bytes()
        if existing != rebuilt:
            print(f"notebook out of date: {args.out} (re-run build_v06_colab_notebook.py)", file=sys.stderr)
            return 1
        print(f"OK byte-identical: {args.out} ({len(rebuilt)} bytes, sha256={hashlib.sha256(rebuilt).hexdigest()})")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(rebuilt)
    print(f"Wrote {args.out} ({len(rebuilt)} bytes, sha256={hashlib.sha256(rebuilt).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
