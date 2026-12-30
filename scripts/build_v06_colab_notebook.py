"""Deterministically build ``notebooks/assay_v06_real_models_colab.ipynb`` and the staged PEP-427 wheel.

    python scripts/build_v06_colab_notebook.py
    python scripts/build_v06_colab_notebook.py --check
    python scripts/build_v06_colab_notebook.py --emit-wheel path/to/assay-0.6.0-py3-none-any.whl

Pins three immutable SHA-256 digests inside Cell 1 of the notebook:
  1. ``PINNED_STUDY_SHA256`` — exact SHA-256 of ``scripts/v06_colab_study.py``.
  2. ``PINNED_WHEEL_SHA256`` — exact SHA-256 of the deterministic pure-Python PEP-427 wheel
     ``assay-0.6.0-py3-none-any.whl`` built from ``src/assay/`` + ``pyproject.toml``.
  3. ``PINNED_SRC_INVENTORY_SHA256`` — exact SHA-256 inventory of ``src/assay/`` for local offline checkouts.

All notebook code cells omit ``from __future__ import annotations`` so ``colab exec --env`` prelude injection
compiles cleanly. Rebuilding twice produces byte-identical wheel and ``.ipynb`` outputs (LF only, 0 outputs).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY_SCRIPT = REPO / "scripts" / "v06_colab_study.py"
DEFAULT_OUT = REPO / "notebooks" / "assay_v06_real_models_colab.ipynb"
PKG_VERSION = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
WHEEL_FILENAME = f"assay-{PKG_VERSION}-py3-none-any.whl"
FIXED_ZIP_TIMESTAMP = (2026, 1, 1, 0, 0, 0)
FIXED_ZIP_PERMS = 0o644 << 16
_TEXT_SUFFIXES = frozenset({
    ".py", ".pyi", ".json", ".toml", ".md", ".txt", ".html", ".css", ".js",
    ".svg", ".yml", ".yaml", ".cfg", ".ini", ".sh", ".ps1", ".ipynb", ".cff",
})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_canonical_bytes(path: Path) -> bytes:
    """Read file bytes, normalizing CRLF -> LF on text files for OS-independent hashing & wheels."""
    raw = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        return raw.replace(b"\r\n", b"\n")
    return raw


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(_read_canonical_bytes(path))


def _iter_assay_pkg_files(src_root: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(rel_posix_path, path)`` pairs for all package files under ``src/assay/``."""
    pkg_dir = src_root / "assay"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"package directory not found: {pkg_dir}")
    entries: list[tuple[str, Path]] = []
    for fp in pkg_dir.rglob("*"):
        if not fp.is_file():
            continue
        if "__pycache__" in fp.parts or fp.suffix.lower() in (".pyc", ".pyo"):
            continue
        rel_posix = fp.relative_to(src_root).as_posix()
        entries.append((rel_posix, fp))
    entries.sort(key=lambda item: item[0])
    return entries


def compute_src_inventory_sha256(repo_root: Path = REPO) -> str:
    """Compute a deterministic SHA-256 digest over every non-bytecode file under ``src/assay/``."""
    h = hashlib.sha256()
    for rel_posix, fp in _iter_assay_pkg_files(repo_root / "src"):
        raw = _read_canonical_bytes(fp)
        file_sha = _sha256_bytes(raw)
        h.update(f"{rel_posix}\t{len(raw)}\t{file_sha}\n".encode())
    return h.hexdigest()


def _record_digest(data: bytes) -> str:
    b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def _write_deterministic_zip_entry(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    zinfo = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIMESTAMP)
    zinfo.compress_type = zipfile.ZIP_DEFLATED
    zinfo.create_system = 3
    zinfo.external_attr = FIXED_ZIP_PERMS
    zf.writestr(zinfo, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def build_wheel_bytes(repo_root: Path = REPO) -> bytes:
    """Build a deterministic pure-Python PEP-427 wheel ``assay-0.6.0-py3-none-any.whl`` in memory."""
    pyproject_path = repo_root / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = pyproject["project"]
    name = str(project["name"])
    version = str(project["version"])
    summary = str(project.get("description", "")).strip()
    requires_python = str(project.get("requires-python", ">=3.11")).strip()
    license_name = str(project.get("license", "Apache-2.0")).strip()
    dependencies = [str(dep).strip() for dep in project.get("dependencies", [])]
    scripts = {str(k): str(v) for k, v in sorted((project.get("scripts") or {}).items())}

    dist_info = f"{name}-{version}.dist-info"
    meta_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        f"Summary: {summary}",
        f"License: {license_name}",
        f"Requires-Python: {requires_python}",
    ]
    for dep in dependencies:
        meta_lines.append(f"Requires-Dist: {dep}")
    metadata_bytes = ("\n".join(meta_lines) + "\n\n").encode("utf-8")

    wheel_bytes_meta = (
        "\n".join([
            "Wheel-Version: 1.0",
            "Generator: assay-deterministic-wheel-builder",
            "Root-Is-Purelib: true",
            "Tag: py3-none-any",
        ])
        + "\n"
    ).encode("utf-8")

    ep_lines = ["[console_scripts]"]
    for ep_name, ep_target in scripts.items():
        ep_lines.append(f"{ep_name} = {ep_target}")
    entry_points_bytes = ("\n".join(ep_lines) + "\n").encode("utf-8")

    staged_entries: list[tuple[str, bytes]] = []
    for rel_posix, fp in _iter_assay_pkg_files(repo_root / "src"):
        staged_entries.append((rel_posix, _read_canonical_bytes(fp)))

    staged_entries.append((f"{dist_info}/METADATA", metadata_bytes))
    staged_entries.append((f"{dist_info}/WHEEL", wheel_bytes_meta))
    staged_entries.append((f"{dist_info}/entry_points.txt", entry_points_bytes))

    record_lines = [f"{arc},{_record_digest(raw)},{len(raw)}" for arc, raw in staged_entries]
    record_arc = f"{dist_info}/RECORD"
    record_lines.append(f"{record_arc},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, raw in staged_entries:
            _write_deterministic_zip_entry(zf, arc, raw)
        _write_deterministic_zip_entry(zf, record_arc, record_bytes)
    return buf.getvalue()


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


def build_notebook_dict(
    study_sha256: str,
    wheel_sha256: str,
    src_inventory_sha256: str,
) -> dict[str, object]:
    """Construct the canonical nbformat-4 notebook dictionary (zero ``from __future__`` in cells)."""
    cells = [
        _md_cell(
            "cell-title",
            """# Assay v0.6.0 — Pre-Registered Real-Model GPU Benchmark

Self-contained, leak-proof, audit-hardened Google Colab benchmark running all 5 pre-registered
Assay v0.6.0 studies on public, ungated Qwen3 pairs (`Qwen/Qwen3-0.6B-Base -> Qwen/Qwen3-0.6B`
and `Qwen/Qwen3-1.7B-Base -> Qwen/Qwen3-1.7B`).

- **Default safe mode (`CANARY = True`):** **`EXPLORATORY / TIMING, PARITY & PIPELINE CANARY ONLY`** (`CAP_CU = 1.0`, `STOP_CU = 0.8`, `MAX_WALL_S = 300`, `qwen3_0.6b` only; NOT used for formal Holm claims).
- **Full pre-registered mode (`CANARY = False`):** Confirmatory benchmark (`CAP_CU = 9.5`, `STOP_CU = 8.0`, `MAX_WALL_S = 4200`, **L4 GPU preferred**, `MIN_VRAM_GB = 20.0`, Holm `m / (B + 1) <= 0.05` across every study).
- **Offline rehearsal (`TINY_REHEARSAL = True`):** Runs all 5 studies on `tiny_transplant_pair` at `0.00 CU` (`CAP_CU = 0.0`, `STOP_CU = 0.0`).
- **Zero `userdata` & zero unpinned `git clone`:** Optional `HF_TOKEN` is read only from `os.environ`; stages immutable SHA-256-pinned wheel + study driver fail-closed.
""",
        ),
        _code_cell(
            "cell-config",
            f'''"""Cell 1: Pre-registered execution flags, budget ceilings, and immutable SHA-256 pins."""

import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

from packaging.version import Version


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes"):
        return True
    if norm in ("0", "false", "no"):
        return False
    raise ValueError(
        f"Invalid boolean environment variable {{name}}={{raw!r}}; expected 1/true/yes or 0/false/no."
    )


# Execution mode (safe Exploratory Canary by default; fail-closed on invalid values)
CANARY = _parse_env_bool("CANARY", True)
TINY_REHEARSAL = _parse_env_bool("TINY_REHEARSAL", False)

# Explicit compute-unit & wall-clock ceilings matching docs/PREREG_V06_EMPIRICAL_BENCHMARK.md
if TINY_REHEARSAL:
    CAP_CU = 0.0
    STOP_CU = 0.0
    MAX_WALL_S = 300.0
elif CANARY:
    CAP_CU = 1.0
    STOP_CU = 0.8
    MAX_WALL_S = 300.0
else:
    CAP_CU = 9.5
    STOP_CU = 8.0
    MAX_WALL_S = 4200.0

SEED = int(os.environ.get("ASSAY_SEED", "0"))
DTYPE = os.environ.get("ASSAY_DTYPE", "bfloat16")
if not CANARY and not TINY_REHEARSAL and (
    type(SEED) is not int or SEED != 0 or not isinstance(DTYPE, str) or DTYPE != "bfloat16"
):
    raise ValueError("Full confirmatory mode requires ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16 per PREREG")
OUT_DIR = Path(os.environ.get("ASSAY_OUT_DIR", "/content/assay_v06_results"))
REPO_DIR = Path(os.environ.get("ASSAY_REPO_DIR", "/content/assay"))

# Fail-closed immutable SHA-256 pins (driver, PEP-427 wheel, and local src/assay inventory)
PINNED_STUDY_SHA256 = "{study_sha256}"
PINNED_WHEEL_SHA256 = "{wheel_sha256}"
PINNED_SRC_INVENTORY_SHA256 = "{src_inventory_sha256}"

print(
    f"Mode: CANARY={{CANARY}} TINY_REHEARSAL={{TINY_REHEARSAL}} | "
    f"CAP_CU={{CAP_CU}} STOP_CU={{STOP_CU}} MAX_WALL_S={{MAX_WALL_S}}"
)
print(f"Pinned driver SHA-256: {{PINNED_STUDY_SHA256}}")
print(f"Pinned wheel  SHA-256: {{PINNED_WHEEL_SHA256}}")
print(f"Pinned src    SHA-256: {{PINNED_SRC_INVENTORY_SHA256}}")
''',
        ),
        _code_cell(
            "cell-install",
            f'''"""Cell 2: Verify SHA-256-pinned wheel & study driver fail-closed (no remote repo cloning)."""


_TEXT_SUFFIXES = frozenset({{
    ".py", ".pyi", ".json", ".toml", ".md", ".txt", ".html", ".css", ".js",
    ".svg", ".yml", ".yaml", ".cfg", ".ini", ".sh", ".ps1", ".ipynb", ".cff",
}})


def _read_canonical_bytes(p: Path) -> bytes:
    raw = p.read_bytes()
    if p.suffix.lower() in _TEXT_SUFFIXES:
        return raw.replace(b"\\r\\n", b"\\n")
    return raw


def _sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_text_path(p: Path) -> str:
    return hashlib.sha256(_read_canonical_bytes(p)).hexdigest()


def _compute_local_src_inventory_sha256(src_root: Path) -> str:
    pkg_dir = src_root / "assay"
    entries = []
    for fp in pkg_dir.rglob("*"):
        if not fp.is_file():
            continue
        if "__pycache__" in fp.parts or fp.suffix.lower() in (".pyc", ".pyo"):
            continue
        entries.append((fp.relative_to(src_root).as_posix(), fp))
    entries.sort(key=lambda item: item[0])
    h = hashlib.sha256()
    for rel_posix, fp in entries:
        raw = _read_canonical_bytes(fp)
        h.update(f"{{rel_posix}}\\t{{len(raw)}}\\t{{hashlib.sha256(raw).hexdigest()}}\\n".encode())
    return h.hexdigest()


# 1. Resolve and verify STUDY_PATH fail-closed
if os.environ.get("ASSAY_STUDY_PATH"):
    STUDY_PATH = Path(os.environ["ASSAY_STUDY_PATH"])
else:
    _study_cands = [
        Path("/content/v06_colab_study.py"),
        REPO_DIR / "scripts" / "v06_colab_study.py",
        Path.cwd() / "scripts" / "v06_colab_study.py",
        Path.cwd().parent / "scripts" / "v06_colab_study.py",
    ]
    STUDY_PATH = next((p for p in _study_cands if p.is_file()), _study_cands[0])

if not STUDY_PATH.is_file():
    raise RuntimeError(
        f"Pinned study driver not found at {{STUDY_PATH}}; stage via "
        "--upload scripts/v06_colab_study.py:/content/v06_colab_study.py "
        "(unpinned remote repository cloning is disabled)."
    )
actual_study_sha = _sha256_text_path(STUDY_PATH)
if actual_study_sha != PINNED_STUDY_SHA256:
    raise RuntimeError(
        f"FAIL-CLOSED SHA-256 MISMATCH for {{STUDY_PATH}}: "
        f"expected {{PINNED_STUDY_SHA256}}, got {{actual_study_sha}}"
    )
print(f"Driver SHA-256 verified: {{actual_study_sha}} ({{STUDY_PATH}})")

# 2. Resolve and verify immutable wheel (or pinned local src/assay checkout) fail-closed
if os.environ.get("ASSAY_WHEEL_PATH"):
    WHEEL_PATH = Path(os.environ["ASSAY_WHEEL_PATH"])
    if not WHEEL_PATH.is_file():
        raise RuntimeError(f"ASSAY_WHEEL_PATH does not exist: {{WHEEL_PATH}}")
else:
    WHEEL_PATH = Path("/content/{WHEEL_FILENAME}")

if WHEEL_PATH.is_file():
    actual_wheel_sha = _sha256_path(WHEEL_PATH)
    if actual_wheel_sha != PINNED_WHEEL_SHA256:
        raise RuntimeError(
            f"FAIL-CLOSED WHEEL SHA-256 MISMATCH for {{WHEEL_PATH}}: "
            f"expected {{PINNED_WHEEL_SHA256}}, got {{actual_wheel_sha}}"
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(WHEEL_PATH)],
        check=True,
    )
    importlib.invalidate_caches()
    print(f"Wheel SHA-256 verified & installed: {{actual_wheel_sha}} ({{WHEEL_PATH}})")
else:
    _repo_cands = [REPO_DIR, Path.cwd(), Path.cwd().parent]
    _local_repo = next((r for r in _repo_cands if (r / "src" / "assay").is_dir()), None)
    if _local_repo is None:
        raise RuntimeError(
            "Immutable Assay v{PKG_VERSION} package missing: upload {WHEEL_FILENAME} and "
            "scripts/v06_colab_study.py via --upload <local_wheel>:/content/{WHEEL_FILENAME} "
            "--upload scripts/v06_colab_study.py:/content/v06_colab_study.py "
            "(unpinned remote repository cloning is prohibited)."
        )
    actual_src_sha = _compute_local_src_inventory_sha256(_local_repo / "src")
    if actual_src_sha != PINNED_SRC_INVENTORY_SHA256:
        raise RuntimeError(
            f"FAIL-CLOSED SRC INVENTORY SHA-256 MISMATCH in {{_local_repo / 'src'}}: "
            f"expected {{PINNED_SRC_INVENTORY_SHA256}}, got {{actual_src_sha}}"
        )
    if str(_local_repo / "src") not in sys.path:
        sys.path.insert(0, str(_local_repo / "src"))
    print(f"Local src/assay inventory SHA-256 verified: {{actual_src_sha}} ({{_local_repo / 'src'}})")

if str(STUDY_PATH.parent) not in sys.path:
    sys.path.insert(0, str(STUDY_PATH.parent))

# 3. Verify/upgrade lightweight HF deps ONLY when missing or < minimum (never touches Colab CUDA torch!)
install_specs = []
for pkg_name, min_ver, req_spec in (
    ("transformers", "5.2", "transformers>=5.2"),
    ("safetensors", None, "safetensors"),
    ("huggingface_hub", "0.24", "huggingface_hub>=0.24"),
):
    try:
        inst_ver = importlib.metadata.version(pkg_name)
        if min_ver is not None and Version(inst_ver) < Version(min_ver):
            install_specs.append(req_spec)
    except importlib.metadata.PackageNotFoundError:
        install_specs.append(req_spec)

if install_specs:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *install_specs], check=True)
    importlib.invalidate_caches()

import transformers  # noqa: E402

assert Version(transformers.__version__) >= Version("5.2"), (
    f"transformers>=5.2 required for Assay v{PKG_VERSION}, got {{transformers.__version__!r}}"
)
print(f"transformers={{transformers.__version__}} verified (>=5.2)")
''',
        ),
        _code_cell(
            "cell-verify-env",
            f'''"""Cell 3: Verify Assay v{PKG_VERSION}, transformers>=5.2, and CUDA GPU VRAM >= 20.0 GB."""

import torch  # noqa: E402

import assay  # noqa: E402

assert assay.__version__ == "{PKG_VERSION}", f"expected assay {PKG_VERSION}, got {{assay.__version__!r}}"
assert Version(transformers.__version__) >= Version("5.2"), (
    f"expected transformers>=5.2, got {{transformers.__version__!r}}"
)
print(
    f"assay={{assay.__version__}} transformers={{transformers.__version__}} "
    f"torch={{torch.__version__}} cuda={{torch.cuda.is_available()}}"
)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024.0 ** 3)
    print(f"GPU: {{props.name}} ({{vram_gb:.2f}} GB VRAM)")
    if not TINY_REHEARSAL and vram_gb < 20.0:
        raise RuntimeError(
            f"GPU VRAM {{vram_gb:.2f}} GB < required 20.0 GB (15 GB T4 is blocked; attach an L4 / A100 / G4 runtime)"
        )
elif not TINY_REHEARSAL:
    raise RuntimeError("CUDA GPU required for live run; attach an L4 / A100 / G4 runtime or set TINY_REHEARSAL=1")
''',
        ),
        _code_cell(
            "cell-run",
            '''"""Cell 4: Execute all 5 pre-registered studies with budget guard, resume, and error isolation."""

import v06_colab_study  # noqa: E402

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
print(f"status:          {manifest['status']} (final={manifest['final']})")
print(f"mode:            {manifest['mode']}")
print(
    f"completed:       {manifest['n_studies_completed']}/{len(manifest['expected_studies'])} "
    f"(resumed: {manifest['n_studies_resumed']})"
)
print(f"failed:          {manifest['n_studies_failed']}")
print(f"budget_skipped:  {manifest['n_studies_skipped_budget']}")
print(f"elapsed_seconds: {manifest['elapsed_seconds']}")
print(f"estimated_cu:    {manifest['estimated_cu_spent']}")
print(f"manifest_sha256: {manifest['manifest_sha256']}")
print(f"out_dir:         {OUT_DIR}")
if manifest.get("full_run_extrapolation"):
    print("timing_note:    ", json.dumps(manifest["full_run_extrapolation"], sort_keys=True))
''',
        ),
        _code_cell(
            "cell-report",
            '''"""Cell 5: Print rendered benchmark report & artifact SHA-256 inventory (exits 0 cleanly)."""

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


def render_notebook_bytes(study_script: Path = STUDY_SCRIPT, repo_root: Path = REPO) -> bytes:
    study_sha = _sha256_file(study_script)
    wheel_sha = _sha256_bytes(build_wheel_bytes(repo_root))
    src_inv_sha = compute_src_inventory_sha256(repo_root)
    nb = build_notebook_dict(study_sha, wheel_sha, src_inv_sha)
    text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    raw = text.encode("utf-8")
    assert b"\r" not in raw
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check notebooks/assay_v06_real_models_colab.ipynb.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output .ipynb path")
    parser.add_argument("--check", action="store_true", help="verify existing notebook matches rebuilt bytes exactly")
    parser.add_argument(
        "--emit-wheel",
        type=Path,
        default=None,
        help="optional staging path to write deterministic assay-0.6.0-py3-none-any.whl",
    )
    args = parser.parse_args(argv)

    wheel_bytes = build_wheel_bytes(REPO)
    wheel_sha = _sha256_bytes(wheel_bytes)
    if args.emit_wheel is not None:
        args.emit_wheel.parent.mkdir(parents=True, exist_ok=True)
        args.emit_wheel.write_bytes(wheel_bytes)
        print(f"Wrote wheel {args.emit_wheel} ({len(wheel_bytes)} bytes, sha256={wheel_sha})")

    rebuilt = render_notebook_bytes()
    rebuilt_sha = _sha256_bytes(rebuilt)
    if args.check:
        if not args.out.is_file():
            print(f"missing notebook: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_bytes().replace(b"\r\n", b"\n")
        if existing != rebuilt:
            print(f"notebook out of date: {args.out} (re-run build_v06_colab_notebook.py)", file=sys.stderr)
            return 1
        print(f"OK byte-identical: {args.out} ({len(rebuilt)} bytes, sha256={rebuilt_sha}, wheel_sha256={wheel_sha})")
        return 0

    if args.emit_wheel is not None and args.out == DEFAULT_OUT and args.out.is_file() and args.out.read_bytes() == rebuilt:
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(rebuilt)
    print(f"Wrote {args.out} ({len(rebuilt)} bytes, sha256={rebuilt_sha}, wheel_sha256={wheel_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
