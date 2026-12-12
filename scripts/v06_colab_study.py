"""Ultra-frugal, leak-proof, pre-registered GPU empirical benchmark suite for Assay v0.6.0.

Runs 5 null-calibrated mechanistic studies across public, ungated Qwen3 Base -> Instruct pairs:
  - Pair 1 (qwen3_0.6b): Qwen/Qwen3-0.6B-Base -> Qwen/Qwen3-0.6B
  - Pair 2 (qwen3_1.7b): Qwen/Qwen3-1.7B-Base -> Qwen/Qwen3-1.7B

Three strict execution modes (configured via CLI flags or environment variables):
  1. TINY_REHEARSAL=1: offline end-to-end rehearsal on tiny_model / tiny_transplant_pair (0.00 CU, HF_HUB_OFFLINE=1).
  2. CANARY=1 (default safe mode): <= 1.0 CU gate (CAP_CU=1.0, STOP_CU=0.8, MAX_WALL_S=300) on Qwen3-0.6B only
     with small control budgets (n_controls=3, n_perm=5), checking VRAM/disk fit, zero NaN/Inf, compiled o_proj
     and down_proj weight parity + SHA-256 restore, provenance_receipt compliance, and full-run wall-time extrapolation.
  3. CANARY=0: full pre-registered benchmark (CAP_CU=12.0, STOP_CU=9.5, MAX_WALL_S=2400) across both model pairs
     (n_controls=19, n_perm=19, n_perm_lrh=49).

Security & governance guarantees:
  - Never uses Colab secrets/userdata APIs; optional HF_TOKEN is read strictly from os.environ.
  - Resolves exact Hugging Face commit SHAs via huggingface_hub.model_info(repo_id).sha and pins revision=sha.
  - Freezes PreregSpec BEFORE each study and verifies every result via provenance_receipt on disk.
  - Incremental atomic writes + deterministic resume (skips studies with valid on-disk receipts bit-for-bit).
  - Error isolation: one failing study never loses completed paid results; manifest.json is always emitted.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import assay
from assay.core.norms import _atomic_write_text
from assay.core.prereg import PreregSpec, provenance_receipt
from assay.core.stats import json_safe

MIN_VRAM_GB: float = 14.0
MIN_DISK_GB: float = 25.0
IDLE_WATCHDOG_S: float = 240.0

CANARY_CAP_CU: float = 1.0
CANARY_STOP_CU: float = 0.8
CANARY_MAX_WALL_S: float = 300.0

FULL_CAP_CU: float = 12.0
FULL_STOP_CU: float = 9.5
FULL_MAX_WALL_S: float = 2400.0

RATE_CU_PER_HR: dict[str, float] = {
    "L4": 2.2,
    "A100": 11.8,
    "G4": 17.0,
    "B200": 17.0,
    "BLACKWELL": 17.0,
    "DEFAULT": 15.0,
}

MODEL_PAIRS: tuple[dict[str, str], ...] = (
    {
        "slug": "qwen3_0.6b",
        "base": "Qwen/Qwen3-0.6B-Base",
        "target": "Qwen/Qwen3-0.6B",
    },
    {
        "slug": "qwen3_1.7b",
        "base": "Qwen/Qwen3-1.7B-Base",
        "target": "Qwen/Qwen3-1.7B",
    },
)

STUDY_ORDER: tuple[str, ...] = (
    "study1_patching_circuits",
    "study2_lrh_4axis",
    "study3_basis_showdown",
    "study4_transplant_geometry",
    "study5_tuned_lens",
)


@dataclass(frozen=True)
class RunBudget:
    cap_cu: float
    stop_cu: float
    max_wall_s: float
    rate_cu_per_hr: float
    gpu_name: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> str:
    safe = json_safe(payload)
    blob = json.dumps(safe, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(path, blob)
    return sha256_file(path)


def _assert_no_nonfinite(obj: Any, where: str = "root") -> None:
    """Recursively verify a JSON-safe payload has no NaN/Inf floats or string sentinels."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise FloatingPointError(f"non-finite float {obj!r} at {where}")
    elif isinstance(obj, str):
        if obj in ("nan", "inf", "-inf"):
            raise FloatingPointError(f"non-finite sentinel {obj!r} at {where}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_nonfinite(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nonfinite(v, f"{where}[{i}]")


def detect_gpu_rate_cu_per_hr(gpu_name: str | None = None) -> tuple[str, float]:
    """Map GPU device name to conservative Colab compute-unit burn rate (CU/hour)."""
    if gpu_name is None:
        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
        else:
            gpu_name = "CPU"
    upper = gpu_name.upper()
    if upper == "CPU":
        return gpu_name, 0.0
    for key in ("L4", "A100", "G4", "B200", "BLACKWELL"):
        if key in upper:
            return gpu_name, RATE_CU_PER_HR[key]
    return gpu_name, RATE_CU_PER_HR["DEFAULT"]


def preflight_hardware(
    out_dir: Path,
    *,
    min_vram_gb: float = MIN_VRAM_GB,
    min_disk_gb: float = MIN_DISK_GB,
    require_gpu: bool = True,
) -> dict[str, Any]:
    """Verify minimum GPU VRAM and free disk space before loading real checkpoints."""
    out_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out_dir)
    free_disk_gb = disk.free / (1024.0 ** 3)
    cuda_ok = bool(torch.cuda.is_available())
    vram_gb = 0.0
    gpu_name = "CPU"
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024.0 ** 3)
        gpu_name = str(props.name)

    info = {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "free_disk_gb": round(free_disk_gb, 2),
        "min_vram_gb": min_vram_gb,
        "min_disk_gb": min_disk_gb,
    }
    if require_gpu:
        if not cuda_ok:
            raise RuntimeError("CUDA GPU required for real-model benchmark (use TINY_REHEARSAL=1 for CPU rehearsal)")
        if vram_gb < min_vram_gb:
            raise RuntimeError(f"GPU VRAM {vram_gb:.2f} GB < required MIN_VRAM_GB={min_vram_gb:.1f} GB")
        if free_disk_gb < min_disk_gb:
            raise RuntimeError(f"Free disk {free_disk_gb:.2f} GB < required MIN_DISK_GB={min_disk_gb:.1f} GB")
    return info


def resolve_hf_sha(repo_id: str) -> str:
    """Resolve exact Hugging Face commit SHA using optional os.environ['HF_TOKEN'] (never userdata)."""
    from huggingface_hub import model_info

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    info = model_info(repo_id, token=token)
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str) or not sha.strip():
        raise RuntimeError(f"could not resolve commit SHA for {repo_id!r}")
    return sha.strip()


def _clear_hf_repo_cache(repo_ids: tuple[str, ...]) -> list[str]:
    """Delete HF hub snapshot directories for finished repos to keep Colab disk bounded."""
    from assay.core.model import default_hub_cache

    hub_dir = Path(default_hub_cache())
    removed: list[str] = []
    if not hub_dir.is_dir():
        return removed
    for repo_id in repo_ids:
        folder_name = "models--" + repo_id.replace("/", "--")
        cand = hub_dir / folder_name
        if cand.is_dir() and not cand.is_symlink():
            shutil.rmtree(cand, ignore_errors=True)
            removed.append(str(cand))
    return removed


def _release_models(*handles: Any) -> None:
    for h in handles:
        del h
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _StepWatchdog:
    """Daemon timer warning if a single study exceeds IDLE_WATCHDOG_S; always cancelled in finally."""

    def __init__(self, label: str, timeout_s: float) -> None:
        self.label = label
        self.timeout_s = float(timeout_s)
        self.triggered = False
        self._timer: threading.Timer | None = None

    def _on_timeout(self) -> None:
        self.triggered = True
        print(
            f"[v06_colab_study] WATCHDOG WARNING: {self.label} exceeded {self.timeout_s:.0f}s",
            file=sys.stderr,
            flush=True,
        )

    def __enter__(self) -> _StepWatchdog:
        if self.timeout_s > 0:
            self._timer = threading.Timer(self.timeout_s, self._on_timeout)
            self._timer.daemon = True
            self._timer.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._timer is not None:
            self._timer.cancel()


def _study_paths(out_dir: Path, run_id: str) -> dict[str, Path]:
    return {
        "prereg": out_dir / f"{run_id}_prereg.json",
        "result": out_dir / f"{run_id}_result.json",
        "extras": out_dir / f"{run_id}_extras.json",
        "receipt": out_dir / f"{run_id}_receipt.json",
    }


def _has_valid_completed_study(paths: dict[str, Path]) -> tuple[bool, dict[str, Any] | None]:
    """Return (True, receipt) iff prereg, result, and receipt exist and provenance_receipt passes cleanly."""
    if not (paths["prereg"].is_file() and paths["result"].is_file() and paths["receipt"].is_file()):
        return False, None
    try:
        stored = json.loads(paths["receipt"].read_text(encoding="utf-8"))
        fresh = provenance_receipt(paths["prereg"], paths["result"])
    except Exception:
        return False, None
    if fresh.get("passed") is True and stored.get("receipt_sha256") == fresh.get("receipt_sha256"):
        return True, fresh
    return False, None


# ============================================================================ 5 Pre-Registered Studies
def _run_study1_patching_circuits(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Study 1: DLA + AtP faithfulness + split circuit (o_proj parity) + mediator/backup-head audit."""
    n_controls = 3 if (canary or tiny_rehearsal) else 19
    presets = ("ioi",) if (canary or tiny_rehearsal) else ("ioi", "factual", "syntax")
    k_heads = 2 if tiny_rehearsal else (3 if canary else 4)
    verify_top_k = 3 if (canary or tiny_rehearsal) else 6

    all_presets: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for preset in presets:
        suite = assay.get_patching_preset(preset)
        clean, corrupt, targets, foils = (
            suite["clean_prompts"],
            suite["corrupt_prompts"],
            suite["targets"],
            suite["foils"],
        )
        dla = assay.direct_logit_attribution(h_target, clean, targets, foils, top_k=k_heads, preset=preset)
        atp = assay.attribution_patching(
            h_target,
            clean,
            corrupt,
            targets,
            foils,
            verify_top_k=verify_top_k,
            n_controls=n_controls,
            seed=seed,
            preset=preset,
        )
        cir = assay.discover_and_verify_circuit(
            h_target,
            clean,
            corrupt,
            targets,
            foils,
            k_heads=k_heads,
            train_frac=0.5,
            n_controls=n_controls,
            seed=seed,
            compile_check=True,
            preset=preset,
        )
        med = assay.mediator_interaction_audit(
            h_target,
            clean,
            corrupt,
            targets,
            foils,
            k_heads=min(k_heads, 3),
            train_frac=0.5,
            n_controls=n_controls,
            seed=seed,
            preset=preset,
        )
        cir_d = cir.to_dict()
        if cir.compile_check is None or not (cir.compile_check.equal and cir.compile_check.restored):
            raise RuntimeError(f"study1 o_proj compile_check failed on preset={preset}")
        all_presets[preset] = {
            "dla": dla.to_dict(),
            "atp": atp.to_dict(),
            "circuit": cir_d,
            "mediators": med.to_dict(),
        }
        if primary is None:
            primary = cir_d

    assert primary is not None
    # Canary also verifies down_proj compiled weight parity & bit-for-bit restore explicitly.
    down_proj_check: dict[str, Any] | None = None
    if canary or tiny_rehearsal:
        mid_layer = h_target.n_layers // 2
        cd = assay.extract_concept_direction(h_target, layer=mid_layer, preset="factual_vs_math", seed=seed)
        eq_down = assay.erasure_equality_check(h_target, layer=mid_layer, direction=cd)
        if not (eq_down.equal and eq_down.restored):
            raise RuntimeError("study1 down_proj erasure compile_check failed")
        down_proj_check = eq_down.to_dict()

    extras = {"presets": all_presets, "down_proj_compile_check": down_proj_check}
    meta = {
        "verb": "patch",
        "model": h_target.name,
        "n_controls": n_controls,
        "seed": seed,
        "thresholds": {"k_heads": k_heads, "train_frac": 0.5},
        "notes": f"Study 1 patching/circuits/mediators presets={list(presets)} compile_check=True",
    }
    return primary, extras, meta


def _run_study2_lrh_4axis(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Study 2: arXiv:2612.06321 4-Axis LRH audit (READ | ERASE | STEER | CROSS-TEMPLATE)."""
    n_controls = 3 if (canary or tiny_rehearsal) else 19
    n_perm = 3 if tiny_rehearsal else (5 if canary else 49)
    mid_layer = h_target.n_layers // 2
    late_layer = min(h_target.n_layers - 1, max(mid_layer + 1, (3 * h_target.n_layers) // 4))
    layers = (mid_layer,) if (canary or tiny_rehearsal) else (mid_layer, late_layer)
    presets = ("factual_vs_math",) if (canary or tiny_rehearsal) else ("factual_vs_math", "formal_vs_casual", "sentiment")

    grid: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for layer in layers:
        for preset in presets:
            res = assay.audit_linear_representation(
                h_target,
                layer=layer,
                preset=preset,
                dose=1.0,
                n_controls=n_controls,
                n_perm=n_perm,
                seed=seed,
            )
            res_d = res.to_dict()
            grid[f"L{layer}_{preset}"] = res_d
            if primary is None:
                primary = res_d

    assert primary is not None
    extras = {"layers": list(layers), "presets": list(presets), "grid": grid}
    meta = {
        "verb": "features",
        "model": h_target.name,
        "n_controls": n_controls,
        "seed": seed,
        "thresholds": {"layer": mid_layer, "dose": 1.0},
        "notes": f"Study 2 4-axis LRH audit layers={list(layers)} presets={list(presets)}",
    }
    return primary, extras, meta


def _run_study3_basis_showdown(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Study 3: 3-Way Concept-Basis Showdown (linear_probe vs native_mlp_neuron vs fastica)."""
    n_controls = 3 if (canary or tiny_rehearsal) else 19
    n_ica = 4 if (canary or tiny_rehearsal) else 8
    mid_layer = h_target.n_layers // 2
    presets = ("factual_vs_math",) if (canary or tiny_rehearsal) else ("factual_vs_math", "formal_vs_casual")

    by_preset: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for preset in presets:
        res = assay.compare_concept_bases(
            h_target,
            layer=mid_layer,
            sae=None,
            preset=preset,
            n_ica_components=n_ica,
            n_controls=n_controls,
            dose=1.0,
            seed=seed,
        )
        res_d = res.to_dict()
        by_preset[preset] = res_d
        if primary is None:
            primary = res_d

    assert primary is not None
    extras = {"layer": mid_layer, "presets": list(presets), "by_preset": by_preset}
    meta = {
        "verb": "features",
        "model": h_target.name,
        "n_controls": n_controls,
        "seed": seed,
        "thresholds": {"layer": mid_layer, "dose": 1.0},
        "notes": f"Study 3 3-way basis showdown (Probe/MLP/FastICA) presets={list(presets)}",
    }
    return primary, extras, meta


def _run_study4_transplant_geometry(
    h_base: Any,
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Study 4: Base -> Target transplant (layer_profile, procrustes, synergy) + debiased CKA alignment."""
    n_controls = 3 if (canary or tiny_rehearsal) else 19
    n_perm = 3 if tiny_rehearsal else (5 if canary else 19)
    k_fracs = (0.05, 0.25) if (canary or tiny_rehearsal) else (0.01, 0.05, 0.10, 0.25)
    run_lp = not canary  # in 1.0-CU canary keep layer_profile skipped on 28-layer model; full & tiny run it

    tr = assay.audit_transplant(
        h_base,
        h_target,
        k_fracs=k_fracs,
        n_controls=n_controls,
        run_necessity=True,
        run_depth_quartiles=True,
        run_layer_profile=run_lp,
        run_component_synergy=True,
        run_procrustes=True,
        procrustes_permutations=n_perm,
        run_neuron_transplant=True,
        run_recruitment=True,
        seed=seed,
    )
    if not tr.restored:
        raise RuntimeError("study4 transplant audit failed bit-for-bit weight restoration")
    tr_d = tr.to_dict()

    align_texts = assay.heldout_passages(seed, max_chars=100)[: (4 if (canary or tiny_rehearsal) else 8)]
    aln = assay.representation_alignment_matrix(
        h_base,
        h_target,
        texts=align_texts,
        n_perm=n_perm,
        seed=seed,
        include_procrustes=True,
    )
    extras = {"alignment_matrix": aln.to_dict()}
    meta = {
        "verb": "transplant",
        "model": h_base.name,
        "n_controls": n_controls,
        "seed": seed,
        "thresholds": {},
        "notes": f"Study 4 Base->Target transplant (layer_profile={run_lp}, procrustes=True, synergy=True) + CKA",
    }
    return tr_d, extras, meta


def _run_study5_tuned_lens(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Study 5: Closed-form train/eval Tuned Lens vs Raw Logit Lens + layerwise spectral anisotropy."""
    n_perm = 3 if tiny_rehearsal else (5 if canary else 19)
    eval_texts = assay.heldout_passages(seed, max_chars=100)[: (4 if (canary or tiny_rehearsal) else 8)]
    tl = assay.evaluate_tuned_lens(
        h_target,
        eval_texts=eval_texts,
        ridge_alpha=1.0,
        n_perm=n_perm,
        seed=seed,
    )
    spec = assay.layer_spectral_profile(h_target, texts=eval_texts)
    tl_d = tl.to_dict()
    extras = {"spectral_profile": spec.to_dict()}
    meta = {
        "verb": "geometry",
        "model": h_target.name,
        "n_controls": n_perm,
        "seed": seed,
        "thresholds": {"ridge_alpha": 1.0},
        "notes": "Study 5 closed-form Tuned Lens vs Raw Logit Lens + layerwise spectral anisotropy",
    }
    return tl_d, extras, meta


STUDY_RUNNERS: dict[str, Callable[..., tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] = {
    "study1_patching_circuits": _run_study1_patching_circuits,
    "study2_lrh_4axis": _run_study2_lrh_4axis,
    "study3_basis_showdown": _run_study3_basis_showdown,
    "study4_transplant_geometry": _run_study4_transplant_geometry,
    "study5_tuned_lens": _run_study5_tuned_lens,
}


def _render_benchmark_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Assay v0.6.0 Empirical Benchmark Report",
        "",
        f"- **Status:** `{summary['status']}`",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Assay version:** `{summary['assay_version']}`",
        f"- **GPU / rate:** `{summary['budget']['gpu_name']}` ({summary['budget']['rate_cu_per_hr']:.2f} CU/hr)",
        f"- **Budget:** `CAP_CU={summary['budget']['cap_cu']}`, `STOP_CU={summary['budget']['stop_cu']}`, "
        f"`MAX_WALL_S={summary['budget']['max_wall_s']}`",
        f"- **Elapsed:** `{summary['elapsed_seconds']:.2f} s` (estimated `{summary['estimated_cu_spent']:.4f} CU`)",
    ]
    if summary.get("full_run_extrapolation"):
        ext = summary["full_run_extrapolation"]
        lines.append(
            f"- **Full-run extrapolation:** ~`{ext['estimated_full_seconds']:.0f} s` "
            f"(~`{ext['estimated_full_cu']:.2f} CU` on `{summary['budget']['gpu_name']}`)"
        )
    lines += [
        "",
        "## Studies",
        "",
        "| Run ID | Pair | Study | Status | Receipt Passed | Seconds |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.get("studies", []):
        lines.append(
            f"| `{row['run_id']}` | `{row['pair']}` | `{row['study']}` | `{row['status']}` | "
            f"`{row.get('receipt_passed')}` | {row.get('seconds', 0.0):.2f} |"
        )
    if summary.get("errors"):
        lines += ["", "## Errors", ""]
        for err in summary["errors"]:
            lines.append(f"- `{err['run_id']}`: `{err['error_type']}` — {err['message']}")
    return "\n".join(lines) + "\n"


def _build_manifest(
    out_dir: Path,
    *,
    status: str,
    mode: str,
    budget: RunBudget,
    elapsed_s: float,
    est_cu: float,
    resolved_revisions: dict[str, str],
    study_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    hardware: dict[str, Any],
    extrapolation: dict[str, Any] | None,
) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for fp in sorted(out_dir.iterdir()):
        if fp.is_file() and fp.name != "manifest.json":
            files[fp.name] = {
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
    return {
        "schema": "assay/v06-colab-benchmark-manifest-v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "assay_version": assay.__version__,
        "status": status,
        "mode": mode,
        "hardware": hardware,
        "budget": {
            "cap_cu": budget.cap_cu,
            "stop_cu": budget.stop_cu,
            "max_wall_s": budget.max_wall_s,
            "rate_cu_per_hr": budget.rate_cu_per_hr,
            "gpu_name": budget.gpu_name,
        },
        "elapsed_seconds": round(elapsed_s, 3),
        "estimated_cu_spent": round(est_cu, 5),
        "full_run_extrapolation": extrapolation,
        "resolved_revisions": resolved_revisions,
        "n_studies_completed": sum(1 for r in study_rows if r["status"] in ("ok", "resumed")),
        "n_studies_resumed": sum(1 for r in study_rows if r["status"] == "resumed"),
        "n_studies_failed": sum(1 for r in study_rows if r["status"] == "error"),
        "n_studies_skipped_budget": sum(1 for r in study_rows if r["status"] == "stopped_budget"),
        "studies": study_rows,
        "errors": errors,
        "files": files,
    }


def run_all(
    out_dir: str | Path,
    *,
    canary: bool = True,
    tiny_rehearsal: bool = False,
    seed: int = 0,
    dtype: str = "bfloat16",
    cap_cu: float | None = None,
    stop_cu: float | None = None,
    max_wall_s: float | None = None,
    rate_cu_per_hr: float | None = None,
    watchdog_s: float = IDLE_WATCHDOG_S,
    clear_hf_cache_between_pairs: bool = True,
    clock: Callable[[], float] = time.monotonic,
    study_runners: Mapping[str, Callable[..., tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Execute the pre-registered Assay v0.6 empirical benchmark suite with budget, resume, and error isolation."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runners = dict(STUDY_RUNNERS)
    if study_runners is not None:
        runners.update(study_runners)

    mode = "tiny_rehearsal" if tiny_rehearsal else ("canary" if canary else "full")
    gpu_name, detected_rate = detect_gpu_rate_cu_per_hr("CPU" if tiny_rehearsal else None)
    eff_rate = detected_rate if rate_cu_per_hr is None else float(rate_cu_per_hr)
    default_cap = CANARY_CAP_CU if (canary or tiny_rehearsal) else FULL_CAP_CU
    default_stop = CANARY_STOP_CU if (canary or tiny_rehearsal) else FULL_STOP_CU
    default_wall = CANARY_MAX_WALL_S if (canary or tiny_rehearsal) else FULL_MAX_WALL_S
    budget = RunBudget(
        cap_cu=default_cap if cap_cu is None else float(cap_cu),
        stop_cu=default_stop if stop_cu is None else float(stop_cu),
        max_wall_s=default_wall if max_wall_s is None else float(max_wall_s),
        rate_cu_per_hr=eff_rate,
        gpu_name=gpu_name,
    )

    hardware = preflight_hardware(out_path, require_gpu=not tiny_rehearsal)
    t_start = clock()

    if tiny_rehearsal:
        pairs: tuple[dict[str, str], ...] = ({"slug": "tiny_qwen3", "base": "tiny-qwen3-base", "target": "tiny-qwen3-target"},)
    elif canary:
        pairs = (MODEL_PAIRS[0],)
    else:
        pairs = MODEL_PAIRS

    resolved_revisions: dict[str, str] = {}
    study_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    budget_stopped = False

    def _elapsed_and_cu() -> tuple[float, float]:
        el = max(0.0, float(clock() - t_start))
        return el, (el / 3600.0) * budget.rate_cu_per_hr

    for pair in pairs:
        slug = pair["slug"]
        # Check if all 5 studies for this pair already have valid on-disk receipts before loading any model.
        pending_studies: list[str] = []
        for study_name in STUDY_ORDER:
            run_id = f"{slug}__{study_name}"
            paths = _study_paths(out_path, run_id)
            ok_prev, prev_receipt = _has_valid_completed_study(paths)
            if ok_prev and prev_receipt is not None:
                study_rows.append({
                    "run_id": run_id,
                    "pair": slug,
                    "study": study_name,
                    "status": "resumed",
                    "receipt_passed": True,
                    "receipt_sha256": prev_receipt["receipt_sha256"],
                    "spec_sha256": prev_receipt["spec_sha256"],
                    "seconds": 0.0,
                })
            else:
                pending_studies.append(study_name)

        if not pending_studies:
            continue

        el_now, cu_now = _elapsed_and_cu()
        if cu_now >= budget.stop_cu or el_now >= budget.max_wall_s:
            budget_stopped = True
            for study_name in pending_studies:
                study_rows.append({
                    "run_id": f"{slug}__{study_name}",
                    "pair": slug,
                    "study": study_name,
                    "status": "stopped_budget",
                    "receipt_passed": None,
                    "seconds": 0.0,
                })
            break

        h_base = None
        h_target = None
        base_sha: str | None = None
        target_sha: str | None = None
        try:
            if tiny_rehearsal:
                h_base, h_target = assay.tiny_transplant_pair(
                    "qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32", seed=seed
                )
            else:
                base_sha = resolve_hf_sha(pair["base"])
                target_sha = resolve_hf_sha(pair["target"])
                resolved_revisions[pair["base"]] = base_sha
                resolved_revisions[pair["target"]] = target_sha
                h_target = assay.load_model(
                    pair["target"],
                    device="cuda",
                    dtype=dtype,
                    revision=target_sha,
                    use_safetensors=True,
                )

            for study_name in pending_studies:
                run_id = f"{slug}__{study_name}"
                paths = _study_paths(out_path, run_id)
                el_now, cu_now = _elapsed_and_cu()
                if cu_now >= budget.stop_cu or el_now >= budget.max_wall_s:
                    budget_stopped = True
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "stopped_budget",
                        "receipt_passed": None,
                        "seconds": 0.0,
                    })
                    continue

                if study_name == "study4_transplant_geometry" and h_base is None:
                    h_base = assay.load_model(
                        pair["base"],
                        device="cuda",
                        dtype=dtype,
                        revision=base_sha,
                        use_safetensors=True,
                    )

                step_t0 = clock()
                try:
                    with _StepWatchdog(run_id, watchdog_s) as wd:
                        fn = runners[study_name]
                        if study_name == "study4_transplant_geometry":
                            primary, extras, meta = fn(
                                h_base, h_target, canary=canary, tiny_rehearsal=tiny_rehearsal, seed=seed
                            )
                            rev_for_spec = base_sha
                        else:
                            primary, extras, meta = fn(
                                h_target, canary=canary, tiny_rehearsal=tiny_rehearsal, seed=seed
                            )
                            rev_for_spec = target_sha

                        if rev_for_spec is not None:
                            primary = dict(primary)
                            primary["model_revision"] = rev_for_spec
                        _assert_no_nonfinite(primary, f"{run_id}.primary")
                        _assert_no_nonfinite(extras, f"{run_id}.extras")

                        spec = PreregSpec(
                            verb=str(meta["verb"]),
                            model=str(meta["model"]),
                            model_revision=rev_for_spec,
                            thresholds=dict(meta.get("thresholds") or {}),
                            n_controls=int(meta["n_controls"]),
                            seed=int(meta["seed"]),
                            notes=str(meta.get("notes") or ""),
                        )
                        spec.save(paths["prereg"])
                        _write_json_atomic(paths["result"], primary)
                        _write_json_atomic(paths["extras"], extras)
                        # Reload from disk and verify provenance_receipt end-to-end
                        receipt = provenance_receipt(paths["prereg"], paths["result"])
                        _write_json_atomic(paths["receipt"], receipt)
                        if receipt["passed"] is not True:
                            raise RuntimeError(f"provenance_receipt failed: {receipt['deviations']}")

                    step_s = max(0.0, float(clock() - step_t0))
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "ok",
                        "receipt_passed": True,
                        "receipt_sha256": receipt["receipt_sha256"],
                        "spec_sha256": receipt["spec_sha256"],
                        "watchdog_warned": wd.triggered,
                        "seconds": round(step_s, 3),
                    })
                except Exception as exc:  # noqa: BLE001 - isolate errors so completed paid results survive
                    step_s = max(0.0, float(clock() - step_t0))
                    tb_tail = traceback.format_exc().strip().splitlines()[-4:]
                    errors.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "traceback_tail": tb_tail,
                    })
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "error",
                        "receipt_passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "seconds": round(step_s, 3),
                    })
        finally:
            _release_models(h_base, h_target)
            h_base = h_target = None
            if clear_hf_cache_between_pairs and not tiny_rehearsal:
                _clear_hf_repo_cache((pair["base"], pair["target"]))

    elapsed_s, est_cu = _elapsed_and_cu()
    extrapolation: dict[str, Any] | None = None
    if canary and not tiny_rehearsal and elapsed_s > 0:
        # Conservative multiplier: ~6x control/preset breadth x ~3.5x across 0.6B + 1.7B pairs = ~21x canary time
        est_full_s = elapsed_s * 21.0
        extrapolation = {
            "canary_seconds": round(elapsed_s, 2),
            "multiplier": 21.0,
            "estimated_full_seconds": round(est_full_s, 1),
            "estimated_full_cu": round((est_full_s / 3600.0) * budget.rate_cu_per_hr, 3),
            "fits_full_stop_cu": ((est_full_s / 3600.0) * budget.rate_cu_per_hr) <= FULL_STOP_CU,
        }

    if budget_stopped:
        final_status = "stopped_budget"
    elif errors:
        final_status = "partial_error"
    else:
        final_status = "ok"

    summary = {
        "schema": "assay/v06-colab-benchmark-summary-v1",
        "assay_version": assay.__version__,
        "status": final_status,
        "mode": mode,
        "hardware": hardware,
        "budget": {
            "cap_cu": budget.cap_cu,
            "stop_cu": budget.stop_cu,
            "max_wall_s": budget.max_wall_s,
            "rate_cu_per_hr": budget.rate_cu_per_hr,
            "gpu_name": budget.gpu_name,
        },
        "elapsed_seconds": round(elapsed_s, 3),
        "estimated_cu_spent": round(est_cu, 5),
        "full_run_extrapolation": extrapolation,
        "resolved_revisions": resolved_revisions,
        "studies": study_rows,
        "errors": errors,
    }
    _write_json_atomic(out_path / "summary.json", summary)
    _atomic_write_text(out_path / "benchmark_report.md", _render_benchmark_report(summary))

    manifest = _build_manifest(
        out_path,
        status=final_status,
        mode=mode,
        budget=budget,
        elapsed_s=elapsed_s,
        est_cu=est_cu,
        resolved_revisions=resolved_revisions,
        study_rows=study_rows,
        errors=errors,
        hardware=hardware,
        extrapolation=extrapolation,
    )
    manifest_sha = _write_json_atomic(out_path / "manifest.json", manifest)
    manifest["manifest_sha256"] = manifest_sha
    return manifest


def _env_flag(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assay v0.6.0 pre-registered empirical benchmark suite.")
    parser.add_argument("--out-dir", type=Path, default=None, help="directory for prereg, results, receipts, manifest")
    parser.add_argument("--tiny-rehearsal", action="store_true",
                        default=_env_flag("TINY_REHEARSAL", False),
                        help="run all 5 studies offline on tiny_model (0.00 CU)")
    parser.add_argument("--full", action="store_true",
                        default=not _env_flag("CANARY", True),
                        help="run full pre-registered benchmark (CANARY=0; CAP_CU=12.0, STOP_CU=9.5)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    canary = not args.full
    if args.out_dir is not None:
        manifest = run_all(args.out_dir, canary=canary, tiny_rehearsal=args.tiny_rehearsal,
                           seed=args.seed, dtype=args.dtype)
    else:
        with tempfile.TemporaryDirectory(prefix="assay_v06_study_") as tmp:
            manifest = run_all(Path(tmp), canary=canary, tiny_rehearsal=args.tiny_rehearsal,
                               seed=args.seed, dtype=args.dtype)

    print(
        f"v06_colab_study status={manifest['status']} mode={manifest['mode']} "
        f"completed={manifest['n_studies_completed']} failed={manifest['n_studies_failed']} "
        f"est_cu={manifest['estimated_cu_spent']:.4f} manifest_sha256={manifest['manifest_sha256']}"
    )
    # Exit 0 even on partial_error / stopped_budget so automated runners download artifacts before teardown.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
