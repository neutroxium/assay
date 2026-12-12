"""Ultra-frugal, leak-proof, pre-registered GPU empirical benchmark suite for Assay v0.6.0.

Runs 5 null-calibrated mechanistic studies across public, ungated Qwen3 Base -> Instruct pairs:
  - Pair 1 (qwen3_0.6b): Qwen/Qwen3-0.6B-Base -> Qwen/Qwen3-0.6B
  - Pair 2 (qwen3_1.7b): Qwen/Qwen3-1.7B-Base -> Qwen/Qwen3-1.7B

Three strict execution modes (configured via CLI flags or environment variables):
  1. TINY_REHEARSAL=1: offline end-to-end rehearsal on tiny_transplant_pair (CAP_CU=0.0, STOP_CU=0.0,
     MAX_WALL_S=300, rate_cu_per_hr=0.0, HF_HUB_OFFLINE=1).
  2. CANARY=1 (default safe mode — EXPLORATORY / TIMING, PARITY & PIPELINE CANARY ONLY): <= 1.0 CU gate
     (CAP_CU=1.0, STOP_CU=0.8, MAX_WALL_S=300) on Qwen3-0.6B only with small control budgets (n_controls=3,
     n_perm=5), checking VRAM/disk fit, zero NaN/Inf, compiled o_proj and down_proj BF16 weight parity +
     SHA-256 restore, provenance_receipt compliance, and heuristic timing. Not used for formal Holm claims.
  3. CANARY=0: full pre-registered confirmatory benchmark (CAP_CU=9.5, STOP_CU=8.0, MAX_WALL_S=4200, L4 GPU
     preferred, MIN_VRAM_GB=20.0) across both model pairs with Holm-reachable null budgets (m / (B + 1) <= 0.05
     for every study family).

Security & governance guarantees:
  - Never uses Colab secrets/userdata APIs; optional HF_TOKEN is read strictly from os.environ.
  - Strictly validates boolean mode env vars (CANARY, TINY_REHEARSAL); rejects typos/empty values fail-closed.
  - Resolves exact Hugging Face commit SHAs via huggingface_hub.model_info(repo_id).sha and pins revision=sha.
  - Freezes PreregSpec to disk strictly BEFORE invoking each study runner (preserving frozen *_prereg.json on
    error or budget stop) and verifies provenance_receipt on disk.
  - Binds base_receipt, result_sha256, extras_sha256, config_sha256, study_config, library_versions, and
    prospective_prereg_saved_utc under extended_receipt_sha256; parameter-bound resume invalidates automatically
    on any config, seed, mode, dtype, driver, library, revision, extras, or receipt tampering.
  - Closes ModelHandle hooks/caches explicitly (releasing h_base immediately after Study 4) to prevent VRAM leaks.
  - Incremental atomic persistence after every study + error isolation across SHA resolution, model loads, and studies.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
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
from assay.core._passages import calibration_passages, evaluation_passages
from assay.core.norms import _atomic_write_text
from assay.core.prereg import PreregSpec, _no_duplicate_object_pairs, provenance_receipt
from assay.core.stats import json_safe

MIN_VRAM_GB: float = 20.0
MIN_DISK_GB: float = 25.0
IDLE_WATCHDOG_S: float = 240.0

TINY_CAP_CU: float = 0.0
TINY_STOP_CU: float = 0.0
TINY_MAX_WALL_S: float = 300.0

CANARY_CAP_CU: float = 1.0
CANARY_STOP_CU: float = 0.8
CANARY_MAX_WALL_S: float = 300.0

FULL_CAP_CU: float = 9.5
FULL_STOP_CU: float = 8.0
FULL_MAX_WALL_S: float = 4200.0

RATE_CU_PER_HR: dict[str, float] = {
    "L4": 4.8,
    "A100": 11.8,
    "G4": 16.84,
    "B200": 16.84,
    "BLACKWELL": 16.84,
    "DEFAULT": 15.0,
}

MODEL_PAIRS: tuple[dict[str, Any], ...] = (
    {
        "slug": "qwen3_0.6b",
        "base": "Qwen/Qwen3-0.6B-Base",
        "target": "Qwen/Qwen3-0.6B",
        "n_layers": 28,
    },
    {
        "slug": "qwen3_1.7b",
        "base": "Qwen/Qwen3-1.7B-Base",
        "target": "Qwen/Qwen3-1.7B",
        "n_layers": 28,
    },
)

STUDY_ORDER: tuple[str, ...] = (
    "study1_patching_circuits",
    "study2_lrh_4axis",
    "study3_basis_showdown",
    "study4_transplant_geometry",
    "study5_tuned_lens",
)


class _BudgetExceededError(RuntimeError):
    """Raised by mid-study budget heartbeats when CU or wall-clock ceilings are reached."""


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


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    safe = json_safe(dict(payload))
    blob = json.dumps(safe, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _driver_sha256() -> str:
    here = Path(__file__).resolve()
    return sha256_file(here) if here.is_file() else ""


def _collect_library_versions(gpu_name: str) -> dict[str, Any]:
    """Capture exact runtime package, CUDA, and GPU versions for cryptographic receipt & manifest binding."""
    import numpy as np
    import transformers

    return {
        "assay": str(assay.__version__),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "numpy": str(np.__version__),
        "cuda": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "gpu_name": str(gpu_name),
    }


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


def _anchor_layers(n_total: int, max_anchors: int = 7) -> list[int]:
    """Deterministic evenly-spaced canonical depth anchors across ``[0, n_total - 1]``."""
    if n_total <= 0 or max_anchors <= 0:
        return []
    if n_total <= max_anchors:
        return list(range(n_total))
    if max_anchors == 1:
        return [0]
    return sorted({round(i * (n_total - 1) / (max_anchors - 1)) for i in range(max_anchors)})


def detect_gpu_rate_cu_per_hr(gpu_name: str | None = None) -> tuple[str, float]:
    """Map GPU device name to calibrated Colab compute-unit burn rate (CU/hour)."""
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


def _resolve_existing_disk_probe(target: Path) -> Path:
    """Return ``target`` (or its nearest existing ancestor directory) for ``shutil.disk_usage``."""
    cand = target.expanduser()
    while not cand.exists() and cand.parent != cand:
        cand = cand.parent
    return cand.resolve() if cand.exists() else Path.cwd()


def preflight_hardware(
    out_dir: Path,
    *,
    min_vram_gb: float = MIN_VRAM_GB,
    min_disk_gb: float = MIN_DISK_GB,
    require_gpu: bool = True,
) -> dict[str, Any]:
    """Verify minimum GPU VRAM (>=20 GB, blocking T4) and free disk on BOTH out_dir and HF hub cache."""
    from assay.core.model import default_hub_cache

    out_dir.mkdir(parents=True, exist_ok=True)
    out_disk = shutil.disk_usage(out_dir)
    free_out_disk_gb = out_disk.free / (1024.0 ** 3)

    hub_cache_path = Path(default_hub_cache()).expanduser()
    if require_gpu:
        hub_cache_path.parent.mkdir(parents=True, exist_ok=True)
    hub_probe = _resolve_existing_disk_probe(hub_cache_path)
    hub_disk = shutil.disk_usage(hub_probe)
    free_hub_disk_gb = hub_disk.free / (1024.0 ** 3)
    free_disk_gb = min(free_out_disk_gb, free_hub_disk_gb)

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
        "free_out_disk_gb": round(free_out_disk_gb, 2),
        "free_hub_cache_disk_gb": round(free_hub_disk_gb, 2),
        "out_dir": str(out_dir),
        "hub_cache_dir": str(hub_cache_path),
        "min_vram_gb": min_vram_gb,
        "min_disk_gb": min_disk_gb,
    }
    if require_gpu:
        if not cuda_ok:
            raise RuntimeError("CUDA GPU required for real-model benchmark (use TINY_REHEARSAL=1 for CPU rehearsal)")
        if vram_gb < min_vram_gb:
            raise RuntimeError(f"GPU VRAM {vram_gb:.2f} GB < required MIN_VRAM_GB={min_vram_gb:.1f} GB")
        if free_out_disk_gb < min_disk_gb:
            raise RuntimeError(
                f"Free disk on out_dir ({out_dir}) {free_out_disk_gb:.2f} GB < required MIN_DISK_GB={min_disk_gb:.1f} GB"
            )
        if free_hub_disk_gb < min_disk_gb:
            raise RuntimeError(
                f"Free disk on HF hub cache ({hub_cache_path}) {free_hub_disk_gb:.2f} GB < "
                f"required MIN_DISK_GB={min_disk_gb:.1f} GB"
            )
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
    """Close ModelHandle hooks/caches to break reference cycles, then run GC and empty CUDA cache."""
    for h in handles:
        if h is not None and hasattr(h, "close"):
            try:
                h.close()
            except Exception:  # noqa: BLE001
                pass
    handles = ()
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


def _resolve_study_params(
    study_name: str,
    *,
    n_layers: int,
    canary: bool,
    tiny_rehearsal: bool,
) -> dict[str, Any]:
    """Single source of truth for prospective PreregSpec, study_config hashing, and study execution."""
    fast = bool(canary or tiny_rehearsal)
    mid_layer = n_layers // 2
    late_layer = min(n_layers - 1, max(mid_layer + 1, (3 * n_layers) // 4))

    if study_name == "study1_patching_circuits":
        k_heads = 2 if tiny_rehearsal else (3 if canary else 4)
        return {
            "verb": "patch",
            "prereg_mode": "circuit",
            "presets": ["ioi"] if fast else ["ioi", "factual", "syntax"],
            "k_heads": k_heads,
            "k_heads_mediators": min(k_heads, 3),
            "verify_top_k": 3 if fast else 6,
            "train_frac": 0.5,
            "n_controls": 3 if fast else 39,
            "compile_check": True,
            "down_proj_compile_check": True,
        }
    if study_name == "study2_lrh_4axis":
        return {
            "verb": "features",
            "prereg_mode": "lrh",
            "layers": [mid_layer] if fast else [mid_layer, late_layer],
            "presets": ["factual_vs_math"] if fast else ["factual_vs_math", "formal_vs_casual", "sentiment"],
            "dose": 1.0,
            "alpha": 0.05,
            "train_frac": 0.5,
            "n_controls": 3 if fast else 79,
            "n_perm": 3 if tiny_rehearsal else (5 if canary else 99),
        }
    if study_name == "study3_basis_showdown":
        return {
            "verb": "features",
            "prereg_mode": "compare",
            "layer": mid_layer,
            "presets": ["factual_vs_math"] if fast else ["factual_vs_math", "formal_vs_casual"],
            "n_ica": 4 if fast else 8,
            "dose": 1.0,
            "train_frac": 0.5,
            "n_controls": 3 if fast else 59,
        }
    if study_name == "study4_transplant_geometry":
        return {
            "verb": "transplant",
            "prereg_mode": None,
            "k_fracs": [0.05, 0.25] if fast else [0.01, 0.05, 0.10, 0.25],
            "n_controls": 3 if fast else 79,
            "run_necessity": True,
            "run_depth_quartiles": True,
            "run_layer_profile": not canary,
            "run_component_synergy": True,
            "run_procrustes": True,
            "procrustes_layers": _anchor_layers(n_layers, 7),
            "procrustes_permutations": 3 if tiny_rehearsal else (5 if canary else 139),
            "procrustes_n_passages": 6,
            "procrustes_max_chars": 140,
            "run_neuron_transplant": True,
            "run_recruitment": True,
            "n_perm_cka": 3 if tiny_rehearsal else (5 if canary else 599),
            "n_align_passages": 4 if fast else 8,
        }
    if study_name == "study5_tuned_lens":
        return {
            "verb": "geometry",
            "prereg_mode": "tuned_lens",
            "tuned_lens_layers": _anchor_layers(max(1, n_layers - 1), 7),
            "spectral_layers": list(range(n_layers)),
            "ridge_alpha": 1.0,
            "n_perm": 3 if tiny_rehearsal else (5 if canary else 139),
            "n_eval_passages": 4 if fast else 8,
        }
    raise ValueError(f"unknown study_name {study_name!r}")


def _study_protocol(
    study_name: str,
    *,
    mode: str,
    canary: bool,
    tiny_rehearsal: bool,
    pair: Mapping[str, Any],
    prereg_model_name: str,
    prereg_model_revision: str | None,
    base_rev_cfg: str,
    target_rev_cfg: str,
    n_layers: int,
    dtype: str,
    seed: int,
    driver_sha256: str,
    library_versions: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Construct prospective ``PreregSpec`` kwargs, full ``study_config``, and ``config_sha256`` BEFORE running."""
    params = _resolve_study_params(
        study_name,
        n_layers=n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )

    if study_name == "study1_patching_circuits":
        thresholds: dict[str, Any] = {
            "k_heads": params["k_heads"],
            "train_frac": params["train_frac"],
        }
        n_controls_spec = int(params["n_controls"])
        notes = (
            f"Study 1 ({mode}) patching/circuits/mediators presets={params['presets']} "
            f"k_heads_circuit={params['k_heads']} k_heads_mediators={params['k_heads_mediators']} compile_check=True"
        )
    elif study_name == "study2_lrh_4axis":
        thresholds = {
            "layer": params["layers"][0],
            "dose": params["dose"],
            "train_frac": params["train_frac"],
            "n_perm": params["n_perm"],
            "alpha": params["alpha"],
        }
        n_controls_spec = int(params["n_controls"])
        notes = f"Study 2 ({mode}) 4-axis LRH audit layers={params['layers']} presets={params['presets']}"
    elif study_name == "study3_basis_showdown":
        thresholds = {
            "layer": params["layer"],
            "dose": params["dose"],
            "train_frac": params["train_frac"],
        }
        n_controls_spec = int(params["n_controls"])
        notes = f"Study 3 ({mode}) 3-way basis showdown (Probe/MLP/FastICA) presets={params['presets']}"
    elif study_name == "study4_transplant_geometry":
        thresholds = {
            "k_fracs": params["k_fracs"],
            "run_layer_profile": params["run_layer_profile"],
            "run_component_synergy": params["run_component_synergy"],
            "run_procrustes": params["run_procrustes"],
            "procrustes_layers": params["procrustes_layers"],
            "procrustes_permutations": params["procrustes_permutations"],
        }
        n_controls_spec = int(params["n_controls"])
        notes = (
            f"Study 4 ({mode}) Base->Target transplant (layer_profile={params['run_layer_profile']}, "
            f"procrustes_layers={params['procrustes_layers']}, "
            f"procrustes_corpus={params['procrustes_n_passages']}x{params['procrustes_max_chars']}c, "
            f"n_perm_cka={params['n_perm_cka']})"
        )
    elif study_name == "study5_tuned_lens":
        thresholds = {"ridge_alpha": params["ridge_alpha"]}
        n_controls_spec = int(params["n_perm"])
        notes = (
            f"Study 5 ({mode}) closed-form Tuned Lens anchors={params['tuned_lens_layers']} + "
            f"all-layer spectral anisotropy"
        )
    else:
        raise ValueError(f"unknown study_name {study_name!r}")

    prereg_kwargs: dict[str, Any] = {
        "verb": str(params["verb"]),
        "mode": params["prereg_mode"],
        "model": prereg_model_name,
        "model_revision": prereg_model_revision,
        "thresholds": thresholds,
        "n_controls": n_controls_spec,
        "seed": int(seed),
        "notes": notes,
    }
    lib_vers = (
        dict(library_versions)
        if library_versions is not None
        else _collect_library_versions("CPU" if tiny_rehearsal else detect_gpu_rate_cu_per_hr(None)[0])
    )
    study_config: dict[str, Any] = {
        "study": study_name,
        "mode": mode,
        "canary": bool(canary),
        "tiny_rehearsal": bool(tiny_rehearsal),
        "pair": {
            "slug": str(pair["slug"]),
            "base": str(pair["base"]),
            "target": str(pair["target"]),
        },
        "base_revision": base_rev_cfg,
        "target_revision": target_rev_cfg,
        "n_layers": int(n_layers),
        "dtype": str(dtype),
        "seed": int(seed),
        "driver_sha256": driver_sha256,
        "assay_version": assay.__version__,
        "library_versions": lib_vers,
        **params,
    }
    config_sha256 = _canonical_json_sha256(study_config)
    return prereg_kwargs, study_config, config_sha256


def _validate_study_extras_schema(
    study_name: str,
    extras: Any,
    study_config: Mapping[str, Any],
) -> bool:
    """Validate non-empty per-study semantic schema of ``extras.json`` so ``{}`` + rehashed receipts cannot resume."""
    if not isinstance(extras, Mapping) or not extras:
        return False
    if study_name == "study1_patching_circuits":
        primary_preset = extras.get("primary_preset")
        presets_map = extras.get("presets")
        if not isinstance(primary_preset, str) or not primary_preset.strip():
            return False
        if not isinstance(presets_map, Mapping) or not presets_map or primary_preset not in presets_map:
            return False
        cfg_presets = study_config.get("presets")
        if isinstance(cfg_presets, list) and cfg_presets:
            if any(not isinstance(p, str) or p not in presets_map for p in cfg_presets):
                return False
        for entry in presets_map.values():
            if not isinstance(entry, Mapping):
                return False
            for sub_k in ("dla", "atp", "circuit", "mediators"):
                sub_v = entry.get(sub_k)
                if not isinstance(sub_v, Mapping) or not sub_v:
                    return False
        need_dp = bool(
            study_config.get("canary")
            or study_config.get("tiny_rehearsal")
            or study_config.get("down_proj_compile_check", True)
        )
        if need_dp:
            dp = extras.get("down_proj_compile_check")
            if not isinstance(dp, Mapping) or not dp:
                return False
        return True
    if study_name == "study2_lrh_4axis":
        layers = extras.get("layers")
        presets = extras.get("presets")
        grid = extras.get("grid")
        if not isinstance(layers, list) or not layers:
            return False
        if any(isinstance(x, bool) or not isinstance(x, int) for x in layers):
            return False
        if not isinstance(presets, list) or not presets or any(not isinstance(p, str) or not p.strip() for p in presets):
            return False
        if not isinstance(grid, Mapping) or not grid:
            return False
        if f"L{layers[0]}_{presets[0]}" not in grid:
            return False
        return all(isinstance(v, Mapping) and bool(v) for v in grid.values())
    if study_name == "study3_basis_showdown":
        presets = extras.get("presets")
        by_preset = extras.get("by_preset")
        if not isinstance(by_preset, Mapping) or not by_preset:
            return False
        if isinstance(presets, list):
            if not presets or any(not isinstance(p, str) or not p.strip() for p in presets):
                return False
            if any(p not in by_preset for p in presets):
                return False
        return all(isinstance(v, Mapping) and bool(v) for v in by_preset.values())
    if study_name == "study4_transplant_geometry":
        aln = extras.get("alignment_matrix")
        return isinstance(aln, Mapping) and bool(aln)
    if study_name == "study5_tuned_lens":
        sp = extras.get("spectral_profile")
        return isinstance(sp, Mapping) and bool(sp)
    return False


def _has_valid_completed_study(
    paths: dict[str, Path],
    expected_config_sha256: str,
    expected_study_name: str | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(True, stored_receipt)`` iff all 4 study files exist and extended receipt, timestamps, & schema match."""
    if not all(paths[k].is_file() for k in ("prereg", "result", "extras", "receipt")):
        return False, None
    try:
        stored = json.loads(
            paths["receipt"].read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
        if not isinstance(stored, dict):
            return False, None
        if stored.get("passed") is not True:
            return False, None
        saved_ts = stored.get("prospective_prereg_saved_utc")
        if not isinstance(saved_ts, str) or not saved_ts.strip():
            return False, None
        parsed_ts = datetime.fromisoformat(saved_ts.strip())
        if parsed_ts.tzinfo is None:
            return False, None

        ext_sha = stored.get("extended_receipt_sha256")
        if not isinstance(ext_sha, str) or len(ext_sha) != 64:
            return False, None
        payload_without_ext = {k: v for k, v in stored.items() if k != "extended_receipt_sha256"}
        if _canonical_json_sha256(payload_without_ext) != ext_sha:
            return False, None

        stored_cfg = stored.get("study_config")
        if not isinstance(stored_cfg, Mapping):
            return False, None
        recomputed_cfg_sha = _canonical_json_sha256(stored_cfg)
        if recomputed_cfg_sha != stored.get("config_sha256") or recomputed_cfg_sha != expected_config_sha256:
            return False, None

        study_name = expected_study_name or stored_cfg.get("study")
        if not isinstance(study_name, str) or study_name != stored_cfg.get("study"):
            return False, None

        expected_extras_sha = stored.get("extras_sha256")
        if not isinstance(expected_extras_sha, str) or sha256_file(paths["extras"]) != expected_extras_sha:
            return False, None
        extras_obj = json.loads(
            paths["extras"].read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
        _assert_no_nonfinite(extras_obj, f"{study_name}.extras")
        if not _validate_study_extras_schema(study_name, extras_obj, stored_cfg):
            return False, None

        expected_result_sha = stored.get("result_sha256")
        if not isinstance(expected_result_sha, str) or sha256_file(paths["result"]) != expected_result_sha:
            return False, None
        result_obj = json.loads(
            paths["result"].read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
        _assert_no_nonfinite(result_obj, f"{study_name}.result")

        fresh = provenance_receipt(paths["prereg"], paths["result"])
    except Exception:  # noqa: BLE001
        return False, None
    if (
        fresh.get("passed") is True
        and stored.get("receipt_sha256") == fresh.get("receipt_sha256")
        and stored.get("spec_sha256") == fresh.get("spec_sha256")
        and stored.get("base_receipt") == fresh
    ):
        return True, stored
    return False, None


_BUDGET_EPS: float = 1e-9


def _budget_exceeded(el_now: float, cu_now: float, budget: RunBudget) -> str | None:
    """Check positive CU and wall-clock ceilings with 1e-9 float tolerance; 0.0 ceilings disable that guard."""
    if budget.stop_cu > 0.0 and cu_now + _BUDGET_EPS >= budget.stop_cu:
        return f"estimated CU {cu_now:.6f} >= STOP_CU {budget.stop_cu:.4f}"
    if budget.cap_cu > 0.0 and cu_now > budget.cap_cu:
        return f"estimated CU {cu_now:.6f} > CAP_CU {budget.cap_cu:.4f}"
    if budget.cap_cu > 0.0 and cu_now + _BUDGET_EPS >= budget.cap_cu:
        return f"estimated CU {cu_now:.6f} >= CAP_CU {budget.cap_cu:.4f}"
    if budget.max_wall_s > 0.0 and el_now + _BUDGET_EPS >= budget.max_wall_s:
        return f"elapsed {el_now:.2f}s >= MAX_WALL_S {budget.max_wall_s:.1f}s"
    return None


def _ping(check_budget: Callable[[str], None] | None, label: str) -> None:
    if check_budget is not None:
        check_budget(label)


# ============================================================================ 5 Pre-Registered Studies
def _run_study1_patching_circuits(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study 1: DLA + AtP faithfulness + split circuit (o_proj parity) + down_proj parity + mediator audit."""
    p = _resolve_study_params(
        "study1_patching_circuits",
        n_layers=h_target.n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )
    n_controls = int(p["n_controls"])
    presets = tuple(p["presets"])
    k_heads = int(p["k_heads"])
    k_heads_med = int(p["k_heads_mediators"])
    verify_top_k = int(p["verify_top_k"])
    train_frac = float(p["train_frac"])

    all_presets: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for preset in presets:
        _ping(check_budget, f"study1.{preset}.dla_atp")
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
        _ping(check_budget, f"study1.{preset}.circuit")
        cir = assay.discover_and_verify_circuit(
            h_target,
            clean,
            corrupt,
            targets,
            foils,
            k_heads=k_heads,
            train_frac=train_frac,
            n_controls=n_controls,
            seed=seed,
            compile_check=True,
            preset=preset,
        )
        _ping(check_budget, f"study1.{preset}.mediators")
        med = assay.mediator_interaction_audit(
            h_target,
            clean,
            corrupt,
            targets,
            foils,
            k_heads=k_heads_med,
            train_frac=train_frac,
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
    _ping(check_budget, "study1.down_proj_compile_check")
    mid_layer = h_target.n_layers // 2
    cd = assay.extract_concept_direction(h_target, layer=mid_layer, preset="factual_vs_math", seed=seed)
    eq_down = assay.erasure_equality_check(h_target, layer=mid_layer, direction=cd)
    down_proj_check = eq_down.to_dict()
    is_low_prec = h_target.dtype in (torch.bfloat16, torch.float16)
    down_proj_ok = bool(
        eq_down.restored and (eq_down.equal or (is_low_prec and eq_down.distribution_equal))
    )
    if not down_proj_ok:
        raise RuntimeError(
            f"study1 down_proj erasure compile_check failed (dtype={h_target.dtype}, "
            f"equal={eq_down.equal}, distribution_equal={eq_down.distribution_equal}, "
            f"mlp_hook_kl={eq_down.mlp_hook_kl:.3e}, restored={eq_down.restored})"
        )

    extras = {
        "primary_preset": str(presets[0]),
        "presets": all_presets,
        "down_proj_compile_check": down_proj_check,
    }
    return primary, extras


def _run_study2_lrh_4axis(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study 2: 4-Axis LRH audit (READ | ERASE | STEER | CROSS-TEMPLATE) with exchangeable label-permutation nulls."""
    p = _resolve_study_params(
        "study2_lrh_4axis",
        n_layers=h_target.n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )
    n_controls = int(p["n_controls"])
    n_perm = int(p["n_perm"])
    layers = tuple(p["layers"])
    presets = tuple(p["presets"])
    dose = float(p["dose"])
    alpha = float(p["alpha"])
    train_frac = float(p["train_frac"])

    grid: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for layer in layers:
        for preset in presets:
            _ping(check_budget, f"study2.L{layer}.{preset}")
            res = assay.audit_linear_representation(
                h_target,
                layer=layer,
                preset=preset,
                dose=dose,
                alpha=alpha,
                train_frac=train_frac,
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
    return primary, extras


def _run_study3_basis_showdown(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study 3: 3-Way Concept-Basis Showdown (linear_probe vs native_mlp_neuron vs fastica)."""
    p = _resolve_study_params(
        "study3_basis_showdown",
        n_layers=h_target.n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )
    n_controls = int(p["n_controls"])
    n_ica = int(p["n_ica"])
    mid_layer = int(p["layer"])
    presets = tuple(p["presets"])
    dose = float(p["dose"])
    train_frac = float(p["train_frac"])

    by_preset: dict[str, Any] = {}
    primary: dict[str, Any] | None = None
    for preset in presets:
        _ping(check_budget, f"study3.L{mid_layer}.{preset}")
        res = assay.compare_concept_bases(
            h_target,
            layer=mid_layer,
            sae=None,
            preset=preset,
            n_ica_components=n_ica,
            n_controls=n_controls,
            dose=dose,
            train_frac=train_frac,
            seed=seed,
        )
        res_d = res.to_dict()
        by_preset[preset] = res_d
        if primary is None:
            primary = res_d

    assert primary is not None
    extras = {"layer": mid_layer, "presets": list(presets), "by_preset": by_preset}
    return primary, extras


def _run_study4_transplant_geometry(
    h_base: Any,
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study 4: Base -> Target transplant (layer_profile, canonical Procrustes anchors, synergy) + debiased CKA."""
    p = _resolve_study_params(
        "study4_transplant_geometry",
        n_layers=h_base.n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )
    n_proc_passages = int(p["procrustes_n_passages"])
    max_proc_chars = int(p["procrustes_max_chars"])
    proc_train_texts = [t[:max_proc_chars] for t in calibration_passages(n_proc_passages)]
    proc_test_texts = evaluation_passages(seed, max_chars=max_proc_chars)[:n_proc_passages]
    _ping(check_budget, "study4.audit_transplant")
    tr = assay.audit_transplant(
        h_base,
        h_target,
        k_fracs=tuple(p["k_fracs"]),
        n_controls=int(p["n_controls"]),
        run_necessity=bool(p["run_necessity"]),
        run_depth_quartiles=bool(p["run_depth_quartiles"]),
        run_layer_profile=bool(p["run_layer_profile"]),
        run_component_synergy=bool(p["run_component_synergy"]),
        run_procrustes=bool(p["run_procrustes"]),
        procrustes_layers=list(p["procrustes_layers"]),
        procrustes_permutations=int(p["procrustes_permutations"]),
        procrustes_train_texts=proc_train_texts,
        procrustes_test_texts=proc_test_texts,
        run_neuron_transplant=bool(p["run_neuron_transplant"]),
        run_recruitment=bool(p["run_recruitment"]),
        seed=seed,
        check_budget=check_budget,
    )
    if not tr.restored:
        raise RuntimeError("study4 transplant audit failed bit-for-bit weight restoration")
    tr_d = tr.to_dict()

    _ping(check_budget, "study4.alignment_matrix")
    align_texts = assay.heldout_passages(seed, max_chars=100)[: int(p["n_align_passages"])]
    aln = assay.representation_alignment_matrix(
        h_base,
        h_target,
        texts=align_texts,
        n_perm=int(p["n_perm_cka"]),
        seed=seed,
        include_procrustes=True,
        check_budget=check_budget,
    )
    extras = {"alignment_matrix": aln.to_dict()}
    return tr_d, extras


def _run_study5_tuned_lens(
    h_target: Any,
    *,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study 5: Closed-form train/eval Tuned Lens on canonical intermediate anchors + all-layer spectral profile."""
    p = _resolve_study_params(
        "study5_tuned_lens",
        n_layers=h_target.n_layers,
        canary=canary,
        tiny_rehearsal=tiny_rehearsal,
    )
    eval_texts = assay.heldout_passages(seed, max_chars=100)[: int(p["n_eval_passages"])]
    _ping(check_budget, "study5.tuned_lens")
    tl = assay.evaluate_tuned_lens(
        h_target,
        eval_texts=eval_texts,
        layers=list(p["tuned_lens_layers"]),
        ridge_alpha=float(p["ridge_alpha"]),
        n_perm=int(p["n_perm"]),
        seed=seed,
    )
    _ping(check_budget, "study5.spectral_profile")
    spec = assay.layer_spectral_profile(h_target, texts=eval_texts)
    tl_d = tl.to_dict()
    extras = {"spectral_profile": spec.to_dict()}
    return tl_d, extras


STUDY_RUNNERS: dict[str, Callable[..., Any]] = {
    "study1_patching_circuits": _run_study1_patching_circuits,
    "study2_lrh_4axis": _run_study2_lrh_4axis,
    "study3_basis_showdown": _run_study3_basis_showdown,
    "study4_transplant_geometry": _run_study4_transplant_geometry,
    "study5_tuned_lens": _run_study5_tuned_lens,
}


def _invoke_study_runner(
    fn: Callable[..., Any],
    *pos_args: Any,
    canary: bool,
    tiny_rehearsal: bool,
    seed: int,
    check_budget: Callable[[str], None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Invoke a study runner (supporting optional ``check_budget`` kwarg and 2-tuple or 3-tuple return)."""
    kwargs: dict[str, Any] = {
        "canary": canary,
        "tiny_rehearsal": tiny_rehearsal,
        "seed": seed,
    }
    try:
        sig = inspect.signature(fn)
        accepts_cb = "check_budget" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_cb = False
    if accepts_cb:
        kwargs["check_budget"] = check_budget

    out = fn(*pos_args, **kwargs)
    if isinstance(out, tuple) and len(out) == 2:
        primary, extras = out
    elif isinstance(out, tuple) and len(out) == 3:
        primary, extras, _ = out
    else:
        raise RuntimeError(f"study runner returned unexpected result of type {type(out).__name__}")
    return dict(primary), dict(extras)


def _fmt_num(val: Any, fmt: str = ".3g") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return format(float(val), fmt)
    return "n/a"


def _extract_study_highlights(
    study_name: str,
    primary: Mapping[str, Any],
    extras: Mapping[str, Any],
) -> str:
    """Extract concise empirical metrics and null-calibration outcomes for Markdown reporting."""
    try:
        if study_name == "study1_patching_circuits":
            p_suff = _fmt_num(primary.get("p_sufficiency"))
            p_nec = _fmt_num(primary.get("p_necessity"))
            cc = primary.get("compile_check") or {}
            dc = extras.get("down_proj_compile_check") or {}
            presets_map = extras.get("presets") or {}
            primary_preset = extras.get("primary_preset", "ioi")
            if isinstance(presets_map, Mapping):
                if isinstance(primary_preset, str) and primary_preset in presets_map:
                    first_p = presets_map[primary_preset] or {}
                elif "ioi" in presets_map:
                    first_p = presets_map["ioi"] or {}
                else:
                    first_p = next(iter(presets_map.values()), {}) or {}
            else:
                first_p = {}
            rho = _fmt_num((first_p.get("atp") or {}).get("faithfulness_spearman_rho"), "+.2f")
            med = first_p.get("mediators") or {}
            p_int = _fmt_num(med.get("p_interaction"))
            n_bk = med.get("n_backup_pairs", "n/a")
            dp_str = (
                f"{dc.get('equal')}(kl_eq={dc.get('distribution_equal')})"
                if ("distribution_equal" in dc and not dc.get("equal"))
                else f"{dc.get('equal')}"
            )
            return (
                f"p_suff={p_suff}, p_nec={p_nec}, o_proj={cc.get('equal')}, "
                f"down_proj={dp_str}, AtP_rho={rho}, p_inter={p_int} (backup={n_bk})"
            )
        if study_name == "study2_lrh_4axis":
            auc = _fmt_num(primary.get("read_auroc"), ".3f")
            pr = _fmt_num(primary.get("p_read_holm"))
            pe = _fmt_num(primary.get("p_erase_holm"))
            ps = _fmt_num(primary.get("p_steer_holm"))
            px = _fmt_num(primary.get("p_cross_template_holm"))
            diss = primary.get("lrh_dissociation")
            return f"AUROC={auc}, p_Holm(R/E/S/X)={pr}/{pe}/{ps}/{px}, dissoc={diss}"
        if study_name == "study3_basis_showdown":
            b_r = primary.get("best_by_heldout_auroc", "n/a")
            b_e = primary.get("best_by_erasure_selectivity", "n/a")
            b_s = primary.get("best_by_steering_kl", "n/a")
            bases = primary.get("bases") or []
            er_ps = [b["p_erasure_selectivity_holm"] for b in bases if isinstance(b, Mapping) and "p_erasure_selectivity_holm" in b]
            st_ps = [b["p_steering_kl_holm"] for b in bases if isinstance(b, Mapping) and "p_steering_kl_holm" in b]
            min_er = _fmt_num(min(er_ps)) if er_ps else "n/a"
            min_st = _fmt_num(min(st_ps)) if st_ps else "n/a"
            return f"best(R/E/S)={b_r}/{b_e}/{b_s}, min_p_Holm(E/S)={min_er}/{min_st}"
        if study_name == "study4_transplant_geometry":
            kl_bt = _fmt_num((primary.get("reference") or {}).get("kl_base_to_target"))
            nts = primary.get("neuron_transplants") or []
            nt_ps = [
                nt["p_random_subset_holm"]
                for nt in nts
                if isinstance(nt, Mapping) and nt.get("p_random_subset_holm") is not None
            ]
            min_nt = _fmt_num(min(nt_ps)) if nt_ps else "n/a"
            aln = extras.get("alignment_matrix") or {}
            diag = [v for v in (aln.get("diag_debiased_cka") or []) if isinstance(v, (int, float))]
            cka_ps = [v for v in (aln.get("p_diag_cka_holm") or []) if isinstance(v, (int, float))]
            mean_cka = _fmt_num(sum(diag) / len(diag), ".3f") if diag else "n/a"
            min_cka_p = _fmt_num(min(cka_ps)) if cka_ps else "n/a"
            return f"KL(T||B)={kl_bt}, min_nt_p_Holm={min_nt}, diag_CKA={mean_cka} (min_p_Holm={min_cka_p})"
        if study_name == "study5_tuned_lens":
            red = _fmt_num(primary.get("mean_kl_reduction"), "+.3g")
            layers = primary.get("layers") or []
            tl_ps = [
                ls["p_kl_reduction_holm"]
                for ls in layers
                if isinstance(ls, Mapping) and ls.get("p_kl_reduction_holm") is not None
            ]
            min_tl = _fmt_num(min(tl_ps)) if tl_ps else "n/a"
            return f"mean_KL_red={red}, min_p_Holm={min_tl}, passes={primary.get('passes')}"
    except Exception:  # noqa: BLE001
        return "n/a"
    return "n/a"


def _load_highlights_from_disk(study_name: str, paths: Mapping[str, Path]) -> str:
    try:
        primary = json.loads(paths["result"].read_text(encoding="utf-8"))
        extras = json.loads(paths["extras"].read_text(encoding="utf-8"))
        if isinstance(primary, Mapping) and isinstance(extras, Mapping):
            return _extract_study_highlights(study_name, primary, extras)
    except Exception:  # noqa: BLE001
        pass
    return "n/a"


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
        rng_s = ext.get("estimated_full_seconds_range") or [ext["estimated_full_seconds"], ext["estimated_full_seconds"]]
        rng_cu = ext.get("estimated_full_cu_range") or [ext["estimated_full_cu"], ext["estimated_full_cu"]]
        lines.append(
            f"- **Heuristic full-run timing note (order-of-magnitude only):** "
            f"~`{rng_s[0]:.0f}-{rng_s[1]:.0f} s` (~`{rng_cu[0]:.2f}-{rng_cu[1]:.2f} CU` on "
            f"`{summary['budget']['gpu_name']}`) — {ext.get('note', '')}"
        )
    lines += [
        "",
        "## Studies",
        "",
        "| Run ID | Pair | Study | Status | Receipt Passed | Seconds | Key Empirical Metrics & Null Outcomes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.get("studies", []):
        hl = str(row.get("highlights") or "—").replace("|", "/")
        lines.append(
            f"| `{row['run_id']}` | `{row['pair']}` | `{row['study']}` | `{row['status']}` | "
            f"`{row.get('receipt_passed')}` | {row.get('seconds', 0.0):.2f} | {hl} |"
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
    final: bool,
    expected_studies: list[str],
    mode: str,
    budget: RunBudget,
    elapsed_s: float,
    est_cu: float,
    resolved_revisions: dict[str, str],
    study_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    hardware: dict[str, Any],
    library_versions: Mapping[str, Any],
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
        "library_versions": dict(library_versions),
        "status": status,
        "final": bool(final),
        "expected_studies": list(expected_studies),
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


def _compute_canary_extrapolation(
    *,
    canary: bool,
    tiny_rehearsal: bool,
    elapsed_s: float,
    budget: RunBudget,
    study_rows: list[dict[str, Any]],
    budget_stopped: bool,
    errors: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Emit a clearly labeled heuristic timing note ONLY when all 5 canary studies ran fresh without skips."""
    if not (canary and not tiny_rehearsal and elapsed_s > 0.0):
        return None
    if budget_stopped or errors or len(study_rows) != len(STUDY_ORDER):
        return None
    if not all(row.get("status") == "ok" for row in study_rows):
        return None

    low_s = elapsed_s * 15.0
    mid_s = elapsed_s * 22.0
    high_s = elapsed_s * 30.0
    low_cu = (low_s / 3600.0) * budget.rate_cu_per_hr
    mid_cu = (mid_s / 3600.0) * budget.rate_cu_per_hr
    high_cu = (high_s / 3600.0) * budget.rate_cu_per_hr
    return {
        "heuristic": True,
        "canary_seconds": round(elapsed_s, 2),
        "estimated_full_seconds": round(mid_s, 1),
        "estimated_full_seconds_range": [round(low_s, 1), round(high_s, 1)],
        "estimated_full_cu": round(mid_cu, 3),
        "estimated_full_cu_range": [round(low_cu, 3), round(high_cu, 3)],
        "fits_full_stop_cu": high_cu <= FULL_STOP_CU,
        "note": (
            "HEURISTIC ORDER-OF-MAGNITUDE TIMING ESTIMATE ONLY (non-binding): CANARY=0 expands null budgets to "
            "Holm-reachable sizes (B=39..599), enables layer_profile, widens preset/layer grids, and adds Qwen3-1.7B."
        ),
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
    study_runners: Mapping[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Execute the pre-registered Assay v0.6 empirical benchmark suite with budget, resume, and error isolation."""
    if not canary and not tiny_rehearsal and (
        type(seed) is not int or seed != 0 or not isinstance(dtype, str) or dtype != "bfloat16"
    ):
        raise ValueError(
            "Full confirmatory mode requires ASSAY_SEED=0 and ASSAY_DTYPE=bfloat16 per PREREG "
            f"(got seed={seed!r}, dtype={dtype!r})"
        )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runners = dict(STUDY_RUNNERS)
    if study_runners is not None:
        runners.update(study_runners)

    mode = "tiny_rehearsal" if tiny_rehearsal else ("canary" if canary else "full")
    gpu_name, detected_rate = detect_gpu_rate_cu_per_hr("CPU" if tiny_rehearsal else None)
    eff_rate = detected_rate if rate_cu_per_hr is None else float(rate_cu_per_hr)
    if tiny_rehearsal:
        default_cap, default_stop, default_wall = TINY_CAP_CU, TINY_STOP_CU, TINY_MAX_WALL_S
    elif canary:
        default_cap, default_stop, default_wall = CANARY_CAP_CU, CANARY_STOP_CU, CANARY_MAX_WALL_S
    else:
        default_cap, default_stop, default_wall = FULL_CAP_CU, FULL_STOP_CU, FULL_MAX_WALL_S

    budget = RunBudget(
        cap_cu=default_cap if cap_cu is None else float(cap_cu),
        stop_cu=default_stop if stop_cu is None else float(stop_cu),
        max_wall_s=default_wall if max_wall_s is None else float(max_wall_s),
        rate_cu_per_hr=eff_rate,
        gpu_name=gpu_name,
    )

    hardware = preflight_hardware(out_path, require_gpu=not tiny_rehearsal)
    lib_versions = _collect_library_versions(budget.gpu_name)
    driver_sha = _driver_sha256()
    t_start = clock()

    if tiny_rehearsal:
        pairs: tuple[dict[str, Any], ...] = (
            {
                "slug": "tiny_qwen3",
                "base": "tiny-qwen3-base",
                "target": "tiny-qwen3-target",
                "n_layers": 4,
            },
        )
    elif canary:
        pairs = (MODEL_PAIRS[0],)
    else:
        pairs = MODEL_PAIRS

    expected_studies = [f"{p['slug']}__{s}" for p in pairs for s in STUDY_ORDER]
    resolved_revisions: dict[str, str] = {}
    study_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    budget_stopped = False

    def _elapsed_and_cu() -> tuple[float, float]:
        el = max(0.0, float(clock() - t_start))
        return el, (el / 3600.0) * budget.rate_cu_per_hr

    def _current_status(el_s: float, cu_val: float, *, final_pass: bool = False) -> tuple[str, bool]:
        if not final_pass:
            return "in_progress", budget_stopped
        stopped = budget_stopped or (_budget_exceeded(el_s, cu_val, budget) is not None)
        if stopped:
            return "stopped_budget", True
        n_done = sum(1 for r in study_rows if r["status"] in ("ok", "resumed"))
        done_ids = [r["run_id"] for r in study_rows if r["status"] in ("ok", "resumed")]
        if errors or n_done != len(expected_studies) or set(done_ids) != set(expected_studies):
            return "partial_error", False
        return "ok", False

    def _persist_progress(*, final_pass: bool = False) -> dict[str, Any]:
        el_s, cu_val = _elapsed_and_cu()
        status_now, stopped_now = _current_status(el_s, cu_val, final_pass=final_pass)
        extrap = (
            _compute_canary_extrapolation(
                canary=canary,
                tiny_rehearsal=tiny_rehearsal,
                elapsed_s=el_s,
                budget=budget,
                study_rows=study_rows,
                budget_stopped=stopped_now,
                errors=errors,
            )
            if final_pass
            else None
        )
        summary = {
            "schema": "assay/v06-colab-benchmark-summary-v1",
            "assay_version": assay.__version__,
            "library_versions": dict(lib_versions),
            "status": status_now,
            "final": bool(final_pass),
            "expected_studies": list(expected_studies),
            "mode": mode,
            "hardware": hardware,
            "budget": {
                "cap_cu": budget.cap_cu,
                "stop_cu": budget.stop_cu,
                "max_wall_s": budget.max_wall_s,
                "rate_cu_per_hr": budget.rate_cu_per_hr,
                "gpu_name": budget.gpu_name,
            },
            "elapsed_seconds": round(el_s, 3),
            "estimated_cu_spent": round(cu_val, 5),
            "full_run_extrapolation": extrap,
            "resolved_revisions": resolved_revisions,
            "studies": study_rows,
            "errors": errors,
        }
        _write_json_atomic(out_path / "summary.json", summary)
        _atomic_write_text(out_path / "benchmark_report.md", _render_benchmark_report(summary))
        manifest = _build_manifest(
            out_path,
            status=status_now,
            final=bool(final_pass),
            expected_studies=expected_studies,
            mode=mode,
            budget=budget,
            elapsed_s=el_s,
            est_cu=cu_val,
            resolved_revisions=resolved_revisions,
            study_rows=study_rows,
            errors=errors,
            hardware=hardware,
            library_versions=lib_versions,
            extrapolation=extrap,
        )
        manifest_sha = _write_json_atomic(out_path / "manifest.json", manifest)
        manifest["manifest_sha256"] = manifest_sha
        return manifest

    for pair in pairs:
        slug = str(pair["slug"])
        base_sha: str | None = None
        target_sha: str | None = None
        if tiny_rehearsal:
            base_rev_cfg = "tiny"
            target_rev_cfg = "tiny"
            default_base_name = f"tiny-qwen3-s{seed}"
            default_target_name = f"tiny-qwen3-s{seed}-target"
        else:
            try:
                base_sha = resolve_hf_sha(str(pair["base"]))
                target_sha = resolve_hf_sha(str(pair["target"]))
                resolved_revisions[str(pair["base"])] = base_sha
                resolved_revisions[str(pair["target"])] = target_sha
                base_rev_cfg = base_sha
                target_rev_cfg = target_sha
                default_base_name = str(pair["base"])
                default_target_name = str(pair["target"])
            except Exception as exc:  # noqa: BLE001 - isolate HF SHA resolution errors per pair
                tb_tail = traceback.format_exc().strip().splitlines()[-4:]
                errors.append({
                    "run_id": f"{slug}__resolve_hf_sha",
                    "pair": slug,
                    "study": "resolve_hf_sha",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback_tail": tb_tail,
                })
                for study_name in STUDY_ORDER:
                    study_rows.append({
                        "run_id": f"{slug}__{study_name}",
                        "pair": slug,
                        "study": study_name,
                        "status": "error",
                        "receipt_passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "seconds": 0.0,
                    })
                _persist_progress()
                continue

        # Parameter- & revision-bound resume check before loading weights into memory.
        pending_studies: list[str] = []
        for study_name in STUDY_ORDER:
            run_id = f"{slug}__{study_name}"
            paths = _study_paths(out_path, run_id)
            probe_layers = int(pair.get("n_layers", 4 if tiny_rehearsal else 28))
            if not tiny_rehearsal and paths["receipt"].is_file():
                try:
                    rec_disk = json.loads(paths["receipt"].read_text(encoding="utf-8"))
                    cand_l = (rec_disk.get("study_config") or {}).get("n_layers")
                    if isinstance(cand_l, int) and not isinstance(cand_l, bool) and cand_l >= 1:
                        probe_layers = cand_l
                except Exception:  # noqa: BLE001
                    pass
            is_s4 = study_name == "study4_transplant_geometry"
            _, _, exp_cfg_sha = _study_protocol(
                study_name,
                mode=mode,
                canary=canary,
                tiny_rehearsal=tiny_rehearsal,
                pair=pair,
                prereg_model_name=default_base_name if is_s4 else default_target_name,
                prereg_model_revision=base_sha if is_s4 else target_sha,
                base_rev_cfg=base_rev_cfg,
                target_rev_cfg=target_rev_cfg,
                n_layers=probe_layers,
                dtype=dtype,
                seed=seed,
                driver_sha256=driver_sha,
                library_versions=lib_versions,
            )
            ok_prev, prev_receipt = _has_valid_completed_study(paths, exp_cfg_sha, study_name)
            if ok_prev and prev_receipt is not None:
                study_rows.append({
                    "run_id": run_id,
                    "pair": slug,
                    "study": study_name,
                    "status": "resumed",
                    "receipt_passed": True,
                    "receipt_sha256": prev_receipt["receipt_sha256"],
                    "extended_receipt_sha256": prev_receipt["extended_receipt_sha256"],
                    "spec_sha256": prev_receipt["spec_sha256"],
                    "config_sha256": prev_receipt["config_sha256"],
                    "extras_sha256": prev_receipt["extras_sha256"],
                    "highlights": _load_highlights_from_disk(study_name, paths),
                    "seconds": 0.0,
                })
            else:
                pending_studies.append(study_name)

        if not pending_studies:
            _persist_progress()
            continue

        el_now, cu_now = _elapsed_and_cu()
        if budget_stopped or _budget_exceeded(el_now, cu_now, budget) is not None:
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
            _persist_progress()
            continue

        h_base: Any = None
        h_target: Any = None
        try:
            try:
                if tiny_rehearsal:
                    h_base, h_target = assay.tiny_transplant_pair(
                        "qwen3", n_layers=4, d_model=64, d_mlp=256, dtype=dtype, seed=seed
                    )
                else:
                    h_target = assay.load_model(
                        str(pair["target"]),
                        device="cuda",
                        dtype=dtype,
                        revision=target_sha,
                        use_safetensors=True,
                    )
            except Exception as exc:  # noqa: BLE001 - isolate target model load failures (e.g. OOM)
                tb_tail = traceback.format_exc().strip().splitlines()[-4:]
                errors.append({
                    "run_id": f"{slug}__load_target",
                    "pair": slug,
                    "study": "load_target",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback_tail": tb_tail,
                })
                for study_name in pending_studies:
                    study_rows.append({
                        "run_id": f"{slug}__{study_name}",
                        "pair": slug,
                        "study": study_name,
                        "status": "error",
                        "receipt_passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "seconds": 0.0,
                    })
                _persist_progress()
                continue

            for study_name in pending_studies:
                run_id = f"{slug}__{study_name}"
                paths = _study_paths(out_path, run_id)
                el_now, cu_now = _elapsed_and_cu()
                if budget_stopped or _budget_exceeded(el_now, cu_now, budget) is not None:
                    budget_stopped = True
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "stopped_budget",
                        "receipt_passed": None,
                        "seconds": 0.0,
                    })
                    _persist_progress()
                    continue

                def _check_step_budget(label: str, _rid: str = run_id) -> None:
                    el_hb, cu_hb = _elapsed_and_cu()
                    print(
                        f"[v06_colab_study] progress {_rid}:{label} | elapsed={el_hb:.1f}s est_cu={cu_hb:.4f}",
                        flush=True,
                    )
                    reason = _budget_exceeded(el_hb, cu_hb, budget)
                    if reason is not None:
                        raise _BudgetExceededError(reason)

                step_t0 = clock()
                is_s4 = study_name == "study4_transplant_geometry"
                try:
                    with _StepWatchdog(run_id, watchdog_s) as wd:
                        if is_s4 and h_base is None:
                            _check_step_budget("load_base")
                            h_base = assay.load_model(
                                str(pair["base"]),
                                device="cuda",
                                dtype=dtype,
                                revision=base_sha,
                                use_safetensors=True,
                            )

                        rev_for_spec = base_sha if is_s4 else target_sha
                        prereg_model_name = h_base.name if is_s4 else h_target.name
                        prereg_kwargs, study_config, config_sha256 = _study_protocol(
                            study_name,
                            mode=mode,
                            canary=canary,
                            tiny_rehearsal=tiny_rehearsal,
                            pair=pair,
                            prereg_model_name=prereg_model_name,
                            prereg_model_revision=rev_for_spec,
                            base_rev_cfg=base_rev_cfg,
                            target_rev_cfg=target_rev_cfg,
                            n_layers=h_target.n_layers,
                            dtype=dtype,
                            seed=seed,
                            driver_sha256=driver_sha,
                            library_versions=lib_versions,
                        )

                        # Clear any stale invalidated outputs before prospectively freezing PreregSpec to disk.
                        for stale_key in ("result", "extras", "receipt"):
                            if paths[stale_key].is_file():
                                paths[stale_key].unlink(missing_ok=True)

                        spec = PreregSpec(**prereg_kwargs)
                        spec.save(paths["prereg"])
                        prospective_saved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

                        fn = runners[study_name]
                        if is_s4:
                            primary, extras = _invoke_study_runner(
                                fn,
                                h_base,
                                h_target,
                                canary=canary,
                                tiny_rehearsal=tiny_rehearsal,
                                seed=seed,
                                check_budget=_check_step_budget,
                            )
                        else:
                            primary, extras = _invoke_study_runner(
                                fn,
                                h_target,
                                canary=canary,
                                tiny_rehearsal=tiny_rehearsal,
                                seed=seed,
                                check_budget=_check_step_budget,
                            )

                        if rev_for_spec is not None:
                            primary = dict(primary)
                            primary["model_revision"] = rev_for_spec
                        _assert_no_nonfinite(primary, f"{run_id}.primary")
                        _assert_no_nonfinite(extras, f"{run_id}.extras")

                        result_sha = _write_json_atomic(paths["result"], primary)
                        extras_sha = _write_json_atomic(paths["extras"], extras)
                        base_receipt = provenance_receipt(paths["prereg"], paths["result"])
                        if base_receipt["passed"] is not True:
                            raise RuntimeError(f"provenance_receipt failed: {base_receipt['deviations']}")

                        payload_without_ext_sha = {
                            **base_receipt,
                            "base_receipt": base_receipt,
                            "result_sha256": result_sha,
                            "extras_file": paths["extras"].name,
                            "extras_sha256": extras_sha,
                            "extras_bytes": paths["extras"].stat().st_size,
                            "config_sha256": config_sha256,
                            "study_config": study_config,
                            "prospective_prereg_saved_utc": prospective_saved_utc,
                            "library_versions": dict(lib_versions),
                        }
                        extended_receipt_sha = _canonical_json_sha256(payload_without_ext_sha)
                        full_receipt = {
                            **payload_without_ext_sha,
                            "extended_receipt_sha256": extended_receipt_sha,
                        }
                        _write_json_atomic(paths["receipt"], full_receipt)

                    step_s = max(0.0, float(clock() - step_t0))
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "ok",
                        "receipt_passed": True,
                        "receipt_sha256": full_receipt["receipt_sha256"],
                        "extended_receipt_sha256": extended_receipt_sha,
                        "spec_sha256": full_receipt["spec_sha256"],
                        "config_sha256": config_sha256,
                        "extras_sha256": extras_sha,
                        "highlights": _extract_study_highlights(study_name, primary, extras),
                        "watchdog_warned": wd.triggered,
                        "seconds": round(step_s, 3),
                    })
                except _BudgetExceededError as exc:
                    step_s = max(0.0, float(clock() - step_t0))
                    budget_stopped = True
                    study_rows.append({
                        "run_id": run_id,
                        "pair": slug,
                        "study": study_name,
                        "status": "stopped_budget",
                        "receipt_passed": None,
                        "budget_reason": str(exc),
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
                    # Release Base model immediately after Study 4 so Study 5 holds only h_target in VRAM.
                    if is_s4 and h_base is not None:
                        if hasattr(h_base, "close"):
                            try:
                                h_base.close()
                            except Exception:  # noqa: BLE001
                                pass
                        h_base = None
                        _release_models()
                    _persist_progress()
        finally:
            if h_base is not None and hasattr(h_base, "close"):
                try:
                    h_base.close()
                except Exception:  # noqa: BLE001
                    pass
            if h_target is not None and hasattr(h_target, "close"):
                try:
                    h_target.close()
                except Exception:  # noqa: BLE001
                    pass
            h_base = None
            h_target = None
            _release_models()
            if clear_hf_cache_between_pairs and not tiny_rehearsal:
                _clear_hf_repo_cache((str(pair["base"]), str(pair["target"])))

    return _persist_progress(final_pass=True)


def _env_flag(name: str, default: bool) -> bool:
    """Strictly parse a boolean env var; reject unrecognized or empty explicitly-set values fail-closed."""
    val = os.environ.get(name)
    if val is None:
        return default
    norm = val.strip().lower()
    if norm in ("1", "true", "yes"):
        return True
    if norm in ("0", "false", "no"):
        return False
    raise ValueError(
        f"invalid boolean environment variable {name}={val!r}; expected 1/true/yes or 0/false/no"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assay v0.6.0 pre-registered empirical benchmark suite.")
    parser.add_argument("--out-dir", type=Path, default=None, help="directory for prereg, results, receipts, manifest")
    parser.add_argument(
        "--tiny-rehearsal",
        action="store_true",
        default=_env_flag("TINY_REHEARSAL", False),
        help="run all 5 studies offline on tiny_transplant_pair (0.00 CU)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=not _env_flag("CANARY", True),
        help="run full pre-registered benchmark (CANARY=0; CAP_CU=9.5, STOP_CU=8.0, MAX_WALL_S=4200)",
    )
    parser.add_argument(
        "--dtype",
        default=os.environ.get("ASSAY_DTYPE", "bfloat16"),
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument("--seed", type=int, default=int(os.environ.get("ASSAY_SEED", "0")))
    args = parser.parse_args(argv)

    canary = not args.full
    if args.out_dir is not None:
        manifest = run_all(
            args.out_dir,
            canary=canary,
            tiny_rehearsal=args.tiny_rehearsal,
            seed=args.seed,
            dtype=args.dtype,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="assay_v06_study_") as tmp:
            manifest = run_all(
                Path(tmp),
                canary=canary,
                tiny_rehearsal=args.tiny_rehearsal,
                seed=args.seed,
                dtype=args.dtype,
            )

    print(
        f"v06_colab_study status={manifest['status']} mode={manifest['mode']} "
        f"completed={manifest['n_studies_completed']} failed={manifest['n_studies_failed']} "
        f"est_cu={manifest['estimated_cu_spent']:.4f} manifest_sha256={manifest['manifest_sha256']}"
    )
    # Exit 0 even on partial_error / stopped_budget so automated runners download artifacts before teardown.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
