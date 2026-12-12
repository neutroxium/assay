"""Side-by-side run comparator and reproducibility auditor for saved ``assay --json`` outputs.

Compares two saved runs of the same assay kind: verifies exact numerical reproducibility within ``(rtol, atol)``,
surfaces setting and provenance differences (model, dtype, seed, control counts, recipe SHA-256), detects boolean or
categorical verdict changes and scalar sign flips, and produces a strict JSON payload renderable by
:mod:`assay.analysis.report`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from assay.core.stats import json_safe

from .report import detect_report_kind, load_result_json

__all__ = [
    "MetricDiff",
    "FieldDiff",
    "RunComparison",
    "compare_runs",
]

_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "base_model",
        "target_model",
        "family",
        "dtype",
        "seed",
        "n_controls",
        "n_mixtures",
        "n_perm",
        "n_rotations",
        "n_random",
        "n_passages",
        "n_prompts",
        "n_texts",
        "n_eval_passages",
        "n_eval_pred_tokens",
        "n_calib_tokens",
        "layer",
        "target_layer",
        "src_layer",
        "dst_layer",
        "neuron",
        "pole",
        "scope",
        "position",
        "focus",
        "focus_mode",
        "mode",
        "metric",
        "strength",
        "scale",
        "k",
        "k_requested",
        "k_used",
        "train_frac",
        "scan_mode",
        "trajectory_mode",
        "patch_mode",
        "features_mode",
        "geometry_mode",
        "granularity",
        "direction",
        "discovery",
        "heads_prespecified",
        "effective_positions",
        "train_effective_positions",
        "eval_effective_positions",
        "k_heads",
        "verify_top_k",
        "n_controls_requested",
        "target_ids",
        "foil_ids",
        "attn_layers",
        "layers",
        "compile_check.layers",
        "compile_check.heads",
        "sae_source",
        "sae_sha256",
        "sae_activation",
        "sae_d_sae",
        "sae_d_model",
        "feature_idx",
        "dose",
        "alpha",
        "ridge_alpha",
        "skip_bos",
        "has_template_b",
        "template_b_train_sha256",
        "template_b_eval_sha256",
        "has_sae",
        "n_ica_components",
        "model_base",
        "model_target",
        "family_base",
        "family_target",
        "n_layers_base",
        "n_layers_target",
        "d_model_base",
        "d_model_target",
        "preset",
        "prompt_set",
        "procedure",
        "ref",
        "neuron_a",
        "neuron_b",
        "recipe.canonical",
        "recipe.sha256",
        "recipe.units",
        "train_split_sha256",
        "eval_split_sha256",
        "equality.fingerprint_before",
        "equality.fingerprint_after",
        "integrity.base_sha256_before",
        "integrity.base_sha256_after",
        "integrity.target_sha256_before",
        "integrity.target_sha256_after",
    }
)

_VERDICT_KEYS: frozenset[str] = frozenset(
    {
        "verified",
        "equal",
        "restored",
        "passes",
        "exploratory",
        "status",
        "verdict",
        "winner",
        "calibration_status",
        "causality_barrier_ok",
        "passes_privilege_gate",
        "overall_ood_regime",
        "all_in_natural_range",
        "dose_audit.overall_ood_regime",
        "dose_audit.all_in_natural_range",
        "phase_regime",
        "best_scale_regime",
        "classification",
        "has_coherent_synergy",
        "has_coherent_antagonism",
        "has_sign_flip",
        "regime_varies_with_dose",
        "saturated_regime",
        "channel_selectivity",
        "unembed_meter.output_role",
        "is_pos0_sink",
        "equality.equal",
        "equality.restored",
        "faithfulness_passed",
        "interaction_regime",
        "absorption_warning",
        "steer_monotonic",
        "lrh_dissociation",
        "ica_converged",
        "best_by_heldout_auroc",
        "best_by_erasure_selectivity",
        "best_by_steering_kl",
        "compile_check.equal",
        "compile_check.restored",
        "integrity.base_restored_bit_for_bit",
        "integrity.target_restored_bit_for_bit",
    }
)

_VERDICT_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "status",
        "verdict",
        "winner",
        "calibration_status",
        "regime",
        "ood_regime",
        "overall_ood_regime",
        "phase_regime",
        "best_scale_regime",
        "interaction_regime",
        "interaction_class",
        "classification",
        "channel_selectivity",
        "output_role",
        "effect_type",
    }
)

_SKIP_METRIC_PREFIXES: tuple[str, ...] = (
    "kind",
    "settings.",
    "recipe.",
    "integrity.",
    "warnings",
    "caveat",
    "prompts",
    "tokens",
    "direction.direction",
)

_SKIP_METRIC_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "seed",
        "n_controls",
        "n_mixtures",
        "n_perm",
        "n_rotations",
        "n_random",
        "n_layers",
        "n_passages",
        "n_prompts",
        "n_texts",
        "n_tokens",
        "n_positions",
        "n_eval_passages",
        "n_eval_pred_tokens",
        "n_eval_tokens",
        "n_calib_tokens",
        "n_body_tokens",
        "n_pos_train",
        "n_neg_train",
        "n_pos_eval",
        "n_neg_eval",
        "n_target_texts",
        "n_collateral_texts",
        "layer",
        "target_layer",
        "src_layer",
        "dst_layer",
        "layer_a",
        "layer_b",
        "head",
        "head_a",
        "head_b",
        "n_heads",
        "n_train",
        "n_eval",
        "k_heads",
        "verify_top_k",
        "n_controls_requested",
        "feature_idx",
        "sae_d_sae",
        "sae_d_model",
        "n_ica_components",
        "n_train_passages",
        "n_train_tokens",
        "n_layers_base",
        "n_layers_target",
        "d_model_base",
        "d_model_target",
        "n_target_tokens",
        "n_active_controls_available",
        "neuron",
        "neuron_a",
        "neuron_b",
        "min_edited_layer",
        "chunk_rows",
        "max_tokens",
        "gen_tokens",
        "k",
        "k_requested",
        "k_used",
        "d_mlp",
        "d_model",
        "span",
        "schema_version",
    }
)


@dataclass(frozen=True)
class MetricDiff:
    name: str
    a: int | float
    b: int | float
    delta: float  # b - a
    rel_delta: float  # |b - a| / max(|a|, |b|, 1e-12)
    sign_changed: bool
    within_tol: bool


@dataclass(frozen=True)
class FieldDiff:
    field: str
    a: Any
    b: Any


@dataclass(frozen=True)
class RunComparison:
    compared_kind: str
    label_a: str
    label_b: str
    rtol: float
    atol: float
    exact_match: bool
    numeric_match: bool
    n_metrics_compared: int
    max_abs_delta: float
    max_rel_delta: float
    n_sign_changes: int
    n_verdict_changes: int
    setting_diffs: list[FieldDiff]
    verdict_changes: list[FieldDiff]
    metric_diffs: list[MetricDiff]
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "compare"
        return d


def _put_unique_entry(out: dict[str, tuple[str, Any]], ptr_key: str, disp_name: str, val: Any) -> None:
    if ptr_key not in out:
        out[ptr_key] = (disp_name, val)
        return
    n = 2
    while f"{ptr_key}#{n}" in out:
        n += 1
    out[f"{ptr_key}#{n}"] = (f"{disp_name}#{n}", val)


def _escape_pointer_segment(seg: str) -> str:
    """RFC-6901 style segment escaping ('~' -> '~0', '/' -> '~1') plus '[' -> '~2', ']' -> '~3', '#' -> '~4'."""
    return (
        seg.replace("~", "~0")
        .replace("/", "~1")
        .replace("[", "~2")
        .replace("]", "~3")
        .replace("#", "~4")
    )


def _escape_key_segment(seg: str) -> str:
    """Bijective segment escaping so literal '.', '[', ']', '#', and '~' never collide with structural separators."""
    return (
        seg.replace("~", "~0")
        .replace(".", "~1")
        .replace("[", "~2")
        .replace("]", "~3")
        .replace("#", "~4")
    )


def _flatten_entries(
    obj: Any,
    ptr_prefix: str = "",
    disp_prefix: str | None = None,
) -> dict[str, tuple[str, Any]]:
    """Flatten nested dicts and keyed lists of dicts into RFC-6901 pointer keys ``/seg`` with dotted display names."""
    out: dict[str, tuple[str, Any]] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            raw_k = str(k)
            ptr_seg = _escape_pointer_segment(raw_k)
            disp_seg = _escape_key_segment(raw_k)
            ptr = f"{ptr_prefix}/{ptr_seg}"
            disp = f"{disp_prefix}.{disp_seg}" if disp_prefix is not None else disp_seg
            if isinstance(v, Mapping):
                if v:
                    for sk, (sdisp, sv) in _flatten_entries(v, ptr, disp).items():
                        _put_unique_entry(out, sk, sdisp, sv)
                else:
                    _put_unique_entry(out, ptr, disp, {})
            elif isinstance(v, list) and v and all(isinstance(it, Mapping) for it in v):
                _put_unique_entry(out, f"{ptr}#__len__", f"{disp}#len", len(v))
                seen_list_keys: dict[str, int] = {}
                for idx, it in enumerate(v):
                    if "layer" in it and "head" in it and it["head"] is not None:
                        base_key = f"L{it['layer']}H{it['head']}"
                    elif "ref_a" in it and "ref_b" in it:
                        base_key = f"{it['ref_a']}->{it['ref_b']}"
                    elif "basis" in it:
                        base_key = str(it["basis"])
                    elif "layer" in it and "neuron" not in it:
                        base_key = f"L{it['layer']}"
                    elif "scale" in it:
                        base_key = f"alpha={it['scale']}"
                    elif "term" in it:
                        base_key = str(it["term"])
                    elif "quartile" in it:
                        base_key = str(it["quartile"])
                    elif "frac" in it:
                        base_key = f"frac={it['frac']}"
                    else:
                        base_key = str(idx)
                    ptr_base = _escape_pointer_segment(base_key)
                    disp_base = _escape_key_segment(base_key)
                    cnt = seen_list_keys.get(ptr_base, 0) + 1
                    seen_list_keys[ptr_base] = cnt
                    ptr_key = ptr_base if cnt == 1 else f"{ptr_base}#{cnt}"
                    disp_key = disp_base if cnt == 1 else f"{disp_base}#{cnt}"
                    ptr_item = f"{ptr}[{ptr_key}]"
                    disp_item = f"{disp}[{disp_key}]"
                    sub_entries = _flatten_entries(it, ptr_item, disp_item)
                    if sub_entries:
                        for sk, (sdisp, sv) in sub_entries.items():
                            _put_unique_entry(out, sk, sdisp, sv)
                    else:
                        _put_unique_entry(out, ptr_item, disp_item, {})
            else:
                _put_unique_entry(out, ptr, disp, v)
    return out


def _flatten(obj: Any) -> dict[str, Any]:
    """Return RFC-6901 pointer-keyed structural map ``{ptr: value}`` (never colliding on empty string keys)."""
    return {ptr: val for ptr, (_, val) in _flatten_entries(obj).items()}


def _strict_equal(a: Any, b: Any) -> bool:
    """Exact structural equality distinguishing ``bool`` from ``int`` and exact > 2**53 mixed ``int``/``float``."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(_strict_equal(a[k], b[k]) for k in a)
    if (
        not isinstance(a, bool)
        and not isinstance(b, bool)
        and isinstance(a, (int, float))
        and isinstance(b, (int, float))
    ):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if (isinstance(a, int) and abs(a) > (1 << 53)) or (isinstance(b, int) and abs(b) > (1 << 53)):
            if not (math.isfinite(float(a)) and math.isfinite(float(b))):
                return False
            return Fraction(a) == Fraction(b)
    return bool(a == b)


def _strip_collision_suffix(name: str) -> str:
    base, sep, tail = name.rpartition("#")
    return base if (sep and base and tail.isdigit()) else name


def _is_verdict_key(k: str) -> bool:
    clean_k = _strip_collision_suffix(k)
    if clean_k in _VERDICT_KEYS or clean_k.startswith(("verdict_flags.", "privilege_gate_checks.", "verdict_matrix.")):
        return True
    leaf = clean_k.rsplit(".", 1)[-1]
    if leaf in _VERDICT_LEAF_NAMES or leaf.endswith(("_status", "_verdict", "_regime", "_winner")):
        return True
    return False


def _is_numeric_scalar(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _strict_finite_float(v: Any, key: str) -> float:
    try:
        out = float(v)
    except OverflowError as e:
        raise ValueError(f"metric {key!r} overflows float64") from e
    if not math.isfinite(out):
        raise ValueError(f"metric {key!r} is non-finite: {v!r}")
    return out


def _parse_nonneg_tol(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    try:
        out = float(value)
    except OverflowError as e:
        raise ValueError(f"{name} overflows float64: must be a finite number >= 0") from e
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return out


def compare_runs(
    run_a: Mapping[str, Any] | str | Path | Any,
    run_b: Mapping[str, Any] | str | Path | Any,
    *,
    label_a: str = "run_a",
    label_b: str = "run_b",
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> RunComparison:
    """Compare two saved ``assay --json`` runs of the same kind for reproducibility and behavioral drift.

    Raises ``ValueError`` if the two runs do not share a recognized assay kind or if ``rtol`` / ``atol`` are invalid.
    """
    rtol_f = _parse_nonneg_tol("rtol", rtol)
    atol_f = _parse_nonneg_tol("atol", atol)

    da = load_result_json(run_a)
    db = load_result_json(run_b)
    ka = detect_report_kind(da)
    kb = detect_report_kind(db)
    if ka == "unknown" or kb == "unknown":
        raise ValueError(f"cannot compare unrecognized assay payload kind(s): {ka!r} vs {kb!r}")
    if ka != kb:
        raise ValueError(f"cannot compare different assay kinds: {ka!r} ({label_a}) vs {kb!r} ({label_b})")

    fa_entries = _flatten_entries(da)
    fb_entries = _flatten_entries(db)
    all_ptrs = sorted(set(fa_entries) | set(fb_entries))

    setting_diffs: list[FieldDiff] = []
    verdict_changes: list[FieldDiff] = []
    metric_diffs: list[MetricDiff] = []

    def _compare_scalar_pair(name: str, a_val: Any, b_val: Any) -> None:
        num_a, num_b = _is_numeric_scalar(a_val), _is_numeric_scalar(b_val)
        if num_a and not num_b:
            _strict_finite_float(a_val, name)
            setting_diffs.append(FieldDiff(field=name, a=a_val, b=b_val))
            return
        if num_b and not num_a:
            _strict_finite_float(b_val, name)
            setting_diffs.append(FieldDiff(field=name, a=a_val, b=b_val))
            return
        if not (num_a and num_b):
            if not _strict_equal(a_val, b_val):
                if isinstance(a_val, bool) or isinstance(b_val, bool):
                    verdict_changes.append(FieldDiff(field=name, a=a_val, b=b_val))
                else:
                    setting_diffs.append(FieldDiff(field=name, a=a_val, b=b_val))
            return
        a_f = _strict_finite_float(a_val, name)
        b_f = _strict_finite_float(b_val, name)
        if (isinstance(a_val, int) or isinstance(b_val, int)) and (
            abs(a_val) > (1 << 53) or abs(b_val) > (1 << 53)
        ):
            frac_a = Fraction(a_val)
            frac_b = Fraction(b_val)
            diff_frac = frac_b - frac_a
            delta = _strict_finite_float(diff_frac, name)
            abs_d = abs(delta)
            denom = max(abs(a_f), abs(b_f), 1e-12)
            rel_d = 0.0 if diff_frac == 0 else abs_d / denom
            if not (math.isfinite(delta) and math.isfinite(rel_d)):
                raise ValueError(f"metric {name!r} difference overflows float64 ({a_val!r} vs {b_val!r})")
            within = diff_frac == 0
            sign_flip = bool((frac_a > 0 and frac_b < 0) or (frac_a < 0 and frac_b > 0))
        else:
            delta = b_f - a_f
            abs_d = abs(delta)
            denom = max(abs(a_f), abs(b_f), 1e-12)
            rel_d = 0.0 if abs_d == 0.0 else abs_d / denom
            if not (math.isfinite(delta) and math.isfinite(rel_d)):
                raise ValueError(f"metric {name!r} difference overflows float64 ({a_f!r} vs {b_f!r})")
            within = abs_d <= atol_f + rtol_f * max(abs(a_f), abs(b_f))
            sign_flip = bool((a_f > atol_f and b_f < -atol_f) or (a_f < -atol_f and b_f > atol_f))
        a_orig: int | float = int(a_val) if isinstance(a_val, int) else a_f
        b_orig: int | float = int(b_val) if isinstance(b_val, int) else b_f
        metric_diffs.append(
            MetricDiff(
                name=name,
                a=a_orig,
                b=b_orig,
                delta=delta,
                rel_delta=rel_d,
                sign_changed=sign_flip,
                within_tol=within,
            )
        )

    def _validate_numeric_value(name: str, val: Any) -> bool:
        """Validate all numeric leaves (scalar or list) against overflow; return True if any numeric leaf exists."""
        if _is_numeric_scalar(val):
            _strict_finite_float(val, name)
            return True
        if isinstance(val, list):
            has_num = False
            for idx, item in enumerate(val):
                if _validate_numeric_value(f"{name}[{idx}]", item):
                    has_num = True
            return has_num
        return False

    def _compare_numeric_lists(name: str, a_list: list[Any], b_list: list[Any]) -> None:
        if len(a_list) != len(b_list):
            setting_diffs.append(FieldDiff(field=name, a=a_list, b=b_list))
            return
        for idx, (ea, eb) in enumerate(zip(a_list, b_list)):
            elem_name = f"{name}[{idx}]"
            if isinstance(ea, list) and isinstance(eb, list):
                _compare_numeric_lists(elem_name, ea, eb)
            elif isinstance(ea, list) or isinstance(eb, list):
                setting_diffs.append(FieldDiff(field=elem_name, a=ea, b=eb))
            else:
                _compare_scalar_pair(elem_name, ea, eb)

    for ptr in all_ptrs:
        in_a = ptr in fa_entries
        in_b = ptr in fb_entries
        disp_a, va = fa_entries[ptr] if in_a else ("", None)
        disp_b, vb = fb_entries[ptr] if in_b else ("", None)
        k = disp_a if in_a else disp_b
        if ptr.endswith("#__len__"):
            if not (in_a and in_b) or va != vb:
                setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
            continue
        clean_k = _strip_collision_suffix(k)
        if clean_k in _SETTING_KEYS or clean_k.startswith("settings."):
            if not (in_a and in_b) or not _strict_equal(va, vb):
                setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
            continue
        if _is_verdict_key(k):
            if not (in_a and in_b) or not _strict_equal(va, vb):
                verdict_changes.append(FieldDiff(field=k, a=va, b=vb))
            continue
        if any(clean_k == p or clean_k.startswith(p) for p in _SKIP_METRIC_PREFIXES):
            continue
        leaf = clean_k.rsplit(".", 1)[-1]
        if leaf in _SKIP_METRIC_LEAF_NAMES:
            if not (in_a and in_b) or not _strict_equal(va, vb):
                setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
            continue

        if isinstance(va, bool) or isinstance(vb, bool):
            if in_a and not isinstance(va, bool):
                _validate_numeric_value(k, va)
            if in_b and not isinstance(vb, bool):
                _validate_numeric_value(k, vb)
            if not (in_a and in_b) or not _strict_equal(va, vb):
                verdict_changes.append(FieldDiff(field=k, a=va, b=vb))
            continue

        if not (in_a and in_b):
            present = va if in_a else vb
            _validate_numeric_value(k, present)
            setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
            continue

        if isinstance(va, list) and isinstance(vb, list):
            has_a = _validate_numeric_value(k, va)
            has_b = _validate_numeric_value(k, vb)
            if not (has_a or has_b):
                if not _strict_equal(va, vb):
                    setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
                continue
            _compare_numeric_lists(k, va, vb)
            continue

        if isinstance(va, list) or isinstance(vb, list):
            _validate_numeric_value(k, va)
            _validate_numeric_value(k, vb)
            setting_diffs.append(FieldDiff(field=k, a=va, b=vb))
            continue

        if _is_numeric_scalar(va) or _is_numeric_scalar(vb):
            _compare_scalar_pair(k, va, vb)
        elif not _strict_equal(va, vb):
            setting_diffs.append(FieldDiff(field=k, a=va, b=vb))

    metric_diffs.sort(key=lambda m: (m.within_tol, -abs(m.delta), m.name))
    max_abs = max((abs(m.delta) for m in metric_diffs), default=0.0)
    max_rel = max((m.rel_delta for m in metric_diffs), default=0.0)
    n_sign = sum(1 for m in metric_diffs if m.sign_changed)
    numeric_match = all(m.within_tol for m in metric_diffs)
    exact_match = bool(numeric_match and not setting_diffs and not verdict_changes and n_sign == 0)

    caveat = (
        f"Compared {len(metric_diffs)} scalar metric(s) for assay kind {ka!r} with tolerances "
        f"rtol={rtol_f:g}, atol={atol_f:g}. Exact match requires identical settings, verdicts, signs, and all "
        "comparable numeric metrics within tolerance."
    )
    return RunComparison(
        compared_kind=ka,
        label_a=str(label_a),
        label_b=str(label_b),
        rtol=rtol_f,
        atol=atol_f,
        exact_match=exact_match,
        numeric_match=numeric_match,
        n_metrics_compared=len(metric_diffs),
        max_abs_delta=max_abs,
        max_rel_delta=max_rel,
        n_sign_changes=n_sign,
        n_verdict_changes=len(verdict_changes),
        setting_diffs=setting_diffs,
        verdict_changes=verdict_changes,
        metric_diffs=metric_diffs,
        caveat=caveat,
    )
