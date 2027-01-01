"""Pre-registration integrity specifications for falsification-first assay runs.

Every assay experiment is exploratory unless its verb, target model, recipe, prompts, control budget, seed and
decision thresholds were frozen beforehand. :class:`PreregSpec` writes those fields to a JSON artifact sealed with a
canonical SHA-256 integrity digest (:meth:`PreregSpec.spec_sha256`). Loading a saved file verifies the stored digest
and rejects missing, malformed or edited fields; because SHA-256 is unkeyed, tamper-evidence holds when
``spec_sha256`` is recorded externally (for example in a git commit, log or registry) before the run.

Zero dependency on :mod:`assay.analysis`: this module lives in :mod:`assay.core` and keeps the one-way dependency
boundary intact.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from .norms import _atomic_write_text
from .stats import json_safe

__all__ = [
    "PREREG_SCHEMA_VERSION",
    "PREREG_VERBS",
    "MAX_PREREG_BYTES",
    "PreregSpec",
    "PreregVerification",
    "canonical_recipe_info",
    "infer_result_kind",
    "verify_result_against_prereg",
    "provenance_receipt",
    "save_prereg",
    "load_prereg",
    "no_duplicate_object_pairs",
    "normalize_verb",
    "normalize_mode",
]

PREREG_SCHEMA_VERSION = 1
MAX_PREREG_BYTES = 2 * 1024 * 1024
MAX_PREREG_DEPTH = 32

PREREG_VERBS: tuple[str, ...] = (
    "audit",
    "ablate",
    "steer",
    "phase_curve",
    "phase_landscape",
    "interactions_coupled",
    "interactions_synergy",
    "decompose",
    "oscilloscope",
    "verify",
    "transplant",
    "scan",
    "erasure",
    "trajectory",
    "patch",
    "features",
    "geometry",
    "hybrid",
    "loop",
    "moe",
)

DETERMINISTIC_VERBS: frozenset[str] = frozenset({
    "steer",
    "interactions_coupled",
    "oscilloscope",
    "trajectory",
})

_VERB_ALIASES: dict[str, str] = {
    "phase curve": "phase_curve",
    "phase-curve": "phase_curve",
    "phase landscape": "phase_landscape",
    "phase-landscape": "phase_landscape",
    "interactions coupled": "interactions_coupled",
    "interactions-coupled": "interactions_coupled",
    "interactions synergy": "interactions_synergy",
    "interactions-synergy": "interactions_synergy",
    "erase": "erasure",
}

_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$", re.ASCII)
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_ALLOWED_PREREG_KEYS = frozenset({
    "schema_version",
    "verb",
    "mode",
    "model",
    "model_revision",
    "recipe",
    "prompts",
    "thresholds",
    "n_controls",
    "seed",
    "notes",
    "created_utc",
    "recipe_canonical",
    "recipe_sha256",
    "spec_sha256",
})

# Matches assay.analysis.audit.parse_recipe's compact grammar without importing assay.analysis.
_MODEL_PREFIX_RE = re.compile(r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|tiny-[A-Za-z0-9_.-]+)$")
_TERM_RE = re.compile(
    r"\s*L(?P<layer>\d+)(?:\s*(?:[/:]\s*)?E(?P<expert>\d+))?\s*(?:[/:]\s*)?N(?P<neuron>\d+)"
    r"(?:\s*(?P<pole>[+-])(?:\s*(?P<mag>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?)?\s*",
    re.ASCII,
)


def _normalize_verb(verb: Any) -> str:
    if not isinstance(verb, str) or not verb.strip():
        raise ValueError("verb must be a non-empty string")
    key = " ".join(verb.strip().lower().split())
    norm = _VERB_ALIASES.get(key, key.replace("-", "_").replace(" ", "_"))
    norm = _VERB_ALIASES.get(norm, norm)
    if norm not in PREREG_VERBS:
        raise ValueError(f"unknown pre-registration verb {verb!r}; expected one of {PREREG_VERBS}")
    return norm


def _normalize_mode(mode: Any) -> str:
    s = _check_clean_str(mode, "mode", allow_empty=False, max_len=128).strip().lower()
    norm = "_".join(s.replace("-", "_").split())
    if not norm:
        raise ValueError("mode must be a non-empty string")
    return norm


def _check_clean_str(value: Any, what: str, *, allow_empty: bool = False, max_len: int = 8192) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    if len(value) > max_len:
        raise ValueError(f"{what} exceeds maximum length of {max_len} characters")
    if any((ord(c) < 32 and c not in "\n\t") or ord(c) == 127 for c in value):
        raise ValueError(f"{what} contains disallowed control characters")
    return value


def _validate_thresholds(obj: Any, *, depth: int = 0) -> Any:
    """Validate thresholds recursively: finite numbers, strings, bools, None, lists, string-keyed dicts."""
    if depth > MAX_PREREG_DEPTH:
        raise ValueError("thresholds nesting is too deep")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        try:
            f = float(obj)
        except OverflowError as e:
            raise ValueError("thresholds integer overflows float64") from e
        if not math.isfinite(f):
            raise ValueError(f"thresholds values must be finite, got {obj!r}")
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"thresholds values must be finite, got {obj!r}")
        return float(obj)
    if isinstance(obj, str):
        return _check_clean_str(obj, "threshold string", allow_empty=True, max_len=2048)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = _check_clean_str(k, "threshold key", allow_empty=False, max_len=256)
            out[ks] = _validate_thresholds(v, depth=depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [_validate_thresholds(v, depth=depth + 1) for v in obj]
    raise ValueError(f"unsupported threshold value type: {type(obj).__name__}")


def _reject_constant(c: str) -> Any:
    raise ValueError(f"non-finite number {c} in JSON")


def canonical_recipe_info(recipe: str, *, units: str = "resid") -> tuple[str, str] | None:
    """Parse a dense neuron recipe string into ``(canonical_str, sha256)`` matching ``audit.RecipeSpec``.

    Returns ``None`` if ``recipe`` is not a dense recipe string (for example a multi-neuron ``verify`` selector
    such as ``"L10 N5,9"``). Raises ``ValueError`` on non-finite doses or routed MoE expert terms.
    """
    if not isinstance(recipe, str) or not recipe.strip():
        return None
    if units not in ("resid", "raw"):
        raise ValueError(f"units must be 'resid' or 'raw', got {units!r}")
    text = recipe.strip()
    parts = text.split(None, 1)
    if len(parts) == 2 and _MODEL_PREFIX_RE.match(parts[0]) and not re.match(r"^L\d", parts[0]) and parts[1].strip():
        text = parts[1]
    rem = text.replace(",", " ").replace(";", " ")
    pos = 0
    raw_terms: list[tuple[int, int, float, str | None]] = []
    while pos < len(rem):
        m = _TERM_RE.match(rem, pos)
        if m is None or m.end() == pos:
            return None
        pos = m.end()
        if m.group("expert") is not None:
            raise ValueError("routed MoE expert terms (L..E..N..) are not supported")
        pole, mag = m.group("pole"), m.group("mag")
        if pole is None:
            dose, explicit = 1.0, None
        elif mag is None:
            dose, explicit = (1.0 if pole == "+" else -1.0), pole
        else:
            val = float(mag)
            if not math.isfinite(val):
                raise ValueError(f"recipe dose must be finite, got {mag!r}")
            dose, explicit = (val if pole == "+" else -val), pole
        raw_terms.append((int(m.group("layer")), int(m.group("neuron")), dose, explicit))
    if not raw_terms:
        return None

    groups: dict[tuple[int, int], list[tuple[float, str]]] = {}
    for layer, neuron, dose, explicit in raw_terms:
        pole_s = "+" if dose > 0 else ("-" if dose < 0 else (explicit or "+"))
        groups.setdefault((layer, neuron), []).append((dose, pole_s))

    compact_parts: list[str] = []
    for layer, neuron in sorted(groups):
        g = groups[(layer, neuron)]
        if len(g) == 1:
            dose, pole_s = g[0]
        else:
            dose = math.fsum(d for d, _ in g)
            poles = {p for _, p in g}
            if dose > 0:
                pole_s = "+"
            elif dose < 0:
                pole_s = "-"
            elif len(poles) == 1:
                pole_s = poles.pop()
            else:
                pole_s = "+"
        compact_parts.append(f"L{layer}N{neuron}{pole_s}{abs(dose):g}")
    canonical = " ".join(compact_parts)
    digest = hashlib.sha256(f"{units}:{canonical}".encode()).hexdigest()
    return canonical, digest


@dataclass(frozen=True)
class PreregSpec:
    """Frozen pre-registration specification sealed with a canonical SHA-256 digest.

    Fields are validated strictly on construction: non-finite floats, malformed verbs, empty models, invalid
    timestamps, negative control counts and non-string prompt items are rejected.
    """

    verb: str
    model: str
    model_revision: str | None = None
    recipe: str | None = None
    prompts: tuple[str, ...] = ()
    thresholds: dict[str, Any] = field(default_factory=dict)
    n_controls: int = 19
    seed: int | None = 0
    notes: str = ""
    created_utc: str = ""
    mode: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "verb", _normalize_verb(self.verb))
        if self.mode is not None:
            object.__setattr__(self, "mode", _normalize_mode(self.mode))
        model = _check_clean_str(self.model, "model", allow_empty=False, max_len=512).strip()
        object.__setattr__(self, "model", model)

        if self.model_revision is not None:
            rev = _check_clean_str(self.model_revision, "model_revision", allow_empty=False, max_len=256).strip()
            object.__setattr__(self, "model_revision", rev)

        rec = self.recipe
        if rec is not None:
            if hasattr(rec, "canonical_str") and isinstance(rec.canonical_str, str):
                rec = rec.canonical_str
            rec = _check_clean_str(rec, "recipe", allow_empty=False, max_len=65_536).strip()
            # Reject non-finite doses or routed-expert syntax early when recipe looks like a dense recipe.
            canonical_recipe_info(rec)
            object.__setattr__(self, "recipe", rec)

        if isinstance(self.prompts, (str, bytes)):
            raise TypeError("prompts must be a sequence of strings, not a bare string")
        if not isinstance(self.prompts, Sequence):
            raise TypeError(f"prompts must be a sequence of strings, got {type(self.prompts).__name__}")
        clean_prompts: list[str] = []
        for idx, p in enumerate(self.prompts):
            ps = _check_clean_str(p, f"prompts[{idx}]", allow_empty=False, max_len=16_384)
            clean_prompts.append(ps)
        object.__setattr__(self, "prompts", tuple(clean_prompts))

        if not isinstance(self.thresholds, Mapping):
            raise ValueError(f"thresholds must be a mapping, got {type(self.thresholds).__name__}")
        object.__setattr__(self, "thresholds", _validate_thresholds(self.thresholds))

        if isinstance(self.n_controls, bool) or not isinstance(self.n_controls, int) or self.n_controls < 0:
            raise ValueError(f"n_controls must be an integer >= 0, got {self.n_controls!r}")
        object.__setattr__(self, "n_controls", int(self.n_controls))

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ValueError(f"seed must be an integer or None, got {self.seed!r}")
            object.__setattr__(self, "seed", int(self.seed))

        notes = _check_clean_str(self.notes, "notes", allow_empty=True, max_len=16_384)
        object.__setattr__(self, "notes", notes)

        ts = self.created_utc
        if not ts:
            ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            ts = _check_clean_str(ts, "created_utc", allow_empty=False, max_len=64).strip()
            if not _ISO_UTC_RE.match(ts):
                raise ValueError(
                    f"created_utc must be an ISO-8601 UTC timestamp like '2026-11-26T00:00:00Z', got {ts!r}"
                )
        object.__setattr__(self, "created_utc", ts)

    @property
    def recipe_canonical(self) -> str | None:
        if self.recipe is None:
            return None
        info = canonical_recipe_info(self.recipe)
        return info[0] if info is not None else self.recipe

    @property
    def recipe_sha256(self) -> str | None:
        if self.recipe is None:
            return None
        info = canonical_recipe_info(self.recipe)
        return info[1] if info is not None else None

    def canonical_payload(self) -> dict[str, Any]:
        """The exact JSON object hashed by :meth:`spec_sha256`."""
        payload: dict[str, Any] = {
            "schema_version": PREREG_SCHEMA_VERSION,
            "verb": self.verb,
            "model": self.model,
            "model_revision": self.model_revision,
            "recipe": self.recipe,
            "prompts": list(self.prompts),
            "thresholds": _validate_thresholds(self.thresholds),
            "n_controls": self.n_controls,
            "seed": self.seed,
            "notes": self.notes,
            "created_utc": self.created_utc,
        }
        if self.mode is not None:
            payload["mode"] = self.mode
        return payload

    def canonical_json(self) -> str:
        """Canonical compact RFC 8259 JSON string (sorted keys, ASCII, no NaN/Inf)."""
        return json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    def spec_sha256(self) -> str:
        """Deterministic SHA-256 hex digest over :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Strict JSON-safe representation including ``spec_sha256`` and derived recipe info."""
        out = self.canonical_payload()
        out["recipe_canonical"] = self.recipe_canonical
        out["recipe_sha256"] = self.recipe_sha256
        out["spec_sha256"] = self.spec_sha256()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, require_sha256: bool = True) -> PreregSpec:
        """Construct and validate a :class:`PreregSpec` from a JSON object.

        Rejects unknown top-level fields, mismatched derived ``recipe_canonical`` / ``recipe_sha256`` fields, and
        (unless ``require_sha256=False``) missing, non-lowercase, or mismatched ``spec_sha256`` digests.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"pre-registration JSON must be an object, got {type(data).__name__}")
        extra = sorted(set(data.keys()) - _ALLOWED_PREREG_KEYS)
        if extra:
            raise ValueError(f"pre-registration integrity failure: unexpected field(s) {extra!r}")
        ver = data.get("schema_version", PREREG_SCHEMA_VERSION)
        if isinstance(ver, bool) or ver != PREREG_SCHEMA_VERSION:
            raise ValueError(f"unsupported pre-registration schema_version: {ver!r}")
        for req in ("verb", "model"):
            if req not in data:
                raise ValueError(f"pre-registration missing required field {req!r}")
        if "mode" in data and data["mode"] is None:
            raise ValueError("pre-registration integrity failure: omitted mode must not be serialized as null")
        spec = cls(
            verb=data["verb"],
            model=data["model"],
            model_revision=data.get("model_revision"),
            recipe=data.get("recipe"),
            prompts=tuple(data.get("prompts") or ()),
            thresholds=dict(data.get("thresholds") or {}),
            n_controls=data.get("n_controls", 19),
            seed=data.get("seed", 0),
            notes=data.get("notes", ""),
            created_utc=data.get("created_utc", ""),
            mode=data.get("mode"),
        )
        if "recipe_canonical" in data and data["recipe_canonical"] != spec.recipe_canonical:
            raise ValueError(
                f"pre-registration integrity failure: stored recipe_canonical {data['recipe_canonical']!r} "
                f"does not match {spec.recipe_canonical!r}"
            )
        if "recipe_sha256" in data and data["recipe_sha256"] != spec.recipe_sha256:
            raise ValueError(
                f"pre-registration integrity failure: stored recipe_sha256 {data['recipe_sha256']!r} "
                f"does not match {spec.recipe_sha256!r}"
            )
        claimed = data.get("spec_sha256")
        if claimed is None:
            if require_sha256:
                raise ValueError("pre-registration integrity failure: missing required spec_sha256")
        else:
            actual = spec.spec_sha256()
            if not isinstance(claimed, str) or not _LOWER_SHA256_RE.match(claimed) or claimed != actual:
                raise ValueError(
                    f"pre-registration integrity failure: stored spec_sha256 {claimed!r} does not match "
                    f"recomputed {actual!r}"
                )
        return spec

    def save(self, path: str | Path) -> Path:
        """Atomically serialize this frozen pre-registration as strict UTF-8 JSON."""
        p = Path(path)
        blob = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        _atomic_write_text(p, blob)
        return p

    @classmethod
    def load(cls, path: str | Path) -> PreregSpec:
        """Load and integrity-verify a saved pre-registration JSON file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"pre-registration file not found: {p}")
        size = p.stat().st_size
        if size > MAX_PREREG_BYTES:
            raise ValueError(f"pre-registration file is {size} bytes, over the {MAX_PREREG_BYTES}-byte limit")
        raw = p.read_bytes()
        if len(raw) > MAX_PREREG_BYTES:
            raise ValueError(f"pre-registration file exceeds {MAX_PREREG_BYTES} bytes")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ValueError("pre-registration file is not valid UTF-8") from e
        try:
            data = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_object_pairs)
        except json.JSONDecodeError as e:
            raise ValueError(f"pre-registration file is not valid JSON: {e}") from e
        return cls.from_dict(data)


def save_prereg(spec: PreregSpec, path: str | Path) -> Path:
    """Atomically write ``spec`` to ``path`` as strict JSON."""
    if not isinstance(spec, PreregSpec):
        raise TypeError(f"expected PreregSpec, got {type(spec).__name__}")
    return spec.save(path)


def load_prereg(path: str | Path) -> PreregSpec:
    """Load and verify a :class:`PreregSpec` JSON file."""
    return PreregSpec.load(path)


# ============================================================================ verification
@dataclass(frozen=True)
class PreregVerification:
    """Result of verifying a saved ``assay --json`` payload against a frozen :class:`PreregSpec`."""

    passed: bool
    spec_sha256: str
    checks: dict[str, bool]
    deviations: list[str]
    inferred_verb: str | None = None
    prereg_verb: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "passed": self.passed,
                "spec_sha256": self.spec_sha256,
                "prereg_verb": self.prereg_verb,
                "inferred_verb": self.inferred_verb,
                "checks": dict(self.checks),
                "deviations": list(self.deviations),
            }
        )


def _no_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _load_json_dict(source: Mapping[str, Any] | str | Path, what: str) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    p = Path(source)
    if not p.is_file():
        raise FileNotFoundError(f"{what} file not found: {p}")
    size = p.stat().st_size
    if size > MAX_PREREG_BYTES * 8:  # allow larger result payloads (up to 16 MiB)
        raise ValueError(f"{what} file is {size} bytes, over the {MAX_PREREG_BYTES * 8}-byte limit")
    try:
        text = p.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"{what} file is not valid UTF-8") from e
    try:
        data = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_object_pairs)
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} file is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{what} JSON must be an object, got {type(data).__name__}")
    return data


def infer_result_kind(result: Mapping[str, Any]) -> str | None:
    """Infer the assay verb that produced a saved ``assay --json`` result dictionary."""
    if not isinstance(result, Mapping):
        return None
    explicit = result.get("kind") or result.get("verb")
    if isinstance(explicit, str) and explicit.strip():
        try:
            return _normalize_verb(explicit)
        except ValueError:
            pass
    if "dose_audit" in result and "random_neuron_controls" in result and "rotated_mixture_controls" in result:
        return "audit"
    if "points" in result and "phase_regime" in result and "p_sweep" in result:
        return "phase_curve"
    if "cells" in result and "p_grid" in result and "doses_a" in result:
        return "phase_landscape"
    if "control_deltas" in result and "focus_mode" in result and "layer" in result and "neuron" in result:
        return "ablate"
    if "rows" in result and "ref" in result and "prompt" in result and "dose" in result:
        return "steer"
    if "pairs" in result and "src_layer" in result and "dst_layer" in result:
        return "interactions_coupled"
    if "kl_interaction" in result and "normalized_kl_interaction" in result and "neuron_a" in result:
        return "interactions_synergy"
    if ("privileged_basis_gap" in result and "top_neurons" in result and "conditions" in result) or (
        isinstance(result.get("roles"), Mapping) and "split" in result
    ):
        return "decompose"
    if "unembed_meter" in result and "channel_selectivity" in result and "activation" in result:
        return "oscilloscope"
    if "equality" in result and "verified" in result:
        return "verify"
    if "weight_diff" in result and "components" in result and "integrity" in result:
        return "transplant"
    if "scan_mode" in result and any(k in result for k in ("candidates", "entropy_null_candidates", "pos0_sinks")):
        return "scan"
    if "target_kl" in result and "control_target_kls" in result:
        return "erasure"
    if "trajectory_mode" in result and ("layer_stats" in result or "grid" in result or "layers" in result):
        return "trajectory"
    if "patch_mode" in result and any(
        k in result for k in ("head_attributions", "top_components", "faithfulness_spearman_rho", "circuit_heads", "pair_matrix")
    ):
        return "patch"
    if "features_mode" in result and any(
        k in result for k in ("sae_d_sae", "verdict_matrix", "pairwise_cosines")
    ):
        return "features"
    if "geometry_mode" in result and any(
        k in result for k in ("debiased_cka_matrix", "mean_kl_reduction", "layers")
    ):
        return "geometry"
    if "hybrid_mode" in result and any(
        k in result for k in ("donor_logit_gap_recovery", "lane_entries")
    ):
        return "hybrid"
    if "loop_mode" in result and any(
        k in result for k in ("pass_metrics", "dose_entries")
    ):
        return "loop"
    if "moe_mode" in result and any(
        k in result for k in ("layer_entries", "control_random_kls")
    ):
        return "moe"
    return None


_STOCHASTIC_MODES: frozenset[str] = frozenset({
    "tuned_lens",
    "lrh",
    "compare",
    "sae",
    "circuit",
    "mediators",
    "denoise",
    "noise",
    "atp",
    "align",
    "contrastive",
    "state_transfer",
    "lanes",
    "persistence",
    "geometry",
    "knockout",
})


def _is_deterministic_result(verb: str, result: Mapping[str, Any], spec_mode: str | None = None) -> bool:
    eff_mode = _extract_mode(result, verb) or spec_mode
    if eff_mode in _STOCHASTIC_MODES:
        return False
    if verb == "trajectory":
        return eff_mode != "tuned_lens"
    if verb in DETERMINISTIC_VERBS:
        return True
    return (
        (verb == "scan" and eff_mode in ("weight", "outliers"))
        or (verb == "patch" and eff_mode == "dla")
        or (verb == "geometry" and eff_mode == "spectrum")
        or (verb == "moe" and eff_mode == "routing")
    )


_VERB_MODE_KEYS: dict[str, str] = {
    "patch": "patch_mode",
    "features": "features_mode",
    "geometry": "geometry_mode",
    "trajectory": "trajectory_mode",
    "scan": "scan_mode",
    "hybrid": "hybrid_mode",
    "loop": "loop_mode",
    "moe": "moe_mode",
}


def _extract_mode(result: Mapping[str, Any], verb: str | None = None) -> str | None:
    ordered_keys: list[str] = []
    if verb in _VERB_MODE_KEYS:
        ordered_keys.append(_VERB_MODE_KEYS[verb])
    for k in ("patch_mode", "features_mode", "geometry_mode", "hybrid_mode", "loop_mode", "moe_mode", "trajectory_mode", "scan_mode", "mode"):
        if k not in ordered_keys:
            ordered_keys.append(k)
    for k in ordered_keys:
        v = result.get(k)
        if isinstance(v, str) and v.strip():
            return _normalize_mode(v)
    settings = result.get("settings")
    if isinstance(settings, Mapping):
        v = settings.get("mode")
        if isinstance(v, str) and v.strip():
            return _normalize_mode(v)
    return None


def _norm_model_name(name: str) -> str:
    return name.strip().replace("\\", "/")


def _extract_model(result: Mapping[str, Any]) -> str | None:
    for key in ("model", "model_base", "base_model"):
        v = result.get(key)
        if isinstance(v, str) and v.strip():
            return v
    settings = result.get("settings")
    if isinstance(settings, Mapping):
        v = settings.get("model")
        if isinstance(v, str) and v.strip():
            return v
    roles = result.get("roles")
    if isinstance(roles, Mapping) and roles:
        first = next(iter(roles.values()))
        if isinstance(first, Mapping) and isinstance(first.get("model"), str):
            return first["model"]
    return None


def _extract_revision(result: Mapping[str, Any]) -> str | None:
    for key in ("model_revision", "revision"):
        v = result.get(key)
        if isinstance(v, str) and v.strip():
            return v
    settings = result.get("settings")
    if isinstance(settings, Mapping):
        for key in ("model_revision", "revision"):
            v = settings.get(key)
            if isinstance(v, str) and v.strip():
                return v
    return None


def _extract_seed(result: Mapping[str, Any]) -> int | None:
    candidates: list[Any] = [result.get("seed")]
    for sub in ("settings", "random_neuron_controls", "controls"):
        m = result.get(sub)
        if isinstance(m, Mapping):
            candidates.append(m.get("seed"))
    roles = result.get("roles")
    if isinstance(roles, Mapping) and roles:
        first = next(iter(roles.values()))
        if isinstance(first, Mapping):
            candidates.append(first.get("seed"))
    for v in candidates:
        if isinstance(v, int) and not isinstance(v, bool):
            return int(v)
    return None


def _extract_n_controls(result: Mapping[str, Any], verb: str) -> int | None:
    if verb == "audit":
        rn = result.get("random_neuron_controls")
        rm = result.get("rotated_mixture_controls")
        settings = result.get("settings")
        counts: list[int] = []
        if isinstance(rn, Mapping) and _is_clean_int(rn.get("n_controls")):
            counts.append(int(rn["n_controls"]))
        elif isinstance(settings, Mapping) and _is_clean_int(settings.get("n_controls")):
            counts.append(int(settings["n_controls"]))
        if isinstance(rm, Mapping) and _is_clean_int(rm.get("n_mixtures")):
            counts.append(int(rm["n_mixtures"]))
        elif isinstance(settings, Mapping) and _is_clean_int(settings.get("n_mixtures")):
            counts.append(int(settings["n_mixtures"]))
        if counts:
            return min(counts)
    if verb == "phase_curve":
        v = result.get("n_mixtures")
        if _is_clean_int(v):
            return int(v)
    if verb == "decompose":
        counts_d: list[int] = []
        for k_d in ("n_rotations", "n_random"):
            v = result.get(k_d)
            if _is_clean_int(v):
                counts_d.append(int(v))
        if counts_d:
            return min(counts_d)
        roles = result.get("roles")
        if isinstance(roles, Mapping) and roles:
            role_counts: list[int] = []
            for r_val in roles.values():
                if isinstance(r_val, Mapping):
                    for k_d in ("n_rotations", "n_random"):
                        if _is_clean_int(r_val.get(k_d)):
                            role_counts.append(int(r_val[k_d]))
            if role_counts:
                return min(role_counts)
    if verb == "scan":
        eff_scan_mode = _extract_mode(result, verb)
        if eff_scan_mode in ("weight", "outliers"):
            return 0
        v = result.get("n_perm")
        if _is_clean_int(v):
            return int(v)
    eff_mode = _extract_mode(result, verb)
    if verb == "patch":
        if eff_mode == "dla":
            return 0
        if result.get("exploratory") is True or result.get("inference_mode") == "exploratory_no_split":
            return 0
        vc = result.get("n_controls")
        if not _is_clean_int(vc):
            return None
        counts_p: list[int] = [int(vc)]
        if "n_unique_null_circuits" in result:
            v_uniq = result.get("n_unique_null_circuits")
            if not _is_clean_int(v_uniq):
                return None
            counts_p.append(int(v_uniq))
        for list_k in (
            "control_sufficiency_scores",
            "control_necessity_scores",
            "token_null_sufficiency_deltas",
            "token_null_necessity_deltas",
            "token_null_deltas",
            "control_surpluses",
            "control_heads",
        ):
            if list_k in result and isinstance(result[list_k], list):
                counts_p.append(len(result[list_k]))
        return min(counts_p)
    if (verb == "trajectory" and eff_mode == "tuned_lens") or (verb == "geometry" and eff_mode == "tuned_lens"):
        if result.get("exploratory") is True:
            return 0
        v = result.get("n_perm")
        if not _is_clean_int(v):
            return None
        n_p = int(v)
        layers_list = result.get("layers")
        if (
            n_p > 0
            and isinstance(layers_list, list)
            and len(layers_list) > 0
            and all(isinstance(ls, Mapping) and ls.get("p_kl_reduction") is None for ls in layers_list)
        ):
            return 0
        return n_p
    if verb == "features":
        if result.get("exploratory") is True:
            return 0
        if eff_mode == "sae":
            counts_f: list[int] = []
            for k_f in ("n_controls", "n_mixtures"):
                v = result.get(k_f)
                if _is_clean_int(v):
                    counts_f.append(int(v))
                else:
                    return None
            for list_k in (
                "control_ablation_target_kls",
                "control_ablation_selectivities",
                "control_steer_feature_kls",
                "control_steer_haar_kls",
            ):
                if list_k in result and isinstance(result[list_k], list):
                    counts_f.append(len(result[list_k]))
            return min(counts_f) if counts_f else None
        if eff_mode == "lrh":
            vc = result.get("n_controls")
            vp = result.get("n_perm")
            if not (_is_clean_int(vc) and _is_clean_int(vp)):
                return None
            counts_lrh = [int(vc), int(vp)]
            ax_pwr = result.get("axis_power")
            if isinstance(ax_pwr, Mapping):
                for ax_info in ax_pwr.values():
                    if isinstance(ax_info, Mapping) and _is_clean_int(ax_info.get("n_null")):
                        counts_lrh.append(int(ax_info["n_null"]))
            return min(counts_lrh)
        if eff_mode == "compare":
            vc = result.get("n_controls")
            return int(vc) if _is_clean_int(vc) else None
    if verb == "geometry":
        if eff_mode == "spectrum":
            return 0
        v = result.get("n_perm")
        if not _is_clean_int(v):
            return None
        n_p = int(v)
        p_diag = result.get("p_diag_cka")
        if n_p > 0 and isinstance(p_diag, list) and len(p_diag) > 0 and all(x is None for x in p_diag):
            return 0
        return n_p
    if verb == "hybrid":
        counts_hy: list[int] = []
        if _is_clean_int(result.get("n_controls")):
            counts_hy.append(int(result["n_controls"]))
        for list_k in ("haar_gap_recoveries", "null_necessity_kls"):
            if isinstance(result.get(list_k), list):
                counts_hy.append(len(result[list_k]))
        return min(counts_hy) if counts_hy else None
    if verb == "loop":
        counts_lp: list[int] = []
        if _is_clean_int(result.get("n_controls")):
            counts_lp.append(int(result["n_controls"]))
        if isinstance(result.get("control_final_kls"), list):
            counts_lp.append(len(result["control_final_kls"]))
        de_list = result.get("dose_entries")
        if isinstance(de_list, list) and de_list:
            for de in de_list:
                if isinstance(de, Mapping) and isinstance(de.get("control_lorentz_gains"), list):
                    counts_lp.append(len(de["control_lorentz_gains"]))
        return min(counts_lp) if counts_lp else None
    if verb == "moe":
        if eff_mode == "routing":
            return 0
        req = result.get("n_controls")
        if not _is_clean_int(req) or int(req) < 0:
            return None
        req_i = int(req)
        rand_kls = result.get("control_random_kls")
        if not isinstance(rand_kls, list) or not all(_is_finite_number(v) for v in rand_kls):
            return None
        if "n_unique_random_controls" in result:
            n_uniq_r = result.get("n_unique_random_controls")
            if not _is_clean_int(n_uniq_r) or len(rand_kls) != int(n_uniq_r):
                return None
        # Cap attainable random-control floor at the finite combinatorial pool C(E, k) - 1 so
        # pre-registered runs do not falsely fail on finite or data-dependent frequency pools,
        # while still rejecting missing, non-finite, mismatched, or truncated control lists.
        n_exp = result.get("num_experts")
        tgt = result.get("target_experts")
        if _is_clean_int(n_exp) and isinstance(tgt, list) and 0 < len(tgt) < int(n_exp):
            pool_cap = math.comb(int(n_exp), len(tgt)) - 1
            expected_rand = min(req_i, pool_cap)
        else:
            expected_rand = req_i
        if len(rand_kls) < expected_rand:
            return 0

        freq_kls = result.get("control_freq_kls")
        if "control_freq_kls" in result:
            if not isinstance(freq_kls, list) or not all(_is_finite_number(v) for v in freq_kls):
                return None
            if "n_unique_freq_controls" in result:
                n_uniq_f = result.get("n_unique_freq_controls")
                if not _is_clean_int(n_uniq_f) or len(freq_kls) != int(n_uniq_f):
                    return None
        freq_pool = result.get("freq_pool_size")
        freq_redundant = result.get("freq_null_redundant_with_random", False)
        if not isinstance(freq_redundant, bool):
            return None
        if freq_pool is not None:
            if not _is_clean_int(freq_pool) or int(freq_pool) < 0:
                return None
            if int(freq_pool) > 0 and not freq_redundant:
                if not isinstance(freq_kls, list) or not all(_is_finite_number(v) for v in freq_kls):
                    return None
                if len(freq_kls) < min(req_i, int(freq_pool)):
                    return 0
        return req_i
    if verb == "ablate":
        counts_ab: list[int] = []
        if _is_clean_int(result.get("n_controls")):
            counts_ab.append(int(result["n_controls"]))
        if isinstance(result.get("control_deltas"), list):
            counts_ab.append(len(result["control_deltas"]))
        if counts_ab:
            return min(counts_ab)
    if verb == "erasure":
        counts_er: list[int] = []
        if _is_clean_int(result.get("n_controls")):
            counts_er.append(int(result["n_controls"]))
        if isinstance(result.get("control_target_kls"), list):
            counts_er.append(len(result["control_target_kls"]))
        if counts_er:
            return min(counts_er)
    for key in ("n_controls", "n_mixtures", "n_perm"):
        v = result.get(key)
        if _is_clean_int(v):
            return int(v)
    for sub in ("settings", "controls"):
        m = result.get(sub)
        if isinstance(m, Mapping):
            sub_counts: list[int] = []
            v = m.get("n_controls")
            if _is_clean_int(v):
                sub_counts.append(int(v))
            ckl = m.get("control_kl")
            if isinstance(ckl, list):
                sub_counts.append(len(ckl))
            if sub_counts:
                return min(sub_counts)
    if verb == "verify" and "controls" in result and result["controls"] is None:
        return 0
    if _is_deterministic_result(verb, result):
        return 0
    return None


def _strict_value_equal(actual: Any, expected: Any) -> bool:
    """Recursive type-aware value comparator (``True != 1``, exact ``> 2**53`` ints & mixed int/float)."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and (actual is expected)
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_strict_value_equal(x, y) for x, y in zip(actual, expected))
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return set(actual.keys()) == set(expected.keys()) and all(
            _strict_value_equal(actual[k], expected[k]) for k in expected
        )
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(actual, int) and isinstance(expected, int):
            return actual == expected
        try:
            a_f = float(actual)
            e_f = float(expected)
        except OverflowError:
            return False
        if not (math.isfinite(a_f) and math.isfinite(e_f)):
            return False
        if (isinstance(actual, int) and abs(actual) > (1 << 53)) or (
            isinstance(expected, int) and abs(expected) > (1 << 53)
        ):
            return Fraction(actual) == Fraction(expected)
        return abs(a_f - e_f) <= 1e-12
    if type(actual) is not type(expected):
        return False
    return bool(actual == expected)


def _is_clean_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _extract_prompts(result: Mapping[str, Any]) -> tuple[list[str] | None, int | None]:
    for container in (result, result.get("settings"), result.get("position_split")):
        if isinstance(container, Mapping):
            ps = container.get("prompts")
            if isinstance(ps, list) and all(isinstance(x, str) for x in ps):
                return list(ps), len(ps)
    if isinstance(result.get("prompt"), str):
        return [result["prompt"]], 1
    if _is_clean_int(result.get("n_prompts")):
        return None, int(result["n_prompts"])
    ref = result.get("reference")
    if isinstance(ref, Mapping) and _is_clean_int(ref.get("n_target_prompts")):
        return None, int(ref["n_target_prompts"])
    if _is_clean_int(result.get("n_target_texts")):
        return None, int(result["n_target_texts"])
    if _is_clean_int(result.get("n_passages")):
        return None, int(result["n_passages"])
    has_eval_pair = _is_clean_int(result.get("n_pos_eval")) and _is_clean_int(result.get("n_neg_eval"))
    has_train_pair = _is_clean_int(result.get("n_pos_train")) and _is_clean_int(result.get("n_neg_train"))
    if has_eval_pair and has_train_pair:
        return (
            None,
            int(result["n_pos_train"]) + int(result["n_neg_train"]) + int(result["n_pos_eval"]) + int(result["n_neg_eval"]),
        )
    if has_eval_pair:
        return None, int(result["n_pos_eval"]) + int(result["n_neg_eval"])
    if has_train_pair:
        return None, int(result["n_pos_train"]) + int(result["n_neg_train"])
    if _is_clean_int(result.get("n_eval_passages")):
        return None, int(result["n_eval_passages"])
    if _is_clean_int(result.get("n_train_passages")):
        return None, int(result["n_train_passages"])
    return None, None


_VERIFY_SELECTOR_RE = re.compile(
    r"^\s*L(?P<layer>\d+)\s*(?:[/:]\s*)?N(?P<neurons>\d+(?:-\d+)?(?:\s*[,;]\s*N?\d+(?:-\d+)?)*)\s*$",
    re.ASCII,
)


def _parse_verify_selector(text: str) -> tuple[int, tuple[int, ...]] | None:
    """Parse a single-layer verify neuron selector like ``'L1 N5'`` or ``'L1 N5,9-11'``."""
    m = _VERIFY_SELECTOR_RE.match(text)
    if m is None:
        return None
    layer = int(m.group("layer"))
    neurons: set[int] = set()
    for tok in re.split(r"[,;]", m.group("neurons")):
        t = tok.strip()
        if t.startswith("N"):
            t = t[1:]
        if "-" in t:
            lo_s, hi_s = t.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo or (hi - lo) > 65_536:
                return None
            neurons.update(range(lo, hi + 1))
        else:
            neurons.add(int(t))
        if len(neurons) > 65_536:
            return None
    return layer, tuple(sorted(neurons))


def _extract_verify_selector_from_result(res: Mapping[str, Any]) -> tuple[int, tuple[int, ...]] | None:
    proc = res.get("procedure")
    if isinstance(proc, str):
        parts = proc.split()
        if len(parts) >= 2:
            parsed = _parse_verify_selector(f"{parts[0]} {parts[1]}")
            if parsed is not None:
                return parsed
    ref = res.get("ref")
    if isinstance(ref, str):
        return _parse_verify_selector(ref)
    return None


def _parse_verify_procedure(text: str) -> tuple[int, tuple[int, ...], str, float | None] | None:
    """Parse a single-layer verify procedure like ``'L1 N5 add 1.0000001'`` or ``'L1 N5 mean'``."""
    parts = text.split()
    if len(parts) not in (3, 4):
        return None
    sel = _parse_verify_selector(f"{parts[0]} {parts[1]}")
    if sel is None:
        return None
    layer, neurons = sel
    mode = parts[2]
    if mode not in ("add", "mul", "clamp", "mean"):
        return None
    if mode == "mean":
        return (layer, neurons, mode, None) if len(parts) == 3 else None
    if len(parts) != 4:
        return None
    try:
        val = float(parts[3])
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    return layer, neurons, mode, val


def _extract_oscilloscope_ref(res: Mapping[str, Any]) -> str | None:
    layer = res.get("layer")
    neuron = res.get("neuron")
    if (
        isinstance(layer, int)
        and not isinstance(layer, bool)
        and isinstance(neuron, int)
        and not isinstance(neuron, bool)
    ):
        pole = res.get("pole")
        if pole not in ("+", "-"):
            return None
        return f"L{layer} N{neuron} {pole}"
    return None


def verify_result_against_prereg(
    result: Mapping[str, Any] | str | Path,
    prereg: PreregSpec | str | Path,
) -> PreregVerification:
    """Verify a saved ``assay --json`` result against a frozen :class:`PreregSpec`.

    Checks verb/kind compatibility, model (and revision if frozen), recipe canonical string and SHA-256 integrity,
    random seed, control count (``actual >= prereg.n_controls``), prompt count (and prompt text equality when
    recorded), and any overlapping numeric thresholds. Every discrepancy is recorded in ``deviations``.
    """
    spec = prereg if isinstance(prereg, PreregSpec) else load_prereg(prereg)
    res = _load_json_dict(result, "result")
    checks: dict[str, bool] = {}
    deviations: list[str] = []

    # 1. Verb / result kind compatibility
    inferred = infer_result_kind(res)
    if inferred is None:
        checks["verb_kind"] = False
        deviations.append(f"could not infer assay verb/kind from result JSON (expected {spec.verb!r})")
    elif inferred != spec.verb:
        checks["verb_kind"] = False
        deviations.append(f"verb mismatch: result is {inferred!r}, pre-registration froze {spec.verb!r}")
    else:
        checks["verb_kind"] = True

    # 1b. Mode match (when frozen)
    if spec.mode is not None:
        actual_mode = _extract_mode(res, inferred or spec.verb)
        if actual_mode is None:
            checks["mode"] = False
            deviations.append(f"result JSON does not record mode (pre-registration froze {spec.mode!r})")
        elif actual_mode != spec.mode:
            checks["mode"] = False
            deviations.append(f"mode mismatch: result used {actual_mode!r}, pre-registration froze {spec.mode!r}")
        else:
            checks["mode"] = True

    # 2. Model match (and revision when frozen)
    actual_model = _extract_model(res)
    if actual_model is None:
        checks["model"] = False
        deviations.append(f"result JSON does not record a model field (pre-registration froze {spec.model!r})")
    elif _norm_model_name(actual_model) != _norm_model_name(spec.model):
        checks["model"] = False
        deviations.append(f"model mismatch: result used {actual_model!r}, pre-registration froze {spec.model!r}")
    else:
        checks["model"] = True

    if spec.model_revision is not None:
        actual_rev = _extract_revision(res)
        if actual_rev is None:
            checks["model_revision"] = False
            deviations.append(
                f"result JSON does not record model_revision (pre-registration froze {spec.model_revision!r})"
            )
        elif actual_rev.strip() != spec.model_revision:
            checks["model_revision"] = False
            deviations.append(
                f"model_revision mismatch: result used {actual_rev!r}, pre-registration froze {spec.model_revision!r}"
            )
        else:
            checks["model_revision"] = True

    # 3. Recipe canonical & SHA-256 match (when frozen)
    if spec.recipe is not None:
        rec_obj = res.get("recipe")
        if isinstance(rec_obj, Mapping):
            units = rec_obj.get("units", "resid")
            actual_canon = rec_obj.get("canonical")
            actual_sha = rec_obj.get("sha256")
            expected = canonical_recipe_info(spec.recipe, units=units if units in ("resid", "raw") else "resid")
            if expected is None:
                checks["recipe_canonical"] = actual_canon == spec.recipe
                checks["recipe_sha256"] = False
                deviations.append(
                    f"pre-registration recipe {spec.recipe!r} could not be canonicalised for structured result"
                )
            else:
                exp_canon, exp_sha = expected
                canon_ok = isinstance(actual_canon, str) and actual_canon == exp_canon
                sha_ok = isinstance(actual_sha, str) and actual_sha.lower() == exp_sha
                checks["recipe_canonical"] = canon_ok
                checks["recipe_sha256"] = sha_ok
                if not canon_ok:
                    deviations.append(
                        f"recipe canonical mismatch: result has {actual_canon!r}, pre-registration froze {exp_canon!r}"
                    )
                if not sha_ok:
                    deviations.append(
                        f"recipe sha256 mismatch: result has {actual_sha!r}, expected {exp_sha!r}"
                    )
        else:
            if inferred == "oscilloscope":
                raw_ref = _extract_oscilloscope_ref(res)
            else:
                raw_ref = rec_obj if isinstance(rec_obj, str) else (res.get("ref") or res.get("procedure"))
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                checks["recipe_canonical"] = False
                checks["recipe_sha256"] = False
                deviations.append(f"result JSON has no recipe/ref field (pre-registration froze {spec.recipe!r})")
            elif inferred == "verify":
                exp_sel = _parse_verify_selector(spec.recipe)
                proc_str = res.get("procedure")
                if exp_sel is not None:
                    act_sel = _extract_verify_selector_from_result(res)
                    ok = act_sel is not None and act_sel == exp_sel
                else:
                    target_str = proc_str if isinstance(proc_str, str) and proc_str.strip() else raw_ref
                    exp_proc = _parse_verify_procedure(spec.recipe)
                    act_proc = _parse_verify_procedure(target_str)
                    if exp_proc is not None and ("mode" in res or "value" in res):
                        exp_layer, exp_neurons, exp_mode, exp_val = exp_proc
                        act_sel = _extract_verify_selector_from_result(res)
                        act_mode = res.get("mode")
                        act_val_raw = res.get("value")
                        sel_ok = act_sel is not None and act_sel == (exp_layer, exp_neurons)
                        mode_ok = isinstance(act_mode, str) and act_mode == exp_mode and (
                            act_proc is None or act_proc[2] == exp_mode
                        )
                        if exp_mode == "mean":
                            val_ok = act_val_raw is None
                        elif isinstance(act_val_raw, bool) or not isinstance(act_val_raw, (int, float)):
                            val_ok = False
                        else:
                            try:
                                act_val = float(act_val_raw)
                                val_ok = (
                                    exp_val is not None
                                    and math.isfinite(act_val)
                                    and abs(exp_val - act_val) <= 1e-12
                                )
                            except OverflowError:
                                val_ok = False
                        ok = sel_ok and mode_ok and val_ok
                    elif exp_proc is not None and act_proc is not None:
                        sel_mode_ok = act_proc[:3] == exp_proc[:3]
                        if exp_proc[2] == "mean":
                            val_ok = act_proc[3] is None
                        else:
                            val_ok = (
                                act_proc[3] is not None
                                and exp_proc[3] is not None
                                and abs(exp_proc[3] - act_proc[3]) <= 1e-12
                            )
                        ok = sel_mode_ok and val_ok
                    else:
                        ok = " ".join(target_str.split()) == " ".join(spec.recipe.split())
                checks["recipe_canonical"] = ok
                checks["recipe_sha256"] = ok
                if not ok:
                    deviations.append(
                        f"verify procedure/selector mismatch: result has {proc_str or raw_ref!r}, "
                        f"pre-registration froze {spec.recipe!r}"
                    )
            else:
                exp_info = canonical_recipe_info(spec.recipe)
                act_info = canonical_recipe_info(raw_ref)
                if exp_info is not None and act_info is not None:
                    checks["recipe_canonical"] = act_info[0] == exp_info[0]
                    checks["recipe_sha256"] = act_info[1] == exp_info[1]
                    if not checks["recipe_canonical"]:
                        deviations.append(
                            f"recipe canonical mismatch: result has {act_info[0]!r}, "
                            f"pre-registration froze {exp_info[0]!r}"
                        )
                else:
                    ok = " ".join(raw_ref.split()) == " ".join(spec.recipe.split())
                    checks["recipe_canonical"] = ok
                    checks["recipe_sha256"] = ok
                    if not ok:
                        deviations.append(
                            f"recipe/ref mismatch: result has {raw_ref!r}, pre-registration froze {spec.recipe!r}"
                        )

    # 4. Seed match (deterministic verbs have no RNG; stochastic verbs/modes must record seed)
    eff_mode_for_seed = _extract_mode(res, inferred or spec.verb) or spec.mode
    actual_seed = _extract_seed(res)
    if actual_seed is not None:
        if spec.seed is not None and actual_seed != spec.seed:
            checks["seed"] = False
            deviations.append(f"seed mismatch: result used {actual_seed}, pre-registration froze {spec.seed}")
        else:
            checks["seed"] = True
    elif eff_mode_for_seed in _STOCHASTIC_MODES:
        checks["seed"] = False
        deviations.append(
            f"result JSON for stochastic mode {eff_mode_for_seed!r} does not record seed"
            + (f" (pre-registration froze {spec.seed})" if spec.seed is not None else "")
        )
    elif spec.seed is None or _is_deterministic_result(spec.verb, res, spec.mode):
        checks["seed"] = True
    else:
        checks["seed"] = False
        deviations.append(f"result JSON does not record seed (pre-registration froze {spec.seed})")

    # 5. Control budget (n_controls >= prereg.n_controls)
    if spec.n_controls > 0:
        actual_nc = _extract_n_controls(res, spec.verb)
        if actual_nc is None:
            checks["n_controls"] = False
            deviations.append(
                f"result JSON does not record n_controls (pre-registration requires >= {spec.n_controls})"
            )
        elif actual_nc < spec.n_controls:
            checks["n_controls"] = False
            deviations.append(
                f"n_controls below pre-registered floor: result used {actual_nc} < {spec.n_controls}"
            )
        else:
            checks["n_controls"] = True
    else:
        checks["n_controls"] = True

    # 6. Prompt count (and exact text sequence when recorded)
    if spec.prompts:
        actual_prompts, actual_n = _extract_prompts(res)
        valid_counts: set[int] = {actual_n} if actual_n is not None else set()
        if (
            actual_prompts is None
            and "n_target_texts" not in res
            and _is_clean_int(res.get("n_pos_eval"))
            and _is_clean_int(res.get("n_neg_eval"))
        ):
            valid_counts.add(int(res["n_pos_eval"]) + int(res["n_neg_eval"]))
        if actual_n is None:
            checks["prompt_count"] = False
            deviations.append(
                f"result JSON does not record prompts or prompt count (pre-registration froze {len(spec.prompts)})"
            )
        elif len(spec.prompts) not in valid_counts:
            checks["prompt_count"] = False
            deviations.append(
                f"prompt count mismatch: result used {actual_n}, pre-registration froze {len(spec.prompts)}"
            )
        else:
            checks["prompt_count"] = True
        if actual_prompts is not None:
            exact_ok = tuple(actual_prompts) == spec.prompts
            checks["prompts_exact"] = exact_ok
            if not exact_ok:
                deviations.append("prompt texts differ from pre-registered prompts")

    # 7. Frozen threshold parameters must be recorded in result or result['settings'] and match
    if spec.thresholds:
        settings = res.get("settings") if isinstance(res.get("settings"), Mapping) else {}
        thresh_ok = True
        for k, expected_val in spec.thresholds.items():
            if k in res:
                actual_val = res[k]
            elif k in settings:
                actual_val = settings[k]
            else:
                thresh_ok = False
                deviations.append(
                    f"threshold {k!r} missing from result JSON (pre-registration froze {expected_val!r})"
                )
                continue
            if not _strict_value_equal(actual_val, expected_val):
                thresh_ok = False
                deviations.append(
                    f"threshold {k!r} mismatch: result used {actual_val!r}, pre-registration froze {expected_val!r}"
                )
        checks["thresholds"] = thresh_ok

    passed = len(deviations) == 0 and all(checks.values())
    return PreregVerification(
        passed=passed,
        spec_sha256=spec.spec_sha256(),
        checks=checks,
        deviations=deviations,
        inferred_verb=inferred,
        prereg_verb=spec.verb,
    )


def _file_sha256(path: Path) -> tuple[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def provenance_receipt(prereg_path: str | Path, result_path: str | Path) -> dict[str, Any]:
    """Deterministic SHA-256 provenance receipt binding a frozen pre-registration file and a result JSON file.

    Returns exact raw-file SHA-256 hashes, canonical JSON digests, verification checks/deviations, and a combined
    ``receipt_sha256`` suitable for paper or report appendices.
    """
    p_pre = Path(prereg_path)
    p_res = Path(result_path)
    pre_sha, pre_bytes = _file_sha256(p_pre)
    res_sha, res_bytes = _file_sha256(p_res)
    spec = load_prereg(p_pre)
    res_data = _load_json_dict(p_res, "result")
    res_canon_json = json.dumps(
        json_safe(res_data),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    res_canon_sha = hashlib.sha256(res_canon_json.encode("utf-8")).hexdigest()
    ver = verify_result_against_prereg(res_data, spec)
    binding = {
        "schema_version": PREREG_SCHEMA_VERSION,
        "spec_sha256": spec.spec_sha256(),
        "prereg_file_sha256": pre_sha,
        "result_file_sha256": res_sha,
        "result_canonical_sha256": res_canon_sha,
        "passed": ver.passed,
        "verb": spec.verb,
        "model": spec.model,
    }
    receipt_sha = hashlib.sha256(
        json.dumps(binding, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return json_safe(
        {
            "schema_version": PREREG_SCHEMA_VERSION,
            "receipt_sha256": receipt_sha,
            "passed": ver.passed,
            "verb": spec.verb,
            "inferred_verb": ver.inferred_verb,
            "model": spec.model,
            "model_revision": spec.model_revision,
            "recipe_canonical": spec.recipe_canonical,
            "recipe_sha256": spec.recipe_sha256,
            "spec_sha256": spec.spec_sha256(),
            "prereg_file": p_pre.name,
            "prereg_file_sha256": pre_sha,
            "prereg_bytes": pre_bytes,
            "result_file": p_res.name,
            "result_file_sha256": res_sha,
            "result_canonical_sha256": res_canon_sha,
            "result_bytes": res_bytes,
            "checks": ver.checks,
            "deviations": ver.deviations,
        }
    )


no_duplicate_object_pairs = _no_duplicate_object_pairs
normalize_verb = _normalize_verb
normalize_mode = _normalize_mode

