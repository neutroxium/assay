"""Cryptographic pre-registration lockbox for falsification-first assay runs.

Every assay experiment is exploratory unless its verb, target model, recipe, prompts, control budget, seed and
decision thresholds were frozen beforehand. :class:`PreregSpec` writes those fields to an immutable JSON artifact
sealed with a canonical SHA-256 digest (:meth:`PreregSpec.spec_sha256`). Any post-hoc edit to a saved pre-registration
file invalidates the stored digest on load.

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
from pathlib import Path
from typing import Any

from .norms import _atomic_write_text

__all__ = [
    "PREREG_SCHEMA_VERSION",
    "PREREG_VERBS",
    "MAX_PREREG_BYTES",
    "PreregSpec",
    "canonical_recipe_info",
    "save_prereg",
    "load_prereg",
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
)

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
    seed: int = 0
    notes: str = ""
    created_utc: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "verb", _normalize_verb(self.verb))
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

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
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
        return {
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
    def from_dict(cls, data: Mapping[str, Any]) -> PreregSpec:
        """Construct and validate a :class:`PreregSpec` from a JSON object, verifying ``spec_sha256`` if present."""
        if not isinstance(data, Mapping):
            raise ValueError(f"pre-registration JSON must be an object, got {type(data).__name__}")
        ver = data.get("schema_version", PREREG_SCHEMA_VERSION)
        if isinstance(ver, bool) or ver != PREREG_SCHEMA_VERSION:
            raise ValueError(f"unsupported pre-registration schema_version: {ver!r}")
        for req in ("verb", "model"):
            if req not in data:
                raise ValueError(f"pre-registration missing required field {req!r}")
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
        )
        claimed = data.get("spec_sha256")
        if claimed is not None:
            actual = spec.spec_sha256()
            if not isinstance(claimed, str) or claimed.lower() != actual:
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
        """Load and tamper-verify a saved pre-registration JSON file."""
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
            data = json.loads(text, parse_constant=_reject_constant)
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
