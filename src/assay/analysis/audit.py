"""Recipe auditor: parse a steering recipe and audit it on four null-calibrated axes.

A *recipe* is a set of dense MLP-neuron edits, written ``"L10 N7757 +1.3"``, ``"L13N7956-1.0 L14N8949+1.0"``
(several neurons), or a local Neuronary-style JSON file. Doses are signed and, by default, in ``resid`` units
(``core.hooks``): a dose ``d`` on neuron ``n`` of layer ``L`` adds ``d * residual_unit(h, L) / ||W_down[:, n]||`` to
its activation.

:func:`audit_recipe` asks four questions of one recipe (definitions: docs/METHODS.md, "1. Audit"):

a. **Natural range.** Is the activation shift inside what the neuron does on real text (first token excluded)?
   Out-of-range pushes (a median ~9x the natural maximum in public persona-neuron audits) are reported as
   ``moderate_ood`` / ``severe_ood``.
b. **Random neurons.** Does the recipe change the model more than the same doses on random neurons of the same
   layers (19 by default, so the smallest possible p is 0.05)?
c. **Rotated mixtures.** Does it beat random directions in neuron space that write exactly as much
   (``||W_down @ delta_a||`` matched per layer), applied at the same hook point (the down_proj input)?
d. **Token position.** How much of the effect persists when the edit touches only the prompt (``prefix_only``,
   carried by the KV cache) versus only generated tokens (``generation_only``)? Measured on teacher-forced
   continuation logits after the prompt, where the comparison is not true by construction.

Axes (b) and (c) run every control as a condition of :class:`assay.core.engine.ConditionRunner`: the layers below the
recipe's lowest layer are computed once, ``condition_batch_size`` conditions share one forward, and only the scored
positions are unembedded. Each condition adds exactly the activation shift :func:`assay.core.hooks.intervene` would
add, so the numbers match the plain hooked forward to float rounding. Default evaluation passages
(:func:`heldout_passages`) never overlap the calibration passages behind dose units and natural peaks.

Everything is exploratory unless the recipe, prompts, thresholds and controls were frozen beforehand.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from assay.core._passages import calibration_passages, evaluation_passages
from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    ConditionRunner,
    intervention_delta,
    kl_rows,
    last_token_sel,
    next_ids,
    next_token_sel,
)
from assay.core.hooks import Intervention, PositionGate, intervene, suspended
from assay.core.model import ModelHandle
from assay.core.stats import assess_holm_power, bootstrap_ci, empirical_p_upper, holm_bonferroni, json_safe
from assay.core.store import ActivationStore

__all__ = [
    "RecipeTerm",
    "RecipeSpec",
    "DoseAuditTerm",
    "DoseAuditSummary",
    "RandomNeuronControlSummary",
    "RotatedMixtureControlSummary",
    "PositionSplitAudit",
    "RecipeAuditResult",
    "parse_recipe",
    "parse_neuronary_json",
    "parse_neuronary_json_many",
    "model_mismatch_warning",
    "audit_recipe",
    "rotated_mixture_deltas",
    "recipe_delta_acts",
    "heldout_passages",
    "capture_activations",
    "check_finite",
    "format_prompts",
    "MAX_RECIPE_CHARS",
    "MAX_JSON_BYTES",
]

MAX_RECIPE_CHARS = 65_536
MAX_JSON_BYTES = 2_000_000
MAX_TERMS = 10_000
MAX_RECIPES = 1_000
MAX_JSON_DEPTH = 64
UNITS = ("resid", "raw")
DOSE_KEYS = ("dose", "value", "strength", "alpha", "weight")
ALPHA = 0.05

EXPLORATORY = (
    "Exploratory unless the recipe, prompts, thresholds and controls were frozen in a pre-registration before this "
    "run."
)


# ============================================================================ recipes
@dataclass(frozen=True)
class RecipeTerm:
    layer: int
    neuron: int
    dose: float  # signed dose (in RecipeSpec.units, default "resid")
    explicit_pole: str | None = None  # preserves "-" on "-0.0"

    @property
    def pole(self) -> str:
        if self.dose > 0:
            return "+"
        if self.dose < 0:
            return "-"
        return self.explicit_pole or "+"

    @property
    def sign(self) -> int:
        return 1 if self.pole == "+" else -1

    def to_compact_str(self) -> str:
        """``"L10N7757+1.3"``"""
        return f"L{self.layer}N{self.neuron}{self.pole}{abs(self.dose):g}"

    def to_str(self) -> str:
        """``"L10 N7757 +1.3"``"""
        return f"L{self.layer} N{self.neuron} {self.pole}{abs(self.dose):g}"


@dataclass(frozen=True)
class RecipeSpec:
    terms: tuple[RecipeTerm, ...]
    units: str = "resid"  # "resid" | "raw"
    model: str | None = None
    name: str | None = None
    prompt: str | None = None

    def __post_init__(self) -> None:
        if self.units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}, got {self.units!r}")
        object.__setattr__(self, "terms", tuple(self.terms))

    @property
    def layers(self) -> tuple[int, ...]:
        return tuple(sorted({t.layer for t in self.terms}))

    @property
    def canonical_str(self) -> str:
        return " ".join(t.to_compact_str() for t in self.terms)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(f"{self.units}:{self.canonical_str}".encode()).hexdigest()

    def to_interventions(self, positions: Any = None) -> list[Intervention]:
        """One ``add`` Intervention per layer, in ``self.units``.

        Duplicate ``(layer, neuron)`` terms (a recipe parsed with ``merge_duplicates=False``) are coalesced by summing
        their doses (``math.fsum``), neurons in ascending order: an indexed assignment would otherwise keep only one.
        """
        by_layer: dict[int, dict[int, list[float]]] = {}
        for t in self.terms:
            by_layer.setdefault(t.layer, {}).setdefault(t.neuron, []).append(float(t.dose))
        out = []
        for L, doses in sorted(by_layer.items()):
            ns = sorted(doses)
            out.append(Intervention(layer=L, neuron=ns, mode="add", value=[math.fsum(doses[n]) for n in ns],
                                    units=self.units, positions=positions))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical": self.canonical_str,
            "sha256": self.sha256,
            "units": self.units,
            "model": self.model,
            "name": self.name,
            "prompt": self.prompt,
            "terms": [{"layer": t.layer, "neuron": t.neuron, "dose": t.dose, "pole": t.pole} for t in self.terms],
        }


_MODEL_RE = re.compile(r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|tiny-[A-Za-z0-9_.-]+)$")
# Separators are unambiguous (``\s*(?:[/:]\s*)?``, never two adjacent ``\s*``), so a failing match backtracks in
# linear time; re.ASCII keeps ``\d`` / ``\s`` to ASCII (no Unicode digits such as Devanagari). The optional ``E<k>``
# group only exists to refuse routed-expert terms with a clear message.
TERM_RE = re.compile(
    r"\s*L(?P<layer>\d+)(?:\s*(?:[/:]\s*)?E(?P<expert>\d+))?\s*(?:[/:]\s*)?N(?P<neuron>\d+)"
    r"(?:\s*(?P<pole>[+-])(?:\s*(?P<mag>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?)?\s*",
    re.ASCII,
)


def _finite(v: float, what: str) -> float:
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {v!r}")
    return v


_MOE_ERROR = ("routed MoE expert neurons (L..E..N..) are not supported: assay edits dense MLP neurons "
              "(write terms like 'L10 N7757 +1.3')")


def _merge(terms: list[RecipeTerm]) -> list[RecipeTerm]:
    groups: dict[tuple[int, int], list[RecipeTerm]] = {}
    for t in terms:
        groups.setdefault((t.layer, t.neuron), []).append(t)
    out = []
    for key in sorted(groups):
        g = groups[key]
        if len(g) == 1:
            out.append(g[0])
            continue
        dose = math.fsum(float(t.dose) for t in g)
        poles = {t.pole for t in g}
        pole = poles.pop() if len(poles) == 1 else None
        if pole is None and dose == 0.0:
            pole = "+"
        out.append(RecipeTerm(layer=g[0].layer, neuron=g[0].neuron, dose=dose, explicit_pole=pole))
    return out


def parse_recipe(text: str, *, default_units: str = "resid", merge_duplicates: bool = True) -> RecipeSpec:
    """Parse a recipe string; every character must belong to a term (malformed input raises ``ValueError``).

    Accepts ``"L10 N7757 +1.3"``, ``"L10/N7757-2"``, ``"L13N7956-1.0 L14N8949+1.0"`` and ``"L0N3-1.5e-2"``,
    separated by spaces, commas or semicolons, optionally after a model id (``"Qwen/Qwen3-0.6B L10 N7757 -"``). No
    pole means ``+1``; a pole without a number means ``+1`` / ``-1``. Duplicate neurons are summed
    (``merge_duplicates``) and terms sorted by (layer, neuron). Routed-expert terms (``"L12E12N1234"``) are refused.
    """
    if not isinstance(text, str):
        raise TypeError(f"recipe must be a string, got {type(text).__name__}")
    if len(text) > MAX_RECIPE_CHARS:
        raise ValueError(f"recipe is longer than {MAX_RECIPE_CHARS} characters")
    if default_units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, got {default_units!r}")
    if not text.strip():
        raise ValueError("empty recipe")
    model = None
    parts = text.strip().split(None, 1)
    if len(parts) == 2 and _MODEL_RE.match(parts[0]) and not re.match(r"^L\d", parts[0]) and parts[1].strip():
        model, text = parts[0], parts[1]
    rem = text.replace(",", " ").replace(";", " ")
    pos, terms = 0, []
    while pos < len(rem):
        m = TERM_RE.match(rem, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"cannot parse recipe near {rem[pos:pos + 32]!r}")
        pos = m.end()
        pole, mag = m.group("pole"), m.group("mag")
        if pole is None:
            dose, explicit = 1.0, None
        elif mag is None:
            dose, explicit = (1.0 if pole == "+" else -1.0), pole
        else:
            val = _finite(float(mag), "dose")
            dose, explicit = (val if pole == "+" else -val), pole
        if m.group("expert") is not None:
            raise ValueError(_MOE_ERROR)
        terms.append(RecipeTerm(layer=int(m.group("layer")), neuron=int(m.group("neuron")), dose=dose,
                                explicit_pole=explicit))
        if len(terms) > MAX_TERMS:
            raise ValueError(f"recipe has more than {MAX_TERMS} terms")
    if not terms:
        raise ValueError("empty recipe")
    if merge_duplicates:
        terms = _merge(terms)
    return RecipeSpec(terms=tuple(terms), units=default_units, model=model)


# ------------------------------------------------------------------ Neuronary JSON (offline)
def _clean_str(v: Any, what: str, limit: int) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str):
        raise ValueError(f"{what} must be a string")
    v = "".join(c for c in v if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return v[:limit]


def _int_field(item: dict, key: str, required: bool = True) -> int | None:
    v = item.get(key)
    if v is None:
        if required:
            raise ValueError(f"neuron item needs an integer {key!r}")
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{key!r} must be an integer, got {v!r}")
    if v < 0:
        raise ValueError(f"{key!r} must be >= 0, got {v}")
    return int(v)


def _item_term(item: Any) -> RecipeTerm:
    if not isinstance(item, dict):
        raise ValueError(f"neuron item must be an object, got {type(item).__name__}")
    layer, neuron = _int_field(item, "layer"), _int_field(item, "neuron")
    if item.get("expert") is not None:
        raise ValueError(_MOE_ERROR)
    pole = item.get("pole")
    if pole is not None and pole not in ("+", "-"):
        raise ValueError(f"pole must be '+' or '-', got {pole!r}")
    raw = 1.0
    for k in DOSE_KEYS:
        if k in item:
            raw = item[k]
            break
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"dose must be a number, got {raw!r}")
    v = _finite(float(raw), "dose")
    if pole == "+" and v < 0:
        raise ValueError("conflicting pole '+' and negative dose")
    if pole == "-":
        dose = -v if v > 0 else v  # never double-negate
    else:
        dose = v
    return RecipeTerm(layer=layer, neuron=neuron, dose=dose, explicit_pole=pole)


_LIST_KEYS = ("neurons", "terms", "edits")


def _is_recipe_obj(o: Any) -> bool:
    return isinstance(o, dict) and (any(k in o for k in _LIST_KEYS) or "recipe" in o)


def _recipe_obj(obj: dict, merge_duplicates: bool) -> RecipeSpec:
    units = obj.get("units", "resid")
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, got {units!r}")
    name = _clean_str(obj.get("name", obj.get("title")), "name", 120)
    model = _clean_str(obj.get("model"), "model", 120)
    prompt = _clean_str(obj.get("prompt"), "prompt", 2000)
    keys = [k for k in _LIST_KEYS if k in obj]
    if len(keys) > 1:
        raise ValueError(f"recipe object has several term lists {keys}; give one")
    list_terms: list[RecipeTerm] | None = None
    if keys:
        items = obj[keys[0]]
        if not isinstance(items, list) or not items:
            raise ValueError(f"{keys[0]!r} must be a non-empty list")
        if len(items) > MAX_TERMS:
            raise ValueError(f"recipe has more than {MAX_TERMS} terms")
        list_terms = [_item_term(it) for it in items]
    spec = None
    if "recipe" in obj:
        text = obj["recipe"]
        if not isinstance(text, str):
            raise ValueError("'recipe' must be a string like 'L13N7956-1.0 L14N8949+1.0'")
        spec = parse_recipe(text, default_units=units, merge_duplicates=merge_duplicates)
    if list_terms is not None and spec is not None and not _same_terms(list_terms, list(spec.terms)):
        # neuronary.org records carry both the compact string and the structured list; accept them when they agree.
        raise ValueError(f"conflicting 'recipe' and {keys[0]!r} fields: {spec.canonical_str!r} vs "
                         f"{' '.join(t.to_compact_str() for t in _merge(list_terms))!r}")
    if list_terms is not None:
        terms = _merge(list_terms) if merge_duplicates else list_terms
        return RecipeSpec(terms=tuple(terms), units=units, model=model or (spec.model if spec else None), name=name,
                          prompt=prompt)
    if spec is None:
        raise ValueError("recipe object needs a 'recipe' string or a 'neurons' / 'terms' / 'edits' list")
    return RecipeSpec(terms=spec.terms, units=units, model=model or spec.model, name=name, prompt=prompt)


def _same_terms(a: list[RecipeTerm], b: list[RecipeTerm], tol: float = 1e-9) -> bool:
    """Do two term lists make the same edit once duplicates are summed and terms sorted? (doses within ``tol``)"""
    ma, mb = _merge(a), _merge(b)
    return len(ma) == len(mb) and all(
        (x.layer, x.neuron) == (y.layer, y.neuron) and abs(x.dose - y.dose) <= tol
        for x, y in zip(ma, mb))


def _model_key(name: str) -> str:
    return name.strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()


def model_mismatch_warning(recipe_model: str | None, loaded_name: str | None) -> str | None:
    """A warning when a recipe names a model other than the loaded one (``None`` when they match or one is unset).

    Names are compared by lowercase basename, so ``"Qwen/Qwen3.5-4B"`` matches ``"Qwen3.5-4B"`` but not
    ``"Qwen/Qwen3-0.6B"``.
    """
    if not recipe_model or not recipe_model.strip() or not loaded_name:
        return None
    if _model_key(recipe_model) == _model_key(loaded_name):
        return None
    return (f"Recipe targets model {recipe_model!r}, but loaded model is {loaded_name!r}; neuron indices do not "
            "transfer across models.")


def _reject_constant(c: str) -> Any:
    raise ValueError(f"non-finite number {c} in JSON")


def _json_loads(raw: str) -> Any:
    try:
        return json.loads(raw, parse_constant=_reject_constant)
    except RecursionError as e:
        raise ValueError("JSON nesting is too deep") from e


def _check_json_depth(data: Any, limit: int = MAX_JSON_DEPTH) -> None:
    """Iteratively reject dict / list trees nested deeper than ``limit`` (also stops on self-referencing objects)."""
    stack = [(data, 1)]
    while stack:
        o, depth = stack.pop()
        if isinstance(o, (dict, list)):
            if depth > limit:
                raise ValueError("JSON nesting is too deep")
            stack.extend((v, depth + 1) for v in (o.values() if isinstance(o, dict) else o))


def _load_json_source(source: Any) -> Any:
    if isinstance(source, (dict, list)):
        return source
    if isinstance(source, bytes):
        if len(source) > MAX_JSON_BYTES:
            raise ValueError(f"JSON is larger than {MAX_JSON_BYTES} bytes")
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError("JSON bytes are not UTF-8") from e
        if not source.lstrip().startswith(("{", "[")):
            raise ValueError("bytes must be JSON text starting with '{' or '['")
    if isinstance(source, str):
        s = source.strip()
        if re.match(r"^https?://", s, re.IGNORECASE):
            raise ValueError("URLs are not fetched; pass a local file path or JSON text")
        if s.startswith(("{", "[")):
            if len(s.encode("utf-8")) > MAX_JSON_BYTES:
                raise ValueError(f"JSON is larger than {MAX_JSON_BYTES} bytes")
            return _json_loads(s)
        if len(s) > 4096:
            raise ValueError("not JSON text and too long to be a file path")
        try:
            is_file = bool(s) and Path(s).is_file()
        except (OSError, ValueError):
            is_file = False
        if not is_file:
            raise ValueError("expected JSON text or the path of a local .json file")
        source = Path(s)
    if isinstance(source, Path):
        if re.match(r"^https?:", str(source), re.IGNORECASE):
            raise ValueError("URLs are not fetched; pass a local file path or JSON text")
        if not source.is_file():
            raise ValueError(f"no such local file: {source}")
        if source.stat().st_size > MAX_JSON_BYTES:
            raise ValueError(f"JSON file is larger than {MAX_JSON_BYTES} bytes")
        try:
            text = source.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ValueError("JSON file is not UTF-8") from e
        return _json_loads(text)
    raise TypeError(f"expected a path, JSON text, bytes, dict or list, got {type(source).__name__}")


def parse_neuronary_json_many(source: str | bytes | Path | dict | list, *,
                              merge_duplicates: bool = True) -> list[RecipeSpec]:
    """All recipes in a local Neuronary-style JSON document (never fetches URLs).

    Schemas: ``{"neurons"|"terms"|"edits": [{"layer", "neuron", "pole"?, "dose"?}, ...], "name"?,
    "model"?, "prompt"?, "units"?}``, ``{"recipe": "L13N7956-1.0 ...", ...}``, ``{"recipes": [obj, ...]}``, a list
    of recipe objects, or a bare list of neuron items (one recipe). An object may carry both a ``"recipe"`` string
    and a term list (as neuronary.org records do) when both describe the same edit (doses within ``1e-9``);
    otherwise ``ValueError``. Other keys (``"method"``, ``"sampling"``, ...) are ignored.
    """
    data = _load_json_source(source)
    _check_json_depth(data)
    if isinstance(data, dict):
        if "recipes" in data:
            objs = data["recipes"]
            if not isinstance(objs, list) or not objs:
                raise ValueError("'recipes' must be a non-empty list")
        elif _is_recipe_obj(data):
            objs = [data]
        else:
            raise ValueError("JSON object has no 'neurons', 'terms', 'edits', 'recipe' or 'recipes' key")
    elif isinstance(data, list):
        if not data:
            raise ValueError("empty JSON list")
        if all(_is_recipe_obj(o) for o in data):
            objs = data
        elif any(_is_recipe_obj(o) for o in data):
            raise ValueError("JSON list mixes recipe objects and neuron items")
        else:
            objs = [{"neurons": data}]
    else:
        raise ValueError("JSON must be an object or a list")
    if len(objs) > MAX_RECIPES:
        raise ValueError(f"more than {MAX_RECIPES} recipes")
    out = []
    for o in objs:
        if not _is_recipe_obj(o):
            raise ValueError("each entry of 'recipes' must be a recipe object")
        out.append(_recipe_obj(o, merge_duplicates))
    return out


def parse_neuronary_json(source: str | bytes | Path | dict | list, *, merge_duplicates: bool = True) -> RecipeSpec:
    """The single recipe in a local Neuronary-style JSON document (see :func:`parse_neuronary_json_many`)."""
    many = parse_neuronary_json_many(source, merge_duplicates=merge_duplicates)
    if len(many) != 1:
        raise ValueError(f"JSON holds {len(many)} recipes; use parse_neuronary_json_many")
    return many[0]


# ============================================================================ results
@dataclass(frozen=True)
class DoseAuditTerm:
    term: str  # canonical term string
    layer: int
    neuron: int
    pole: str
    dose_resid: float  # signed dose in median-residual-norm units
    delta_act_raw: float  # signed shift in down_proj input units
    down_col_norm: float  # ||W_down[:, n]||_2
    natural_abs_peak: float  # max |a| on non-BOS calibration tokens
    natural_pole_peak: float  # max(0, max(sign * a)) on non-BOS calibration tokens
    natural_q999_abs: float  # 0.999 quantile of |a| on non-BOS calibration tokens
    steered_prompt_abs_peak: float  # max |a_clean + delta_act_raw| on non-BOS prompt tokens
    abs_dose_to_abs_peak_ratio: float
    pole_dose_to_pole_peak_ratio: float
    steered_peak_to_abs_peak_ratio: float
    dead_on_calib: bool
    in_natural_range: bool  # abs_ratio <= ood_warn_ratio and pole_ratio <= ood_warn_ratio
    ood_regime: str  # "in_range" | "moderate_ood" | "severe_ood"


@dataclass(frozen=True)
class DoseAuditSummary:
    terms: list[DoseAuditTerm]
    calib_source: str  # "store" | "builtin_calib" | "custom_texts"
    n_calib_tokens: int
    max_abs_ratio: float
    median_abs_ratio: float
    all_in_natural_range: bool
    overall_ood_regime: str  # worst regime across terms
    caveat: str


@dataclass(frozen=True)
class RandomNeuronControlSummary:
    n_controls: int
    seed: int
    eval_n_passages: int
    eval_n_pred_tokens: int
    loss_clean: float
    loss_recipe: float
    delta_loss_recipe: float
    kl_recipe: float  # mean KL(P_clean || P_recipe) on eval_texts
    prompt_kl_recipe: float  # mean KL(P_clean || P_recipe) at last prompt token
    selectivity_ratio: float  # prompt_kl_recipe / max(kl_recipe, 1e-8)
    control_neurons: list[dict[int, list[int]]]
    control_delta_losses: list[float]
    control_kls: list[float]
    control_prompt_kls: list[float]
    rank_eval_kl: int
    p_eval_kl: float
    rank_prompt_kl: int
    p_prompt_kl: float
    rank_abs_delta_loss: int
    p_abs_delta_loss: float
    prompt_kl_rows: list[float] = field(default_factory=list)
    prompt_kl_ci_95: tuple[float, float] = (0.0, 0.0)
    p_eval_kl_holm: float = 1.0
    p_prompt_kl_holm: float = 1.0
    p_abs_delta_loss_holm: float = 1.0


@dataclass(frozen=True)
class RotatedMixtureControlSummary:
    n_mixtures: int
    seed: int
    layer_target_write_norms: dict[int, float]  # L -> ||sum_{i in L} delta_a_i W_down[:, n_i]||_2
    has_post_mlp_norm: bool
    empirical_resid_shift_norm_recipe: dict[int, float] | None  # populated when has_post_mlp_norm=True
    empirical_resid_shift_norm_mix_mean: dict[int, float] | None
    kl_recipe: float
    prompt_kl_recipe: float
    mixture_kls: list[float]
    mixture_prompt_kls: list[float]
    mixture_delta_losses: list[float]
    rank_eval_kl: int
    p_eval_kl: float
    rank_prompt_kl: int
    p_prompt_kl: float
    p_eval_kl_holm: float = 1.0
    p_prompt_kl_holm: float = 1.0


@dataclass(frozen=True)
class PositionSplitAudit:
    prompts: list[str]
    gen_tokens: int
    clean_generations: list[str]
    all_tokens_generations: list[str]
    prefix_only_generations: list[str]
    generation_only_generations: list[str]
    boundary_parity_max_diff: float
    kl_all_from_clean: float  # over post-prefix continuation logits r in [P_b, P_b + M - 1)
    kl_prefix_from_clean: float
    kl_gen_from_clean: float
    kl_prefix_to_all: float  # KL(P_all || P_prefix)
    kl_gen_to_all: float  # KL(P_all || P_gen)
    prefix_persistence_share: float  # kl_prefix_from_clean / (kl_prefix_from_clean + kl_gen_from_clean + 1e-12)
    exact_token_match_prefix_vs_all: float


@dataclass(frozen=True)
class RecipeAuditResult:
    model: str
    recipe: RecipeSpec
    dose_audit: DoseAuditSummary
    random_neuron_controls: RandomNeuronControlSummary
    rotated_mixture_controls: RotatedMixtureControlSummary
    position_split: PositionSplitAudit | None
    warnings: list[str]
    verdict_flags: dict[str, Any]
    caveat: str
    settings: dict[str, Any] = field(default_factory=dict)
    prompt_kl_ci_95: tuple[float, float] = (0.0, 0.0)
    holm_p_values: dict[str, float] = field(default_factory=dict)
    min_attainable_p_holm: float = 1.0
    power_sufficient: bool = False
    exploratory: bool = True

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (non-finite floats become the strings "inf", "-inf", "nan")."""
        return {
            "model": self.model,
            "recipe": self.recipe.to_dict(),
            "dose_audit": json_safe(self.dose_audit),
            "random_neuron_controls": json_safe(self.random_neuron_controls),
            "rotated_mixture_controls": json_safe(self.rotated_mixture_controls),
            "position_split": json_safe(self.position_split),
            "warnings": list(self.warnings),
            "verdict_flags": json_safe(self.verdict_flags),
            "prompt_kl_ci_95": json_safe(self.prompt_kl_ci_95),
            "holm_p_values": json_safe(self.holm_p_values),
            "min_attainable_p_holm": json_safe(self.min_attainable_p_holm),
            "power_sufficient": bool(self.power_sufficient),
            "exploratory": bool(self.exploratory),
            "settings": json_safe(self.settings),
            "caveat": self.caveat,
        }


# ============================================================================ helpers
def heldout_passages(seed: int = 0, per_category: int = 1, max_chars: int | None = 120) -> list[str]:
    """Default held-out evaluation text: ``per_category`` passages from each of the 12 built-in categories.

    Drawn (shuffled by ``seed``) only from the evaluation half of the built-in corpus
    (:func:`assay.core._passages.evaluation_passages`), so it never shares a passage with the calibration text behind
    residual-norm dose units and natural activation peaks, whatever the seed. ``max_chars`` truncates each passage.
    """
    return evaluation_passages(seed, per_category=per_category, max_chars=max_chars)


def _hp(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


class _Stop(Exception):
    pass


def _capture(h: ModelHandle, batch: dict, layers: Sequence[int] = (), resid: Sequence[int] = (),
             clean: bool = False, mlp_out: Sequence[int] = ()) -> dict:
    """Neuron activations (down_proj inputs) and residual outputs of ``layers`` / ``resid`` on one batch.

    ``mlp_out`` layers also record the per-token MLP residual write (the ``post_mlp_norm`` output on families
    with a post-MLP norm, else the MLP output) under ``"mlp"``. Keeps float32 / float64 precision (half precision
    is upcast). ``clean=True`` suspends every assay hook, so outer interventions never contaminate the capture.
    Stops after the deepest captured layer.
    """
    layers, resid, mlp_out = [int(l) for l in layers], [int(l) for l in resid], [int(l) for l in mlp_out]
    if h.adapter.loop_steps > 1:
        raise ValueError(f"single-pass capture does not support looped models (loop_steps={h.adapter.loop_steps})")
    acts: dict[int, torch.Tensor] = {}
    res: dict[int, torch.Tensor] = {}
    mlp: dict[int, torch.Tensor] = {}
    every = layers + resid + mlp_out
    deepest = max(every) if every else None
    stop_post = deepest if deepest is not None and deepest in resid else None
    stop_mlp = deepest if deepest is not None and stop_post is None and deepest in mlp_out else None
    stop_pre = deepest if deepest is not None and stop_post is None and stop_mlp is None else None

    def mk_pre(l: int):
        def fn(module, args):
            acts[l] = _hp(args[0].detach()).cpu().clone()
            if l == stop_pre:
                raise _Stop

        return fn

    def mk_post(l: int):
        def fn(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            res[l] = _hp(hs.detach()).cpu().clone()
            if l == stop_post:
                raise _Stop

        return fn

    def mk_mlp(l: int):
        def fn(module, args, output):
            o = output[0] if isinstance(output, tuple) else output
            mlp[l] = _hp(o.detach()).cpu().clone()
            if l == stop_mlp:
                raise _Stop

        return fn

    post = bool(h.adapter.has_post_mlp_norm)
    handles = []
    try:
        for l in layers:
            handles.append(h.adapter.down_proj(l).register_forward_pre_hook(mk_pre(l)))
        for l in mlp_out:
            mod = h.adapter.post_mlp_norm(l) if post else h.adapter.mlp(l)
            handles.append(mod.register_forward_hook(mk_mlp(l)))
        for l in resid:
            handles.append(h.adapter.layer(l).register_forward_hook(mk_post(l)))
        inputs = h.model_inputs(batch)
        ctx = suspended(h) if clean else nullcontext()
        with ctx, torch.no_grad():
            try:
                h.model(**inputs, use_cache=False)
            except _Stop:
                pass
    finally:
        for hd in handles:
            hd.remove()
    return {"acts": acts, "resid": res, "mlp": mlp, "mask": inputs["attention_mask"].bool().cpu(),
            "input_ids": inputs["input_ids"].cpu()}


def _logprobs(h: ModelHandle, batch: dict, clean: bool = False) -> torch.Tensor:
    """log_softmax of the logits in float32 (float64 for float64 models), CPU, ``[B, T, V]``."""
    inputs = h.model_inputs(batch)
    ctx = suspended(h) if clean else nullcontext()
    with ctx, torch.no_grad():
        logits = h.model(**inputs, use_cache=False).logits
    return torch.log_softmax(_hp(logits), dim=-1).cpu()


def _check_finite(*vals: float) -> None:
    if not all(math.isfinite(v) for v in vals):
        raise FloatingPointError(
            "non-finite effect (a NaN or overflow would otherwise rank first; check for huge doses, or on Gemma2 in "
            "float64 on padded batches run in float32 or bfloat16).")


def _format_prompts(h: ModelHandle, prompts: Sequence[str], use_chat_template: bool) -> list[str]:
    tpl = getattr(h.tokenizer, "chat_template", None) if use_chat_template else None
    if tpl:
        from assay.core.model import validate_chat_template

        for t in (tpl.values() if isinstance(tpl, dict) else [tpl]):  # named templates: check every one
            validate_chat_template(t)
        return [h.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                add_generation_prompt=True) for p in prompts]
    return list(prompts)


class _EvalSet:
    """Clean next-token scores on eval texts and at the last token of each prompt, for KL / loss deltas.

    Every edit is a :class:`ConditionRunner` condition (``{layer: raw activation shift}``): the layers below
    ``min_layer`` run once per batch, ``condition_batch_size`` edits share a forward, only the scored positions (next-token
    positions of the eval texts, the last prompt token) leave the last decoder layer, and they are unembedded
    ``chunk_rows`` rows at a time, so no ``[K, N_sel, V]`` logits are ever held.
    """

    def __init__(self, h: ModelHandle, eval_texts: Sequence[str], prompts: Sequence[str], min_layer: int,
                 condition_batch_size: int, chunk_rows: int = UNEMBED_ROW_CHUNK):
        eval_batch = h.model_inputs(list(eval_texts))
        sel = next_token_sel(eval_batch["attention_mask"])
        if not bool(sel.any()):
            raise ValueError("evaluation texts have no next-token predictions (texts too short)")
        self.nxt = next_ids(eval_batch, sel)
        self.n_pred = int(sel.sum())
        prompt_batch = h.model_inputs(list(prompts))
        psel = last_token_sel(prompt_batch["attention_mask"])
        self.eval_runner = ConditionRunner(h, eval_batch, sel, min_layer=min_layer,
                                           condition_batch_size=condition_batch_size, chunk_rows=chunk_rows)
        self.prompt_runner = ConditionRunner(h, prompt_batch, psel, min_layer=min_layer,
                                             condition_batch_size=condition_batch_size, chunk_rows=chunk_rows)
        self.loss0 = self.eval_runner.clean_stats(self.nxt)["loss"]

    @property
    def n_passes(self) -> dict[str, int]:
        return {"eval": self.eval_runner.n_passes, "prompt": self.prompt_runner.n_passes}

    def measure(self, conditions: Sequence[dict[int, torch.Tensor]]) -> list[tuple[float, float, float]]:
        """(eval KL(P_clean || P_c), prompt last-token KL, delta loss) for every condition ``c``, in order."""
        ev = self.eval_runner.score_kl_loss(conditions, self.nxt)
        pr = self.prompt_runner.score_kl_rows(conditions)
        self.last_prompt_kl_rows = [[float(x) for x in rows.tolist()] for _, rows in pr]
        out = []
        for (kl, loss), (pkl, _) in zip(ev, pr):
            dl = loss - self.loss0
            _check_finite(kl, pkl, dl)
            out.append((kl, pkl, dl))
        return out


# ============================================================================ axis (c)
def rotated_mixture_deltas(
    h: ModelHandle, layer_deltas: dict[int, torch.Tensor], n_mixtures: int, rng: np.random.Generator
) -> tuple[dict[int, float], list[dict[int, torch.Tensor]]]:
    """Random neuron-space directions writing exactly as much as the recipe, per layer.

    ``layer_deltas[L]``: the recipe's raw activation shift ``delta_a`` (float64 ``[d_mlp]``, sparse). Returns
    ``tau[L] = ||W_down^L delta_a||`` and ``n_mixtures`` dicts ``{L: delta_a_mix}`` with
    ``delta_a_mix = tau / ||W z|| * z``, ``z ~ N(0, I)`` (so ``z / ||z||`` is Haar-uniform on the sphere, distributed
    like a uniformly rotated copy of the recipe direction) and ``||W delta_a_mix|| == tau`` to float64 precision.
    Draw order: mixture-major, layers ascending.
    """
    W = {L: h.w_out(L).detach().double().cpu() for L in sorted(layer_deltas)}
    tau = {L: float(torch.linalg.vector_norm(W[L] @ layer_deltas[L].double().cpu())) for L in sorted(layer_deltas)}
    mixes = []
    for _ in range(n_mixtures):
        mix = {}
        for L in sorted(layer_deltas):
            if tau[L] == 0.0:
                mix[L] = torch.zeros(h.d_mlp, dtype=torch.float64)
                continue
            for _attempt in range(9):
                z = torch.from_numpy(rng.standard_normal(h.d_mlp))
                wn = float(torch.linalg.vector_norm(W[L] @ z))
                if wn > 1e-12:
                    break
                if float(torch.linalg.matrix_norm(W[L])) <= 1e-12:
                    raise FloatingPointError("zero W_down")
            else:
                raise FloatingPointError(f"could not draw a mixture with a nonzero write in layer {L}")
            mix[L] = (tau[L] / wn) * z
        mixes.append(mix)
    return tau, mixes


def _mix_ivs(mix: dict[int, torch.Tensor], d_mlp: int, positions: Any = None) -> list[Intervention]:
    """A rotated mixture as raw ``add`` Interventions (used for the post-MLP-norm residual-shift report)."""
    return [Intervention(L, list(range(d_mlp)), "add", mix[L], units="raw", positions=positions) for L in sorted(mix)]


# ============================================================================ audit
_REGIME_ORDER = {"in_range": 0, "moderate_ood": 1, "severe_ood": 2}


def _regime(rho: float, warn: float, severe: float) -> str:
    if rho <= warn:
        return "in_range"
    if rho <= severe:
        return "moderate_ood"
    return "severe_ood"


def _calibration_stats(h, recipe, store, calib_texts, warnings) -> tuple[dict, str, int]:
    """{(L, n): (a_max, a_min, q999_abs)}, source, n_tokens. First real token of every sequence excluded."""
    layers = list(recipe.layers)
    by_layer: dict[int, list[int]] = {}
    for t in recipe.terms:
        by_layer.setdefault(t.layer, []).append(t.neuron)
    stats: dict[tuple[int, int], tuple[float, float, float]] = {}
    if store is not None and all(L in store.layers for L in layers):
        if not store.meta.get("skip_bos", True):
            warnings.append("The activation store was built with skip_bos=False: its natural peaks include the first "
                            "(attention-sink) token, which can inflate them.")
        for L, ns in by_layer.items():
            for n in ns:
                q = np.asarray(store.quantiles(L, n), dtype=np.float64)
                stats[(L, n)] = (float(store.max(L, n)), float(store.min(L, n)),
                                 max(abs(float(q[0])), abs(float(q[-1]))))
        return stats, "store", int(store.meta["n_tokens"])
    if calib_texts is not None:
        txts, source = [t for t in calib_texts if t and t.strip()], "custom_texts"
        if not txts:
            raise ValueError("calib_texts holds no text")
    else:
        txts, source = calibration_passages(24), "builtin_calib"
    vals: dict[tuple[int, int], list[torch.Tensor]] = {(L, n): [] for L, ns in by_layer.items() for n in ns}
    n_tok = 0
    for s in range(0, len(txts), 8):
        enc = h.tokenize(txts[s: s + 8], max_length=128)
        cap = _capture(h, enc, layers=layers, clean=True)
        valid = cap["mask"].clone()
        first = valid.long().argmax(1)
        valid[torch.arange(valid.shape[0]), first] = False
        n_tok += int(valid.sum())
        for L, ns in by_layer.items():
            a = cap["acts"][L].double()[valid]  # [N, d_mlp]
            for n in ns:
                vals[(L, n)].append(a[:, n])
    if n_tok < 1:
        raise ValueError("calibration passages have no non-BOS tokens")
    for key, chunks in vals.items():
        a = torch.cat(chunks)
        stats[key] = (float(a.max()), float(a.min()), float(torch.quantile(a.abs(), 0.999)))
    return stats, source, n_tok


def _term_shift(h: ModelHandle, t: RecipeTerm, units: str) -> tuple[float, float, float]:
    """(||W_down[:, n]||, signed resid-unit dose, signed raw activation shift) of one dense term."""
    from assay.core.norms import residual_unit

    nu = max(float(torch.linalg.vector_norm(h.w_out(t.layer)[:, t.neuron].detach().double())), 1e-12)
    r_L = residual_unit(h, t.layer)
    if units == "resid":
        return nu, float(t.dose), float(t.dose) * r_L / nu
    return nu, float(t.dose) * nu / max(r_L, 1e-12), float(t.dose)


def recipe_delta_acts(h: ModelHandle, recipe: RecipeSpec) -> dict[int, torch.Tensor]:
    """Per recipe layer, the raw activation shift ``delta_a`` (float64 ``[d_mlp]``) the recipe adds at down_proj."""
    out = {L: torch.zeros(h.d_mlp, dtype=torch.float64) for L in recipe.layers}
    for t in recipe.terms:
        out[t.layer][t.neuron] += _term_shift(h, t, recipe.units)[2]
    return out


def _dose_axis(h, recipe, stats, prompt_batch, warn, severe) -> tuple[list[DoseAuditTerm], dict[int, torch.Tensor],
                                                                      dict[int, list[float]]]:
    cap = _capture(h, prompt_batch, layers=list(recipe.layers), clean=True)
    pmask = cap["mask"].clone()
    lens = pmask.long().sum(1)
    first = pmask.long().argmax(1)
    for b in range(pmask.shape[0]):
        if int(lens[b]) >= 2:
            pmask[b, first[b]] = False
    rows: list[DoseAuditTerm] = []
    layer_deltas: dict[int, torch.Tensor] = {L: torch.zeros(h.d_mlp, dtype=torch.float64) for L in recipe.layers}
    resid_doses: dict[int, list[float]] = {}
    for t in recipe.terms:
        L, n = t.layer, t.neuron
        nu, d_resid, da = _term_shift(h, t, recipe.units)
        layer_deltas[L][n] += da
        resid_doses.setdefault(L, []).append(d_resid)
        a_max, a_min, q999 = stats[(L, n)]
        peak_abs = max(abs(a_max), abs(a_min))
        peak_pole = max(0.0, a_max) if t.sign > 0 else max(0.0, -a_min)
        dead = bool(peak_abs <= 1e-8)
        abs_ratio = 0.0 if da == 0 else (float("inf") if dead else abs(da) / peak_abs)
        pole_ratio = 0.0 if da == 0 else (float("inf") if peak_pole <= 1e-8 else abs(da) / peak_pole)
        a_clean = cap["acts"][L].double()[..., n][pmask]
        steered = float((a_clean + da).abs().max()) if a_clean.numel() else abs(da)
        rho = max(abs_ratio, pole_ratio)
        rows.append(DoseAuditTerm(
            term=t.to_compact_str(), layer=L, neuron=n, pole=t.pole, dose_resid=d_resid, delta_act_raw=da,
            down_col_norm=nu, natural_abs_peak=peak_abs, natural_pole_peak=peak_pole, natural_q999_abs=q999,
            steered_prompt_abs_peak=steered, abs_dose_to_abs_peak_ratio=abs_ratio,
            pole_dose_to_pole_peak_ratio=pole_ratio, steered_peak_to_abs_peak_ratio=steered / max(peak_abs, 1e-12),
            dead_on_calib=dead, in_natural_range=bool(abs_ratio <= warn and pole_ratio <= warn),
            ood_regime=_regime(rho, warn, severe),
        ))
    return rows, layer_deltas, resid_doses


def _position_split(h, recipe, prompts_fmt, gen_tokens) -> PositionSplitAudit:
    M = int(gen_tokens)

    def gen(mode: str | None) -> list[str]:
        if mode is None:
            return h.generate(prompts_fmt, max_new_tokens=M)
        with intervene(h, recipe.to_interventions(PositionGate(mode))):
            return h.generate(prompts_fmt, max_new_tokens=M)

    free = {m: gen(m) for m in (None, "all_tokens", "prefix_only", "generation_only")}

    tok = h.tokenizer
    old = getattr(tok, "padding_side", "right")
    try:
        tok.padding_side = "left"
        enc = h.tokenize(prompts_fmt)
    finally:
        tok.padding_side = old
    prompt_ids, prompt_mask = enc["input_ids"], enc["attention_mask"]
    P = [int(x) for x in prompt_mask.long().sum(1)]
    if min(P) < 1:
        raise ValueError("every prompt needs at least one token")
    Tp = prompt_ids.shape[1]
    gkw: dict[str, Any] = {"max_new_tokens": M, "min_new_tokens": M, "do_sample": False}
    pad = getattr(tok, "pad_token_id", None)
    if pad is not None:
        gkw["pad_token_id"] = pad
    with suspended(h), torch.no_grad():
        out = h.model.generate(input_ids=prompt_ids, attention_mask=prompt_mask, **gkw)
    ref = out[:, Tp:]
    if ref.shape[1] != M:
        raise RuntimeError(f"reference continuation has {ref.shape[1]} tokens, expected {M}")
    full_ids = torch.cat([prompt_ids, ref], 1)
    full_mask = torch.cat([prompt_mask, torch.ones_like(ref)], 1)
    batch = {"input_ids": full_ids, "attention_mask": full_mask}

    def tf(mode: str | None) -> torch.Tensor:
        if mode is None:
            return _logprobs(h, batch, clean=True)
        with intervene(h, recipe.to_interventions(PositionGate(mode, prompt_lens=tuple(P)))):
            return _logprobs(h, batch)

    lc, la, lp, lg = tf(None), tf("all_tokens"), tf("prefix_only"), tf("generation_only")
    if not bool(prompt_mask[:, -1].bool().all()):
        raise RuntimeError("left padding expected: the last prompt column must be real in every row")
    c = Tp - 1  # rank == P_b - 1 in every row
    boundary = max(float((lp[:, c] - la[:, c]).abs().max()), float((lg[:, c] - lc[:, c]).abs().max()))
    cols = slice(Tp, Tp + M - 1)  # r in [P_b, P_b + M - 1)

    def kl(p, q) -> float:
        return float(kl_rows(p[:, cols], q[:, cols]).mean())

    k_all, k_pre, k_gen = kl(lc, la), kl(lc, lp), kl(lc, lg)
    k_pa, k_ga = kl(la, lp), kl(la, lg)
    _check_finite(boundary, k_all, k_pre, k_gen, k_pa, k_ga)

    def ids(texts: list[str]) -> list[list[int]]:
        out_ids = []
        for t in texts:
            e = tok(t, add_special_tokens=False)["input_ids"]
            out_ids.append(e.tolist() if torch.is_tensor(e) else list(e))
        return out_ids

    ip, ia = ids(free["prefix_only"]), ids(free["all_tokens"])
    fr = [sum(1 for x, y in zip(p_, a_) if x == y) / max(len(p_), len(a_), 1) for p_, a_ in zip(ip, ia)]
    return PositionSplitAudit(
        prompts=list(prompts_fmt), gen_tokens=M, clean_generations=free[None],
        all_tokens_generations=free["all_tokens"], prefix_only_generations=free["prefix_only"],
        generation_only_generations=free["generation_only"], boundary_parity_max_diff=boundary,
        kl_all_from_clean=k_all, kl_prefix_from_clean=k_pre, kl_gen_from_clean=k_gen, kl_prefix_to_all=k_pa,
        kl_gen_to_all=k_ga, prefix_persistence_share=k_pre / (k_pre + k_gen + 1e-12),
        exact_token_match_prefix_vs_all=float(np.mean(fr)) if fr else 0.0,
    )


def _resid_shift(h, batch, layers, ivs, clean_res) -> dict[int, float]:
    with intervene(h, list(ivs)):
        cap = _capture(h, batch, resid=layers)
    m = cap["mask"]
    return {L: float(torch.linalg.vector_norm((cap["resid"][L] - clean_res[L]).double(), dim=-1)[m].mean())
            for L in layers}


def _prefix_flags(split: PositionSplitAudit | None) -> tuple[bool | None, bool | None]:
    """Return ``(prefix_sufficient, prefix_dominant)`` for a position-split audit (spec section 6, N6)."""
    if split is None:
        return None, None
    dominant = bool(split.prefix_persistence_share >= 0.5)
    sufficient = bool(
        split.kl_all_from_clean >= 1e-4
        and dominant
        and split.kl_prefix_to_all <= split.kl_gen_to_all
        and split.kl_prefix_to_all <= 0.5 * split.kl_all_from_clean
    )
    return sufficient, dominant


def audit_recipe(
    h: ModelHandle,
    recipe: RecipeSpec | str,
    *,
    prompts: Sequence[str] | str = ("Who are you?",),
    eval_texts: Sequence[str] | None = None,
    calib_texts: Sequence[str] | None = None,
    store: ActivationStore | None = None,
    n_controls: int = 19,
    n_mixtures: int = 19,
    gen_tokens: int = 24,
    run_position_split: bool = True,
    use_chat_template: bool = False,
    ood_warn_ratio: float = 1.0,
    ood_severe_ratio: float = 3.0,
    seed: int = 0,
    condition_batch_size: int = 8,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> RecipeAuditResult:
    """Audit a dense recipe on the four axes of the module docstring.

    ``condition_batch_size``: edits per batched forward on axes (b) and (c) (activation memory grows linearly with it;
    the results do not depend on it beyond float rounding). ``chunk_rows``: rows unembedded at a time on axes (b) and
    (c), which bounds the transient logits to about ``2 * chunk_rows * V`` floats (results again independent of it
    beyond float rounding). Every p-value is :func:`assay.core.stats.empirical_p_upper`.
    """
    if isinstance(recipe, str):
        recipe = parse_recipe(recipe)
    if not isinstance(recipe, RecipeSpec):
        raise TypeError("recipe must be a RecipeSpec or a recipe string")
    if not recipe.terms:
        raise ValueError("empty recipe")
    if isinstance(condition_batch_size, bool) or not isinstance(condition_batch_size, int) or condition_batch_size < 1:
        raise ValueError("condition_batch_size must be an integer >= 1")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be an integer >= 1")
    entry_notes: list[str] = []
    keys = [(t.layer, t.neuron) for t in recipe.terms]
    if len(set(keys)) < len(keys):  # parsed with merge_duplicates=False: sum doses so every axis sees one term
        recipe = RecipeSpec(terms=tuple(_merge(list(recipe.terms))), units=recipe.units, model=recipe.model,
                            name=recipe.name, prompt=recipe.prompt)
        entry_notes.append(f"The recipe repeats a neuron; duplicate terms were merged by summing their doses "
                           f"({recipe.canonical_str}) so every axis audits the same edit.")
    for t in recipe.terms:
        if not (0 <= t.layer < h.n_layers):
            raise IndexError(f"recipe term {t.to_compact_str()} out of range (n_layers={h.n_layers})")
        if not h.adapter.has_dense_mlp(t.layer):
            raise ValueError(
                f"layer {t.layer} of {h.name!r} is not a dense MLP (e.g. routed MoE block); "
                "dense recipe auditing only supports dense MLPs — use assay.analysis.moe (assay moe)"
            )
        if not (0 <= t.neuron < h.d_mlp):
            raise IndexError(f"recipe term {t.to_compact_str()} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    prompts = [p for p in prompts if isinstance(p, str) and p.strip()]
    if not prompts:
        raise ValueError("give at least one prompt")
    if n_controls < 1 or n_mixtures < 1:
        raise ValueError("n_controls and n_mixtures must be >= 1")
    if run_position_split and gen_tokens < 2:
        raise ValueError("gen_tokens must be >= 2 for position-split audit")
    if not 0 < ood_warn_ratio <= ood_severe_ratio:
        raise ValueError("need 0 < ood_warn_ratio <= ood_severe_ratio")

    ss = np.random.SeedSequence(seed)
    s_neurons, s_mixtures = ss.spawn(2)
    rng_neurons = np.random.default_rng(s_neurons)
    rng_mixtures = np.random.default_rng(s_mixtures)
    warnings: list[str] = list(entry_notes)
    mismatch = model_mismatch_warning(recipe.model, h.name)
    if mismatch:
        warnings.insert(0, mismatch)
    prompts_fmt = _format_prompts(h, prompts, use_chat_template)
    eval_texts = heldout_passages(0) if eval_texts is None else [t for t in eval_texts if t and t.strip()]
    if not eval_texts:
        raise ValueError("eval_texts holds no text")
    if h.truncated:
        warnings.append("Truncated model (max_layer): logits are not the model's predictions, so KL / loss axes "
                        "only describe the partial network.")

    # ---- axis (a)
    stats, calib_source, n_cal = _calibration_stats(h, recipe, store, calib_texts, warnings)
    prompt_batch = h.model_inputs(prompts_fmt)
    rows, layer_deltas, resid_doses = _dose_axis(h, recipe, stats, prompt_batch, ood_warn_ratio, ood_severe_ratio)
    abs_ratios = [r.abs_dose_to_abs_peak_ratio for r in rows]
    worst = max((r.ood_regime for r in rows), key=lambda g: _REGIME_ORDER[g])
    dose = DoseAuditSummary(
        terms=rows, calib_source=calib_source, n_calib_tokens=n_cal, max_abs_ratio=float(max(abs_ratios)),
        median_abs_ratio=float(np.median(abs_ratios)), all_in_natural_range=all(r.in_natural_range for r in rows),
        overall_ood_regime=worst,
        caveat=(f"Natural peaks are the max |activation| over {n_cal} calibration tokens ({calib_source}), first token "
                "excluded. A small calibration set under-estimates the tail: a dose that looks out of range may be "
                "in range on a larger corpus (build an ActivationStore for tighter peaks). " + EXPLORATORY),
    )

    # ---- axes (b) and (c): the recipe, n_controls random-neuron edits and n_mixtures rotated mixtures, all run as
    # ConditionRunner conditions (each the exact activation shift intervene() would add)
    ev = _EvalSet(h, eval_texts, prompts_fmt, min(recipe.layers), condition_batch_size, chunk_rows)
    ivs = recipe.to_interventions()
    recipe_cond = {iv.layer: intervention_delta(h, iv) for iv in ivs}
    by_layer = {L: [t.neuron for t in recipe.terms if t.layer == L] for L in recipe.layers}
    control_neurons: list[dict[int, list[int]]] = []
    control_conds: list[dict[int, torch.Tensor]] = []
    for _c in range(n_controls):
        chosen: dict[int, list[int]] = {}
        cond: dict[int, torch.Tensor] = {}
        for L in sorted(by_layer):
            k_L = len(by_layer[L])
            pool = np.setdiff1d(np.arange(h.d_mlp), by_layer[L])
            if len(pool) >= k_L:
                pick = rng_neurons.choice(pool, size=k_L, replace=False).tolist()
            else:
                msg = (f"layer {L}: the recipe uses {k_L} of {h.d_mlp} neurons, so random controls may overlap it")
                if msg not in warnings:
                    warnings.append(msg)
                pick = rng_neurons.choice(np.arange(h.d_mlp), size=k_L, replace=False).tolist()
            chosen[L] = [int(x) for x in pick]
            cond[L] = intervention_delta(h, Intervention(L, chosen[L], "add", resid_doses[L], units="resid"))
        control_neurons.append(chosen)
        control_conds.append(cond)
    tau, mixes = rotated_mixture_deltas(h, layer_deltas, n_mixtures, rng_mixtures)
    measured = ev.measure([recipe_cond, *control_conds, *mixes])
    kl_r, pkl_r, dl_r = measured[0]
    c_kl, c_pkl, c_dl = ([m[i] for m in measured[1: 1 + n_controls]] for i in range(3))
    m_kl, m_pkl, m_dl = ([m[i] for m in measured[1 + n_controls:]] for i in range(3))
    r_e, p_e = empirical_p_upper(kl_r, c_kl)
    r_p, p_p = empirical_p_upper(pkl_r, c_pkl)
    r_l, p_l = empirical_p_upper(abs(dl_r), [abs(x) for x in c_dl])
    recipe_prompt_rows = ev.last_prompt_kl_rows[0] if getattr(ev, "last_prompt_kl_rows", None) else [pkl_r]
    prompt_ci = bootstrap_ci(recipe_prompt_rows, stat="mean", n_resamples=1000, alpha=0.05, seed=seed)
    p_e_h, p_p_h, p_l_h = holm_bonferroni([p_e, p_p, p_l])
    rand = RandomNeuronControlSummary(
        n_controls=n_controls, seed=seed, eval_n_passages=len(eval_texts), eval_n_pred_tokens=ev.n_pred,
        loss_clean=ev.loss0, loss_recipe=ev.loss0 + dl_r, delta_loss_recipe=dl_r, kl_recipe=kl_r,
        prompt_kl_recipe=pkl_r, selectivity_ratio=pkl_r / max(kl_r, 1e-8), control_neurons=control_neurons,
        control_delta_losses=c_dl, control_kls=c_kl, control_prompt_kls=c_pkl, rank_eval_kl=r_e, p_eval_kl=p_e,
        rank_prompt_kl=r_p, p_prompt_kl=p_p, rank_abs_delta_loss=r_l, p_abs_delta_loss=p_l,
        prompt_kl_rows=recipe_prompt_rows, prompt_kl_ci_95=prompt_ci, p_eval_kl_holm=p_e_h, p_prompt_kl_holm=p_p_h,
        p_abs_delta_loss_holm=p_l_h,
    )

    # ---- axis (c), continued
    post = bool(h.adapter.has_post_mlp_norm)
    emp_r = emp_m = None
    if post:
        layers = list(recipe.layers)
        clean_res = _capture(h, prompt_batch, resid=layers, clean=True)["resid"]
        emp_r = _resid_shift(h, prompt_batch, layers, ivs, clean_res)
        per_mix = [_resid_shift(h, prompt_batch, layers, _mix_ivs(mix, h.d_mlp), clean_res) for mix in mixes]
        emp_m = {L: float(np.mean([pm[L] for pm in per_mix])) for L in layers}
        warnings.append(f"{h.family} normalises the MLP output (post_feedforward_layernorm): recipe and mixtures write "
                        "exactly the same pre-norm norm ||W_down @ delta_a|| per layer, but the norm rescales each "
                        "write dynamically; compare the empirical residual shifts reported alongside.")
    r_me, p_me = empirical_p_upper(kl_r, m_kl)
    r_mp, p_mp = empirical_p_upper(pkl_r, m_pkl)
    p_me_h, p_mp_h = holm_bonferroni([p_me, p_mp])
    rot = RotatedMixtureControlSummary(
        n_mixtures=n_mixtures, seed=seed, layer_target_write_norms=tau, has_post_mlp_norm=post,
        empirical_resid_shift_norm_recipe=emp_r, empirical_resid_shift_norm_mix_mean=emp_m, kl_recipe=kl_r,
        prompt_kl_recipe=pkl_r, mixture_kls=m_kl, mixture_prompt_kls=m_pkl, mixture_delta_losses=m_dl,
        rank_eval_kl=r_me, p_eval_kl=p_me, rank_prompt_kl=r_mp, p_prompt_kl=p_mp,
        p_eval_kl_holm=p_me_h, p_prompt_kl_holm=p_mp_h,
    )
    joint_h = holm_bonferroni([p_e, p_p, p_l, p_me, p_mp])
    holm_joint = {
        "random_eval_kl": joint_h[0],
        "random_prompt_kl": joint_h[1],
        "random_abs_delta_loss": joint_h[2],
        "mixture_eval_kl": joint_h[3],
        "mixture_prompt_kl": joint_h[4],
    }
    holm_power = assess_holm_power(
        len(holm_joint),
        min(n_controls, n_mixtures),
        alpha=ALPHA,
        per_test_n_null=(n_controls, n_controls, n_controls, n_mixtures, n_mixtures),
    )
    if holm_power["warning"] is not None:
        warnings.append(holm_power["warning"])

    # ---- axis (d)
    split = _position_split(h, recipe, prompts_fmt, gen_tokens) if run_position_split else None

    if len(prompts) < 5:
        warnings.append(f"Only {len(prompts)} steering prompt(s): the prompt-KL axis rests on {len(prompts)} "
                        "next-token distribution(s).")
    prefix_sufficient, prefix_dominant = _prefix_flags(split)
    flags = {
        "ood_free": bool(dose.all_in_natural_range),
        "beats_random_neurons_prompt": bool(p_p <= ALPHA),
        "beats_rotated_mixtures_prompt": bool(p_mp <= ALPHA),
        "prefix_sufficient": prefix_sufficient,
        "prefix_dominant": prefix_dominant,
        "alpha": ALPHA,
        "min_attainable_p_random_neurons": 1.0 / (1 + n_controls),
        "min_attainable_p_rotated_mixtures": 1.0 / (1 + n_mixtures),
        "min_attainable_p_holm": holm_power["min_attainable_p_holm"],
        "power_sufficient": holm_power["power_sufficient"],
    }
    caveat = (
        f"Sample sizes: {len(prompts)} prompt(s), {len(eval_texts)} evaluation passages ({ev.n_pred} predicted "
        f"tokens), {n_controls} random-neuron controls and {n_mixtures} rotated mixtures (smallest possible p "
        f"{1 / (1 + n_controls):.3g} / {1 / (1 + n_mixtures):.3g}), {n_cal} calibration tokens for natural peaks "
        "(corpus tail under-sampled). One recipe, one seed, no correction for testing several recipes. "
        + EXPLORATORY
    )
    settings = {"prompts": prompts, "use_chat_template": bool(use_chat_template), "n_controls": n_controls,
                "n_mixtures": n_mixtures, "gen_tokens": gen_tokens, "run_position_split": run_position_split,
                "ood_warn_ratio": ood_warn_ratio, "ood_severe_ratio": ood_severe_ratio, "seed": seed,
                "dtype": str(h.dtype), "n_eval_texts": len(eval_texts), "condition_batch_size": condition_batch_size,
                "chunk_rows": chunk_rows, "forward_passes": ev.n_passes, "prefix_cached_below_layer": min(recipe.layers)}
    return RecipeAuditResult(model=h.name, recipe=recipe, dose_audit=dose, random_neuron_controls=rand,
                             rotated_mixture_controls=rot, position_split=split, warnings=warnings,
                             verdict_flags=flags, caveat=caveat, settings=settings,
                             prompt_kl_ci_95=prompt_ci, holm_p_values=holm_joint,
                             min_attainable_p_holm=holm_power["min_attainable_p_holm"],
                             power_sufficient=holm_power["power_sufficient"],
                             exploratory=not holm_power["power_sufficient"])


# Clean public aliases for cross-module helpers
capture_activations = _capture
check_finite = _check_finite
format_prompts = _format_prompts
