"""The workbench's jobs: request validation, one worker thread, a one-model cache.

Every job runs the very ``assay.cli`` command function the command line runs, on a namespace built from the CLI's own
parser, so types, ranges, defaults, numbers and JSON are those of ``assay <verb> --json``. No argument string is ever
assembled from request data: each value is converted by the matching parser action and set on the namespace.

Security: request data can never set ``--trust-remote-code``, ``--allow-pickle``, ``--device``, ``--out`` or any file
path argument. Model, target and adapter sources pass ``normalize_model_source`` and the local-folder preflight before
a job is accepted. Recipes are parsed from the request text and never read from disk.

Rule: one model job at a time, at most ``MAX_PENDING`` waiting, and at most one model (or one Base + Target pair) in
memory. Cancellation is cooperative: a forward pre-hook raises in the worker at the next layer, and every instrument
restores hooks and weights in ``finally``.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from assay import cli
from assay.core.stats import json_safe

__all__ = ["VERBS", "JobRunner", "QueueFull", "JobFinished", "sanitize_message"]

MAX_LIST_ITEMS = 256
MAX_TEXT_CHARS = 20_000
MAX_SOURCE_CHARS = 4_096
MAX_LOG_LINES = 200
MAX_ERROR_CHARS = 800

# verb -> (CLI path, dummy argv that satisfies the parser, {request field: parser dest; "!dest" negates a switch},
#          required request fields)
_COMMON = {"model": "model", "tiny": "tiny", "dtype": "dtype"}
_SEED = {"seed": "seed"}
VERBS: dict[str, tuple[tuple[str, ...], tuple[str, ...], dict[str, str], tuple[str, ...]]] = {
    "transplant": (("transplant",), (), {
        "base_model": "model", "target_model": "target", "adapter": "adapter", "tiny": "tiny", "dtype": "dtype",
        "chat_template": "chat_template", "prompts": "prompt", "base_texts": "base_text", "k_fracs": "k_fracs",
        "n_controls": "n_controls", "ut_step": "ut_step", "run_necessity": "!no_necessity",
        "run_neurons": "!no_neurons", "run_quartiles": "!no_quartiles", "run_recruitment": "!no_recruitment",
        "layer_profile": "layer_profile", "procrustes": "procrustes", "synergy": "synergy",
        **_SEED}, ()),
    "audit": (("audit",), ("_",), {
        **_COMMON, **_SEED, "recipe": "recipe", "prompts": "prompt", "chat_template": "chat_template",
        "n_controls": "n_controls", "n_mixtures": "n_mixtures", "gen_tokens": "gen_tokens",
        "run_position_split": "!no_position_split"}, ("recipe",)),
    "ablate": (("ablate",), ("_",), {
        **_COMMON, **_SEED, "ref": "ref", "texts": "text", "metric": "metric", "focus": "focus", "mode": "mode",
        "n_controls": "n_controls"}, ("ref",)),
    "steer": (("steer",), ("_",), {
        **_COMMON, "ref": "ref", "prompt": "prompt", "dose": "dose", "chat_template": "chat_template",
        "max_new_tokens": "max_new_tokens", "top_k": "top_k"}, ("ref",)),
    "phase_curve": (("phase", "curve"), ("_",), {
        **_COMMON, **_SEED, "recipe": "recipe", "scales": "scales", "prompts": "prompt",
        "chat_template": "chat_template", "n_mixtures": "n_mixtures", "fluency_wall": "fluency_wall"}, ("recipe",)),
    "phase_landscape": (("phase", "landscape"), ("_", "_"), {
        **_COMMON, **_SEED, "neuron_a": "neuron_a", "neuron_b": "neuron_b", "doses_a": "doses_a",
        "doses_b": "doses_b", "focus": "focus", "n_controls": "n_controls", "fluency_wall": "fluency_wall"},
        ("neuron_a", "neuron_b")),
    "interactions_coupled": (("interactions", "coupled"), ("--src-layer", "0"), {
        **_COMMON, "src_layer": "src_layer", "dst_layer": "dst_layer", "src_neurons": "src_neurons", "pole": "pole",
        "metric": "metric", "k": "k"}, ("src_layer",)),
    "interactions_synergy": (("interactions", "synergy"), ("_", "_"), {
        **_COMMON, **_SEED, "neuron_a": "neuron_a", "neuron_b": "neuron_b", "focus": "focus",
        "n_controls": "n_controls"}, ("neuron_a", "neuron_b")),
    "decompose": (("decompose",), ("--layer", "0"), {
        **_COMMON, **_SEED, "layer": "layer", "preset": "preset", "k": "k", "scale": "scale", "scope": "scope",
        "position": "position", "n_rotations": "n_rotations", "n_random": "n_random", "gen_tokens": "gen_tokens"},
        ("layer",)),
    "oscilloscope": (("oscilloscope",), ("_",), {
        **_COMMON, "ref": "ref", "text": "text", "span": "span", "k": "k", "max_tokens": "max_tokens"}, ("ref",)),
    "verify": (("verify",), ("_",), {
        **_COMMON, **_SEED, "ref": "ref", "mode": "mode", "value": "value", "texts": "text",
        "n_controls": "n_controls"}, ("ref",)),
    "scan": (("scan",), (), {
        **_COMMON, **_SEED, "mode": "mode", "layers": "layer", "preset": "preset", "texts": "text", "k": "k",
        "n_perm": "n_perm", "train_frac": "train_frac", "position": "position", "emit_recipe": "emit_recipe",
        "recipe_k": "recipe_k", "recipe_dose": "recipe_dose"}, ()),
    "erase": (("erase",), ("--layer", "0"), {
        **_COMMON, **_SEED, "layer": "layer", "preset": "preset", "position": "position", "train_frac": "train_frac",
        "strength": "strength", "n_controls": "n_controls", "compile_check": "compile_check"}, ("layer",)),
    "trajectory": (("trajectory",), (), {
        **_COMMON, **_SEED, "recipe": "recipe", "texts": "text", "token_grid": "token_grid",
        "tuned_lens": "tuned_lens", "ridge_alpha": "ridge_alpha", "n_perm": "n_perm", "max_tokens": "max_tokens"}, ()),
    "patch": (("patch",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "preset": "preset", "direction": "direction",
        "heads": "heads", "granularity": "granularity", "layers": "layer", "positions": "positions",
        "discovery": "discovery", "k_heads": "k_heads", "verify_top_k": "verify_top_k",
        "n_controls": "n_controls", "train_frac": "train_frac", "compile_check": "compile_check"}, ()),
    "features": (("features",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "layer": "layer", "preset": "preset",
        "feature_idx": "feature_idx", "position": "position", "dose": "dose", "n_controls": "n_controls",
        "n_mixtures": "n_mixtures", "n_perm": "n_perm", "n_ica": "n_ica", "train_frac": "train_frac",
        "texts": "text"}, ()),
    "geometry": (("geometry",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "target_model": "target",
        "ridge_alpha": "ridge_alpha", "n_perm": "n_perm", "texts": "text",
        "include_bos": "include_bos", "run_procrustes": "!no_procrustes"}, ()),
    "hybrid": (("hybrid",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "layers": "layer",
        "placebo_scales": "placebo_scales", "lanes": "lanes", "texts": "text", "n_controls": "n_controls"}, ()),
    "loop": (("loop",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "pass_idx": "pass_idx",
        "layer": "layer", "neuron": "neuron", "dose": "dose", "doses": "doses",
        "loop_steps": "loop_steps", "texts": "text", "n_controls": "n_controls"}, ()),
    "moe": (("moe",), (), {
        **_COMMON, **_SEED, "family": "family", "mode": "mode", "layers": "layer",
        "experts": "experts", "compile_check": "compile_check", "texts": "text", "n_controls": "n_controls"}, ()),
    "info": (("info",), (), {**_COMMON, "family": "family", "list_families": "list_families"}, ()),
}
_DECOMPOSE_TEXT_FIELDS = ("pos_texts", "neg_texts", "roles")  # inline replacements for --pos-file / --roles-json
_CONTRAST_TEXT_FIELDS = ("pos_texts", "neg_texts")  # inline replacements for --pos-file / --neg-file
_FEATURES_INLINE_FIELDS = ("pos_texts", "neg_texts", "use_tiny_sae")  # never expose --pos-file / --neg-file / --sae path
_CONTRAST_VERBS = frozenset({"scan", "erase"})
_NUMBER_LIST_FIELDS = ("k_fracs", "scales", "doses_a", "doses_b", "placebo_scales", "doses")


class QueueFull(Exception):
    """``MAX_PENDING`` jobs are already waiting (HTTP 409)."""


class JobFinished(Exception):
    """Cancel requested for a job that already ended (HTTP 409)."""


class _Cancelled(BaseException):
    """Raised inside a forward hook; a BaseException so no ``except Exception`` on the way swallows it."""


_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def sanitize_message(message: Any) -> str:
    """One bounded line without control characters or Hugging Face tokens, safe to send to the browser."""
    text = _CONTROL_RE.sub(" ", str(message))
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        secret = os.environ.get(var)
        if secret and len(secret) >= 8:
            text = text.replace(secret, "***")
    text = " ".join(_TOKEN_RE.sub("hf_***", text).split())
    return text[:MAX_ERROR_CHARS] + ("..." if len(text) > MAX_ERROR_CHARS else "")


# ============================================================================ request -> namespace
def _leaf_parser(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> argparse.ArgumentParser:
    for name in path:
        sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = sub.choices[name]
    return parser


def _text(value: Any, name: str, limit: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(value, str):
        raise cli.CLIError(f"{name} must be a string")
    if len(value) > limit:
        raise cli.CLIError(f"{name} is longer than {limit} characters")
    if "\x00" in value:
        raise cli.CLIError(f"{name} holds a null character")
    return value


def _text_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list):
        raise cli.CLIError(f"{name} must be a list of strings")
    if len(value) > MAX_LIST_ITEMS:
        raise cli.CLIError(f"{name} holds more than {MAX_LIST_ITEMS} entries")
    return [t for t in (_text(v, name) for v in value) if t.strip()]


def _convert(action: argparse.Action, value: Any, name: str) -> Any:
    """``value`` (from JSON) as the parser action would have read it from the command line."""
    if isinstance(action, argparse._StoreTrueAction):
        if not isinstance(value, bool):
            raise cli.CLIError(f"{name} must be true or false")
        return value
    if isinstance(action, argparse._AppendAction):
        if action.type is not None:
            if isinstance(value, str):
                raw_items: list[Any] = [p for p in re.split(r"[,;\s]+", value.strip()) if p]
            elif isinstance(value, list):
                raw_items = value
            else:
                raise cli.CLIError(f"{name} must be a list of numbers or comma-separated string")
            if len(raw_items) > MAX_LIST_ITEMS:
                raise cli.CLIError(f"{name} holds more than {MAX_LIST_ITEMS} entries")
            out_list = []
            for item in raw_items:
                if isinstance(item, bool) or not isinstance(item, (int, float, str)):
                    raise cli.CLIError(f"{name} entries must be numbers")
                if isinstance(item, str) and len(item) > 64:
                    raise cli.CLIError(f"{name}: number is too long")
                try:
                    out_list.append(action.type(str(item)))
                except argparse.ArgumentTypeError as e:
                    raise cli.CLIError(f"{name}: {e}") from None
                except (ValueError, TypeError, OverflowError):
                    raise cli.CLIError(f"{name}: not a valid number: {item!r}") from None
            return out_list or None
        return _text_list(value, name) or None
    if name in _NUMBER_LIST_FIELDS and isinstance(value, list):
        if len(value) > MAX_LIST_ITEMS or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
            raise cli.CLIError(f"{name} must be a short list of numbers")
        value = ",".join(repr(v) for v in value)
    if action.type is None:
        out: Any = _text(value, name, MAX_SOURCE_CHARS if action.dest in ("model", "target", "adapter")
                         else 100_000)
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise cli.CLIError(f"{name} must be a number")
        if isinstance(value, str) and len(value) > 64:
            raise cli.CLIError(f"{name}: number is too long")
        try:
            out = action.type(str(value))
        except argparse.ArgumentTypeError as e:
            raise cli.CLIError(f"{name}: {e}") from None
        except (ValueError, TypeError, OverflowError):
            raise cli.CLIError(f"{name}: not a valid number: {value!r}") from None
    if action.choices is not None and out not in action.choices:
        raise cli.CLIError(f"{name} must be one of {list(action.choices)}")
    return out


def _parse_recipe_text(text: str):
    """The recipe as text or JSON. ``assay``'s CLI also takes the path of a ``.json`` file; this never touches the
    filesystem, so a request cannot read a file or even learn whether one exists."""
    from assay.analysis.audit import parse_neuronary_json, parse_recipe

    s = text.strip()
    is_json = s.startswith(("{", "["))  # parse_neuronary_json reads such a string as JSON text, never as a path
    if not is_json and s.lower().endswith(".json"):
        raise cli.CLIError("recipe: file paths are not read over HTTP; paste the recipe text or its JSON")
    try:
        return parse_neuronary_json(s) if is_json else parse_recipe(s)
    except (ValueError, TypeError) as e:
        raise cli.CLIError(f"recipe: {e}") from None


def _check_sources(ns: argparse.Namespace, verb: str) -> None:
    from assay.core.model import _preflight_local_dir, normalize_model_source

    try:
        if ns.model is not None:
            cli._check_source(ns.model, "model", None, weights=True, allow_pickle=ns.allow_pickle)
        if verb in ("transplant", "geometry") and ns.target is not None:
            cli._check_source(ns.target, "target_model", None, weights=True, allow_pickle=ns.allow_pickle)
        if verb == "transplant" and ns.adapter is not None:
            try:
                src, _, is_local = normalize_model_source(ns.adapter)
                if is_local:
                    _preflight_local_dir(Path(src), require_safetensors=True, kind="adapter")
                    if not (Path(src) / "adapter_model.safetensors").is_file():
                        raise ValueError("no adapter_model.safetensors there (pickled adapters are never loaded)")
            except (ValueError, FileNotFoundError) as e:
                raise cli.CLIError(f"adapter: {e}") from None
    except OSError as e:
        raise cli.CLIError(f"model source: {e.strerror or e}") from None


def _validate(ns: argparse.Namespace, verb: str) -> None:
    """The argument checks the command functions make before loading, made here so a bad request is a 400."""
    _check_sources(ns, verb)
    if verb == "transplant":
        if ns.tiny and (ns.target or ns.adapter):
            raise cli.CLIError("tiny builds its own synthetic target; drop target_model / adapter")
        if not ns.tiny and bool(ns.target) == bool(ns.adapter):
            raise cli.CLIError("give exactly one of target_model or adapter")
        fracs = cli._floats(ns.k_fracs, "k_fracs")
        if len(fracs) > MAX_LIST_ITEMS:
            raise cli.CLIError(f"k_fracs holds more than {MAX_LIST_ITEMS} entries")
        if any(not 0 < f <= 1 for f in fracs):
            raise cli.CLIError("k_fracs: every fraction must lie in (0, 1]")
    elif verb in ("audit", "phase_curve"):
        ns.recipe = _parse_recipe_text(ns.recipe)
    elif verb in ("ablate", "steer", "oscilloscope"):
        cli._neuron_ref(ns.ref)
        if verb == "ablate" and ns.focus == "own_top_k" and ns.metric != "kl":
            raise cli.CLIError("focus own_top_k scores KL: use metric kl (or focus all)")
        if verb == "steer" and not ns.prompt.strip():
            raise cli.CLIError("prompt must be non-empty")
    elif verb == "verify":
        from assay.analysis.verify import parse_neurons

        m = cli._VERIFY_REF_RE.match(ns.ref)
        if m is None:
            raise cli.CLIError(f"cannot parse {ns.ref!r}; expected like 'L10 N5' or 'L10 N5,9,12-15'")
        try:
            parse_neurons(m.group("neurons"))
        except ValueError as e:
            raise cli.CLIError(f"neurons: {e}") from None
        if ns.mode == "mean" and ns.value is not None:
            raise cli.CLIError("mode mean replaces activations with their mean; drop value")
    elif verb in ("phase_landscape", "interactions_synergy"):
        cli._single_term(ns.neuron_a, "neuron_a")
        cli._single_term(ns.neuron_b, "neuron_b")
    elif verb == "interactions_coupled" and ns.src_neurons:
        from assay.analysis.verify import parse_neurons

        try:
            parse_neurons(ns.src_neurons)
        except ValueError as e:
            raise cli.CLIError(f"src_neurons: {e}") from None
    elif verb == "scan" and ns.mode == "contrastive":
        if not (0.0 < ns.train_frac < 1.0):
            raise cli.CLIError(f"train_frac must lie strictly in (0, 1), got {ns.train_frac!r}")
    elif verb == "erase":
        if not (0.0 < ns.train_frac < 1.0):
            raise cli.CLIError(f"train_frac must lie strictly in (0, 1), got {ns.train_frac!r}")
    elif verb == "trajectory":
        if ns.recipe:
            ns.recipe = _parse_recipe_text(ns.recipe)
        if ns.tuned_lens and (ns.recipe or ns.token_grid):
            raise cli.CLIError("tuned_lens cannot be combined with recipe or token_grid")
    elif verb == "patch":
        if ns.mode in ("circuit", "mediators") and not (0.0 < ns.train_frac < 1.0):
            raise cli.CLIError(f"train_frac must lie strictly in (0, 1), got {ns.train_frac!r}")
        if ns.compile_check and ns.mode != "circuit":
            raise cli.CLIError("compile_check is supported with mode circuit")
    elif verb == "features":
        if not (0.0 < ns.train_frac < 1.0):
            raise cli.CLIError(f"train_frac must lie strictly in (0, 1), got {ns.train_frac!r}")
        if ns.mode == "lrh" and ns.preset is not None:
            from assay.analysis.features import LRH_PRESETS

            if ns.preset not in LRH_PRESETS:
                raise cli.CLIError(f"mode lrh supports presets {tuple(LRH_PRESETS)}, got {ns.preset!r}")
    elif verb == "geometry":
        if ns.mode == "align":
            if ns.tiny and ns.target:
                raise cli.CLIError("tiny builds its own synthetic target; drop target_model")
            if not ns.tiny and not ns.target:
                raise cli.CLIError("geometry align requires target_model (or set tiny=true)")
        elif ns.target:
            raise cli.CLIError("target_model is only valid with mode align")
    elif verb == "hybrid":
        hmode = ns.mode.replace("-", "_")
        if hmode == "state_transfer":
            if ns.lanes:
                raise cli.CLIError("lanes is only valid with mode lanes")
            if ns.placebo_scales:
                scales = cli._floats(ns.placebo_scales, "placebo_scales")
                if any(s <= 0.0 for s in scales):
                    raise cli.CLIError("placebo_scales values must be > 0")
        elif ns.placebo_scales:
            raise cli.CLIError("placebo_scales is only valid with mode state-transfer")
    elif verb == "loop":
        if ns.mode == "persistence":
            if ns.doses:
                raise cli.CLIError("doses is only valid with mode geometry")
            if float(ns.dose) == 0.0:
                raise cli.CLIError("dose must be non-zero")
        elif ns.doses:
            vals = cli._floats(ns.doses, "doses")
            if any(v <= 0.0 for v in vals):
                raise cli.CLIError("doses values must be > 0")
    elif verb == "moe":
        if ns.mode == "routing":
            if ns.experts:
                raise cli.CLIError("experts is only valid with mode knockout")
            if ns.compile_check:
                raise cli.CLIError("compile_check is only valid with mode knockout")
        elif ns.layer and len(ns.layer) > 1:
            raise cli.CLIError("mode knockout takes a single layer index")
    elif verb == "info" and ns.family is not None:
        from assay.core.registry import FAMILIES, FAMILY_ALIASES
        from assay.core.testing import TINY_FAMILIES

        fam = FAMILY_ALIASES.get(ns.family.lower(), ns.family.lower())
        if ns.tiny and not ns.list_families:
            if fam not in TINY_FAMILIES:
                raise cli.CLIError(
                    f"unknown tiny family {ns.family!r}; available tiny families: {list(TINY_FAMILIES)}"
                )
        elif fam not in FAMILIES:
            raise cli.CLIError(f"unknown family {ns.family!r}; known: {sorted(FAMILIES)}")
    if verb in ("patch", "features", "geometry", "hybrid", "loop", "moe") and getattr(ns, "family", None) is not None:
        from assay.core.registry import FAMILIES, FAMILY_ALIASES

        fam = FAMILY_ALIASES.get(ns.family.lower(), ns.family.lower())
        if fam not in FAMILIES:
            raise cli.CLIError(f"unknown family {ns.family!r}; known: {sorted(FAMILIES)}")
    if verb.startswith("phase"):
        if ns.fluency_wall <= 1.0:
            raise cli.CLIError("fluency_wall must be > 1")
        for attr in ("scales",) if verb == "phase_curve" else ("doses_a", "doses_b"):
            if getattr(ns, attr):
                vals = cli._floats(getattr(ns, attr), attr)
                if len(vals) > MAX_LIST_ITEMS:
                    raise cli.CLIError(f"{attr} holds more than {MAX_LIST_ITEMS} entries")


def _inline_roles(params: Mapping[str, Any], ns: argparse.Namespace) -> None:
    preset = params.get("preset") is not None
    pair = params.get("pos_texts") is not None or params.get("neg_texts") is not None
    roles = params.get("roles")
    if preset + pair + (roles is not None) != 1:
        raise cli.CLIError("give exactly one of preset, pos_texts + neg_texts, or roles")
    if roles is not None:
        if not isinstance(roles, dict) or len(roles) > MAX_LIST_ITEMS:
            raise cli.CLIError("roles must be an object of at most 256 roles")
        checked = cli._check_roles(roles)
        for pos, neg in checked.values():
            _text_list(pos, "roles prompts")
            _text_list(neg, "roles prompts")
        ns.inline_roles = (checked, True)
    elif pair:
        pos = _text_list(params.get("pos_texts"), "pos_texts")
        neg = _text_list(params.get("neg_texts"), "neg_texts")
        if not pos or not neg:
            raise cli.CLIError("pos_texts and neg_texts both need at least one prompt")
        ns.inline_roles = ({"contrast": (pos, neg)}, False)


def _inline_contrast(params: Mapping[str, Any], ns: argparse.Namespace, *, required: bool) -> None:
    preset = params.get("preset") is not None
    pair = params.get("pos_texts") is not None or params.get("neg_texts") is not None
    if not required:
        if preset or pair:
            raise cli.CLIError("preset, pos_texts and neg_texts are only valid in contrastive mode")
        return
    if preset and pair:
        raise cli.CLIError("give either preset or pos_texts + neg_texts, not both")
    if not preset and not pair:
        raise cli.CLIError("give either preset or pos_texts + neg_texts")
    if pair:
        pos = _text_list(params.get("pos_texts"), "pos_texts")
        neg = _text_list(params.get("neg_texts"), "neg_texts")
        if len(pos) < 2 or len(neg) < 2:
            raise cli.CLIError("pos_texts and neg_texts both need at least 2 non-empty prompts")
        ns.inline_contrast = (pos, neg)


def _inline_features(params: Mapping[str, Any], ns: argparse.Namespace) -> None:
    use_tiny_sae = params.get("use_tiny_sae")
    if use_tiny_sae is not None and not isinstance(use_tiny_sae, bool):
        raise cli.CLIError("use_tiny_sae must be true or false")
    preset = params.get("preset") is not None
    pair = params.get("pos_texts") is not None or params.get("neg_texts") is not None

    if ns.mode == "sae":
        if preset or pair:
            raise cli.CLIError("preset, pos_texts and neg_texts are only valid in lrh or compare mode")
        want_tiny_sae = use_tiny_sae if use_tiny_sae is not None else bool(ns.tiny)
        if not want_tiny_sae:
            raise cli.CLIError(
                "sae mode over HTTP does not accept disk paths; set tiny=true or use_tiny_sae=true for a synthetic SAE"
            )
        ns.sae = "tiny"
        return

    if ns.mode == "lrh" and use_tiny_sae is True:
        raise cli.CLIError("use_tiny_sae is only valid in sae or compare mode")
    if ns.mode == "compare":
        want_tiny_sae = use_tiny_sae if use_tiny_sae is not None else bool(ns.tiny)
        ns.sae = "tiny" if want_tiny_sae else None

    if preset and pair:
        raise cli.CLIError("give either preset or pos_texts + neg_texts, not both")
    if pair:
        pos = _text_list(params.get("pos_texts"), "pos_texts")
        neg = _text_list(params.get("neg_texts"), "neg_texts")
        if len(pos) < 2 or len(neg) < 2:
            raise cli.CLIError("pos_texts and neg_texts both need at least 2 non-empty prompts")
        ns.inline_contrast = (pos, neg)


def build_namespace(verb: str, params: Mapping[str, Any], *, trust_remote_code: bool = False,
                    allow_pickle: bool = False) -> argparse.Namespace:
    """A validated CLI namespace for ``verb``; raises :class:`assay.cli.CLIError` on anything unexpected."""
    if not isinstance(verb, str) or verb not in VERBS:
        raise cli.CLIError(f"unknown verb {verb!r}; known: {sorted(VERBS)}")
    if not isinstance(params, Mapping):
        raise cli.CLIError("params must be an object")
    path, dummy, fields, required = VERBS[verb]
    inline_fields = (
        set(_DECOMPOSE_TEXT_FIELDS) if verb == "decompose"
        else (
            set(_FEATURES_INLINE_FIELDS) if verb == "features"
            else (set(_CONTRAST_TEXT_FIELDS) if verb in _CONTRAST_VERBS else set())
        )
    )
    allowed = set(fields) | inline_fields
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise cli.CLIError(f"unknown parameter(s) for {verb}: {', '.join(map(repr, unknown[:5]))}")
    missing = [k for k in required if params.get(k) is None]
    if missing:
        raise cli.CLIError(f"{verb} needs {', '.join(missing)}")
    parser = cli.build_parser()
    ns = parser.parse_args([*path, *dummy])
    actions = {a.dest: a for a in _leaf_parser(parser, path)._actions}
    for name, value in params.items():
        if value is None or name in inline_fields:
            continue
        dest = fields[name]
        if dest.startswith("!"):
            if not isinstance(value, bool):
                raise cli.CLIError(f"{name} must be true or false")
            setattr(ns, dest[1:], not value)
        else:
            setattr(ns, dest, _convert(actions[dest], value, name))
    ns.trust_remote_code, ns.allow_pickle, ns.safetensors_only = trust_remote_code, allow_pickle, False
    ns.device, ns.out, ns.json = "cpu", None, True
    if verb == "decompose":
        _inline_roles(params, ns)
    elif verb == "scan":
        _inline_contrast(params, ns, required=(ns.mode == "contrastive"))
    elif verb == "erase":
        _inline_contrast(params, ns, required=True)
    elif verb == "features":
        _inline_features(params, ns)
    _validate(ns, verb)
    return ns


# ============================================================================ one-model cache
def _folder_signature(source: Any) -> tuple:
    """Names, sizes and modification times of a local checkpoint folder, so a changed checkpoint is reloaded."""
    if not isinstance(source, str):
        return ()
    try:
        p = Path(source).expanduser()
        if not p.is_dir():
            return ()
        return tuple(sorted((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in p.iterdir() if f.is_file()))
    except OSError:
        return ()


def _cache_key(ns: argparse.Namespace, kind: str) -> tuple:
    if ns.tiny:
        seed = getattr(ns, "seed", None)
        if kind == "single_looped":
            return (kind, "tiny", seed, getattr(ns, "loop_steps", None))
        return (kind, "tiny", seed)
    names = ["model", "revision", "tokenizer", "family", "adapter", "adapter_revision", "dtype", "device",
             "trust_remote_code", "allow_pickle"]
    if kind == "pair":
        names += ["target", "target_revision", "target_tokenizer", "chat_template"]
    values = tuple(getattr(ns, n, None) for n in names)
    folders = tuple(_folder_signature(getattr(ns, n, None)) for n in ("model", "target", "adapter", "tokenizer"))
    return (kind, *values, folders)


class ModelCache:
    """At most one loaded model (or Base + Target pair); the old one is freed before the next one is read."""

    def __init__(self) -> None:
        self.key: tuple | None = None
        self.value: Any = None

    def release(self) -> None:
        if self.key is None and self.value is None:
            return
        self.key = self.value = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get(self, key: tuple, load: Callable[[], Any]) -> tuple[Any, bool]:
        if self.key == key and self.value is not None:
            return self.value, True
        self.release()
        value = load()
        self.key, self.value = key, value
        return value, False


# ============================================================================ jobs
def _job_name(verb: str, params: Mapping[str, Any]) -> str:
    """A short label for the job list: the verb, what it looks at, and the model."""
    subject = [params.get(key) for key in ("ref", "recipe", "neuron_a", "neuron_b")]
    if verb in ("patch", "features", "geometry", "hybrid", "loop", "moe") and isinstance(params.get("mode"), str):
        subject.insert(0, params["mode"])
    subject += [f"{label} {params[key]}" for key, label in (("src_layer", "from layer"), ("layer", "layer"))
                if params.get(key) is not None]
    source = "tiny" if params.get("tiny") else (params.get("target_model") or params.get("adapter")
                                                or params.get("model") or params.get("base_model"))
    words = [verb.replace("_", " ")] + [v for v in subject if isinstance(v, str)] + [source]
    name = sanitize_message(" \u00b7 ".join(str(v) for v in words if v))
    return name[:96] + ("..." if len(name) > 96 else "")


class Job:
    def __init__(self, verb: str, params: dict[str, Any], args: argparse.Namespace | None):
        self.id = secrets.token_hex(8)
        self.verb = verb
        self.params = params
        self.args = args
        self.status = "queued"
        self.created = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.log: list[dict[str, Any]] = []
        self.result: Any = None
        self.error: str | None = None
        self.exit_code: int | None = None
        self.forwards = 0
        self.imported = False
        self.name = _job_name(verb, params)
        self.cancel = threading.Event()

    def note(self, message: str, level: str = "info") -> None:
        if len(self.log) < MAX_LOG_LINES:
            self.log.append({"t": time.time(), "level": level, "message": sanitize_message(message)})

    def end(self, status: str) -> None:
        self.status = status
        self.finished = time.time()
        self.args = None  # drop parsed request objects

    def summary(self) -> dict[str, Any]:
        end = self.finished if self.finished is not None else time.time()
        return {"id": self.id, "verb": self.verb, "name": self.name, "status": self.status, "imported": self.imported,
                "created": self.created, "started": self.started, "finished": self.finished,
                "elapsed_seconds": None if self.started is None else round(end - self.started, 3),
                "forwards": self.forwards, "cancel_requested": self.cancel.is_set(), "error": self.error,
                "exit_code": self.exit_code}

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "params": self.params, "log": list(self.log), "result": self.result}


def _echo(params: Mapping[str, Any]) -> dict[str, Any]:
    """The request parameters for the history view, long strings and lists shortened."""

    def short(v: Any) -> Any:
        if isinstance(v, str):
            return v if len(v) <= 300 else v[:300] + "..."
        if isinstance(v, list):
            return [short(x) for x in v[:12]] + (["..."] if len(v) > 12 else [])
        if isinstance(v, dict):
            return {k: short(x) for k, x in list(v.items())[:12]}
        return v

    return json_safe({k: short(v) for k, v in params.items()})


class JobRunner:
    """One daemon worker thread; jobs run in submission order."""

    MAX_PENDING = 4
    MAX_HISTORY = 40

    def __init__(self, *, trust_remote_code: bool = False, allow_pickle: bool = False):
        self.trust_remote_code = bool(trust_remote_code)
        self.allow_pickle = bool(allow_pickle)
        self.cache = ModelCache()
        self._jobs: collections.OrderedDict[str, Job] = collections.OrderedDict()
        self._queue: collections.deque[Job] = collections.deque()
        self._lock = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="assay-worker", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- public
    def submit(self, verb: str, params: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if len(self._queue) >= self.MAX_PENDING:
                raise QueueFull(f"{self.MAX_PENDING} jobs are already waiting; wait for one or cancel it")
        ns = build_namespace(verb, params, trust_remote_code=self.trust_remote_code, allow_pickle=self.allow_pickle)
        job = Job(verb, _echo(params), ns)
        job.note(f"queued {verb}")
        with self._lock:
            if self._closed:
                raise QueueFull("the workbench is shutting down")
            if len(self._queue) >= self.MAX_PENDING:
                raise QueueFull(f"{self.MAX_PENDING} jobs are already waiting; wait for one or cancel it")
            self._jobs[job.id] = job
            self._queue.append(job)
            self._trim()
            self._lock.notify_all()
            return job.summary()

    def add_imported(self, name: str, result: Any) -> str:
        """A preloaded ``--json`` file, listed with the jobs."""
        job = Job("imported", {}, None)
        job.imported, job.name, job.result = True, name, result
        job.end("done")
        with self._lock:
            self._jobs[job.id] = job
        return job.id

    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.summary() for j in reversed(self._jobs.values())]

    def job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._jobs[job_id].detail()

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "queued": len(self._queue),
                "running": sum(1 for j in self._jobs.values() if j.status == "running"),
            }

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            if job.status not in ("queued", "running"):
                raise JobFinished(f"the job already ended ({job.status})")
            job.cancel.set()
            if job.status == "queued":
                self._queue.remove(job)
                job.note("cancelled before it started", "warning")
                job.end("cancelled")
            else:
                job.note("cancel requested; stopping at the next model layer", "warning")
            return job.summary()

    def close(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                job.cancel.set()
            for job in self._queue:
                job.end("cancelled")
            self._queue.clear()
            self._lock.notify_all()
        self._thread.join(timeout)

    # ---------------------------------------------------------------- worker
    def _trim(self) -> None:
        done = [k for k, j in self._jobs.items() if j.status not in ("queued", "running") and not j.imported]
        for k in done[: max(0, len(done) - self.MAX_HISTORY)]:
            del self._jobs[k]

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._closed:
                    self._lock.wait()
                if self._closed:
                    break
                job = self._queue.popleft()
                job.status, job.started = "running", time.time()
            self._run(job)
        self.cache.release()

    def _run(self, job: Job) -> None:
        ns = job.args
        payloads: list[Any] = []
        hooks: list[Any] = []

        def check(module, args) -> None:
            if job.cancel.is_set():
                raise _Cancelled

        def count(module, args) -> None:
            job.forwards += 1
            check(module, args)

        def provide(args, kind: str, load):
            check(None, None)
            key = _cache_key(args, kind)
            if self.cache.key != key:
                job.note("loading " + ("Base and Target" if kind == "pair" else "model"))
            value, cached = self.cache.get(key, lambda: load(args))
            job.note("using the cached model" if cached else "model ready")
            for h in value if kind == "pair" else (value,):
                hooks.append(h.model.register_forward_pre_hook(count))
                hooks.extend(h.adapter.layer(i).register_forward_pre_hook(check) for i in range(h.n_layers))
            check(None, None)
            job.note(f"running {job.verb}")
            return value

        keep = False
        try:
            ns.model_provider, ns.result_sink = provide, payloads.append
            ns.warn_sink = lambda message: job.note(message, "warning")
            code = int(ns.func(ns) or 0)
            if not payloads:
                raise RuntimeError("the command produced no result")
            job.result = json.loads(cli._dumps(payloads[-1]))
            job.exit_code = code
            if code:
                job.note("the check failed: read the result before using it", "warning")
            job.note("done")
            keep, status = code == 0, "done"
        except _Cancelled:
            job.note("cancelled", "warning")
            status = "cancelled"
        except BaseException as e:  # noqa: BLE001 - the worker must survive; the browser never gets a traceback
            if os.environ.get("ASSAY_DEBUG"):
                traceback.print_exc()  # server console only
            message = str(e).strip() or type(e).__name__
            if isinstance(e, (cli.CLIError, IndexError)):
                job.exit_code = 2
            else:
                job.exit_code = 1
                if not cli._is_handled(e):
                    message = f"unexpected {type(e).__name__}: {message}"
            job.error = sanitize_message(message)
            job.note(job.error, "error")
            status = "error"
        finally:
            for hook in hooks:
                hook.remove()
        if not keep:
            self.cache.release()  # never reuse a model after an interrupted or failed run
        with self._lock:
            job.end(status)
            self._trim()
