"""Shared CLI constants, argument types, model loaders, file readers, and output helpers."""

from __future__ import annotations

import argparse
import json
import math
import re
import stat
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TRANSPLANT_BASE = "Qwen/Qwen3-0.6B-Base"
MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024


class CLIError(Exception):
    """A bad argument found after parsing (exit code 2)."""


# Library errors that are reported as a clean one-line message; matched by class name so that optional
# dependencies (safetensors, huggingface_hub) need not be importable for the CLI to start.
_HANDLED = (
    OSError,
    ValueError,
    IndexError,
    KeyError,
    TypeError,
    FloatingPointError,
    RuntimeError,
    MemoryError,
    json.JSONDecodeError,
)
_HANDLED_NAMES = frozenset({
    "SafetensorError",
    "StrictDataclassClassValidationError",
    "StrictDataclassFieldValidationError",
    "HFValidationError",
})


def _is_handled(e: BaseException) -> bool:
    return isinstance(e, _HANDLED) or any(c.__name__ in _HANDLED_NAMES for c in type(e).__mro__)


def _finite_float(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}") from None
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {s!r}")
    return v


def _positive_float(s: str) -> float:
    v = _finite_float(s)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {s!r}")
    return v


def _int_in(lo: int, hi: int):
    def parse(s: str) -> int:
        try:
            v = int(s)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {s!r}") from None
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"must be in {lo}..{hi}, got {v}")
        return v

    parse.__name__ = f"int[{lo}..{hi}]"
    return parse


def _floats(s: str, flag: str) -> list[float]:
    parts = [p for p in re.split(r"[,;\s]+", (s or "").strip()) if p]
    if not parts:
        raise CLIError(f"{flag} needs at least one number")
    out = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            raise CLIError(f"{flag}: not a number: {p!r}") from None
        if not math.isfinite(v):
            raise CLIError(f"{flag}: values must be finite, got {p!r}")
        out.append(v)
    return out


def _f(v: Any, spec: str = "+.4f") -> str:
    return "n/a" if v is None else format(v, spec)


# The command functions are also run by the local workbench (``assay.web``). It sets three optional attributes on
# the namespace: ``result_sink(payload)`` (instead of printing), ``model_provider(args, kind, loader)`` (its one-model
# cache) and ``warn_sink(message)``. The command line sets none of them.
def _warn(args: argparse.Namespace, message: str) -> None:
    sink = getattr(args, "warn_sink", None)
    if sink is not None:
        sink(message)
        return
    print(f"assay {args.command}: warning: {message}", file=sys.stderr)


def _load(args: argparse.Namespace):
    provider = getattr(args, "model_provider", None)
    if provider is not None:
        return provider(args, "single", _load_fresh)
    return _load_fresh(args)


def _load_fresh(args: argparse.Namespace):
    if args.safetensors_only and args.allow_pickle:
        raise CLIError("--safetensors-only and --allow-pickle contradict each other")
    if args.adapter_revision and not args.adapter:
        raise CLIError("--adapter-revision needs --adapter")
    if args.family is not None:
        from assay.core.registry import FAMILIES, FAMILY_ALIASES

        fam = FAMILY_ALIASES.get(args.family.lower(), args.family.lower())
        if fam not in FAMILIES:
            raise CLIError(f"unknown family {args.family!r}; known: {sorted(FAMILIES)}")
    if args.tiny:
        from assay.core.testing import tiny_model

        return tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256)
    from assay.core.model import load_model

    return load_model(
        args.model,
        device=args.device,
        dtype=args.dtype,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        tokenizer=args.tokenizer,
        family=args.family,
        adapter=args.adapter,
        adapter_revision=args.adapter_revision,
        allow_pickle=args.allow_pickle,
        use_safetensors=None if args.allow_pickle else True,
    )


def _model_label(args: argparse.Namespace, h) -> str:
    return "tiny-qwen3 (random weights)" if args.tiny else h.name


def _warn_mismatch(args: argparse.Namespace, recipe_model: str | None, h) -> None:
    from assay.analysis.audit import model_mismatch_warning

    msg = model_mismatch_warning(recipe_model, h.name)
    if msg:
        _warn(args, msg)


def _dumps(payload: Any) -> str:
    from assay.core.stats import json_safe

    return json.dumps(json_safe(payload), indent=2, allow_nan=False)


def _emit(args: argparse.Namespace, payload: Any, text: str) -> None:
    """Human-readable ``text``, or strict JSON with ``--json``; ``--out PATH`` also writes the JSON to PATH."""
    sink = getattr(args, "result_sink", None)
    if sink is not None:
        sink(payload)
        return
    blob = _dumps(payload)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(blob + "\n")
    print(blob if args.json else text)
    if args.out and not args.json:
        print(f"Saved {args.out}")


def _check_out(args: argparse.Namespace) -> None:
    v = getattr(args, "out", None)
    if v is None:
        return
    if not str(v).strip():
        raise CLIError("--out needs a file path")
    p = Path(v)
    if p.is_dir():
        raise CLIError(f"--out {v!r} is a directory")


def _read_recipe(src: str):
    """A recipe string, Neuronary-style JSON text, or the path of a local .json file (URLs are never fetched).

    Anything that does not parse is a bad argument (exit code 2). An already parsed ``RecipeSpec`` passes through.
    """
    from assay.analysis.audit import RecipeSpec, parse_neuronary_json, parse_recipe

    if isinstance(src, RecipeSpec):
        return src
    s = src.strip()
    try:
        if s.startswith(("{", "[")):
            return parse_neuronary_json(s)
        if s.lower().endswith(".json") or (len(s) < 4096 and Path(s).is_file()):
            return parse_neuronary_json(Path(s))
        return parse_recipe(s)
    except (ValueError, TypeError, OSError) as e:
        raise CLIError(f"recipe: {e}") from None


def _texts(args: argparse.Namespace, attr: str = "text"):
    given = [t for t in (getattr(args, attr, None) or []) if t.strip()]
    if given:
        return given
    from assay.analysis.audit import heldout_passages

    return heldout_passages(0)


def _neuron_ref(s: str):
    from assay.core.hooks import NeuronRef

    try:
        return NeuronRef.parse(s)
    except (ValueError, TypeError) as e:
        raise CLIError(f"neuron reference: {e}") from None


def _single_term(s: str, what: str):
    """``"L0 N3 +1.5"`` -> a single-neuron RecipeTerm, or a bad-argument error."""
    from assay.analysis.interactions import as_recipe_term

    try:
        return as_recipe_term(s, what)
    except (ValueError, TypeError) as e:
        raise CLIError(f"{what}: {e}") from None


def _read_text_file(path: str, flag: str) -> str:
    """A small regular UTF-8 file: size and type are checked before anything is read, and the read is bounded."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError as e:
        raise CLIError(f"{flag} {path}: {e.strerror or e}") from None
    if not stat.S_ISREG(st.st_mode):
        raise CLIError(f"{flag} {path} is not a regular file")
    if st.st_size > MAX_TEXT_FILE_BYTES:
        raise CLIError(f"{flag} {path} is {st.st_size} bytes, over the {MAX_TEXT_FILE_BYTES}-byte (2 MiB) limit")
    with open(p, "rb") as f:
        raw = f.read(MAX_TEXT_FILE_BYTES + 1)
    if len(raw) > MAX_TEXT_FILE_BYTES:
        raise CLIError(f"{flag} {path} is over the {MAX_TEXT_FILE_BYTES}-byte (2 MiB) limit")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CLIError(f"{flag} {path} is not UTF-8 text") from None


def _read_lines(path: str, flag: str = "--pos-file/--neg-file") -> list[str]:
    return [ln.strip() for ln in _read_text_file(path, flag).splitlines() if ln.strip()]


def _roles_file(path: str) -> dict[str, tuple[list[str], list[str]]]:
    from assay.core.prereg import no_duplicate_object_pairs

    try:
        data = json.loads(_read_text_file(path, "--roles-json"), object_pairs_hook=no_duplicate_object_pairs)
    except (json.JSONDecodeError, ValueError) as e:
        raise CLIError(f"--roles-json {path}: not valid JSON ({e})") from None
    return _check_roles(data)


def _check_roles(data: Any) -> dict[str, tuple[list[str], list[str]]]:
    if not isinstance(data, dict) or len(data) < 2:
        raise CLIError('--roles-json must map at least 2 role names to {"pos": [...], "neg": [...]}')
    roles = {}
    for name, v in data.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            raise CLIError("role names must be non-empty strings of at most 120 characters")
        if not isinstance(v, dict) or not all(isinstance(v.get(k), list) for k in ("pos", "neg")):
            raise CLIError(f'role {name!r} needs "pos" and "neg" lists of prompts')
        if not all(isinstance(x, str) for x in v["pos"] + v["neg"]):
            raise CLIError(f"role {name!r}: prompts must be strings")
        roles[name] = (v["pos"], v["neg"])
    return roles


def _check_source(value: str, flag: str, revision: str | None, *, weights: bool, allow_pickle: bool) -> None:
    """Validate a checkpoint / adapter / tokenizer source before anything is loaded (bad sources exit 2)."""
    from assay.core.model import normalize_model_source, preflight_local_dir

    try:
        src, _, is_local = normalize_model_source(value, revision=revision)
        if is_local and weights:
            preflight_local_dir(Path(src), require_safetensors=not allow_pickle, kind="checkpoint")
    except (ValueError, FileNotFoundError) as e:
        raise CLIError(f"{flag}: {e}") from None


def _load_pair(args: argparse.Namespace):
    """(Base, Target): ``--model`` and either ``--target`` or ``--model`` + ``--adapter`` (or the tiny pair)."""
    provider = getattr(args, "model_provider", None)
    if provider is not None:
        return provider(args, "pair", _load_pair_fresh)
    return _load_pair_fresh(args)


def _load_pair_fresh(args: argparse.Namespace):
    if args.tiny:
        if args.target or args.adapter:
            raise CLIError("--tiny builds its own synthetic target; drop --target / --adapter")
        from assay.core.testing import tiny_transplant_pair

        return tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256)
    if args.safetensors_only and args.allow_pickle:
        raise CLIError("--safetensors-only and --allow-pickle contradict each other")
    if bool(args.target) == bool(args.adapter):
        raise CLIError(
            "give exactly one of --target (a fine-tuned checkpoint) or --adapter (a LoRA merged onto a copy of --model)"
        )
    if args.target_revision and not args.target:
        raise CLIError("--target-revision needs --target")
    if args.adapter_revision and not args.adapter:
        raise CLIError("--adapter-revision needs --adapter")
    if args.family is not None:
        from assay.core.registry import FAMILIES, FAMILY_ALIASES

        if FAMILY_ALIASES.get(args.family.lower(), args.family.lower()) not in FAMILIES:
            raise CLIError(f"unknown family {args.family!r}; known: {sorted(FAMILIES)}")
    if args.target:
        _check_source(args.target, "--target", args.target_revision, weights=True, allow_pickle=args.allow_pickle)
    if args.adapter:
        _check_source(args.adapter, "--adapter", args.adapter_revision, weights=False, allow_pickle=False)
    for flag, v in (("--tokenizer", args.tokenizer), ("--target-tokenizer", args.target_tokenizer)):
        if v:
            _check_source(v, flag, None, weights=False, allow_pickle=False)
    from assay.core.model import load_model

    common = dict(
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        family=args.family,
        allow_pickle=args.allow_pickle,
        use_safetensors=None if args.allow_pickle else True,
    )
    base = load_model(args.model, revision=args.revision, tokenizer=args.tokenizer, **common)
    target_common = {**common, "dtype": str(base.dtype).replace("torch.", "")}
    tok_t = args.target_tokenizer or (None if (getattr(args, "chat_template", False) and args.target) else base.tokenizer)
    if args.adapter:
        target = load_model(
            args.model,
            revision=args.revision,
            tokenizer=tok_t,
            adapter=args.adapter,
            adapter_revision=args.adapter_revision,
            **target_common,
        )
    else:
        target = load_model(args.target, revision=args.target_revision, tokenizer=tok_t, **target_common)
    return base, target
