"""``assay`` command line: 25 top-level commands (29 leaf subcommands) for falsification-first mechanistic auditing.

Core neuron, recipe, and weight-diff commands:
    assay audit "L16 N570 +1.3"                  4-axis recipe audit (OOD, random neurons, Haar mixtures, position split)
    assay ablate "L16 N570 +"                    own-top-K ablation KL vs matched random same-layer neurons
    assay steer "L16 N570 +1.3"                  signed dose steering (-dose / 0 / +dose) and next-token top-k shift
    assay phase curve "L10 N7 +1.0"              1D dose-response curve against a rotated-mixture null envelope
    assay phase landscape "L9 N8 -1" "L10 N17 +1"  2D pair dose landscape with double-gated synergy per cell
    assay interactions coupled --src-layer 10    norm-folded weight coupling between two layers (weights only)
    assay interactions synergy "L10 N1 +1" "L11 N2 +1"  causal pair synergy vs random pairs, double-gated
    assay decompose --layer 10 --preset injection  contrastive vector -> sparse MLP neurons vs rotated basis
    assay oscilloscope "L10 N7 +"                SwiGLU gate/up attribution, unembedding meter, circuit neighbours
    assay verify "L10 N5,9" --mode add --value 1 compile edit into down_proj: hook == weights, SHA-256 restored
    assay transplant --model BASE --target TUNED Base -> Target weight diff: components, quartiles, neurons, Procrustes

Discovery, erasure, trajectory, circuits, features, and geometry commands:
    assay scan --mode weight|contrastive|outliers  candidate neuron discovery (weight-space, train/eval, outliers)
    assay erase --layer 10 --preset injection    train/eval concept direction, orthogonal-null erasure, compile check
    assay trajectory [--recipe ...] [--tuned-lens] layerwise logit-lens / tuned-lens trajectory and token grid
    assay patch --mode circuit|denoise|noise|atp|dla|mediators  DLA, activation patching, AtP, circuits, mediators
    assay features --mode lrh|sae|compare        4-axis LRH decomposition, 5-axis SAE audit, 4-way basis showdown
    assay geometry --mode spectrum|align|tuned-lens  spectral anisotropy, debiased CKA alignment, closed-form Tuned Lens
    assay hybrid --mode state-transfer|lanes     hybrid recurrent-state transfer vs placebos/Haar nulls, multi-lane audit
    assay loop --mode persistence|geometry       looped visit persistence (causality barrier) & Euclidean vs Lorentz boost
    assay moe --mode routing|knockout            routed MoE entropy/Gini/router logit lens & causal expert knockout

Pre-registration, reporting, workbench, and operational commands:
    assay prereg create --verb audit ...         freeze a SHA-256-sealed pre-registration JSON
    assay prereg check PREREG.json RESULT.json   verify saved JSON results against a pre-registration with receipt
    assay report INPUT.json --format md|html     render any saved `assay --json` output to Markdown or standalone HTML
    assay compare A.json B.json                  side-by-side numeric and verdict diff of two `assay --json` runs
    assay serve (alias: assay ui)                local loopback web workbench on 127.0.0.1 over the same commands
    assay info [--list-families]                 model architecture, adapter layout, footprint, or registered families
    assay doctor                                 offline environment, RAM, dependency, family, and cache diagnostic
    assay cache status                           inspect files and bytes stored in Assay's local disk cache
    assay cache clear --yes                      clear cached files strictly inside Assay's cache directory

Every model command takes ``--model`` (Hugging Face id or local path), ``--device``, ``--dtype``, ``--json`` and
``--out PATH``. JSON is strict (``allow_nan=False``; non-finite numbers are written as the strings "nan" / "inf").
Errors print ``assay <command>: <message>`` on stderr without a traceback: exit code 2 for bad arguments (unparsable
recipes and neuron references, non-finite numbers, layer or neuron indices out of range), 1 for a failed run (a model
that cannot be loaded, a corrupt checkpoint, a numerical failure). ``ASSAY_DEBUG=1`` re-raises for debugging.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any

from .commands_core import (
    _VERIFY_REF_RE,
    _cmd_ablate,
    _cmd_audit,
    _cmd_decompose,
    _cmd_interactions,
    _cmd_oscilloscope,
    _cmd_phase,
    _cmd_steer,
    _cmd_transplant,
    _cmd_verify,
)
from .commands_ops import (
    _KNOWN_CACHE_SUBDIRS,
    _cache_inventory,
    _cmd_cache,
    _cmd_doctor,
    _cmd_info,
    _cmd_serve,
    _is_link_or_junction,
    _pkg_version,
)
from .commands_v05 import (
    _cmd_compare,
    _cmd_erase,
    _cmd_prereg,
    _cmd_report,
    _cmd_scan,
    _cmd_trajectory,
    _parse_threshold_item,
)
from .commands_v06 import (
    _cmd_features,
    _cmd_geometry,
    _cmd_patch,
    _read_patch_prompts_json,
)
from .commands_v07 import (
    _cmd_hybrid,
    _cmd_loop,
    _cmd_moe,
)
from .common import (
    DEFAULT_MODEL,
    DEFAULT_TRANSPLANT_BASE,
    MAX_TEXT_FILE_BYTES,
    CLIError,
    _check_out,
    _check_roles,
    _check_source,
    _dumps,
    _emit,
    _f,
    _finite_float,
    _floats,
    _int_in,
    _is_handled,
    _load,
    _load_fresh,
    _load_pair,
    _load_pair_fresh,
    _model_label,
    _neuron_ref,
    _positive_float,
    _read_lines,
    _read_recipe,
    _read_text_file,
    _roles_file,
    _single_term,
    _texts,
    _warn,
    _warn_mismatch,
)
from .formatters import _audit_text, _decomp_text, _transplant_text
from .parsers import build_parser

_NUMERIC_FLAGS = (
    "--scales",
    "--doses-a",
    "--doses-b",
    "--value",
    "--scale",
    "--dose",
    "--doses",
    "--recipe-dose",
    "--strength",
    "--ridge-alpha",
)
_NEGATIVE_VALUE = re.compile(r"^-(?:[0-9.]|inf|nan)", re.IGNORECASE)


def _join_dose_values(argv: list[str]) -> list[str]:
    """``--scales -1,-0.5,0`` -> ``--scales=-1,-0.5,0``: argparse would read ``-1,``, ``-1e-3`` or ``-inf`` as an option
    (the value is then validated, so ``--value -inf`` gets a clear "must be finite" error).
    """
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in _NUMERIC_FLAGS and i + 1 < len(argv) and _NEGATIVE_VALUE.match(argv[i + 1]):
            out.append(f"{a}={argv[i + 1]}")
            i += 2
            continue
        out.append(a)
        i += 1
    return out


def _safe_streams() -> None:
    """Never die on a character the console cannot encode (token strings can be any Unicode)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def _exit_code(code: Any) -> int:
    if code is None:
        return 0
    return code if isinstance(code, int) else 2


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns the exit code (0 ok, 1 failed run, 2 bad arguments) and never prints a traceback."""
    _safe_streams()
    parser = build_parser()
    try:
        args = parser.parse_args(_join_dose_values(list(sys.argv[1:] if argv is None else argv)))
    except SystemExit as e:  # --help / --version (0) and argparse usage errors (2), already printed
        return _exit_code(e.code)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    cmd = " ".join(x for x in (args.command, getattr(args, "subaction", None)) if x)
    try:
        _check_out(args)
        return int(args.func(args) or 0)
    except CLIError as e:
        print(f"assay {cmd}: {e}", file=sys.stderr)
        return 2
    except IndexError as e:  # a layer or neuron index outside the loaded model: a bad argument, not a failed run
        if os.environ.get("ASSAY_DEBUG"):
            raise
        print(f"assay {cmd}: {str(e).strip() or 'index out of range'}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"assay {cmd}: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - the CLI's contract is a clean message, never a traceback
        if os.environ.get("ASSAY_DEBUG"):
            raise
        msg = str(e).strip() or type(e).__name__
        if not _is_handled(e):
            msg = f"unexpected {type(e).__name__}: {msg}"
        print(f"assay {cmd}: {msg}", file=sys.stderr)
        return 1


__all__ = [
    "CLIError",
    "DEFAULT_MODEL",
    "DEFAULT_TRANSPLANT_BASE",
    "MAX_TEXT_FILE_BYTES",
    "build_parser",
    "main",
]

_INTERNAL_COMPAT = (
    _KNOWN_CACHE_SUBDIRS,
    _VERIFY_REF_RE,
    _audit_text,
    _cache_inventory,
    _check_out,
    _check_roles,
    _check_source,
    _cmd_ablate,
    _cmd_audit,
    _cmd_cache,
    _cmd_compare,
    _cmd_decompose,
    _cmd_doctor,
    _cmd_erase,
    _cmd_features,
    _cmd_geometry,
    _cmd_hybrid,
    _cmd_info,
    _cmd_interactions,
    _cmd_loop,
    _cmd_moe,
    _cmd_oscilloscope,
    _cmd_patch,
    _cmd_phase,
    _cmd_prereg,
    _cmd_report,
    _cmd_scan,
    _cmd_serve,
    _cmd_steer,
    _cmd_trajectory,
    _cmd_transplant,
    _cmd_verify,
    _decomp_text,
    _dumps,
    _emit,
    _f,
    _finite_float,
    _floats,
    _int_in,
    _is_handled,
    _is_link_or_junction,
    _load,
    _load_fresh,
    _load_pair,
    _load_pair_fresh,
    _model_label,
    _neuron_ref,
    _parse_threshold_item,
    _pkg_version,
    _positive_float,
    _read_lines,
    _read_patch_prompts_json,
    _read_recipe,
    _read_text_file,
    _roles_file,
    _single_term,
    _texts,
    _transplant_text,
    _warn,
    _warn_mismatch,
)
