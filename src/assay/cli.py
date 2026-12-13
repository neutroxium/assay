"""``assay`` command line: nine falsification-first verbs on open-weight models.

    assay audit "L16 N570 +1.3"                 natural range, random neurons, Haar-rotated mixtures, PositionGate split
    assay ablate "L16 N570 +"                   own-top-K ablation KL vs matched random same-layer neurons
    assay steer "L16 N570 +1.3"                 signed dose steering (-dose / 0 / +dose), next-token top-k shift
    assay phase curve "L10 N7 +1.0"             1D dose-response curve against a rotated-mixture null envelope
    assay phase landscape "L9 N8 -1" "L10 N17 +1"   2D pair dose landscape, double-gated synergy per cell
    assay interactions coupled --src-layer 10   norm-folded weight coupling between two layers (weights only)
    assay interactions synergy "L10 N1 +1" "L11 N2 +1"   causal pair synergy vs random pairs, double-gated
    assay decompose --layer 10 --preset injection   contrastive vector -> sparse MLP neurons vs rotated basis
    assay oscilloscope "L10 N7 +"               SwiGLU gate/up attribution, unembedding meter, circuit neighbours
    assay verify "L10 N5,9" --mode add --value 1   compile an edit into down_proj: hook == weights, SHA-256 restored
    assay transplant --model BASE --target TUNED   Base -> Target weight diff: component / quartile / neuron transplants
    assay serve (alias: assay ui)                  local web workbench on 127.0.0.1 over the same commands

Every command takes ``--model`` (Hugging Face id or local path), ``--device``, ``--dtype``, ``--json`` and
``--out PATH``. JSON is strict (``allow_nan=False``; non-finite numbers are written as the strings "nan" / "inf").
Errors print ``assay <command>: <message>`` on stderr without a traceback: exit code 2 for bad arguments (unparsable
recipes and neuron references, non-finite numbers, layer or neuron indices out of range), 1 for a failed run (a model
that cannot be loaded, a corrupt checkpoint, a numerical failure). ``ASSAY_DEBUG=1`` re-raises for debugging.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TRANSPLANT_BASE = "Qwen/Qwen3-0.6B-Base"


class CLIError(Exception):
    """A bad argument found after parsing (exit code 2)."""


# Library errors that are reported as a clean one-line message; matched by class name so that optional
# dependencies (safetensors, huggingface_hub) need not be importable for the CLI to start.
_HANDLED = (OSError, ValueError, IndexError, KeyError, TypeError, FloatingPointError, RuntimeError, MemoryError,
            json.JSONDecodeError)
_HANDLED_NAMES = frozenset({"SafetensorError", "StrictDataclassClassValidationError",
                            "StrictDataclassFieldValidationError", "HFValidationError"})


def _is_handled(e: BaseException) -> bool:
    return isinstance(e, _HANDLED) or any(c.__name__ in _HANDLED_NAMES for c in type(e).__mro__)


# ============================================================================ argument types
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


# ============================================================================ shared helpers
# The command functions below are also run by the local workbench (``assay.web``). It sets three optional attributes on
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

    # safetensors-only is the default; --allow-pickle lets Hugging Face fall back to pickled .bin weights
    return load_model(args.model, device=args.device, dtype=args.dtype, revision=args.revision,
                      trust_remote_code=args.trust_remote_code, tokenizer=args.tokenizer, family=args.family,
                      adapter=args.adapter, adapter_revision=args.adapter_revision, allow_pickle=args.allow_pickle,
                      use_safetensors=None if args.allow_pickle else True)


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

    Anything that does not parse is a bad argument (exit code 2). An already parsed ``RecipeSpec`` passes through."""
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
    from assay.analysis.interactions import _as_term

    try:
        return _as_term(s, what)
    except (ValueError, TypeError) as e:
        raise CLIError(f"{what}: {e}") from None


# ============================================================================ 1. audit
def _audit_text(r) -> str:
    d, rn, rm, ps = r.dose_audit, r.random_neuron_controls, r.rotated_mixture_controls, r.position_split
    hj = getattr(r, "holm_p_values", None) or {}
    hp_rp = hj.get("random_prompt_kl", rn.p_prompt_kl_holm)
    hp_re = hj.get("random_eval_kl", rn.p_eval_kl_holm)
    hp_rl = hj.get("random_abs_delta_loss", rn.p_abs_delta_loss_holm)
    hp_mp = hj.get("mixture_prompt_kl", rm.p_prompt_kl_holm)
    hp_me = hj.get("mixture_eval_kl", rm.p_eval_kl_holm)
    lines = [f"Recipe {r.recipe.canonical_str} on {r.model}"]
    pwr = getattr(r, "power_sufficient", None)
    exp = getattr(r, "exploratory", None)
    min_p_h = getattr(r, "min_attainable_p_holm", None)
    if pwr is False or exp is True:
        min_txt = f"{min_p_h:.4g}" if isinstance(min_p_h, (int, float)) else "n/a"
        lines.append(
            f"EXPLORATORY / UNDERPOWERED (min attainable p_Holm = {min_txt} > alpha = 0.05; 5-test joint Holm)"
        )
    lines += [
        "",
        f"(a) natural range: worst regime {d.overall_ood_regime}, max |da|/peak {d.max_abs_ratio:.3g} "
        f"(median {d.median_abs_ratio:.3g}) over {d.n_calib_tokens} calibration tokens ({d.calib_source})",
    ]
    for t in d.terms:
        lines.append(f"    {t.term:<16} dose {t.dose_resid:+.4g} resid  da {t.delta_act_raw:+.4g}  natural |a| peak "
                     f"{t.natural_abs_peak:.4g}  ratio {t.abs_dose_to_abs_peak_ratio:.3g}  {t.ood_regime}")
    lines += [
        f"(b) random neurons ({rn.n_controls}): "
        f"prompt KL {rn.prompt_kl_recipe:.4g} p_Holm (5-test joint)={hp_rp:.3g} (raw p={rn.p_prompt_kl:.3g}); "
        f"eval KL {rn.kl_recipe:.4g} p_Holm (5-test joint)={hp_re:.3g} (raw p={rn.p_eval_kl:.3g}); "
        f"delta loss {rn.delta_loss_recipe:+.4f} p_Holm (5-test joint)={hp_rl:.3g} (raw p={rn.p_abs_delta_loss:.3g})",
        f"(c) rotated mixtures ({rm.n_mixtures}): "
        f"prompt KL p_Holm (5-test joint)={hp_mp:.3g} (raw p={rm.p_prompt_kl:.3g}); "
        f"eval KL p_Holm (5-test joint)={hp_me:.3g} (raw p={rm.p_eval_kl:.3g})",
    ]
    if ps is not None:
        lines.append(f"(d) position split: KL from clean all {ps.kl_all_from_clean:.4g}, prefix only "
                     f"{ps.kl_prefix_from_clean:.4g}, generation only {ps.kl_gen_from_clean:.4g}; prefix persistence "
                     f"share {ps.prefix_persistence_share:.1%}; boundary parity {ps.boundary_parity_max_diff:.1e}")
    f = r.verdict_flags
    lines.append(f"flags: ood_free={f['ood_free']} beats_random_neurons={f['beats_random_neurons_prompt']} "
                 f"beats_rotated_mixtures={f['beats_rotated_mixtures_prompt']} "
                 f"prefix_sufficient={f['prefix_sufficient']} power_sufficient={pwr}")
    lines += [f"warning: {w}" for w in r.warnings]
    lines += ["", r.caveat]
    return "\n".join(lines)


def _cmd_audit(args: argparse.Namespace) -> None:
    from assay.analysis.audit import audit_recipe

    spec = _read_recipe(args.recipe)
    h = _load(args)
    _warn_mismatch(args, spec.model, h)
    r = audit_recipe(h, spec, prompts=args.prompt or ["Who are you?"], n_controls=args.n_controls,
                     n_mixtures=args.n_mixtures, gen_tokens=args.gen_tokens,
                     run_position_split=not args.no_position_split, use_chat_template=args.chat_template,
                     seed=args.seed, condition_batch_size=args.condition_batch_size, chunk_rows=args.chunk_rows)
    _emit(args, r, _audit_text(r))


# ============================================================================ 2. ablate
def _cmd_ablate(args: argparse.Namespace) -> None:
    from assay.analysis.causal import ablation_test

    ref = _neuron_ref(args.ref)
    if args.focus == "own_top_k" and args.metric != "kl":
        raise CLIError("--focus own_top_k scores KL(P_clean || P_ablated): use --metric kl (or --focus all)")
    texts = _texts(args)
    h = _load(args)
    _warn_mismatch(args, ref.model, h)
    r = ablation_test(h, texts, ref.layer, ref.neuron, n_controls=args.n_controls, mode=args.mode, seed=args.seed,
                      metric=args.metric, focus_mode="own_top_k" if args.focus == "own_top_k" else None,
                      sign=ref.sign)
    what = ("mean KL(P_clean || P_ablated) at each neuron's own top-K firing positions"
            if r.focus_mode == "own_top_k" else
            ("mean KL(P_clean || P_ablated) over all next-token positions" if args.metric == "kl"
             else "change in mean next-token loss"))
    lines = [f"Ablate L{r.layer} N{r.neuron} ({r.mode}) on {_model_label(args, h)}: {what}",
             f"  target {r.delta:.6g}; rank {r.rank} of {r.n_controls + 1}; p = {r.p:.3g} "
             f"(smallest possible {1 / (r.n_controls + 1):.3g})"]
    if r.k_fire is not None:
        lines.append(f"  K_fire = {r.k_fire}, target positions used {r.n_focus_target}")
    if r.control_deltas:
        cs = sorted(r.control_deltas)
        lines.append(f"  {r.n_controls} random same-layer controls: min {cs[0]:.6g}, median {cs[len(cs) // 2]:.6g}, "
                     f"max {cs[-1]:.6g}")
    lines += ["", f"Exploratory: {len(texts)} passage(s), one seed; a claim needs fresh passages and a frozen "
                  "pre-registration."]
    _emit(args, {"model": h.name, "ref": str(ref), "n_passages": len(texts), **asdict(r), "n_controls": r.n_controls,
                 "seed": args.seed}, "\n".join(lines))


# ============================================================================ 3. steer
def _cmd_steer(args: argparse.Namespace) -> None:
    from assay.analysis.causal import steer
    from assay.core.hooks import NeuronRef

    ref = _neuron_ref(args.ref)
    dose = args.dose if args.dose is not None else (abs(ref.value) if ref.value is not None else 1.0)
    if not (math.isfinite(dose) and dose > 0):
        raise CLIError(f"the dose must be a positive finite number, got {dose!r}")
    base = NeuronRef(ref.model, ref.layer, ref.neuron, ref.pole)
    h = _load(args)
    _warn_mismatch(args, ref.model, h)
    if not (0 <= ref.layer < h.n_layers and 0 <= ref.neuron < h.d_mlp):
        raise IndexError(f"{base} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    prompt = args.prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise CLIError("--prompt must be non-empty")
    if args.chat_template:
        from assay.analysis.audit import _format_prompts

        prompt = _format_prompts(h, [prompt], True)[0]
    rows = steer(h, prompt, base, doses=(-dose, 0.0, dose), max_new_tokens=args.max_new_tokens, k=args.top_k)
    lines = [f"Steer {base} on {_model_label(args, h)}: doses -{dose:g} / 0 / +{dose:g} (residual-norm units, signed "
             f"by the pole)", f"prompt: {args.prompt!r}", ""]
    for row in rows:
        top = ", ".join(f"{t!r} {p:.3f}" for t, p in row["top"][:5])
        lines += [f"dose {row['dose']:+g}: next-token top {top}", f"    {row['text']!r}"]
    lines += ["", "Exploratory: one prompt, greedy decoding; compare against `assay audit` before reading meaning "
                  "into a shift."]
    _emit(args, {"model": h.name, "ref": str(base), "prompt": args.prompt, "dose": dose, "rows": rows},
          "\n".join(lines))


# ============================================================================ 4. phase
def _cmd_phase(args: argparse.Namespace) -> None:
    from assay.analysis import phase as P

    if args.fluency_wall <= 1.0:
        raise CLIError("--fluency-wall must be > 1")
    if args.subaction == "curve":
        spec = _read_recipe(args.recipe)
        scales = _floats(args.scales, "--scales") if args.scales else list(P.DEFAULT_PHASE_SCALES)
        h = _load(args)
        _warn_mismatch(args, spec.model, h)
        r = P.sweep_dose_phase(h, spec, scales=scales, prompts=args.prompt or list(P.DEFAULT_PHASE_PROMPTS),
                               n_mixtures=args.n_mixtures, fluency_wall_ratio=args.fluency_wall,
                               use_chat_template=args.chat_template, seed=args.seed,
                               condition_batch_size=args.condition_batch_size, chunk_rows=args.chunk_rows)
        best = "none" if r.best_scale is None else f"{r.best_scale:+g} ({r.best_scale_regime})"
        lines = [f"Dose-response of {r.recipe.canonical_str} on {r.model}: regime {r.phase_regime} at alpha = "
                 f"{r.regime_scale:g}; best working dose {best}; sweep max-statistic p_sweep = {r.p_sweep:.3g} "
                 f"(rank {r.rank_sweep} of {r.n_mixtures + 1})", ""]
        for p in r.points:
            lines.append(f"    alpha {p.scale:+7g}  prompt KL {p.prompt_kl:.4g}  null median {p.null_median:.4g}  "
                         f"p {p.p_rotated_prompt:.3g}{' breaks out' if p.breaks_out else ''}  ppl x{p.ppl_ratio:.3g}"
                         f"  dH {p.prompt_delta_entropy:+.3g}  {p.ood_regime}")
        _emit(args, r, "\n".join(lines + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]))
        return
    da, db = _floats(args.doses_a, "--doses-a"), _floats(args.doses_b, "--doses-b")
    na, nb = _single_term(args.neuron_a, "neuron_a"), _single_term(args.neuron_b, "neuron_b")
    r = P.sweep_pair_landscape(_load(args), na, nb, doses_a=da, doses_b=db, focus=args.focus,
                               n_controls=args.n_controls, fluency_wall_ratio=args.fluency_wall, seed=args.seed,
                               condition_batch_size=args.condition_batch_size)
    rc = r.regime_counts
    lines = [f"Pair dose landscape {r.neuron_a_ref} x {r.neuron_b_ref} on {r.model}: {len(r.doses_a)} x "
             f"{len(r.doses_b)} doses, {r.n_controls} random control pairs; grid max-statistic p_grid = {r.p_grid:.3g} "
             f"(rank {r.rank_grid})",
             "  off-axis cells: " + ", ".join(f"{k} {rc.get(k, 0)}" for k in (*P.PAIR_CLASSES, "fluency_collapsed")),
             ""]
    for c in r.off_axis_cells():
        lines.append(f"    ({c.dose_a:+g}, {c.dose_b:+g})  {c.interaction_class:<30} KL_int {c.kl_interaction:.4g}  "
                     f"p {c.p_interaction:.3g} / {c.p_normalized_interaction:.3g}  ppl x{c.ppl_ratio:.3g}"
                     f"{'  fluency collapsed' if c.fluency_collapsed else ''}")
    _emit(args, r, "\n".join(lines + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]))


# ============================================================================ 5. interactions
def _cmd_interactions(args: argparse.Namespace) -> None:
    from assay.analysis import interactions as IX

    if args.subaction == "coupled":
        neurons = None
        if args.src_neurons:
            from assay.analysis.verify import parse_neurons

            try:
                neurons = list(parse_neurons(args.src_neurons))
            except ValueError as e:
                raise CLIError(f"--src-neurons: {e}") from None
        dst = args.src_layer + 1 if args.dst_layer is None else args.dst_layer
        h = _load(args)
        pairs = IX.find_coupled_pairs(h, args.src_layer, dst, src_neurons=neurons, src_pole=args.pole,
                                      k=args.k, metric=args.metric)
        rows = [{**asdict(p), "source": p.source, "target": p.target} for p in pairs]
        text = "\n".join([f"Top {len(pairs)} weight-coupled pairs L{args.src_layer} ({args.pole}) -> L{dst} by "
                          f"robust-z-scored |{args.metric}| (weight-only leads, not circuits):"]
                         + [f"  {p.source:<12} -> {p.target:<10} cos {p.cos_score:+.4f}  z {p.z_score:.2f}  "
                            f"{p.effect_type}" for p in pairs])
        _emit(args, {"model": h.name, "src_layer": args.src_layer, "dst_layer": dst, "metric": args.metric,
                     "pole": args.pole, "pairs": rows}, text)
        return
    na, nb = _single_term(args.neuron_a, "neuron_a"), _single_term(args.neuron_b, "neuron_b")
    r = IX.measure_pair_synergy(_load(args), na, nb, focus=args.focus,
                                n_controls=args.n_controls, seed=args.seed)
    text = (f"{r.neuron_a} with {r.neuron_b} (doses as written, resid units): {r.classification}\n"
            f"  KL(joint || additive) {r.kl_interaction:.4g}, rank {r.rank_interaction} of {r.n_controls + 1}, "
            f"raw p = {r.p_interaction:.3g}\n"
            f"  potency-normalised KL_int / (max(KL_A, 1e-4) * max(KL_B, 1e-4)) {r.normalized_kl_interaction:.4g}, "
            f"rank {r.rank_normalized_interaction} of {r.n_controls + 1}, normalised p = "
            f"{r.p_normalized_interaction:.3g} (synergistic / antagonistic needs both p <= 0.05)\n"
            f"  single-neuron KL A {r.kl_a:.4g}, B {r.kl_b:.4g}; nonlinear KL gain {r.nonlinear_kl_gain:+.4g}; "
            f"scalar KL excess {r.scalar_kl_excess:+.4g}\n"
            + "".join(f"warning: {w}\n" for w in r.warnings) + f"\n{r.caveat}")
    _emit(args, r, text)


# ============================================================================ 6. decompose
MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024


def _read_text_file(path: str, flag: str) -> str:
    """A small regular UTF-8 file: size and type are checked before anything is read, and the read is bounded."""
    import stat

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
    from assay.core.prereg import _no_duplicate_object_pairs

    try:
        data = json.loads(_read_text_file(path, "--roles-json"), object_pairs_hook=_no_duplicate_object_pairs)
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


def _decomp_text(name: str, r) -> str:
    from assay.analysis.interactions import remainder_label

    c = r.conditions
    auroc = "n/a" if r.heldout_auroc is None else f"{r.heldout_auroc:.2f}"
    nec = "n/a" if r.necessity_drop_fraction is None else f"{r.necessity_drop_fraction:.1%}"
    lines = [f"{name}: layer {r.target_layer} ({r.scope}, {r.position}) |v| {r.vector_norm:.4g}, held-out AUROC "
             f"{auroc}; MLP share {r.mlp_proj_fraction:.1%}, remainder ({remainder_label(r.scope, r.target_layer)}) "
             f"{r.rem_proj_fraction:.1%}; top {r.k_used} carry {r.top_k_proj_fraction:.1%}; privileged-basis gap "
             f"{r.privileged_basis_gap:+.3f}; necessity drop {nec}; privilege gate "
             f"{'PASS' if r.passes_privilege_gate else 'fail'}"]
    for k in ("full_vector", "top_k_neurons", "rotated_top_k", "random_neurons"):
        m = c[k]
        lines.append(f"    {k:<15} logit cosine {m.logit_cosine:+.3f}  logit projection {m.logit_recovery:+.3f}  "
                     f"KL recovery {m.kl_recovery:+.3f}  unrelated d loss {m.unrelated_loss_delta:+.4f}")
    lines.append("    top neurons: " + ", ".join(n.ref for n in r.top_neurons[:min(10, r.k_used)]))
    return "\n".join(lines)


def _cmd_decompose(args: argparse.Namespace) -> None:
    from assay.analysis import interactions as IX

    inline = getattr(args, "inline_roles", None)  # (roles, split by role): the workbench sends prompts, not paths
    given = [bool(args.preset), bool(args.pos_file or args.neg_file), bool(args.roles_json), inline is not None]
    if sum(given) != 1:
        raise CLIError("give exactly one of --preset injection, --pos-file/--neg-file, --roles-json")
    by_role = bool(args.roles_json)
    if inline is not None:
        roles, by_role = inline
    elif args.roles_json:
        roles = _roles_file(args.roles_json)
    elif args.preset:
        roles = {"injection": (list(IX.INJECTION_A), list(IX.INJECTION_B))}
    else:
        if not (args.pos_file and args.neg_file):
            raise CLIError("--pos-file and --neg-file go together")
        roles = {"contrast": (_read_lines(args.pos_file, "--pos-file"), _read_lines(args.neg_file, "--neg-file"))}
    kw = dict(k=args.k, scale=args.scale, scope=args.scope, position=args.position, n_rotations=args.n_rotations,
              n_random=args.n_random, gen_tokens=args.gen_tokens, seed=args.seed)
    h = _load(args)
    res = {name: IX.decompose_persona_vector(h, pos, neg, args.layer, **kw) for name, (pos, neg) in roles.items()}
    split = IX.split_shared_vs_specific(res) if by_role else None
    text = "\n".join(_decomp_text(n, r) for n, r in res.items())
    if split is not None:
        text += (f"\n\nShared across >= {split.shared_min_roles} roles (top {split.k}): "
                 + (", ".join(s["ref"] for s in split.shared_poles[:15]) or "none"))
    text += "\n\n" + next(iter(res.values())).caveat
    data = (next(iter(res.values())) if split is None
            else {"roles": res, "split": split})
    _emit(args, data, text)


# ============================================================================ 7. oscilloscope
def _cmd_oscilloscope(args: argparse.Namespace) -> None:
    from assay.analysis.oscilloscope import DEFAULT_OSC_TEXT, inspect_neuron_oscilloscope

    ref = _neuron_ref(args.ref)
    r = inspect_neuron_oscilloscope(_load(args), ref, args.text or DEFAULT_OSC_TEXT, span=args.span, k=args.k,
                                    max_tokens=args.max_tokens)
    m = r.unembed_meter
    lines = [f"{r.ref} on {r.model} ({r.family}, {'gated ' + r.act_fn_name if r.gated else r.act_fn_name}), "
             f"{len(r.tokens)} tokens: {r.channel_selectivity}; reconstruction max |err| "
             f"{r.reconstruction_max_abs_err:.2e}",
             f"  body peak {r.body_peak_val:+.4g} at token {r.body_peak_pos}; position-0 massive activation "
             f"{'yes' if r.is_pos0_sink else 'no'} ({r.pos0_to_body_peak_ratio:.3g}x body peak)",
             f"  eta_U {m.eta_u:.3f} ({m.output_role}); vocab kurtosis {m.vocab_kurtosis:.3g}",
             "  upstream gate writers: " + (", ".join(n.ref for n in r.upstream_gate) or "none"),
             "  upstream up writers: " + (", ".join(n.ref for n in r.upstream_up) or "none"),
             "  downstream readers: " + (", ".join(n.ref for n in r.downstream) or "none"), "", r.caveat]
    _emit(args, r, "\n".join(lines))


# ============================================================================ 8. verify
_VERIFY_REF_RE = re.compile(r"^\s*L(?P<layer>\d+)\s*(?:[/:]\s*)?N(?P<neurons>.+?)\s*$", re.ASCII)


def _cmd_verify(args: argparse.Namespace) -> int:
    from assay.analysis.audit import parse_recipe
    from assay.analysis.verify import (
        Procedure,
        _prepare_recipe,
        check_range,
        equality_check,
        parse_neurons,
        recipe_equality_check,
        run_procedure,
        run_recipe_procedure,
    )

    m = _VERIFY_REF_RE.match(args.ref)
    proc = None
    recipe_spec = None
    neuron_err: ValueError | None = None
    if m is not None:
        try:
            neurons = parse_neurons(m.group("neurons"))
            if args.mode == "mean":
                if args.value is not None:
                    raise CLIError("--mode mean replaces activations with their mean; drop --value")
                value = None
            else:
                value = 1.0 if args.value is None else args.value
            proc = Procedure(layer=int(m.group("layer")), neurons=neurons, mode=args.mode, value=value)
        except ValueError as e:
            neuron_err = e

    if proc is None:
        try:
            recipe_spec = parse_recipe(args.ref)
        except (ValueError, TypeError):
            if neuron_err is not None:
                raise CLIError(f"neurons: {neuron_err}") from None
            raise CLIError(
                f"cannot parse {args.ref!r}; expected like 'L10 N5', 'L10 N5,9,12-15', or 'L0 N3 +1 L2 N5 -0.5'"
            ) from None
        if args.mode != "add" or args.value is not None:
            raise CLIError("multi-layer recipe syntax carries its own signed add doses; drop --mode and --value")

    texts = _texts(args)
    h = _load(args)
    if proc is not None:
        try:
            check_range(h, proc)
        except ValueError as e:
            raise CLIError(str(e)) from None
        eq = equality_check(h, proc, texts)
        pr = run_procedure(h, proc, texts, n_controls=args.n_controls, seed=args.seed) if args.n_controls else None
        ctl_label = "random same-size same-layer edits"
    else:
        assert recipe_spec is not None
        _warn_mismatch(args, recipe_spec.model, h)
        try:
            recipe_spec = _prepare_recipe(h, recipe_spec)
        except ValueError as e:
            raise CLIError(str(e)) from None
        eq = recipe_equality_check(h, recipe_spec, texts)
        pr = (
            run_recipe_procedure(h, recipe_spec, texts, n_controls=args.n_controls, seed=args.seed)
            if args.n_controls
            else None
        )
        ctl_label = "random matched multi-layer edits"

    ok = bool(eq.equal and eq.restored)
    lines = [f"Verify {eq.procedure} on {_model_label(args, h)} ({eq.dtype})",
             f"  hook == compiled weights: {'YES' if eq.equal else 'NO'} (max |logit diff| {eq.max_abs_diff:.3e}, "
             f"tolerance {eq.tolerance:g}; the edit itself moves logits by up to {eq.edit_effect:.3e})",
             f"  weights restored bit for bit: {'YES' if eq.restored else 'NO'} (sha256 {eq.fingerprint_before[:16]} "
             f"-> {eq.fingerprint_after[:16]})",
             "  changed while compiled: " + "; ".join(eq.changed)]
    if pr is not None:
        lines.append(f"  edit KL {pr.kl:.4g}, delta loss {pr.delta_loss:+.4g}; rank {pr.rank} of {pr.n_controls + 1} "
                     f"against {ctl_label}, p = {pr.p:.3g}")
    lines += ["", eq.caveat()] + ([pr.caveat()] if pr is not None else [])
    payload: dict[str, Any] = {
        "model": h.name,
        "procedure": eq.procedure,
        "verified": ok,
        "seed": args.seed,
        "n_controls": args.n_controls,
        "equality": asdict(eq),
        "controls": None if pr is None else {**asdict(pr), "delta_loss": pr.delta_loss},
    }
    if proc is not None:
        payload["ref"] = args.ref
        payload["mode"] = proc.mode
        payload["value"] = proc.value
    if recipe_spec is not None:
        payload["recipe"] = recipe_spec.to_dict()
    _emit(args, payload, "\n".join(lines))
    if not ok:
        print(f"assay verify: verification FAILED ({'logits differ' if not eq.equal else 'weights not restored'})",
              file=sys.stderr)
        return 1
    return 0


# ============================================================================ 9. transplant
def _check_source(value: str, flag: str, revision: str | None, *, weights: bool, allow_pickle: bool) -> None:
    """Validate a checkpoint / adapter / tokenizer source before anything is loaded (bad sources exit 2)."""
    from assay.core.model import _preflight_local_dir, normalize_model_source

    try:
        src, _, is_local = normalize_model_source(value, revision=revision)
        if is_local and weights:
            _preflight_local_dir(Path(src), require_safetensors=not allow_pickle, kind="checkpoint")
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
        raise CLIError("give exactly one of --target (a fine-tuned checkpoint) or --adapter (a LoRA merged onto a "
                       "copy of --model)")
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

    common = dict(device=args.device, dtype=args.dtype, trust_remote_code=args.trust_remote_code, family=args.family,
                  allow_pickle=args.allow_pickle, use_safetensors=None if args.allow_pickle else True)
    base = load_model(args.model, revision=args.revision, tokenizer=args.tokenizer, **common)
    # Resolve target with Base's actual dtype so `--dtype auto` never loads Base in float32 and Target in bfloat16
    # after Base reduces free RAM.
    target_common = {**common, "dtype": str(base.dtype).replace("torch.", "")}
    # When --chat-template is requested with --target and no --target-tokenizer, let target load its own tokenizer
    # (for its chat_template) while token ids still always come from the Base tokenizer inside TransplantScorer.
    tok_t = args.target_tokenizer or (None if (getattr(args, "chat_template", False) and args.target) else base.tokenizer)
    if args.adapter:
        target = load_model(args.model, revision=args.revision, tokenizer=tok_t, adapter=args.adapter,
                            adapter_revision=args.adapter_revision, **target_common)
    else:
        target = load_model(args.target, revision=args.target_revision, tokenizer=tok_t, **target_common)
    return base, target


def _f(v: Any, spec: str = "+.4f") -> str:
    return "n/a" if v is None else format(v, spec)


def _transplant_text(r, label_b: str, label_t: str) -> str:
    ref, wd = r.reference, r.weight_diff
    lines = [f"Transplant audit: base {label_b} -> target {label_t} ({r.family}, {r.n_layers} layers, d_mlp {r.d_mlp}, "
             f"{'gated' if r.gated else 'non-gated'} MLP)",
             f"  weight diff: ||dW||_F {wd.total.diff_frob:.4g} (rel {wd.total.rel_frob:.3g}); "
             f"{wd.total.n_modified:,} of {wd.total.n_params:,} parameters changed",
             f"  reference on {ref['n_target_prompts']} target prompt(s) ({ref['n_target_positions']} positions): "
             f"KL(P_T || P_B) {ref['kl_base_to_target']:.4g}, base top-1 match {ref['top1_match_base']:.1%}; "
             f"target's own drift on {ref['n_base_texts']} base text(s) KL(P_B || P_T) "
             f"{ref['collateral_reference_kl']:.4g}",
             f"  sanity: full transplant kl_recovery {_f(r.sanity['full_transplant_kl_recovery'], '.6f')}, "
             f"full revert kl_knockout {_f(r.sanity['full_revert_kl_knockout'], '.6f')} (both should be 1)", "",
             "Components      rel_frob  suff kl_rec  top1   collateral  nec knockout  efficiency"]
    for c, a in r.components.items():
        s, n = a.sufficiency, a.necessity
        lines.append(f"  {c:<13} {a.rel_frob:9.3g}  {s.kl_recovery:+11.4f}  {s.top1_match_target:5.1%}  "
                     f"{_f(s.collateral_kl_base, '10.4g')}  {_f(n.kl_knockout if n else None, '12.4f')}  "
                     f"{a.efficiency:+10.3g}{'  (no diff)' if a.zero_diff else ''}")
    nmc = r.norm_matched_channels
    if nmc is not None:
        lines.append("")
        if "skipped" in nmc:
            lines.append(f"Norm-matched SwiGLU channels: skipped ({nmc['skipped']})")
        else:
            lines.append(f"Norm-matched SwiGLU channels (each dW scaled to ||dW||_F = f_min = {nmc['f_min']:.4g}):")
            for c, a in nmc["channels"].items():
                ne = a["necessity"]
                lines.append(f"  {c:<9} scale {a['scale']:.3g}  ||dW||_F {a['diff_frob']:.4g}  suff kl_rec "
                             f"{a['sufficiency']['kl_recovery']:+.4f}  nec knockout "
                             f"{_f(ne['kl_knockout'] if ne else None)}")
    if r.depth_quartiles:
        lines += ["", "Depth quartiles"]
        for q in r.depth_quartiles:
            span = f"L{q.layers[0]}-{q.layers[-1]}"
            lines.append(f"  {q.quartile} {span:<9} rel_frob {q.rel_frob:.3g}  suff kl_rec "
                         f"{q.sufficiency.kl_recovery:+.4f}  collateral {_f(q.sufficiency.collateral_kl_base, '.4g')}  "
                         f"nec knockout {_f(q.necessity.kl_knockout if q.necessity else None)}")
    syn = r.component_synergy
    if syn is not None:
        lines += [
            "",
            f"Component synergy (attn_all + mlp_all): joint kl_rec {syn.joint_sufficiency.kl_recovery:+.4f}, "
            f"additive sum {syn.additive_sum_kl_recovery:+.4f} "
            f"(attn {syn.attn_kl_recovery:+.4f} + mlp {syn.mlp_kl_recovery:+.4f}), "
            f"gap {syn.synergy_gap:+.4f}, ratio {_f(syn.synergy_ratio, '.3f')}",
        ]
    if r.layer_profile:
        lines += ["", "Per-layer transplant profile"]
        for lp in r.layer_profile:
            lines.append(
                f"  L{lp.layer:<3} rel_frob {lp.rel_frob:8.3g}  suff kl_rec {lp.sufficiency.kl_recovery:+.4f}  "
                f"top1 {lp.sufficiency.top1_match_target:5.1%}  "
                f"collateral {_f(lp.sufficiency.collateral_kl_base, '.4g')}  "
                f"nec knockout {_f(lp.necessity.kl_knockout if lp.necessity else None)}"
                f"{'  (no diff)' if lp.zero_diff else ''}"
            )
    if r.neuron_transplants:
        n_c = r.neuron_transplants[0].n_controls
        lines += ["", f"Top-k% neuron transplants ({n_c} draws per null; smallest p {1 / (1 + n_c):.3g})"]
        for t in r.neuron_transplants:
            lines.append(f"  {t.frac:6.1%}  k={t.k:<7} dW share {t.frob_fraction_of_mlp:6.1%}  kl_rec "
                         f"{t.kl_recovery:+.4f}  p_rnd {t.p_random_subset:.3g}  p_perm {t.p_permuted_index:.3g}  "
                         f"collateral {_f(t.collateral_kl_base, '.4g')}")
    rec = r.recruitment
    if rec is not None:
        qs = ", ".join(f"{k} {_f(v, '+.3f')}" for k, v in rec.spearman_rho_quartiles.items())
        lines += ["", f"Recruitment ({rec.n_passages} Base passages, {rec.n_tokens} tokens): Spearman rho(Base peak "
                      f"|a|, neuron diff norm) {_f(rec.spearman_rho, '+.3f')} ({qs}); median within-layer Base-peak "
                      f"percentile of the top-1% moved {_f(rec.median_base_peak_percentile_top1pct, '.1f')}, top-5% "
                      f"{_f(rec.median_base_peak_percentile_top5pct, '.1f')}"]
    proc = r.procrustes
    if proc is not None:
        lines += [
            "",
            f"Procrustes residual geometry ({proc.n_train_tokens} train / {proc.n_test_tokens} test tokens, "
            f"{proc.n_permutations} permutations):",
        ]
        for lp in proc.layers:
            ev = lp.eval
            lines.append(
                f"  L{lp.layer:<3} heldout R_rot {_f(ev.heldout_r_rot, '+.4f')} "
                f"(p {_f(ev.p_heldout_r_rot, '.3g')}, holm {_f(lp.p_heldout_r_rot_holm, '.3g')})  "
                f"centered {_f(ev.heldout_centered_r_rot, '+.4f')} "
                f"(p {_f(ev.p_heldout_centered_r_rot, '.3g')}, holm {_f(lp.p_heldout_centered_r_rot_holm, '.3g')})"
            )
    ig = r.integrity
    lines += ["", f"Weights restored bit for bit: base {'YES' if ig['base_restored_bit_for_bit'] else 'NO'}, target "
                  f"{'YES' if ig['target_restored_bit_for_bit'] else 'NO'} (sha256 {ig['base_sha256_after'][:16]} / "
                  f"{ig['target_sha256_after'][:16]})"]
    lines += [f"warning: {w}" for w in r.warnings]
    lines += ["", r.caveat]
    return "\n".join(lines)


def _cmd_transplant(args: argparse.Namespace) -> int:
    from assay.analysis.audit import _format_prompts
    from assay.analysis.transplant import DEFAULT_TARGET_PROMPTS, DEFAULT_TARGET_QUESTIONS, audit_transplant

    fracs = _floats(args.k_fracs, "--k-fracs")
    if any(not 0 < f <= 1 for f in fracs):
        raise CLIError("--k-fracs: every fraction must lie in (0, 1]")
    prompts = [p for p in (args.prompt or []) if p.strip()]
    base_texts = [t for t in (args.base_text or []) if t.strip()] or None
    h_base, h_target = _load_pair(args)
    if args.ut_step is not None and not 1 <= args.ut_step <= h_base.adapter.loop_steps:
        raise CLIError(f"--ut-step must lie in 1..{h_base.adapter.loop_steps} for {h_base.family}, got {args.ut_step}")
    if args.chat_template:
        if getattr(h_target.tokenizer, "chat_template", None):
            prompts = _format_prompts(h_target, prompts or list(DEFAULT_TARGET_QUESTIONS), True)
        else:
            _warn(args, "the target tokenizer has no chat template; prompts are used as written")
    r = audit_transplant(h_base, h_target, target_prompts=prompts or list(DEFAULT_TARGET_PROMPTS),
                         base_texts=base_texts, k_fracs=fracs, n_controls=args.n_controls,
                         run_necessity=not args.no_necessity, run_depth_quartiles=not args.no_quartiles,
                         run_layer_profile=args.layer_profile, run_component_synergy=args.synergy,
                         run_procrustes=args.procrustes, procrustes_permutations=args.n_controls,
                         run_neuron_transplant=not args.no_neurons, run_recruitment=not args.no_recruitment,
                         chunk_rows=args.chunk_rows, ut_step=args.ut_step, seed=args.seed)
    lb = "tiny-qwen3 (random weights)" if args.tiny else h_base.name
    lt = "tiny-qwen3 + synthetic diff" if args.tiny else (
        f"{h_base.name} + LoRA {args.adapter}" if args.adapter else h_target.name)
    _emit(args, r, _transplant_text(r, lb, lt))
    if not r.restored:
        print("assay transplant: weights were NOT restored bit for bit", file=sys.stderr)
        return 1
    return 0


# ============================================================================ 10. scan
def _cmd_scan(args: argparse.Namespace) -> int:
    from assay.analysis import scan as SC

    layers = args.layer or None
    inline = getattr(args, "inline_contrast", None)  # (pos, neg): workbench sends prompts, never file paths
    if args.mode == "contrastive":
        if not (0.0 < args.train_frac < 1.0):
            raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
        has_preset = bool(args.preset)
        has_files = bool(args.pos_file or args.neg_file)
        has_inline = inline is not None
        if sum((has_preset, has_files, has_inline)) != 1:
            raise CLIError("--mode contrastive requires either --preset or --pos-file/--neg-file")
        if has_files and not (args.pos_file and args.neg_file):
            raise CLIError("--pos-file and --neg-file go together")
        h = _load(args)
        if has_preset:
            r = SC.scan_contrastive_neurons(
                h,
                layers=layers,
                k=args.k,
                train_frac=args.train_frac,
                n_perm=args.n_perm,
                seed=args.seed,
                position=args.position,
                preset=args.preset,
            )
        else:
            pos, neg = inline if has_inline else (_read_lines(args.pos_file, "--pos-file"),
                                                  _read_lines(args.neg_file, "--neg-file"))
            r = SC.scan_contrastive_neurons(
                h,
                pos,
                neg,
                layers=layers,
                k=args.k,
                train_frac=args.train_frac,
                n_perm=args.n_perm,
                seed=args.seed,
                position=args.position,
            )
        payload = r.to_dict()
        lines = [
            f"Contrastive neuron scan on {_model_label(args, h)} ({r.preset}, {r.position}, layers={r.layers}):",
            f"  train {r.n_pos_train}+{r.n_neg_train} / eval {r.n_pos_eval}+{r.n_neg_eval}, "
            f"{r.n_perm} eval permutations; significant raw={r.n_significant_raw}, Holm={r.n_significant_holm}",
        ]
        for c in r.candidates[: min(10, len(r.candidates))]:
            lines.append(
                f"  {c.ref:<12} train_d={c.train_cohens_d:+.3f}  eval_d={c.eval_cohens_d:+.3f}  "
                f"eval_auroc={c.eval_auroc:.3f}  p={c.p_perm:.3g}  p_holm={c.p_perm_holm:.3g}"
            )
        if args.emit_recipe and r.candidates:
            rec = r.to_recipe(k=min(args.recipe_k, len(r.candidates)), dose=args.recipe_dose)
            payload["emitted_recipe"] = rec.to_dict()
            lines.append(f"  emitted recipe: {rec.canonical_str}")
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, payload, "\n".join(lines))
        return 0

    if args.preset or args.pos_file or args.neg_file or inline is not None:
        raise CLIError(f"--preset / --pos-file / --neg-file are only valid with --mode contrastive (got {args.mode})")

    h = _load(args)
    if args.mode == "weight":
        r = SC.scan_weight_neurons(h, layers=layers, k=args.k)
        payload = r.to_dict()
        lines = [f"Weight-space neuron scan on {_model_label(args, h)} ({r.family}, layers={r.layers}, zero forwards):"]
        lines.append("  entropy-null candidates (lowest eta_u):")
        for c in r.entropy_null_candidates[: min(5, len(r.entropy_null_candidates))]:
            lines.append(
                f"    {c.ref:<12} eta_u={c.eta_u:.3f} (pct {c.eta_u_layer_pct:.1%})  "
                f"||w||={c.write_norm:.4g} (z={c.write_norm_z:+.2f})  kurt={c.vocab_kurtosis:.2f}"
            )
        lines.append("  high-kurtosis writers:")
        for c in r.high_kurtosis_writers[: min(5, len(r.high_kurtosis_writers))]:
            lines.append(
                f"    {c.ref:<12} kurt={c.vocab_kurtosis:.2f} (z={c.vocab_kurtosis_z:+.2f})  "
                f"eta_u={c.eta_u:.3f}  ||w||={c.write_norm:.4g}"
            )
        if args.emit_recipe and r.entropy_null_candidates:
            rec = r.to_recipe(k=min(args.recipe_k, len(r.entropy_null_candidates)), dose=args.recipe_dose)
            payload["emitted_recipe"] = rec.to_dict()
            lines.append(f"  emitted recipe: {rec.canonical_str}")
        lines += ["", r.caveat]
        _emit(args, payload, "\n".join(lines))
        return 0

    # outliers
    texts = [t for t in (args.text or []) if t.strip()] or None
    r = SC.scan_activation_outliers(h, texts=texts, layers=layers, k=args.k)
    payload = r.to_dict()
    lines = [
        f"Activation outlier scan on {_model_label(args, h)} ({r.n_texts} passage(s), {r.n_body_tokens} body tokens):",
        f"  pos-0 sinks: {len(r.pos0_sinks)}  dead neurons: {len(r.dead_neurons)}",
    ]
    for c in r.pos0_sinks[: min(5, len(r.pos0_sinks))]:
        lines.append(f"  sink  {c.ref:<12} pos0/body={c.pos0_to_body_peak_ratio:.2f}x  pos0={c.pos0_abs_max:.4g}")
    for c in r.heavy_tail[: min(5, len(r.heavy_tail))]:
        lines.append(f"  tail  {c.ref:<12} kurtosis={c.body_kurtosis:.2f}  crest={c.body_crest:.2f}")
    if args.emit_recipe and r.heavy_tail:
        rec = r.to_recipe(k=min(args.recipe_k, len(r.heavy_tail)), dose=args.recipe_dose)
        payload["emitted_recipe"] = rec.to_dict()
        lines.append(f"  emitted recipe: {rec.canonical_str}")
    lines += ["", r.caveat]
    _emit(args, payload, "\n".join(lines))
    return 0


# ============================================================================ 11. erase
def _cmd_erase(args: argparse.Namespace) -> int:
    from assay.analysis import erasure as ER

    if not (0.0 < args.train_frac < 1.0):
        raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
    inline = getattr(args, "inline_contrast", None)  # (pos, neg): workbench sends prompts, never file paths
    has_preset = bool(args.preset)
    has_files = bool(args.pos_file or args.neg_file)
    has_inline = inline is not None
    if sum((has_preset, has_files, has_inline)) != 1:
        raise CLIError("give either --preset or --pos-file/--neg-file")
    if has_files and not (args.pos_file and args.neg_file):
        raise CLIError("--pos-file and --neg-file go together")

    h = _load(args)
    if has_preset:
        cd = ER.extract_concept_direction(
            h,
            layer=args.layer,
            position=args.position,
            train_frac=args.train_frac,
            seed=args.seed,
            preset=args.preset,
        )
    else:
        pos, neg = inline if has_inline else (_read_lines(args.pos_file, "--pos-file"),
                                              _read_lines(args.neg_file, "--neg-file"))
        cd = ER.extract_concept_direction(
            h,
            pos,
            neg,
            layer=args.layer,
            position=args.position,
            train_frac=args.train_frac,
            seed=args.seed,
        )
    er = ER.causal_erasure_test(
        h,
        cd,
        n_controls=args.n_controls,
        strength=args.strength,
        seed=args.seed,
    )
    eq = ER.erasure_equality_check(h, args.layer, cd, strength=args.strength) if args.compile_check else None

    lines = [
        f"Directional concept erasure at L{cd.layer} on {_model_label(args, h)} ({cd.preset}, {cd.position}, "
        f"strength={er.strength:g}):",
        f"  direction ||v||={cd.direction_norm:.4g}  train {cd.n_pos_train}+{cd.n_neg_train} / "
        f"eval {cd.n_pos_eval}+{cd.n_neg_eval}  held-out AUROC {cd.heldout_auroc:.3f} (d={cd.heldout_cohens_d:+.3f})",
        f"  projection RMS drop {er.projection_drop_fraction:.1%} ({er.proj_rms_before:.4g} -> {er.proj_rms_after:.4g})",
        f"  target KL {er.target_kl:.4g} (rank {er.rank_target_kl}/{er.n_controls + 1}, p={er.p_target_kl:.3g}); "
        f"collateral KL {er.collateral_kl:.4g}; selectivity {er.selectivity_ratio:.3g} "
        f"(rank {er.rank_selectivity}/{er.n_controls + 1}, p={er.p_selectivity:.3g})",
    ]
    if eq is not None:
        lines.append(
            f"  compile check: down_proj hook == compiled weights {'YES' if eq.equal else 'NO'} "
            f"(max |diff| {eq.mlp_hook_max_abs_diff:.3e}, tol {eq.tolerance:g}); "
            f"write leakage {eq.write_leakage_before:.3e} -> {eq.write_leakage_after:.3e}; "
            f"weights restored {'YES' if eq.restored else 'NO'}"
        )
    warnings = list(cd.warnings) + list(er.warnings) + (list(eq.warnings) if eq is not None else [])
    lines += [f"warning: {w}" for w in warnings] + ["", er.caveat]

    payload = {
        "kind": "erasure",
        "model": h.name,
        "family": h.family,
        "layer": cd.layer,
        "preset": cd.preset,
        "position": cd.position,
        "strength": er.strength,
        "n_controls": er.n_controls,
        "seed": er.seed,
        "direction_norm": cd.direction_norm,
        "heldout_auroc": cd.heldout_auroc,
        "projection_drop_fraction": er.projection_drop_fraction,
        "target_kl": er.target_kl,
        "target_js": er.target_js,
        "collateral_kl": er.collateral_kl,
        "collateral_js": er.collateral_js,
        "selectivity_ratio": er.selectivity_ratio,
        "control_target_kls": er.control_target_kls,
        "control_collateral_kls": er.control_collateral_kls,
        "p_target_kl": er.p_target_kl,
        "p_collateral_kl": er.p_collateral_kl,
        "p_selectivity": er.p_selectivity,
        "direction": cd.to_dict(),
        "erasure": er.to_dict(),
        "compile_check": None if eq is None else eq.to_dict(),
        "warnings": warnings,
        "caveat": er.caveat,
    }
    _emit(args, payload, "\n".join(lines))
    if eq is not None and not (eq.equal and eq.restored):
        print(
            f"assay erase: compile check FAILED ({'logits differ' if not eq.equal else 'weights not restored'})",
            file=sys.stderr,
        )
        return 1
    return 0


# ============================================================================ 12. trajectory
def _cmd_trajectory(args: argparse.Namespace) -> int:
    from assay.analysis import trajectory as TR

    spec = _read_recipe(args.recipe) if args.recipe else None
    if args.tuned_lens:
        if spec is not None:
            raise CLIError("--tuned-lens cannot be combined with --recipe")
        if args.token_grid:
            raise CLIError("--tuned-lens cannot be combined with --token-grid")
        h = _load(args)
        texts = [t for t in (args.text or []) if t.strip()] or None
        r = TR.trace_tuned_lens_trajectory(
            h,
            texts,
            ridge_alpha=args.ridge_alpha,
            n_perm=args.n_perm,
            seed=args.seed,
            chunk_rows=args.chunk_rows,
        )
        lines = [
            f"Tuned Lens trajectory on {_model_label(args, h)} (alpha={r.ridge_alpha:g}, "
            f"train {r.n_train_tokens} tok / eval {r.n_eval_tokens} tok, mean KL red={r.mean_kl_reduction:+.4g}):"
        ]
        for ls in r.layers:
            lines.append(
                f"  L{ls.layer:<3} raw_KL={ls.raw_kl_to_final:.4g}  tuned_KL={ls.tuned_kl_to_final:.4g}  "
                f"red={ls.kl_reduction:+.4g}  top1 {ls.raw_top1_agree:.1%}->{ls.tuned_top1_agree:.1%}  "
                f"p={_f(ls.p_kl_reduction, '.3g')}  p_holm={_f(ls.p_kl_reduction_holm, '.3g')}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        payload = r.to_dict()
        payload.pop("geometry_mode", None)
        payload["kind"] = "trajectory"
        payload["trajectory_mode"] = "tuned_lens"
        _emit(args, payload, "\n".join(lines))
        return 0

    h = _load(args)
    if spec is not None:
        _warn_mismatch(args, spec.model, h)

    if args.token_grid:
        txts = [t for t in (args.text or []) if t.strip()]
        text = txts[0] if txts else "The quick brown fox jumps over the lazy dog."
        r = TR.token_logit_lens_grid(h, text, max_tokens=args.max_tokens, recipe=spec, chunk_rows=args.chunk_rows)
        lines = [
            f"Token logit-lens grid on {_model_label(args, h)} ({r.n_layers} layers x {r.n_tokens} tokens"
            f"{f', recipe {r.recipe.canonical_str}' if r.recipe is not None else ''}):",
            "  tokens: " + " | ".join(repr(t) for t in r.tokens[:16]),
        ]
        for row in r.grid:
            summary = " ".join(f"{c.top1_token!r}({c.top1_prob:.2f})" for c in row[:8])
            lines.append(f"  L{row[0].layer:<3} {summary}")
        lines += ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    texts = [t for t in (args.text or []) if t.strip()] or None
    if spec is not None:
        r = TR.compare_steered_trajectory(h, texts, spec, chunk_rows=args.chunk_rows)
        lines = [
            f"Steered logit-lens trajectory for {r.recipe.canonical_str} on {_model_label(args, h)} "
            f"({r.n_passages} passage(s), {r.n_positions} positions):",
            f"  causality barrier (< L{r.min_edited_layer}): {'PASS' if r.causality_barrier_ok else 'FAIL'} "
            f"(max pre-edit KL {r.max_pre_edit_kl:.3e}, max resid diff {r.max_pre_edit_resid_diff:.3e})",
        ]
        for pt in r.layer_stats:
            lines.append(
                f"  L{pt.layer:<3} KL={pt.kl_clean_to_steered:.4g}  JS={pt.js_clean_to_steered:.4g}  "
                f"dH={pt.delta_entropy:+.4g}  dNLL={pt.delta_nll:+.4g}  flip={pt.top1_flip_rate:.1%}  "
                f"||dr||={pt.resid_l2_diff:.4g}"
            )
        lines += ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        if not r.causality_barrier_ok:
            print("assay trajectory: causality barrier FAILED", file=sys.stderr)
            return 1
        return 0

    r = TR.trace_logit_trajectory(h, texts, chunk_rows=args.chunk_rows)
    lines = [
        f"Logit-lens trajectory on {_model_label(args, h)} ({r.n_layers} layers, {r.n_passages} passage(s), "
        f"{r.n_positions} positions):"
    ]
    for pt in r.layer_stats:
        lines.append(
            f"  L{pt.layer:<3} NLL={pt.nll:.4f}  H={pt.entropy:.4f}  KL->final={pt.kl_to_final:.4g}  "
            f"JS->final={pt.js_to_final:.4g}  top1_agree={pt.top1_agreement_with_final:.1%}  "
            f"||r||={pt.median_resid_norm:.4g}"
        )
    lines += ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0


# ============================================================================ 12b. patch
def _read_patch_prompts_json(path: str, *, need_corrupt: bool) -> tuple[list[str], list[str], list[Any], list[Any]]:
    from assay.core.prereg import _no_duplicate_object_pairs

    raw_text = _read_text_file(path, "--prompts-json")
    try:
        data = json.loads(
            raw_text,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite number {c} in JSON")),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
    except (json.JSONDecodeError, ValueError) as e:
        raise CLIError(f"--prompts-json {path}: invalid JSON ({e})") from None
    if not isinstance(data, dict):
        raise CLIError(f"--prompts-json {path}: expected a JSON object")

    if "pairs" in data:
        pairs = data["pairs"]
        if not isinstance(pairs, list) or not pairs:
            raise CLIError(f'--prompts-json {path}: "pairs" must be a non-empty list of objects')
        clean, corrupt, targets, foils = [], [], [], []
        for idx, item in enumerate(pairs):
            if not isinstance(item, dict):
                raise CLIError(f"--prompts-json {path}: pairs[{idx}] must be an object")
            c_val = item.get("clean", item.get("prompt"))
            k_val = item.get("corrupt", c_val if not need_corrupt else None)
            t_val = item.get("target")
            f_val = item.get("foil")
            if not isinstance(c_val, str) or not c_val.strip():
                raise CLIError(f"--prompts-json {path}: pairs[{idx}].clean must be a non-empty string")
            if need_corrupt and (not isinstance(k_val, str) or not k_val.strip()):
                raise CLIError(f"--prompts-json {path}: pairs[{idx}].corrupt must be a non-empty string")
            if t_val is None or f_val is None:
                raise CLIError(f"--prompts-json {path}: pairs[{idx}] needs target and foil")
            clean.append(c_val)
            corrupt.append(k_val if isinstance(k_val, str) else c_val)
            targets.append(t_val)
            foils.append(f_val)
        return clean, corrupt, targets, foils

    clean = data.get("clean_prompts", data.get("clean", data.get("prompts")))
    corrupt = data.get("corrupt_prompts", data.get("corrupt"))
    targets = data.get("targets", data.get("target_tokens"))
    foils = data.get("foils", data.get("foil_tokens"))
    if not isinstance(clean, list) or not clean or not all(isinstance(x, str) and x.strip() for x in clean):
        raise CLIError(f'--prompts-json {path}: needs a non-empty "clean_prompts" list of strings')
    if corrupt is None and not need_corrupt:
        corrupt = list(clean)
    if not isinstance(corrupt, list) or len(corrupt) != len(clean) or not all(
        isinstance(x, str) and x.strip() for x in corrupt
    ):
        raise CLIError(f'--prompts-json {path}: "corrupt_prompts" must be a string list matching clean_prompts length')
    if not isinstance(targets, list) or not isinstance(foils, list) or len(targets) != len(clean) or len(foils) != len(clean):
        raise CLIError(f'--prompts-json {path}: "targets" and "foils" must be lists matching clean_prompts length')
    return clean, corrupt, targets, foils


def _cmd_patch(args: argparse.Namespace) -> int:
    from assay.analysis import patching as PA

    if args.preset and args.prompts_json:
        raise CLIError("give either --preset or --prompts-json, not both")
    if args.mode in ("circuit", "mediators") and not (0.0 < args.train_frac < 1.0):
        raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
    if args.compile_check and args.mode != "circuit":
        raise CLIError("--compile-check is supported with --mode circuit")

    if args.prompts_json:
        clean, corrupt, targets, foils = _read_patch_prompts_json(
            args.prompts_json, need_corrupt=(args.mode != "dla")
        )
        preset_name = "custom"
    else:
        preset_key = args.preset or "ioi"
        suite = PA.get_patching_preset(preset_key)
        clean = suite["clean_prompts"]
        corrupt = suite["corrupt_prompts"]
        targets = suite["targets"]
        foils = suite["foils"]
        preset_name = suite["name"]

    h = _load(args)
    layers = args.layer or None

    if args.mode == "dla":
        r = PA.direct_logit_attribution(h, clean, targets, foils, top_k=args.k_heads, preset=preset_name)
        lines = [
            f"Direct Logit Attribution on {_model_label(args, h)} ({r.n_prompts} prompt(s), preset={r.preset}):",
            f"  exact logit diff {r.exact_logit_diff:+.4g}, reconstructed {r.reconstructed_logit_diff:+.4g} "
            f"(max |logit err| {r.reconstruction_max_abs_err:.3e}, max |resid err| "
            f"{r.residual_reconstruction_max_abs_err:.3e})",
            f"  embed {r.embed_attribution:+.4g}, bias {r.bias_attribution:+.4g}",
            "  top positive heads: " + ", ".join(f"{e.ref} ({e.attribution:+.3g})" for e in r.top_positive_heads[:6]),
            "  top negative heads: " + ", ".join(f"{e.ref} ({e.attribution:+.3g})" for e in r.top_negative_heads[:6]),
        ] + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    if args.mode in ("denoise", "noise"):
        r = PA.activation_patching(
            h,
            clean,
            corrupt,
            targets,
            foils,
            mode=args.mode,
            granularity=args.granularity,
            layers=layers,
            positions=args.positions,
            top_k=args.k_heads,
            n_controls=args.n_controls,
            seed=args.seed,
            preset=preset_name,
        )
        rank_s = "n/a" if r.max_stat_rank is None else f"{r.max_stat_rank}/{r.n_controls + 1}"
        lines = [
            f"Activation patching ({r.patch_mode}, {r.granularity}, pos={r.effective_positions}, "
            f"inference={r.inference_mode}) on {_model_label(args, h)} ({r.n_prompts} pair(s), preset={r.preset}):",
            f"  baseline: clean {r.clean_logit_diff:+.4g}, corrupt {r.corrupt_logit_diff:+.4g}, "
            f"gap {r.baseline_gap:+.4g}, KL {r.baseline_kl:.4g}",
            f"  top unit: {r.max_stat_ref} effect={r.max_stat_score:+.4g} "
            f"(rank {rank_s}, p={_f(r.max_stat_p, '.3g')}, p_holm={_f(r.max_stat_p_holm, '.3g')}, "
            f"null={r.null_scope})",
        ]
        for c in r.top_components[:6]:
            lines.append(
                f"    {c.ref:<10} effect={c.effect_score:+.4g}  rec={_f(c.logit_diff_recovery, '+.3f')}  "
                f"kl_rec={_f(c.kl_recovery, '+.3f')}  p={_f(c.p_raw, '.3g')}  p_holm={_f(c.p_holm, '.3g')}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    if args.mode == "atp":
        r = PA.attribution_patching(
            h,
            clean,
            corrupt,
            targets,
            foils,
            mode="denoise",
            layers=layers,
            positions=args.positions,
            verify_top_k=args.verify_top_k,
            n_controls=args.n_controls,
            seed=args.seed,
            preset=preset_name,
        )
        lines = [
            f"Attribution Patching (AtP, pos={r.effective_positions}) on {_model_label(args, h)} "
            f"({r.n_prompts} pair(s), preset={r.preset}):",
            f"  faithfulness: Spearman rho={_f(r.faithfulness_spearman_rho, '+.3f')}, "
            f"Pearson r={_f(r.faithfulness_pearson_r, '+.3f')}, max |err|={r.faithfulness_max_abs_err:.3e} "
            f"({'PASS' if r.faithfulness_passed else 'LOW'})",
        ]
        for e in r.top_heads[:6]:
            lines.append(
                f"    {e.ref:<10} atp={e.atp_delta:+.4g}  causal={e.causal_delta:+.4g}  err={e.abs_error:.3e}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    if args.mode == "mediators":
        explicit_heads = None
        if args.heads:
            raw_heads = [tok.strip() for item in args.heads for tok in item.split(",") if tok.strip()]
            explicit_heads = raw_heads
        r = PA.mediator_interaction_audit(
            h,
            clean,
            corrupt,
            targets,
            foils,
            heads=explicit_heads,
            k_heads=args.k_heads,
            mode=args.direction,
            train_frac=args.train_frac,
            discovery=args.discovery,
            layers=layers,
            positions=args.positions,
            n_controls=args.n_controls,
            seed=args.seed,
            preset=preset_name,
        )
        heads_s = ", ".join(e.ref for e in r.candidate_heads)
        lines = [
            f"Mediator interaction audit ({r.direction}, {r.discovery}, k={r.k_heads}) on {_model_label(args, h)} "
            f"({r.n_train} TRAIN / {r.n_eval} EVAL, preset={r.preset}):",
            f"  heads:          {heads_s}",
            f"  joint effect:   {r.joint_effect:+.4g} (95% CI [{r.joint_effect_ci_95[0]:+.4g}, {r.joint_effect_ci_95[1]:+.4g}])",
            f"  sum marginals:  {r.sum_of_marginals:+.4g}  surplus {r.interaction_surplus:+.4g}  "
            f"ratio {_f(r.additivity_ratio, '.3f')}  regime={r.interaction_regime}",
            f"  |surplus| null: rank {r.rank_interaction}/{r.n_controls + 1}, p={_f(r.p_interaction, '.3g')}; "
            f"backup pairs={r.n_backup_pairs}/{len(r.pair_matrix)}",
        ]
        for pair in r.pair_matrix[:12]:
            lines.append(
                f"    {pair.ref_a} -> {pair.ref_b}: dB={pair.delta_b_marginal:+.4g}  "
                f"dB|!A={pair.delta_b_given_not_a:+.4g}  amp={pair.backup_amplification:+.4g}"
                f"{'  [BACKUP]' if pair.backup_detected else ''}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    # circuit mode (default)
    r = PA.discover_and_verify_circuit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        k_heads=args.k_heads,
        train_frac=args.train_frac,
        discovery=args.discovery,
        layers=layers,
        positions=args.positions,
        n_controls=args.n_controls,
        seed=args.seed,
        compile_check=args.compile_check,
        preset=preset_name,
    )
    heads_s = ", ".join(e.ref for e in r.circuit_heads)
    lines = [
        f"Circuit discovery ({r.discovery}, k={r.k_heads}) on {_model_label(args, h)} "
        f"({r.n_train} TRAIN / {r.n_eval} EVAL, preset={r.preset}):",
        f"  discovered circuit: {heads_s} (cardinality {r.layer_cardinality})",
        f"  EVAL sufficiency:   recovery {_f(r.eval_sufficiency_recovery, '+.3f')} "
        f"(95% CI [{r.eval_sufficiency_ci_95[0]:+.3f}, {r.eval_sufficiency_ci_95[1]:+.3f}], "
        f"rank {r.rank_sufficiency}/{r.n_controls + 1}, p={_f(r.p_sufficiency, '.3g')})",
        f"  EVAL necessity:     drop {_f(r.eval_necessity_drop, '+.3f')} "
        f"(95% CI [{r.eval_necessity_ci_95[0]:+.3f}, {r.eval_necessity_ci_95[1]:+.3f}], "
        f"rank {r.rank_necessity}/{r.n_controls + 1}, p={_f(r.p_necessity, '.3g')})",
    ]
    if r.compile_check is not None:
        cc = r.compile_check
        lines.append(
            f"  compile check:      o_proj hook == compiled weights {'YES' if cc.equal else 'NO'} "
            f"(max |diff| {cc.max_abs_diff:.3e}, tol {cc.tolerance:g}); "
            f"weights restored {'YES' if cc.restored else 'NO'}"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    if r.compile_check is not None and not (r.compile_check.equal and r.compile_check.restored):
        print(
            f"assay patch: compile check FAILED ({'logits differ' if not r.compile_check.equal else 'weights not restored'})",
            file=sys.stderr,
        )
        return 1
    return 0


# ============================================================================ 12c. features
def _cmd_features(args: argparse.Namespace) -> int:
    from assay.analysis import features as FT

    if not (0.0 < args.train_frac < 1.0):
        raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
    inline = getattr(args, "inline_contrast", None)  # (pos, neg): workbench sends prompts, never file paths
    if args.preset and (args.pos_file or args.neg_file or inline is not None):
        raise CLIError("give either --preset or --pos-file/--neg-file, not both")
    if inline is not None and (args.pos_file or args.neg_file):
        raise CLIError("inline prompts cannot be combined with --pos-file/--neg-file")
    if bool(args.pos_file) != bool(args.neg_file):
        raise CLIError("--pos-file and --neg-file go together")

    n_controls = (79 if args.mode == "lrh" else 19) if args.n_controls is None else args.n_controls
    n_perm = 99 if args.n_perm is None else args.n_perm
    h = _load(args)

    if args.mode == "sae":
        if inline is not None or args.preset or args.pos_file or args.neg_file:
            raise CLIError("--preset / --pos-file / --neg-file are only valid in lrh or compare mode")
        if not args.sae:
            raise CLIError("--mode sae requires --sae PATH or --sae tiny")
        if args.sae.strip().lower() == "tiny":
            layer_i = args.layer if args.layer is not None else min(1, h.n_layers - 1)
            sae = FT.tiny_sae(h, layer=layer_i, seed=args.seed)
        else:
            sae = FT.load_sae(args.sae, layer=args.layer)
        target_texts = _texts(args)[:6] if not args.text else [t for t in args.text if t.strip()]
        sae_pos = "all" if args.position == "all" else "last"
        r = FT.audit_sae_feature(
            h,
            sae,
            feature_idx=args.feature_idx,
            target_texts=target_texts,
            dose=args.dose,
            n_controls=n_controls,
            n_mixtures=args.n_mixtures,
            seed=args.seed,
            position=sae_pos,
        )
        lines = [
            f"SAE feature audit L{r.layer} F{r.feature_idx} ({r.sae_activation}, d_sae={r.sae_d_sae}) on "
            f"{_model_label(args, h)}:",
            f"  recon:   L0={r.mean_l0:.2f}  R^2={r.explained_variance_r2:+.3f}  recon_KL={r.recon_kl:.4g}  "
            f"max_sibling={r.max_sibling_cosine:.3f} (warn={r.absorption_warning})",
            f"  ablate:  target_KL={r.ablation_target_kl:.4g} (p={r.p_ablation_kl:.3g}, holm={r.p_ablation_kl_holm:.3g})  "
            f"sel={r.ablation_selectivity:.3g} (p={r.p_ablation_selectivity:.3g})  err_id={r.error_term_identity_max_diff:.2e}",
            f"  steer:   target_KL={r.steering_target_kl:.4g} (p_sae={r.p_steer_random_features:.3g}, "
            f"p_haar={r.p_steer_haar_directions:.3g})",
            f"  align:   max_mlp_cos={r.max_mlp_cosine:.3f}  eta_u={r.eta_u:.3f}",
        ] + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    layer_i = args.layer if args.layer is not None else min(1, h.n_layers - 1)
    lrh_pos = "mean" if args.position == "mean" else "last"

    if args.mode == "lrh":
        if inline is not None or args.pos_file:
            pos_t, neg_t = (
                inline
                if inline is not None
                else (_read_lines(args.pos_file, "--pos-file"), _read_lines(args.neg_file, "--neg-file"))
            )
            r = FT.audit_linear_representation(
                h,
                layer_i,
                pos_texts=pos_t,
                neg_texts=neg_t,
                dose=args.dose,
                n_controls=n_controls,
                n_perm=n_perm,
                train_frac=args.train_frac,
                seed=args.seed,
                position=lrh_pos,
            )
        else:
            preset_key = args.preset or "factual_vs_math"
            if preset_key not in FT.LRH_PRESETS:
                raise CLIError(f"--mode lrh supports presets {tuple(FT.LRH_PRESETS)}, got {preset_key!r}")
            r = FT.audit_linear_representation(
                h,
                layer_i,
                preset=preset_key,
                dose=args.dose,
                n_controls=n_controls,
                n_perm=n_perm,
                train_frac=args.train_frac,
                seed=args.seed,
                position=lrh_pos,
            )
        vm = r.verdict_matrix
        lines = [
            f"4-Axis LRH audit at L{r.layer} on {_model_label(args, h)} ({r.preset}, {r.position}, dose={r.dose:g}):",
            f"  READ:           AUROC={r.read_auroc:.3f}  d={r.read_cohens_d:+.3f}  p={r.p_read:.3g}  holm={r.p_read_holm:.3g}  pass={vm['read_passes']}",
            f"  ERASE:          drop={r.erase_proj_drop:.1%}  KL={r.erase_target_kl:.4g}  sel={r.erase_selectivity:.3g}  "
            f"p_t={r.p_erase_target:.3g}  p_sel={r.p_erase_selectivity:.3g}  pass={vm['erase_passes']}",
            f"  STEER:          mean_KL={r.steer_mean_kl:.4g}  JS={r.steer_bidirectional_js:.4g}  mono={r.steer_monotonic}  "
            f"p_kl={r.p_steer_kl:.3g}  p_sh={r.p_steer_shift:.3g}  pass={vm['steer_passes']}",
            f"  CROSS-TEMPLATE: cos={_f(r.cross_template_cosine, '+.3f')}  A->B={_f(r.transfer_auroc_a_to_b, '.3f')}  "
            f"B->A={_f(r.transfer_auroc_b_to_a, '.3f')}  pass={vm['cross_template_passes']}",
            f"  dissociation:   {r.lrh_dissociation}",
        ] + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    # compare (4-way basis showdown)
    sae_obj = None
    if args.sae:
        if args.sae.strip().lower() == "tiny":
            sae_obj = FT.tiny_sae(h, layer=layer_i, seed=args.seed)
        else:
            sae_obj = FT.load_sae(args.sae, layer=layer_i)
    if inline is not None or args.pos_file:
        pos_t, neg_t = (
            inline
            if inline is not None
            else (_read_lines(args.pos_file, "--pos-file"), _read_lines(args.neg_file, "--neg-file"))
        )
        r = FT.compare_concept_bases(
            h,
            layer_i,
            sae=sae_obj,
            preset=None,
            pos_texts=pos_t,
            neg_texts=neg_t,
            n_ica_components=args.n_ica,
            n_controls=n_controls,
            dose=args.dose,
            train_frac=args.train_frac,
            seed=args.seed,
            position=lrh_pos,
        )
    else:
        r = FT.compare_concept_bases(
            h,
            layer_i,
            sae=sae_obj,
            preset=args.preset or "factual_vs_math",
            n_ica_components=args.n_ica,
            n_controls=n_controls,
            dose=args.dose,
            train_frac=args.train_frac,
            seed=args.seed,
            position=lrh_pos,
        )
    lines = [
        f"Concept-basis showdown at L{r.layer} on {_model_label(args, h)} ({r.preset}, "
        f"{r.n_pos_train}+{r.n_neg_train} TRAIN / {r.n_pos_eval}+{r.n_neg_eval} EVAL):",
    ]
    for b in r.bases:
        lines.append(
            f"  {b.basis:<18} ({b.selection_info:<20}) AUROC={b.heldout_auroc:.3f}  "
            f"er_sel={b.erasure_selectivity:.3g} (p={b.p_erasure_selectivity:.3g})  "
            f"st_KL={b.steering_kl:.4g} (p={b.p_steering_kl:.3g})"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0


# ============================================================================ 12d. geometry
def _cmd_geometry(args: argparse.Namespace) -> int:
    from assay.analysis import geometry as GE

    texts = [t for t in (args.text or []) if t.strip()] or None
    if args.mode == "spectrum":
        if args.target:
            raise CLIError("--target is only valid with --mode align")
        h = _load(args)
        r = GE.layer_spectral_profile(h, texts=texts, skip_bos=not args.include_bos)
        lines = [
            f"Layerwise spectral & anisotropy profile on {_model_label(args, h)} "
            f"({r.n_layers} layers, {r.n_passages} passage(s), {r.n_tokens} tokens):"
        ]
        for ls in r.layers:
            lines.append(
                f"  L{ls.layer:<3} eff_rank={ls.effective_rank:6.2f}  stable={ls.stable_rank:5.2f}  "
                f"PR={ls.participation_ratio:5.2f}  top1={ls.top1_variance_share:.1%}  "
                f"cos={ls.mean_pairwise_cosine:+.3f}  ||r||={ls.median_resid_norm:.4g}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    if args.mode == "align":
        h_base, h_target = _load_pair(args)
        r = GE.representation_alignment_matrix(
            h_base,
            h_target,
            texts=texts,
            n_perm=args.n_perm,
            seed=args.seed,
            skip_bos=not args.include_bos,
            include_procrustes=not args.no_procrustes,
        )
        lines = [
            f"Representation alignment: {r.model_base} ({r.n_layers_base}L) x {r.model_target} ({r.n_layers_target}L) "
            f"({r.n_passages} passage(s), {r.n_tokens} tokens, {r.n_perm} perms):"
        ]
        for L in range(len(r.diag_debiased_cka)):
            proc_s = (
                f"  R_rot={_f(r.diag_procrustes_r_rot[L], '+.3f')}"
                if r.diag_procrustes_r_rot is not None
                else ""
            )
            lines.append(
                f"  L{L:<3} CKA_u={_f(r.diag_debiased_cka[L], '+.4f')}  CKA_b={_f(r.diag_biased_cka[L], '+.4f')}  "
                f"peak=L{r.peak_target_layer[L]} (shift={r.depth_shifts[L]})  "
                f"p={_f(r.p_diag_cka[L], '.3g')}  holm={_f(r.p_diag_cka_holm[L], '.3g')}{proc_s}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

    # tuned-lens
    if args.target:
        raise CLIError("--target is only valid with --mode align")
    h = _load(args)
    r = GE.evaluate_tuned_lens(
        h,
        eval_texts=texts,
        ridge_alpha=args.ridge_alpha,
        n_perm=args.n_perm,
        seed=args.seed,
        skip_bos=not args.include_bos,
        chunk_rows=args.chunk_rows,
    )
    lines = [
        f"Closed-form Tuned Lens on {_model_label(args, h)} (alpha={r.ridge_alpha:g}, "
        f"train {r.n_train_tokens} tok / eval {r.n_eval_tokens} tok, mean KL red={r.mean_kl_reduction:+.4g}):"
    ]
    for ls in r.layers:
        lines.append(
            f"  L{ls.layer:<3} raw_KL={ls.raw_kl_to_final:.4g}  tuned_KL={ls.tuned_kl_to_final:.4g}  "
            f"red={ls.kl_reduction:+.4g}  top1 {ls.raw_top1_agree:.1%}->{ls.tuned_top1_agree:.1%}  "
            f"p={_f(ls.p_kl_reduction, '.3g')}  holm={_f(ls.p_kl_reduction_holm, '.3g')}"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0


# ============================================================================ 13. report
def _cmd_report(args: argparse.Namespace) -> int:
    from assay.analysis.report import render_html_report, render_markdown_report
    from assay.core.norms import _atomic_write_text

    p = Path(args.input)
    if not p.is_file():
        raise CLIError(f"input file not found: {args.input}")
    try:
        rendered = (
            render_html_report(p, title=args.title)
            if args.format == "html"
            else render_markdown_report(p, title=args.title)
        )
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        raise CLIError(str(e)) from None
    if args.out:
        _atomic_write_text(Path(args.out), rendered)
        print(f"Saved {args.out}")
    else:
        print(rendered, end="")
    return 0


# ============================================================================ 14. compare
def _cmd_compare(args: argparse.Namespace) -> int:
    from assay.analysis.compare import compare_runs

    pa, pb = Path(args.run_a), Path(args.run_b)
    if not pa.is_file():
        raise CLIError(f"file not found: {args.run_a}")
    if not pb.is_file():
        raise CLIError(f"file not found: {args.run_b}")
    try:
        comp = compare_runs(
            pa,
            pb,
            label_a=args.label_a or pa.name,
            label_b=args.label_b or pb.name,
            rtol=args.rtol,
            atol=args.atol,
        )
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        raise CLIError(str(e)) from None

    lines = [
        f"Compare {comp.compared_kind}: {comp.label_a} vs {comp.label_b}",
        f"  exact_match: {'YES' if comp.exact_match else 'NO'}  "
        f"numeric_match: {'YES' if comp.numeric_match else 'NO'}  "
        f"metrics: {comp.n_metrics_compared}  max |delta|: {comp.max_abs_delta:.3e}  "
        f"sign_changes: {comp.n_sign_changes}  verdict_changes: {comp.n_verdict_changes}",
    ]
    for s in comp.setting_diffs[:10]:
        lines.append(f"  setting diff {s.field}: {s.a!r} -> {s.b!r}")
    for v in comp.verdict_changes[:10]:
        lines.append(f"  verdict diff {v.field}: {v.a!r} -> {v.b!r}")
    for m in comp.metric_diffs[:10]:
        if not m.within_tol or comp.exact_match:
            lines.append(f"  metric {m.name}: {m.a:.6g} -> {m.b:.6g} (delta {m.delta:+.3e})")
    lines += ["", comp.caveat]
    _emit(args, comp, "\n".join(lines))
    return 0


# ============================================================================ 15. info
def _cmd_info(args: argparse.Namespace) -> int:
    from assay.core.registry import FAMILIES, FAMILY_ALIASES
    from assay.core.testing import TINY_FAMILIES, tiny_model

    if args.list_families:
        rows = [
            {
                "name": name,
                "gated": spec.gated,
                "conv1d": spec.conv1d,
                "parallel_residual": spec.parallel_residual,
                "post_mlp_norm_attr": spec.post_mlp_norm_attr,
                "down_attr": spec.down_attr,
                "up_attr": spec.up_attr,
                "gate_attr": spec.gate_attr,
                "tiny_supported": name in TINY_FAMILIES,
            }
            for name, spec in sorted(FAMILIES.items())
        ]
        payload = {"kind": "info", "families": rows, "aliases": dict(sorted(FAMILY_ALIASES.items()))}
        lines = [f"Registered assay model families ({len(rows)}; {len(TINY_FAMILIES)} offline tiny fixtures):"]
        for r in rows:
            flags = [
                "gated" if r["gated"] else "non-gated",
                "conv1d" if r["conv1d"] else "linear",
                "post-mlp-norm" if r["post_mlp_norm_attr"] else "plain-mlp",
                "tiny" if r["tiny_supported"] else "no-tiny",
            ]
            lines.append(f"  {r['name']:<10} down={r['down_attr']:<13} ({', '.join(flags)})")
        _emit(args, payload, "\n".join(lines))
        return 0

    if args.tiny:
        fam = "qwen3"
        if args.family is not None:
            fam = FAMILY_ALIASES.get(args.family.lower(), args.family.lower())
            if fam not in TINY_FAMILIES:
                raise CLIError(f"unknown tiny family {args.family!r}; available tiny families: {list(TINY_FAMILIES)}")
        h = tiny_model(fam, n_layers=4, d_model=64, d_mlp=256)
    else:
        h = _load(args)

    summary = h.summary()
    sp = h.adapter.spec
    payload = {
        "kind": "info",
        **summary,
        "layers_path": h.adapter.layers_path,
        "mlp_attr": sp.mlp_attr,
        "down_attr": sp.down_attr,
        "up_attr": sp.up_attr,
        "gate_attr": sp.gate_attr,
        "post_mlp_norm_attr": sp.post_mlp_norm_attr,
        "conv1d": sp.conv1d,
        "logit_softcap": h.adapter.logit_softcap,
        "down_proj_has_bias": h.adapter.b_down(0) is not None,
        "registered_families": sorted(FAMILIES),
        "tiny_families": list(TINY_FAMILIES),
    }
    lines = [
        f"Model info: {summary['name']} ({summary['family']}, {summary['dtype']} on {summary['device']})",
        f"  shape:      {summary['n_layers']} layers, d_model={summary['d_model']}, d_mlp={summary['d_mlp']}, "
        f"vocab={summary['vocab_size']}",
        f"  parameters: {summary['n_params']:,} ({summary['ram_mb']:.2f} MiB)",
        f"  MLP:        gated={summary['gated']}, conv1d={sp.conv1d}, down_attr={sp.down_attr}, "
        f"has_bias={payload['down_proj_has_bias']}, post_mlp_norm={summary['has_post_mlp_norm']}",
        f"  residual:   parallel={summary['parallel_residual']}, tied_embeddings={summary['tied_embeddings']}, "
        f"loop_steps={summary['loop_steps']}, softcap={payload['logit_softcap']}",
        f"  adapter:    layers={h.adapter.layers_path}",
    ]
    _emit(args, payload, "\n".join(lines))
    return 0


# ============================================================================ 16. doctor & cache
def _pkg_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    import torch

    from assay import __version__
    from assay.core.model import default_hf_home, default_hub_cache
    from assay.core.norms import cache_dir
    from assay.core.ram import available_gb, cgroup_limit_gb, host_total_gb, ram_gb
    from assay.core.registry import FAMILIES
    from assay.core.testing import TINY_FAMILIES

    required = ("torch", "transformers", "numpy", "safetensors", "huggingface_hub")
    deps = {pkg: _pkg_version(pkg) for pkg in required}
    cdir = cache_dir()
    hcache = Path(default_hub_cache())
    ram = {
        "budget_gb": ram_gb(),
        "host_total_gb": host_total_gb(),
        "available_gb": available_gb(),
        "cgroup_limit_gb": cgroup_limit_gb(),
    }
    env_vars = {
        k: os.environ.get(k)
        for k in (
            "ASSAY_CACHE_DIR",
            "ASSAY_HF_HOME",
            "ASSAY_RAM_GB",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    }
    ok = all(deps[k] is not None for k in required)
    payload = {
        "kind": "doctor",
        "ok": ok,
        "assay_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": deps,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "ram": ram,
        "cache": {
            "assay_cache_dir": str(cdir),
            "assay_cache_exists": cdir.is_dir(),
            "hf_home": default_hf_home(),
            "hf_hub_cache": str(hcache),
            "hf_hub_cache_exists": hcache.is_dir(),
        },
        "families": {
            "count": len(FAMILIES),
            "registered": sorted(FAMILIES),
            "tiny_count": len(TINY_FAMILIES),
            "tiny": list(TINY_FAMILIES),
        },
        "env": env_vars,
    }
    dep_s = ", ".join(f"{k}={v or 'MISSING'}" for k, v in deps.items())
    lines = [
        f"Assay doctor: {'OK' if ok else 'ISSUES FOUND'} (assay {__version__}, Python {platform.python_version()})",
        f"  platform:     {platform.platform()}",
        f"  dependencies: {dep_s}",
        f"  cuda:         {'available' if payload['torch_cuda_available'] else 'unavailable (CPU mode)'}",
        f"  RAM:          budget {ram['budget_gb']:.2f} GB "
        f"(total {_f(ram['host_total_gb'], '.2f')} GB, available {_f(ram['available_gb'], '.2f')} GB)",
        f"  cache dir:    {cdir} ({'exists' if cdir.is_dir() else 'not created yet'})",
        f"  HF hub cache: {hcache} ({'exists' if hcache.is_dir() else 'not created yet'})",
        f"  families:     {len(FAMILIES)} registered ({len(TINY_FAMILIES)} offline tiny fixtures)",
    ]
    _emit(args, payload, "\n".join(lines))
    return 0 if ok else 1


_KNOWN_CACHE_SUBDIRS: tuple[str, ...] = ("resid_norms", "corpus")


def _is_link_or_junction(p: Path) -> bool:
    if p.is_symlink():
        return True
    is_junc = getattr(p, "is_junction", None)
    if callable(is_junc):
        try:
            if is_junc():
                return True
        except OSError:
            pass
    if os.name == "nt":
        try:
            st = os.lstat(p)
            return bool(getattr(st, "st_file_attributes", 0) & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
        except OSError:
            return False
    return False


def _cache_inventory(root: Path) -> dict[str, Any]:
    if not root.exists() or not root.is_dir() or _is_link_or_junction(root):
        return {
            "cache_dir": str(root),
            "exists": root.is_dir() and not _is_link_or_junction(root),
            "n_files": 0,
            "total_bytes": 0,
            "total_mb": 0.0,
            "subdirs": {},
        }
    resolved = root.resolve()
    n_files = 0
    total_bytes = 0
    subdirs: dict[str, dict[str, int]] = {}
    for bucket in _KNOWN_CACHE_SUBDIRS:
        sub_root = resolved / bucket
        if not sub_root.exists() or not sub_root.is_dir() or _is_link_or_junction(sub_root):
            continue
        sub_resolved = sub_root.resolve()
        if not sub_resolved.is_relative_to(resolved):
            continue
        for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=True, followlinks=False):
            dp = Path(dirpath)
            if not dp.resolve().is_relative_to(sub_resolved):
                dirnames[:] = []
                continue
            dirnames[:] = [dn for dn in dirnames if not _is_link_or_junction(dp / dn)]
            for fn in filenames:
                fp = dp / fn
                if _is_link_or_junction(fp):
                    continue
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                n_files += 1
                total_bytes += sz
                b = subdirs.setdefault(bucket, {"n_files": 0, "bytes": 0})
                b["n_files"] += 1
                b["bytes"] += sz
    return {
        "cache_dir": str(resolved),
        "exists": True,
        "n_files": n_files,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024.0 * 1024.0),
        "subdirs": dict(sorted(subdirs.items())),
    }


def _cmd_cache(args: argparse.Namespace) -> int:
    from assay.core.norms import cache_dir

    raw_root = cache_dir()
    if args.subaction == "status":
        inv = _cache_inventory(raw_root)
        payload = {"kind": "cache_status", **inv}
        lines = [
            f"Assay cache: {inv['cache_dir']} ({'exists' if inv['exists'] else 'empty / not created'})",
            f"  files: {inv['n_files']}  size: {inv['total_mb']:.3f} MiB ({inv['total_bytes']:,} bytes)",
        ]
        for sub_name, stats in inv["subdirs"].items():
            lines.append(f"  {sub_name:<16} {stats['n_files']} file(s), {stats['bytes']:,} bytes")
        _emit(args, payload, "\n".join(lines))
        return 0

    # clear: only touch Assay's known cache subdirectories so a misconfigured ASSAY_CACHE_DIR cannot wipe user files.
    if not args.yes:
        raise CLIError("refusing to clear assay cache without --yes")
    if _is_link_or_junction(raw_root):
        raise CLIError(f"refusing to clear symlink/junction cache_dir: {raw_root}")
    resolved = raw_root.resolve()
    home = Path.home().resolve()
    if resolved == resolved.parent or resolved == home:
        raise CLIError(f"refusing to clear unsafe cache_dir path: {resolved}")

    # Preflight every known cache subdirectory before deleting anything so symlink/junction refusals are atomic.
    targets: list[tuple[str, Path]] = []
    if resolved.exists() and resolved.is_dir():
        for name in _KNOWN_CACHE_SUBDIRS:
            sub_root = resolved / name
            if _is_link_or_junction(sub_root):
                raise CLIError(f"refusing to clear symlink/junction cache subdirectory: {sub_root}")
            if not sub_root.exists() or not sub_root.is_dir():
                continue
            sub_resolved = sub_root.resolve()
            if not sub_resolved.is_relative_to(resolved):
                raise CLIError(f"refusing to clear cache subdirectory outside cache_dir: {sub_root}")
            for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=True, followlinks=False):
                dp = Path(dirpath)
                if not dp.resolve().is_relative_to(sub_resolved):
                    raise CLIError(f"refusing to clear cache path outside cache_dir: {dp}")
                for dn in dirnames:
                    sub_p = dp / dn
                    if _is_link_or_junction(sub_p):
                        raise CLIError(f"refusing to clear cache containing symlink/junction: {sub_p}")
                    if not sub_p.resolve().is_relative_to(sub_resolved):
                        raise CLIError(f"refusing to clear cache directory outside cache_dir: {sub_p}")
                for fn in filenames:
                    fp = dp / fn
                    if _is_link_or_junction(fp):
                        raise CLIError(f"refusing to clear cache containing symlink/junction: {fp}")
                    if not fp.resolve().is_relative_to(sub_resolved):
                        raise CLIError(f"refusing to clear cache file outside cache_dir: {fp}")
            targets.append((name, sub_resolved))

    removed_files = 0
    removed_dirs = 0
    removed_bytes = 0
    cleared_subdirs: list[str] = []
    for name, sub_resolved in targets:
        for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=False, followlinks=False):
            dp = Path(dirpath)
            for fn in filenames:
                fp = dp / fn
                try:
                    removed_bytes += fp.stat().st_size
                except OSError:
                    pass
                fp.unlink()
                removed_files += 1
            for dn in dirnames:
                (dp / dn).rmdir()
                removed_dirs += 1
        sub_resolved.rmdir()
        removed_dirs += 1
        cleared_subdirs.append(name)
    payload = {
        "kind": "cache_clear",
        "cache_dir": str(resolved),
        "cleared": True,
        "cleared_subdirs": cleared_subdirs,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "removed_bytes": removed_bytes,
    }
    text = (
        f"Cleared assay cache {resolved}: removed {removed_files} file(s), {removed_dirs} subdir(s) "
        f"({removed_bytes:,} bytes)."
    )
    _emit(args, payload, text)
    return 0


# ============================================================================ 17. prereg
def _parse_threshold_item(raw: str) -> tuple[str, Any]:
    from assay.core.prereg import _no_duplicate_object_pairs

    if "=" not in raw:
        raise CLIError(f"--threshold must have the form KEY=VALUE, got {raw!r}")
    key, val_s = raw.split("=", 1)
    key = key.strip()
    if not key:
        raise CLIError(f"--threshold key is empty in {raw!r}")
    val_stripped = val_s.strip()
    if val_stripped.lower() in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
        raise CLIError(f"--threshold {key!r}: value must be finite, got {val_stripped!r}")
    try:
        val = json.loads(
            val_stripped,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
    except ValueError as e:
        if "non-finite" in str(e) or "duplicate JSON key" in str(e):
            raise CLIError(f"--threshold {key!r}: {e}") from None
        val = val_stripped
    return key, val


def _cmd_prereg(args: argparse.Namespace) -> int:
    from assay.core.prereg import PreregSpec, _no_duplicate_object_pairs, provenance_receipt

    if args.subaction == "create":
        prompts = [p for p in (args.prompt or []) if p.strip()]
        if args.prompts_file:
            prompts.extend(_read_lines(args.prompts_file, "--prompts-file"))
        thresholds: dict[str, Any] = {}
        if args.thresholds_json:
            try:
                raw_t = json.loads(
                    args.thresholds_json,
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")),
                    object_pairs_hook=_no_duplicate_object_pairs,
                )
            except ValueError as e:
                raise CLIError(f"--thresholds-json: {e}") from None
            if not isinstance(raw_t, dict):
                raise CLIError("--thresholds-json must be a JSON object")
            thresholds.update(raw_t)
        for item in args.threshold or []:
            k, v = _parse_threshold_item(item)
            thresholds[k] = v
        from assay.core.prereg import DETERMINISTIC_VERBS, _normalize_mode, _normalize_verb

        try:
            norm_verb = _normalize_verb(args.verb)
            norm_mode = _normalize_mode(args.mode) if args.mode is not None else None
        except ValueError as e:
            raise CLIError(str(e)) from None
        default_zero_verbs = DETERMINISTIC_VERBS | {"scan"}
        is_zero_mode = (
            (norm_verb in default_zero_verbs and norm_mode not in ("contrastive", "tuned_lens"))
            or (norm_verb == "patch" and norm_mode == "dla")
            or (norm_verb == "geometry" and norm_mode == "spectrum")
        )
        n_controls = (0 if is_zero_mode else 19) if args.n_controls is None else args.n_controls
        try:
            spec = PreregSpec(
                verb=norm_verb,
                model=args.model,
                model_revision=args.revision,
                recipe=args.recipe,
                prompts=tuple(prompts),
                thresholds=thresholds,
                n_controls=n_controls,
                seed=args.seed,
                notes=args.notes,
                created_utc=args.created_utc,
                mode=norm_mode,
            )
        except (ValueError, TypeError) as e:
            raise CLIError(str(e)) from None
        payload = spec.to_dict()
        mode_part = f" mode={spec.mode}" if spec.mode is not None else ""
        lines = [
            f"Pre-registration frozen: verb={spec.verb}{mode_part} model={spec.model}",
            f"  spec_sha256: {spec.spec_sha256()}",
            f"  n_controls:  {spec.n_controls}  seed: {spec.seed}  prompts: {len(spec.prompts)}",
        ]
        if spec.recipe is not None:
            lines.append(f"  recipe:      {spec.recipe_canonical} (sha256 {spec.recipe_sha256 or 'n/a'})")
        if spec.model_revision is not None:
            lines.append(f"  revision:    {spec.model_revision}")
        if spec.thresholds:
            lines.append(f"  thresholds:  {json.dumps(spec.thresholds, sort_keys=True, allow_nan=False)}")
        lines.append(f"  created_utc: {spec.created_utc}")
        if args.out:
            spec.save(args.out)
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
            else:
                print("\n".join(lines))
                print(f"Saved {args.out}")
            return 0
        _emit(args, payload, "\n".join(lines))
        return 0

    # check
    p_pre = Path(args.prereg)
    p_res = Path(args.result)
    if not p_pre.is_file():
        raise CLIError(f"pre-registration file not found: {args.prereg}")
    if not p_res.is_file():
        raise CLIError(f"result file not found: {args.result}")
    try:
        receipt = provenance_receipt(p_pre, p_res)
    except ValueError as e:
        msg = str(e)
        if "integrity failure" in msg:
            print(f"assay prereg check: {msg}", file=sys.stderr)
            return 1
        raise CLIError(msg) from None
    status = "COMPLIANT" if receipt["passed"] else "DEVIATION"
    lines = [
        f"Pre-registration check: {status} (verb={receipt['verb']}, model={receipt['model']})",
        f"  spec_sha256:    {receipt['spec_sha256']}",
        f"  receipt_sha256: {receipt['receipt_sha256']}",
        f"  prereg file:    {receipt['prereg_file']} (sha256 {receipt['prereg_file_sha256'][:16]})",
        f"  result file:    {receipt['result_file']} (sha256 {receipt['result_file_sha256'][:16]})",
        "  checks:         " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in receipt["checks"].items()),
    ]
    for dev in receipt["deviations"]:
        lines.append(f"  deviation:      {dev}")
    _emit(args, receipt, "\n".join(lines))
    if not receipt["passed"]:
        print(
            f"assay prereg check: {len(receipt['deviations'])} deviation(s) found",
            file=sys.stderr,
        )
        return 1
    return 0


# ============================================================================ 11. serve
def _cmd_serve(args: argparse.Namespace) -> int:
    from assay.web.server import LOOPBACK_HOSTS, load_preload, serve

    if args.host not in LOOPBACK_HOSTS:
        raise CLIError(f"--host {args.host!r} is refused: the workbench is local only "
                       f"({', '.join(LOOPBACK_HOSTS)}) and is never exposed to a network")
    preload = []
    for path in args.preload or []:
        try:
            preload.append(load_preload(path))
        except (OSError, ValueError) as e:
            raise CLIError(f"--preload {path}: {e}") from None
    return serve(args.host, args.port, preload=preload, open_browser=not args.no_browser,
                 trust_remote_code=args.trust_remote_code, allow_pickle=args.allow_pickle)


# ============================================================================ parser
def build_parser() -> argparse.ArgumentParser:
    from assay import __version__

    p = argparse.ArgumentParser(prog="assay", description="Falsification-first mechanistic interpretability and "
                                "neuron-level auditing for open-weight LLMs.")
    p.add_argument("--version", action="version", version=f"assay {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def model_flags(q: argparse.ArgumentParser, default_model: str = DEFAULT_MODEL,
                    adapter_help: str = "PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors) merged "
                                        "into the weights; never unpickled") -> None:
        g = q.add_argument_group("model and output")
        g.add_argument("--model", default=default_model,
                       help=f"Hugging Face id, https://huggingface.co/<owner>/<repo> URL or local checkpoint "
                            f"directory (default {default_model})")
        g.add_argument("--revision", default=None, help="model revision (branch, tag or commit)")
        g.add_argument("--tokenizer", metavar="HF_ID_URL_OR_PATH", default=None,
                       help="load the tokenizer from here instead of from --model")
        g.add_argument("--adapter", metavar="HF_ID_URL_OR_PATH", default=None, help=adapter_help)
        g.add_argument("--adapter-revision", metavar="REV", default=None, help="revision of --adapter")
        g.add_argument("--family", metavar="NAME", default=None,
                       help="architecture family (e.g. qwen3, llama, gpt2) when auto-detection fails")
        g.add_argument("--device", default="cpu", help="cpu (default) or cuda")
        g.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16", "float64"],
                       help="auto (default): float32 if it fits in 60%% of RAM, else bfloat16")
        g.add_argument("--safetensors-only", action="store_true",
                       help="refuse pickled .bin weights (now the default; kept for compatibility)")
        g.add_argument("--allow-pickle", action="store_true",
                       help="allow pickled .bin/.pt model weights (only for checkpoints you trust)")
        g.add_argument("--trust-remote-code", action="store_true",
                       help="run the checkpoint's own Python code (off by default)")
        g.add_argument("--json", action="store_true", help="print the full result as strict JSON")
        g.add_argument("--out", metavar="PATH", help="also write the JSON result to PATH")
        g.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)

    batch_help = "conditions per batched forward (memory grows with it; results do not)"
    chunk_help = "rows unembedded at a time (peak logits memory about 2 x rows x vocab floats; results do not change)"

    ad = sub.add_parser("audit", help="4-axis recipe audit: natural range, random neurons, rotated mixtures, "
                                      "position split")
    ad.add_argument("recipe", help='e.g. "L13N7956-1.0 L14N8949+1.0", or a local Neuronary-style .json file')
    ad.add_argument("--prompt", action="append", help='steering prompt (repeatable; default "Who are you?")')
    ad.add_argument("--chat-template", action="store_true", help="wrap prompts in the model's chat template")
    ad.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="random same-layer neuron controls")
    ad.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="norm-matched Haar-rotated mixtures")
    ad.add_argument("--gen-tokens", type=_int_in(2, 1024), default=24, help="generated tokens for the position split")
    ad.add_argument("--no-position-split", action="store_true", help="skip axis (d)")
    ad.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=batch_help)
    ad.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=chunk_help)
    ad.add_argument("--seed", type=int, default=0)
    model_flags(ad)
    ad.set_defaults(func=_cmd_audit)

    ab = sub.add_parser("ablate", help="ablation effect vs matched random same-layer neurons (exchangeable own-top-K "
                                       "null by default)")
    ab.add_argument("ref", help='e.g. "L16 N570 +" (the pole sets which side counts as firing)')
    ab.add_argument("--text", action="append", help="passage (repeatable; default: 12 built-in held-out passages)")
    ab.add_argument("--metric", choices=["kl", "loss"], default="kl")
    ab.add_argument("--focus", choices=["own_top_k", "all"], default="own_top_k",
                    help="own_top_k (default): every neuron scored at its own top-K firing positions; all: every "
                         "next-token position")
    ab.add_argument("--mode", choices=["mean", "zero"], default="mean", help="clamp to the mean (default) or zero")
    ab.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    ab.add_argument("--seed", type=int, default=0)
    model_flags(ab)
    ab.set_defaults(func=_cmd_ablate)

    st = sub.add_parser("steer", help="signed dose steering (-dose / 0 / +dose) with the next-token top-k shift")
    st.add_argument("ref", help='e.g. "L16 N570 +1.3" (a value on the ref sets the dose)')
    st.add_argument("--prompt", default="Who are you?")
    st.add_argument("--dose", type=_positive_float, default=None,
                    help="dose magnitude in residual-norm units (default: the ref's value, else 1)")
    st.add_argument("--chat-template", action="store_true", help="wrap the prompt in the model's chat template")
    st.add_argument("--max-new-tokens", type=_int_in(1, 1024), default=32)
    st.add_argument("--top-k", type=_int_in(1, 100), default=10)
    model_flags(st)
    st.set_defaults(func=_cmd_steer)

    ph = sub.add_parser("phase", help="dose-response curve of a recipe, or the dose landscape of a neuron pair")
    phs = ph.add_subparsers(dest="subaction", required=True, metavar="<curve|landscape>")
    pc = phs.add_parser("curve", help="sweep one recipe over signed multipliers against rotated mixtures")
    pc.add_argument("recipe", help='e.g. "L24 N1796 +1.0" (the dose at alpha = 1)')
    pc.add_argument("--scales", help='comma-separated multipliers (default "-2,-1,-0.5,-0.25,0,0.25,0.5,1,2"; '
                                     "0 is always added)")
    pc.add_argument("--prompt", action="append", help="steering prompt (repeatable; default: 3 built-in prompts)")
    pc.add_argument("--chat-template", action="store_true", help="wrap prompts in the model's chat template")
    pc.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="norm-matched rotated mixtures")
    pc.add_argument("--fluency-wall", type=_positive_float, default=1.5, help="held-out perplexity ratio wall")
    pc.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=batch_help)
    pc.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=chunk_help)
    pc.add_argument("--seed", type=int, default=0)
    model_flags(pc)
    pc.set_defaults(func=_cmd_phase)
    pl = phs.add_parser("landscape", help="the double-gated synergy test at every cell of a signed 2D dose grid")
    pl.add_argument("neuron_a", help='e.g. "L9 N8 -1.0"')
    pl.add_argument("neuron_b", help='e.g. "L10 N17 +1.0"')
    pl.add_argument("--doses-a", default="-1,-0.5,0,0.5,1")
    pl.add_argument("--doses-b", default="-1,-0.5,0,0.5,1")
    pl.add_argument("--focus", choices=["all", "last"], default="all")
    pl.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    pl.add_argument("--fluency-wall", type=_positive_float, default=1.5)
    pl.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=batch_help)
    pl.add_argument("--seed", type=int, default=0)
    model_flags(pl)
    pl.set_defaults(func=_cmd_phase)

    ix = sub.add_parser("interactions", help="norm-folded weight coupling, or double-gated causal pair synergy")
    ixs = ix.add_subparsers(dest="subaction", required=True, metavar="<coupled|synergy>")
    cp = ixs.add_parser("coupled", help="top weight-space coupled pairs between two layers (weights only)")
    cp.add_argument("--src-layer", type=_int_in(0, 100_000), required=True)
    cp.add_argument("--dst-layer", type=_int_in(0, 100_000), help="default: src-layer + 1")
    cp.add_argument("--src-neurons", help='"5", "5, 9" or "5-8" (default: every neuron)')
    cp.add_argument("--pole", choices=["+", "-"], default="+")
    cp.add_argument("--metric", choices=["cosine", "product"], default="cosine")
    cp.add_argument("--k", type=_int_in(1, 100_000), default=25)
    model_flags(cp)
    cp.set_defaults(func=_cmd_interactions)
    sy = ixs.add_parser("synergy", help="do two neuron edits add up? (against random pairs at the same doses)")
    sy.add_argument("neuron_a", help='e.g. "L0 N3 +1.5"')
    sy.add_argument("neuron_b", help='e.g. "L1 N7 +0.5"')
    sy.add_argument("--focus", choices=["all", "last"], default="all")
    sy.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    sy.add_argument("--seed", type=int, default=0)
    model_flags(sy)
    sy.set_defaults(func=_cmd_interactions)

    dc = sub.add_parser("decompose", help="contrastive / persona vector -> sparse MLP neurons vs a Haar-rotated "
                                          "basis and random neurons")
    dc.add_argument("--layer", type=_int_in(0, 100_000), required=True, help="target layer of the contrastive vector")
    dc.add_argument("--preset", choices=["injection"], help="prompt injection vs matched benign prompts")
    dc.add_argument("--pos-file", metavar="PATH", help="positive prompts, one per non-empty line")
    dc.add_argument("--neg-file", metavar="PATH", help="negative prompts, one per non-empty line")
    dc.add_argument("--roles-json", metavar="PATH",
                    help='{"role": {"pos": [...], "neg": [...]}, ...}: one decomposition per role plus the '
                         "shared-vs-specific split")
    dc.add_argument("--k", type=_int_in(1, 100_000), default=50)
    dc.add_argument("--scale", type=_finite_float, default=1.0,
                    help="median residual-norm units at the target layer (default 1.0; >= 1.5 saturates the final "
                         "norm)")
    dc.add_argument("--scope", choices=["up_to_layer", "single_layer"], default="up_to_layer")
    dc.add_argument("--position", choices=["last", "mean"], default="last")
    dc.add_argument("--n-rotations", type=_int_in(1, 1000), default=5)
    dc.add_argument("--n-random", type=_int_in(1, 1000), default=5)
    dc.add_argument("--gen-tokens", type=_int_in(1, 1024), default=20)
    dc.add_argument("--seed", type=int, default=0)
    model_flags(dc)
    dc.set_defaults(func=_cmd_decompose)

    os_ = sub.add_parser("oscilloscope", help="SwiGLU gate/up attribution, radial-projected unembedding meter and "
                                              "circuit neighbours of one neuron")
    os_.add_argument("ref", help='e.g. "L24 N1796 +"')
    os_.add_argument("--text", default=None, help="text to trace (default: a built-in 3-sentence passage)")
    os_.add_argument("--span", type=_int_in(1, 6), default=2, help="layers searched for neighbours (1..6)")
    os_.add_argument("--k", type=_int_in(1, 20), default=5, help="neighbours per direction (1..20)")
    os_.add_argument("--max-tokens", type=_int_in(8, 256), default=96, help="token cap on the text (8..256)")
    model_flags(os_)
    os_.set_defaults(func=_cmd_oscilloscope)

    vf = sub.add_parser("verify", help="compile a neuron procedure into down_proj; prove hook == weights and "
                                       "bit-for-bit SHA-256 restoration")
    vf.add_argument("ref", help='layer and neurons ("L10 N5", "L10 N5,9,12-15") or a multi-layer recipe '
                                '("L0 N3 +1 L2 N5 -0.5")')
    vf.add_argument("--mode", choices=["add", "mul", "clamp", "mean"], default="add")
    vf.add_argument("--value", type=_finite_float, default=None,
                    help="add: dose in residual-norm units; mul: factor; clamp: raw activation (default 1; none for "
                         "mean)")
    vf.add_argument("--text", action="append", help="passage (repeatable; default: 12 built-in held-out passages)")
    vf.add_argument("--n-controls", type=_int_in(0, 10_000), default=19,
                    help="random same-size same-layer edits to rank against (0 skips)")
    vf.add_argument("--seed", type=int, default=0)
    model_flags(vf)
    vf.set_defaults(func=_cmd_verify)

    tp = sub.add_parser("transplant", help="diff a Base and a fine-tuned Target checkpoint; transplant components, "
                                           "depth quartiles and top-k%% neurons against nulls")
    tp.add_argument("--target", metavar="HF_ID_URL_OR_PATH", default=None,
                    help="the fine-tuned Target checkpoint (same architecture as --model)")
    tp.add_argument("--target-revision", metavar="REV", default=None, help="revision of --target")
    tp.add_argument("--target-tokenizer", metavar="HF_ID_URL_OR_PATH", default=None,
                    help="tokenizer whose chat template --chat-template uses (default: the Base tokenizer); token ids "
                         "always come from the Base tokenizer")
    tp.add_argument("--prompt", action="append",
                    help="target prompt where Base and Target differ (repeatable; default: 8 built-in instructions)")
    tp.add_argument("--base-text", action="append",
                    help="pretraining-style text for collateral drift (repeatable; default: 12 held-out passages)")
    tp.add_argument("--chat-template", action="store_true",
                    help="wrap the prompts in the target tokenizer's chat template")
    tp.add_argument("--k-fracs", default="0.01,0.05,0.10,0.25",
                    help='top-k%% neuron fractions (default "0.01,0.05,0.10,0.25")')
    tp.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="draws per neuron null")
    tp.add_argument("--no-necessity", action="store_true", help="skip the knockout (Target - dW) runs")
    tp.add_argument("--no-neurons", action="store_true", help="skip the top-k%% neuron transplants")
    tp.add_argument("--no-quartiles", action="store_true", help="skip the depth quartiles")
    tp.add_argument("--no-recruitment", action="store_true", help="skip the dormant-vs-active recruitment analysis")
    tp.add_argument("--layer-profile", action="store_true",
                    help="score per-layer sufficiency (and necessity) for every decoder layer")
    tp.add_argument("--procrustes", action="store_true",
                    help="compute held-out layerwise orthogonal Procrustes geometry on residual streams")
    tp.add_argument("--synergy", action="store_true",
                    help="measure joint attn_all + mlp_all transplant synergy against the additive sum")
    tp.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=chunk_help)
    tp.add_argument("--ut-step", type=_int_in(1, 128), default=None,
                    help="recurrent pass to score on looped transformers (1..total_ut_steps; default: final pass)")
    tp.add_argument("--seed", type=int, default=0)
    model_flags(tp, default_model=DEFAULT_TRANSPLANT_BASE,
                adapter_help="PEFT LoRA adapter merged onto a copy of --model to make the Target (instead of "
                             "--target); never unpickled")
    tp.set_defaults(func=_cmd_transplant)

    sv = sub.add_parser("serve", aliases=["ui"], help="local web workbench on 127.0.0.1 (alias: ui)",
                        description="Serve the workbench on a loopback address only. Jobs run one at a time and the "
                                    "last loaded model (or Base + Target pair) stays in memory.")
    sv.add_argument("--port", type=_int_in(0, 65535), default=7860, help="TCP port (default 7860; 0: any free port)")
    sv.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 (default), ::1 or localhost; any other address is refused")
    sv.add_argument("--no-browser", action="store_true", help="do not open the default web browser")
    sv.add_argument("--preload", action="append", metavar="PATH",
                    help="an `assay --json` output file to show in the workbench at start (repeatable)")
    sv.add_argument("--trust-remote-code", action="store_true",
                    help="let workbench jobs run checkpoint code (off by default)")
    sv.add_argument("--allow-pickle", action="store_true",
                    help="let workbench jobs load pickled .bin/.pt weights (off by default)")
    sv.set_defaults(func=_cmd_serve)

    pr = sub.add_parser("prereg", help="freeze a SHA-256-sealed pre-registration spec and verify saved results")
    prs = pr.add_subparsers(dest="subaction", required=True, metavar="<create|check>")
    prc = prs.add_parser("create", help="freeze experiment parameters into a SHA-256-sealed pre-registration JSON")
    prc.add_argument("--verb", required=True, help="assay verb (e.g. audit, phase_curve, erasure, scan, trajectory)")
    prc.add_argument("--mode", default=None, help="optional frozen sub-mode (e.g. dla, atp, circuit, lrh, sae, spectrum, tuned_lens)")
    prc.add_argument("--model", default=DEFAULT_MODEL, help=f"target model id or path (default {DEFAULT_MODEL})")
    prc.add_argument("--revision", default=None, help="frozen model revision (branch, tag or commit)")
    prc.add_argument("--recipe", default=None, help='frozen recipe string, e.g. "L10 N5 +1.0"')
    prc.add_argument("--prompt", action="append", help="frozen prompt (repeatable)")
    prc.add_argument("--prompts-file", metavar="PATH", help="UTF-8 file with frozen prompts, one per non-empty line")
    prc.add_argument("--threshold", action="append", metavar="KEY=VALUE",
                     help="frozen numeric/string threshold (repeatable, e.g. alpha=0.05)")
    prc.add_argument("--thresholds-json", default=None, help='JSON object of frozen thresholds, e.g. \'{"alpha":0.05}\'')
    prc.add_argument("--n-controls", type=_int_in(0, 100_000), default=None,
                     help="minimum control count (default 19 for null-calibrated verbs, 0 for deterministic verbs)")
    prc.add_argument("--seed", type=int, default=0, help="frozen random seed (default 0)")
    prc.add_argument("--notes", default="", help="free-text pre-registration notes")
    prc.add_argument("--created-utc", default="", help="explicit ISO-8601 UTC timestamp (default: now)")
    prc.add_argument("--json", action="store_true", help="print the frozen pre-registration as strict JSON")
    prc.add_argument("--out", metavar="PATH", help="write the frozen pre-registration JSON to PATH")
    prc.set_defaults(func=_cmd_prereg)

    prk = prs.add_parser("check", help="verify a saved `assay --json` output against a frozen pre-registration JSON")
    prk.add_argument("prereg", metavar="PREREG_JSON", help="path to the frozen pre-registration JSON file")
    prk.add_argument("result", metavar="RESULT_JSON", help="path to a saved `assay --json` output file")
    prk.add_argument("--json", action="store_true", help="print the verification & provenance receipt as strict JSON")
    prk.add_argument("--out", metavar="PATH", help="also write the JSON receipt to PATH")
    prk.set_defaults(func=_cmd_prereg)

    sc = sub.add_parser("scan", help="discover candidate neurons (weight-space, contrastive train/eval, or outliers)")
    sc.add_argument("--mode", choices=["weight", "contrastive", "outliers"], default="weight",
                    help="weight (zero forwards), contrastive (train/eval + Holm), or outliers (one-pass record)")
    sc.add_argument("--layer", type=_int_in(0, 100_000), action="append",
                    help="layer index to scan (repeatable; default: all layers)")
    sc.add_argument("--preset", choices=["injection", "factual_vs_math", "formal_vs_casual"], default=None,
                    help="built-in contrastive prompt preset (contrastive mode)")
    sc.add_argument("--pos-file", metavar="PATH", help="positive prompts file, one per line (contrastive mode)")
    sc.add_argument("--neg-file", metavar="PATH", help="negative prompts file, one per line (contrastive mode)")
    sc.add_argument("--text", action="append", help="passage to scan (repeatable; outliers mode)")
    sc.add_argument("--k", type=_int_in(1, 10_000), default=20, help="top candidates to keep (default 20)")
    sc.add_argument("--n-perm", type=_int_in(1, 10_000), default=19, help="eval permutations (contrastive mode)")
    sc.add_argument("--train-frac", type=_finite_float, default=0.5, help="train split fraction (contrastive mode)")
    sc.add_argument("--position", choices=["last", "mean"], default="last", help="token reduction (contrastive mode)")
    sc.add_argument("--seed", type=int, default=0)
    sc.add_argument("--emit-recipe", action="store_true", help="emit a canonical RecipeSpec from the top candidates")
    sc.add_argument("--recipe-k", type=_int_in(1, 1000), default=5, help="number of terms in --emit-recipe (default 5)")
    sc.add_argument("--recipe-dose", type=_finite_float, default=1.0, help="dose magnitude for --emit-recipe")
    model_flags(sc)
    sc.set_defaults(func=_cmd_scan)

    er = sub.add_parser("erase", help="train/eval concept direction extraction, orthogonal-null causal erasure, "
                                      "and compiled weight check")
    er.add_argument("--layer", type=_int_in(0, 100_000), required=True, help="layer index for concept direction")
    er.add_argument("--preset", choices=["injection", "factual_vs_math", "formal_vs_casual"], default=None,
                    help="built-in contrastive prompt preset")
    er.add_argument("--pos-file", metavar="PATH", help="positive prompts file, one per non-empty line")
    er.add_argument("--neg-file", metavar="PATH", help="negative prompts file, one per non-empty line")
    er.add_argument("--position", choices=["last", "mean"], default="last")
    er.add_argument("--train-frac", type=_finite_float, default=0.5)
    er.add_argument("--strength", type=_finite_float, default=1.0, help="projection erasure strength (default 1.0)")
    er.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="Haar-random orthogonal directions")
    er.add_argument("--compile-check", action="store_true",
                    help="compile down_proj orthogonalization and verify hook parity + bit-for-bit restoration")
    er.add_argument("--seed", type=int, default=0)
    model_flags(er)
    er.set_defaults(func=_cmd_erase)

    tr = sub.add_parser("trajectory", help="chunked layerwise logit-lens trajectory (clean, steered, token grid, or tuned lens)")
    tr.add_argument("--recipe", default=None, help='optional steering recipe to compare, e.g. "L2 N5 +1.0"')
    tr.add_argument("--text", action="append", help="passage (repeatable; default: 6 built-in held-out passages)")
    tr.add_argument("--token-grid", action="store_true",
                    help="emit per-token layerwise top-1 probability grid for one prompt")
    tr.add_argument("--tuned-lens", action="store_true",
                    help="fit closed-form ridge Tuned Lens on TRAIN and evaluate KL reduction vs raw logit lens on EVAL")
    tr.add_argument("--ridge-alpha", type=_positive_float, default=1.0,
                    help="ridge regularization strength for --tuned-lens (default 1.0)")
    tr.add_argument("--n-perm", type=_int_in(0, 10_000), default=19,
                    help="row-shuffled target permutations for --tuned-lens (default 19)")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--max-tokens", type=_int_in(1, 256), default=32, help="token cap for --token-grid (default 32)")
    tr.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=chunk_help)
    model_flags(tr)
    tr.set_defaults(func=_cmd_trajectory)

    pt = sub.add_parser(
        "patch",
        help="DLA, null-calibrated activation patching, Attribution Patching (AtP), split circuit discovery, and mediator audit",
    )
    pt.add_argument("--preset", choices=["ioi", "factual", "arithmetic", "syntax"], default=None,
                    help="built-in counterfactual prompt suite (default: ioi when --prompts-json is omitted)")
    pt.add_argument("--prompts-json", metavar="PATH", default=None,
                    help="local JSON file with clean_prompts, corrupt_prompts, targets, foils (2 MiB cap)")
    pt.add_argument("--mode", choices=["denoise", "noise", "atp", "circuit", "dla", "mediators"], default="circuit",
                    help="circuit (default), denoise, noise, atp, dla, or mediators")
    pt.add_argument("--direction", choices=["denoise", "noise"], default="denoise",
                    help="patching direction for --mode mediators (default: denoise)")
    pt.add_argument("--heads", action="append", default=None,
                    help='explicit head ref(s) for --mode mediators, e.g. "L0 H0,L0 H1" (repeatable)')
    pt.add_argument("--granularity", choices=["head", "mlp", "resid"], default="head",
                    help="patching unit for denoise/noise mode (default: head)")
    pt.add_argument("--layer", type=_int_in(0, 100_000), action="append",
                    help="restrict to specific layer index(es) (repeatable; default: all attention/model layers)")
    pt.add_argument("--positions", choices=["auto", "all", "last"], default="auto",
                    help="token alignment mode for patching (default: auto)")
    pt.add_argument("--discovery", choices=["atp", "exact"], default="atp",
                    help="TRAIN discovery method for circuit/mediators mode (default: atp)")
    pt.add_argument("--k-heads", type=_int_in(1, 10_000), default=4,
                    help="circuit size / top-k heads to report (default: 4)")
    pt.add_argument("--verify-top-k", type=_int_in(1, 10_000), default=6,
                    help="top AtP heads verified by exact causal patching (default: 6)")
    pt.add_argument("--n-controls", type=_int_in(0, 10_000), default=19,
                    help="matched random controls / random circuits (default: 19)")
    pt.add_argument("--train-frac", type=_finite_float, default=0.5,
                    help="TRAIN split fraction for circuit/mediators mode (default: 0.5)")
    pt.add_argument("--compile-check", action="store_true",
                    help="verify zeroing discovered circuit heads via hooks matches compiled o_proj weights")
    pt.add_argument("--seed", type=int, default=0)
    model_flags(pt)
    pt.set_defaults(func=_cmd_patch)

    ft = sub.add_parser(
        "features",
        help="4-axis LRH decomposition, 5-axis SAE falsification audit, and 4-way concept-basis showdown (Probe/MLP/ICA/SAE)",
    )
    ft.add_argument("--mode", choices=["lrh", "sae", "compare"], default="lrh",
                    help="lrh (default), sae, or compare")
    ft.add_argument("--layer", type=_int_in(0, 100_000), default=None,
                    help="target decoder layer (default: inferred from SAE cfg.json in sae mode, else 1)")
    ft.add_argument("--sae", metavar="PATH_OR_TINY", default=None,
                    help="pure-safetensors SAE path/HF repo id, or 'tiny' for an offline synthetic SAE")
    ft.add_argument("--feature-idx", type=_int_in(0, 10_000_000), default=0,
                    help="SAE feature index to audit (--mode sae, default: 0)")
    ft.add_argument("--preset", choices=["factual_vs_math", "formal_vs_casual", "sentiment", "injection"], default=None,
                    help="built-in contrastive preset (default: factual_vs_math)")
    ft.add_argument("--pos-file", metavar="PATH", default=None, help="positive prompts file, one per non-empty line")
    ft.add_argument("--neg-file", metavar="PATH", default=None, help="negative prompts file, one per non-empty line")
    ft.add_argument("--text", action="append", help="target passage for --mode sae (repeatable)")
    ft.add_argument("--position", choices=["last", "mean", "all"], default="last")
    ft.add_argument("--dose", type=_positive_float, default=1.0, help="steering dose in residual-norm units (default 1.0)")
    ft.add_argument("--n-controls", type=_int_in(1, 10_000), default=None,
                    help="matched random/Haar controls (default: 79 for --mode lrh, 19 for sae/compare)")
    ft.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="Haar-rotated steering nulls for --mode sae")
    ft.add_argument("--n-perm", type=_int_in(1, 10_000), default=None,
                    help="label permutations for --mode lrh (default: 99)")
    ft.add_argument("--n-ica", type=_int_in(1, 1024), default=8, help="FastICA components for --mode compare (default 8)")
    ft.add_argument("--train-frac", type=_finite_float, default=0.5, help="TRAIN split fraction (default 0.5)")
    ft.add_argument("--seed", type=int, default=0)
    model_flags(ft)
    ft.set_defaults(func=_cmd_features)

    gm = sub.add_parser(
        "geometry",
        help="layerwise spectral anisotropy, debiased linear CKA Base x Target alignment, and closed-form Tuned Lens",
    )
    gm.add_argument("--mode", choices=["spectrum", "align", "tuned-lens", "tuned_lens"], default="spectrum",
                    help="spectrum (default), align, or tuned-lens")
    gm.add_argument("--target", metavar="HF_ID_URL_OR_PATH", default=None,
                    help="target checkpoint for --mode align (omitted with --tiny to build a synthetic pair)")
    gm.add_argument("--target-revision", metavar="REV", default=None, help="revision of --target")
    gm.add_argument("--target-tokenizer", metavar="HF_ID_URL_OR_PATH", default=None,
                    help="tokenizer for --target in --mode align")
    gm.add_argument("--text", action="append", help="passage (repeatable; default: built-in held-out passages)")
    gm.add_argument("--ridge-alpha", type=_positive_float, default=1.0,
                    help="ridge regularization for --mode tuned-lens (default 1.0)")
    gm.add_argument("--n-perm", type=_int_in(0, 10_000), default=19,
                    help="row permutations for align / tuned-lens nulls (default 19)")
    gm.add_argument("--no-procrustes", action="store_true", help="skip diagonal Procrustes in --mode align")
    gm.add_argument("--include-bos", action="store_true", help="include position-0 BOS tokens (default: skipped)")
    gm.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=chunk_help)
    gm.add_argument("--seed", type=int, default=0)
    model_flags(gm)
    gm.set_defaults(func=_cmd_geometry)

    rp = sub.add_parser("report", help="render any saved `assay --json` output as Markdown or standalone HTML")
    rp.add_argument("input", metavar="INPUT.json", help="path to a saved `assay --json` output file")
    rp.add_argument("--format", choices=["md", "html"], default="md", help="output format: md (default) or html")
    rp.add_argument("--title", default=None, help="optional report heading / HTML title")
    rp.add_argument("--out", metavar="PATH", help="write the rendered report to PATH")
    rp.set_defaults(func=_cmd_report)

    cm = sub.add_parser("compare", help="side-by-side comparison and reproducibility check of two `assay --json` runs")
    cm.add_argument("run_a", metavar="A.json", help="first saved `assay --json` output file")
    cm.add_argument("run_b", metavar="B.json", help="second saved `assay --json` output file")
    cm.add_argument("--label-a", default=None, help="display label for A (default: filename)")
    cm.add_argument("--label-b", default=None, help="display label for B (default: filename)")
    cm.add_argument("--rtol", type=_finite_float, default=1e-9, help="relative tolerance (default 1e-9)")
    cm.add_argument("--atol", type=_finite_float, default=1e-12, help="absolute tolerance (default 1e-12)")
    cm.add_argument("--json", action="store_true", help="print the comparison as strict JSON")
    cm.add_argument("--out", metavar="PATH", help="also write the comparison JSON to PATH")
    cm.set_defaults(func=_cmd_compare)

    inf = sub.add_parser("info", help="inspect model architecture, adapter layout, parameter footprint, or families")
    inf.add_argument("--list-families", action="store_true",
                     help="list all registered model families and offline tiny fixtures without loading a model")
    model_flags(inf)
    inf.set_defaults(func=_cmd_info)

    doc = sub.add_parser("doctor", help="offline environment, RAM, dependency, family, and cache diagnostic")
    doc.add_argument("--json", action="store_true", help="print the diagnostic report as strict JSON")
    doc.add_argument("--out", metavar="PATH", help="also write the diagnostic JSON to PATH")
    doc.set_defaults(func=_cmd_doctor)

    ca = sub.add_parser("cache", help="inspect or clear assay's local disk cache (strictly bounded to cache_dir())")
    cas = ca.add_subparsers(dest="subaction", required=True, metavar="<status|clear>")
    cast = cas.add_parser("status", help="report files and bytes stored in cache_dir()")
    cast.add_argument("--json", action="store_true", help="print cache status as strict JSON")
    cast.add_argument("--out", metavar="PATH", help="also write cache status JSON to PATH")
    cast.set_defaults(func=_cmd_cache)
    cacl = cas.add_parser("clear", help="delete cached files strictly inside cache_dir() (requires --yes)")
    cacl.add_argument("--yes", action="store_true", help="confirm deletion of cached files inside cache_dir()")
    cacl.add_argument("--json", action="store_true", help="print clear summary as strict JSON")
    cacl.add_argument("--out", metavar="PATH", help="also write clear summary JSON to PATH")
    cacl.set_defaults(func=_cmd_cache)
    return p


_NUMERIC_FLAGS = ("--scales", "--doses-a", "--doses-b", "--value", "--scale", "--dose", "--recipe-dose", "--strength", "--ridge-alpha")
_NEGATIVE_VALUE = re.compile(r"^-(?:[0-9.]|inf|nan)", re.IGNORECASE)


def _join_dose_values(argv: list[str]) -> list[str]:
    """``--scales -1,-0.5,0`` -> ``--scales=-1,-0.5,0``: argparse would read ``-1,``, ``-1e-3`` or ``-inf`` as an option
    (the value is then validated, so ``--value -inf`` gets a clear "must be finite" error)."""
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


if __name__ == "__main__":
    raise SystemExit(main())
