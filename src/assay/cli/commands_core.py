"""Core neuron-level and weight-diff CLI commands (audit, ablate, steer, phase, interactions, decompose, oscilloscope, verify, transplant)."""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import asdict
from typing import Any

from .common import (
    CLIError,
    _emit,
    _floats,
    _load,
    _load_pair,
    _model_label,
    _neuron_ref,
    _read_lines,
    _read_recipe,
    _roles_file,
    _single_term,
    _texts,
    _warn,
    _warn_mismatch,
)
from .formatters import _audit_text, _decomp_text, _transplant_text

_VERIFY_REF_RE = re.compile(r"^\s*L(?P<layer>\d+)\s*(?:[/:]\s*)?N(?P<neurons>.+?)\s*$", re.ASCII)


def _cmd_audit(args: argparse.Namespace) -> None:
    from assay.analysis.audit import audit_recipe

    spec = _read_recipe(args.recipe)
    h = _load(args)
    _warn_mismatch(args, spec.model, h)
    r = audit_recipe(
        h,
        spec,
        prompts=args.prompt or ["Who are you?"],
        n_controls=args.n_controls,
        n_mixtures=args.n_mixtures,
        gen_tokens=args.gen_tokens,
        run_position_split=not args.no_position_split,
        use_chat_template=args.chat_template,
        seed=args.seed,
        condition_batch_size=args.condition_batch_size,
        chunk_rows=args.chunk_rows,
    )
    _emit(args, r, _audit_text(r))


def _cmd_ablate(args: argparse.Namespace) -> None:
    from assay.analysis.causal import ablation_test

    ref = _neuron_ref(args.ref)
    if args.focus == "own_top_k" and args.metric != "kl":
        raise CLIError("--focus own_top_k scores KL(P_clean || P_ablated): use --metric kl (or --focus all)")
    texts = _texts(args)
    h = _load(args)
    _warn_mismatch(args, ref.model, h)
    r = ablation_test(
        h,
        texts,
        ref.layer,
        ref.neuron,
        n_controls=args.n_controls,
        mode=args.mode,
        seed=args.seed,
        metric=args.metric,
        focus_mode="own_top_k" if args.focus == "own_top_k" else None,
        sign=ref.sign,
    )
    what = (
        "mean KL(P_clean || P_ablated) at each neuron's own top-K firing positions"
        if r.focus_mode == "own_top_k"
        else (
            "mean KL(P_clean || P_ablated) over all next-token positions"
            if args.metric == "kl"
            else "change in mean next-token loss"
        )
    )
    lines = [
        f"Ablate L{r.layer} N{r.neuron} ({r.mode}) on {_model_label(args, h)}: {what}",
        f"  target {r.delta:.6g}; rank {r.rank} of {r.n_controls + 1}; p = {r.p:.3g} "
        f"(smallest possible {1 / (r.n_controls + 1):.3g})",
    ]
    if r.k_fire is not None:
        lines.append(f"  K_fire = {r.k_fire}, target positions used {r.n_focus_target}")
    if r.control_deltas:
        cs = sorted(r.control_deltas)
        lines.append(
            f"  {r.n_controls} random same-layer controls: min {cs[0]:.6g}, median {cs[len(cs) // 2]:.6g}, "
            f"max {cs[-1]:.6g}"
        )
    lines += [
        "",
        f"Exploratory: {len(texts)} passage(s), one seed; a claim needs fresh passages and a frozen pre-registration.",
    ]
    _emit(
        args,
        {"model": h.name, "ref": str(ref), "n_passages": len(texts), **asdict(r), "n_controls": r.n_controls, "seed": args.seed},
        "\n".join(lines),
    )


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
        from assay.analysis.audit import format_prompts

        prompt = format_prompts(h, [prompt], True)[0]
    rows = steer(h, prompt, base, doses=(-dose, 0.0, dose), max_new_tokens=args.max_new_tokens, k=args.top_k)
    lines = [
        f"Steer {base} on {_model_label(args, h)}: doses -{dose:g} / 0 / +{dose:g} (residual-norm units, signed by the pole)",
        f"prompt: {args.prompt!r}",
        "",
    ]
    for row in rows:
        top = ", ".join(f"{t!r} {p:.3f}" for t, p in row["top"][:5])
        lines += [f"dose {row['dose']:+g}: next-token top {top}", f"    {row['text']!r}"]
    lines += [
        "",
        "Exploratory: one prompt, greedy decoding; compare against `assay audit` before reading meaning into a shift.",
    ]
    _emit(args, {"model": h.name, "ref": str(base), "prompt": args.prompt, "dose": dose, "rows": rows}, "\n".join(lines))


def _cmd_phase(args: argparse.Namespace) -> None:
    from assay.analysis import phase as P

    if args.fluency_wall <= 1.0:
        raise CLIError("--fluency-wall must be > 1")
    if args.subaction == "curve":
        spec = _read_recipe(args.recipe)
        scales = _floats(args.scales, "--scales") if args.scales else list(P.DEFAULT_PHASE_SCALES)
        h = _load(args)
        _warn_mismatch(args, spec.model, h)
        r = P.sweep_dose_phase(
            h,
            spec,
            scales=scales,
            prompts=args.prompt or list(P.DEFAULT_PHASE_PROMPTS),
            n_mixtures=args.n_mixtures,
            fluency_wall_ratio=args.fluency_wall,
            use_chat_template=args.chat_template,
            seed=args.seed,
            condition_batch_size=args.condition_batch_size,
            chunk_rows=args.chunk_rows,
        )
        best = "none" if r.best_scale is None else f"{r.best_scale:+g} ({r.best_scale_regime})"
        lines = [
            f"Dose-response of {r.recipe.canonical_str} on {r.model}: regime {r.phase_regime} at alpha = "
            f"{r.regime_scale:g}; best working dose {best}; sweep max-statistic p_sweep = {r.p_sweep:.3g} "
            f"(rank {r.rank_sweep} of {r.n_mixtures + 1})",
            "",
        ]
        for p in r.points:
            lines.append(
                f"    alpha {p.scale:+7g}  prompt KL {p.prompt_kl:.4g}  null median {p.null_median:.4g}  "
                f"p {p.p_rotated_prompt:.3g}{' breaks out' if p.breaks_out else ''}  ppl x{p.ppl_ratio:.3g}"
                f"  dH {p.prompt_delta_entropy:+.3g}  {p.ood_regime}"
            )
        _emit(args, r, "\n".join(lines + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]))
        return
    da, db = _floats(args.doses_a, "--doses-a"), _floats(args.doses_b, "--doses-b")
    na, nb = _single_term(args.neuron_a, "neuron_a"), _single_term(args.neuron_b, "neuron_b")
    r = P.sweep_pair_landscape(
        _load(args),
        na,
        nb,
        doses_a=da,
        doses_b=db,
        focus=args.focus,
        n_controls=args.n_controls,
        fluency_wall_ratio=args.fluency_wall,
        seed=args.seed,
        condition_batch_size=args.condition_batch_size,
    )
    rc = r.regime_counts
    lines = [
        f"Pair dose landscape {r.neuron_a_ref} x {r.neuron_b_ref} on {r.model}: {len(r.doses_a)} x "
        f"{len(r.doses_b)} doses, {r.n_controls} random control pairs; grid max-statistic p_grid = {r.p_grid:.3g} "
        f"(rank {r.rank_grid})",
        "  off-axis cells: " + ", ".join(f"{k} {rc.get(k, 0)}" for k in (*P.PAIR_CLASSES, "fluency_collapsed")),
        "",
    ]
    for c in r.off_axis_cells():
        lines.append(
            f"    ({c.dose_a:+g}, {c.dose_b:+g})  {c.interaction_class:<30} KL_int {c.kl_interaction:.4g}  "
            f"p {c.p_interaction:.3g} / {c.p_normalized_interaction:.3g}  ppl x{c.ppl_ratio:.3g}"
            f"{'  fluency collapsed' if c.fluency_collapsed else ''}"
        )
    _emit(args, r, "\n".join(lines + [f"warning: {w}" for w in r.warnings] + ["", r.caveat]))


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
        pairs = IX.find_coupled_pairs(
            h, args.src_layer, dst, src_neurons=neurons, src_pole=args.pole, k=args.k, metric=args.metric
        )
        rows = [{**asdict(p), "source": p.source, "target": p.target} for p in pairs]
        text = "\n".join(
            [
                f"Top {len(pairs)} weight-coupled pairs L{args.src_layer} ({args.pole}) -> L{dst} by "
                f"robust-z-scored |{args.metric}| (weight-only leads, not circuits):"
            ]
            + [
                f"  {p.source:<12} -> {p.target:<10} cos {p.cos_score:+.4f}  z {p.z_score:.2f}  {p.effect_type}"
                for p in pairs
            ]
        )
        _emit(
            args,
            {"model": h.name, "src_layer": args.src_layer, "dst_layer": dst, "metric": args.metric, "pole": args.pole, "pairs": rows},
            text,
        )
        return
    na, nb = _single_term(args.neuron_a, "neuron_a"), _single_term(args.neuron_b, "neuron_b")
    r = IX.measure_pair_synergy(_load(args), na, nb, focus=args.focus, n_controls=args.n_controls, seed=args.seed)
    text = (
        f"{r.neuron_a} with {r.neuron_b} (doses as written, resid units): {r.classification}\n"
        f"  KL(joint || additive) {r.kl_interaction:.4g}, rank {r.rank_interaction} of {r.n_controls + 1}, "
        f"raw p = {r.p_interaction:.3g}\n"
        f"  potency-normalised KL_int / (max(KL_A, 1e-4) * max(KL_B, 1e-4)) {r.normalized_kl_interaction:.4g}, "
        f"rank {r.rank_normalized_interaction} of {r.n_controls + 1}, normalised p = "
        f"{r.p_normalized_interaction:.3g} (synergistic / antagonistic needs both p <= 0.05)\n"
        f"  single-neuron KL A {r.kl_a:.4g}, B {r.kl_b:.4g}; nonlinear KL gain {r.nonlinear_kl_gain:+.4g}; "
        f"scalar KL excess {r.scalar_kl_excess:+.4g}\n"
        + "".join(f"warning: {w}\n" for w in r.warnings)
        + f"\n{r.caveat}"
    )
    _emit(args, r, text)


def _cmd_decompose(args: argparse.Namespace) -> None:
    from assay.analysis import interactions as IX

    inline = getattr(args, "inline_roles", None)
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
    kw = dict(
        k=args.k,
        scale=args.scale,
        scope=args.scope,
        position=args.position,
        n_rotations=args.n_rotations,
        n_random=args.n_random,
        gen_tokens=args.gen_tokens,
        seed=args.seed,
    )
    h = _load(args)
    res = {name: IX.decompose_persona_vector(h, pos, neg, args.layer, **kw) for name, (pos, neg) in roles.items()}
    split = IX.split_shared_vs_specific(res) if by_role else None
    text = "\n".join(_decomp_text(n, r) for n, r in res.items())
    if split is not None:
        text += (
            f"\n\nShared across >= {split.shared_min_roles} roles (top {split.k}): "
            + (", ".join(s["ref"] for s in split.shared_poles[:15]) or "none")
        )
    text += "\n\n" + next(iter(res.values())).caveat
    data = next(iter(res.values())) if split is None else {"roles": res, "split": split}
    _emit(args, data, text)


def _cmd_oscilloscope(args: argparse.Namespace) -> None:
    from assay.analysis.oscilloscope import DEFAULT_OSC_TEXT, inspect_neuron_oscilloscope

    ref = _neuron_ref(args.ref)
    r = inspect_neuron_oscilloscope(
        _load(args), ref, args.text or DEFAULT_OSC_TEXT, span=args.span, k=args.k, max_tokens=args.max_tokens
    )
    m = r.unembed_meter
    lines = [
        f"{r.ref} on {r.model} ({r.family}, {'gated ' + r.act_fn_name if r.gated else r.act_fn_name}), "
        f"{len(r.tokens)} tokens: {r.channel_selectivity}; reconstruction max |err| "
        f"{r.reconstruction_max_abs_err:.2e}",
        f"  body peak {r.body_peak_val:+.4g} at token {r.body_peak_pos}; position-0 massive activation "
        f"{'yes' if r.is_pos0_sink else 'no'} ({r.pos0_to_body_peak_ratio:.3g}x body peak)",
        f"  eta_U {m.eta_u:.3f} ({m.output_role}); vocab kurtosis {m.vocab_kurtosis:.3g}",
        "  upstream gate writers: " + (", ".join(n.ref for n in r.upstream_gate) or "none"),
        "  upstream up writers: " + (", ".join(n.ref for n in r.upstream_up) or "none"),
        "  downstream readers: " + (", ".join(n.ref for n in r.downstream) or "none"),
        "",
        r.caveat,
    ]
    _emit(args, r, "\n".join(lines))


def _cmd_verify(args: argparse.Namespace) -> int:
    from assay.analysis.audit import parse_recipe
    from assay.analysis.verify import (
        Procedure,
        check_range,
        equality_check,
        parse_neurons,
        prepare_recipe,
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
            recipe_spec = prepare_recipe(h, recipe_spec)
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
    lines = [
        f"Verify {eq.procedure} on {_model_label(args, h)} ({eq.dtype})",
        f"  hook == compiled weights: {'YES' if eq.equal else 'NO'} (max |logit diff| {eq.max_abs_diff:.3e}, "
        f"tolerance {eq.tolerance:g}; the edit itself moves logits by up to {eq.edit_effect:.3e})",
        f"  weights restored bit for bit: {'YES' if eq.restored else 'NO'} (sha256 {eq.fingerprint_before[:16]} "
        f"-> {eq.fingerprint_after[:16]})",
        "  changed while compiled: " + "; ".join(eq.changed),
    ]
    if pr is not None:
        lines.append(
            f"  edit KL {pr.kl:.4g}, delta loss {pr.delta_loss:+.4g}; rank {pr.rank} of {pr.n_controls + 1} "
            f"against {ctl_label}, p = {pr.p:.3g}"
        )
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
        print(
            f"assay verify: verification FAILED ({'logits differ' if not eq.equal else 'weights not restored'})",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_transplant(args: argparse.Namespace) -> int:
    from assay.analysis.audit import format_prompts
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
            prompts = format_prompts(h_target, prompts or list(DEFAULT_TARGET_QUESTIONS), True)
        else:
            _warn(args, "the target tokenizer has no chat template; prompts are used as written")
    r = audit_transplant(
        h_base,
        h_target,
        target_prompts=prompts or list(DEFAULT_TARGET_PROMPTS),
        base_texts=base_texts,
        k_fracs=fracs,
        n_controls=args.n_controls,
        run_necessity=not args.no_necessity,
        run_depth_quartiles=not args.no_quartiles,
        run_layer_profile=args.layer_profile,
        run_component_synergy=args.synergy,
        run_procrustes=args.procrustes,
        procrustes_permutations=args.n_controls,
        run_neuron_transplant=not args.no_neurons,
        run_recruitment=not args.no_recruitment,
        chunk_rows=args.chunk_rows,
        ut_step=args.ut_step,
        seed=args.seed,
    )
    lb = "tiny-qwen3 (random weights)" if args.tiny else h_base.name
    lt = (
        "tiny-qwen3 + synthetic diff"
        if args.tiny
        else (f"{h_base.name} + LoRA {args.adapter}" if args.adapter else h_target.name)
    )
    _emit(args, r, _transplant_text(r, lb, lt))
    if not r.restored:
        print("assay transplant: weights were NOT restored bit for bit", file=sys.stderr)
        return 1
    return 0
