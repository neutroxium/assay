"""Discovery, erasure, trajectory, reporting, comparison, and pre-registration CLI commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .common import (
    CLIError,
    _emit,
    _f,
    _load,
    _model_label,
    _read_lines,
    _read_recipe,
    _warn_mismatch,
)


def _cmd_scan(args: argparse.Namespace) -> int:
    from assay.analysis import scan as SC

    layers = args.layer or None
    inline = getattr(args, "inline_contrast", None)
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
            pos, neg = (
                inline
                if has_inline
                else (_read_lines(args.pos_file, "--pos-file"), _read_lines(args.neg_file, "--neg-file"))
            )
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


def _cmd_erase(args: argparse.Namespace) -> int:
    from assay.analysis import erasure as ER

    if not (0.0 < args.train_frac < 1.0):
        raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
    inline = getattr(args, "inline_contrast", None)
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
            h, layer=args.layer, position=args.position, train_frac=args.train_frac, seed=args.seed, preset=args.preset
        )
    else:
        pos, neg = (
            inline
            if has_inline
            else (_read_lines(args.pos_file, "--pos-file"), _read_lines(args.neg_file, "--neg-file"))
        )
        cd = ER.extract_concept_direction(
            h, pos, neg, layer=args.layer, position=args.position, train_frac=args.train_frac, seed=args.seed
        )
    er = ER.causal_erasure_test(h, cd, n_controls=args.n_controls, strength=args.strength, seed=args.seed)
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
            h, texts, ridge_alpha=args.ridge_alpha, n_perm=args.n_perm, seed=args.seed, chunk_rows=args.chunk_rows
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


def _cmd_report(args: argparse.Namespace) -> int:
    from assay.analysis.report import render_html_report, render_markdown_report
    from assay.core.norms import atomic_write_text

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
        atomic_write_text(Path(args.out), rendered)
        print(f"Saved {args.out}")
    else:
        print(rendered, end="")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from assay.analysis.compare import compare_runs

    pa, pb = Path(args.run_a), Path(args.run_b)
    if not pa.is_file():
        raise CLIError(f"file not found: {args.run_a}")
    if not pb.is_file():
        raise CLIError(f"file not found: {args.run_b}")
    try:
        comp = compare_runs(
            pa, pb, label_a=args.label_a or pa.name, label_b=args.label_b or pb.name, rtol=args.rtol, atol=args.atol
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


def _parse_threshold_item(raw: str) -> tuple[str, Any]:
    from assay.core.prereg import no_duplicate_object_pairs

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
            object_pairs_hook=no_duplicate_object_pairs,
        )
    except ValueError as e:
        if "non-finite" in str(e) or "duplicate JSON key" in str(e):
            raise CLIError(f"--threshold {key!r}: {e}") from None
        val = val_stripped
    return key, val


def _cmd_prereg(args: argparse.Namespace) -> int:
    from assay.core.prereg import (
        DETERMINISTIC_VERBS,
        PreregSpec,
        no_duplicate_object_pairs,
        normalize_mode,
        normalize_verb,
        provenance_receipt,
    )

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
                    object_pairs_hook=no_duplicate_object_pairs,
                )
            except ValueError as e:
                raise CLIError(f"--thresholds-json: {e}") from None
            if not isinstance(raw_t, dict):
                raise CLIError("--thresholds-json must be a JSON object")
            thresholds.update(raw_t)
        for item in args.threshold or []:
            k, v = _parse_threshold_item(item)
            thresholds[k] = v
        try:
            norm_verb = normalize_verb(args.verb)
            norm_mode = normalize_mode(args.mode) if args.mode is not None else None
        except ValueError as e:
            raise CLIError(str(e)) from None
        default_zero_verbs = DETERMINISTIC_VERBS | {"scan"}
        is_zero_mode = (
            (norm_verb in default_zero_verbs and norm_mode not in ("contrastive", "tuned_lens"))
            or (norm_verb == "patch" and norm_mode == "dla")
            or (norm_verb == "geometry" and norm_mode == "spectrum")
            or (norm_verb == "moe" and norm_mode == "routing")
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
        print(f"assay prereg check: {len(receipt['deviations'])} deviation(s) found", file=sys.stderr)
        return 1
    return 0
