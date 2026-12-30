"""Patching, feature-basis, and representation-geometry CLI commands (patch, features, geometry)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .common import (
    CLIError,
    _emit,
    _f,
    _load,
    _load_pair,
    _model_label,
    _read_lines,
    _read_text_file,
    _texts,
)


def _read_patch_prompts_json(path: str, *, need_corrupt: bool) -> tuple[list[str], list[str], list[Any], list[Any]]:
    from assay.core.prereg import no_duplicate_object_pairs

    raw_text = _read_text_file(path, "--prompts-json")
    try:
        data = json.loads(
            raw_text,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite number {c} in JSON")),
            object_pairs_hook=no_duplicate_object_pairs,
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
    if (
        not isinstance(corrupt, list)
        or len(corrupt) != len(clean)
        or not all(isinstance(x, str) and x.strip() for x in corrupt)
    ):
        raise CLIError(f'--prompts-json {path}: "corrupt_prompts" must be a string list matching clean_prompts length')
    if (
        not isinstance(targets, list)
        or not isinstance(foils, list)
        or len(targets) != len(clean)
        or len(foils) != len(clean)
    ):
        raise CLIError(f'--prompts-json {path}: "targets" and "foils" must be lists matching clean_prompts length')
    return clean, corrupt, targets, foils


def _patch_dla(args: argparse.Namespace, PA: Any, h: Any, clean: list[str], targets: list[Any], foils: list[Any], preset_name: str) -> int:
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


def _patch_activation(
    args: argparse.Namespace, PA: Any, h: Any, clean: list[str], corrupt: list[str], targets: list[Any], foils: list[Any], layers: Any, preset_name: str
) -> int:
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


def _patch_atp(
    args: argparse.Namespace, PA: Any, h: Any, clean: list[str], corrupt: list[str], targets: list[Any], foils: list[Any], layers: Any, preset_name: str
) -> int:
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
        lines.append(f"    {e.ref:<10} atp={e.atp_delta:+.4g}  causal={e.causal_delta:+.4g}  err={e.abs_error:.3e}")
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0


def _patch_mediators(
    args: argparse.Namespace, PA: Any, h: Any, clean: list[str], corrupt: list[str], targets: list[Any], foils: list[Any], layers: Any, preset_name: str
) -> int:
    explicit_heads = None
    if args.heads:
        explicit_heads = [tok.strip() for item in args.heads for tok in item.split(",") if tok.strip()]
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


def _patch_circuit(
    args: argparse.Namespace, PA: Any, h: Any, clean: list[str], corrupt: list[str], targets: list[Any], foils: list[Any], layers: Any, preset_name: str
) -> int:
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
        suite = PA.get_patching_preset(args.preset or "ioi")
        clean = suite["clean_prompts"]
        corrupt = suite["corrupt_prompts"]
        targets = suite["targets"]
        foils = suite["foils"]
        preset_name = suite["name"]

    h = _load(args)
    layers = args.layer or None
    if args.mode == "dla":
        return _patch_dla(args, PA, h, clean, targets, foils, preset_name)
    if args.mode in ("denoise", "noise"):
        return _patch_activation(args, PA, h, clean, corrupt, targets, foils, layers, preset_name)
    if args.mode == "atp":
        return _patch_atp(args, PA, h, clean, corrupt, targets, foils, layers, preset_name)
    if args.mode == "mediators":
        return _patch_mediators(args, PA, h, clean, corrupt, targets, foils, layers, preset_name)
    return _patch_circuit(args, PA, h, clean, corrupt, targets, foils, layers, preset_name)


def _features_sae(args: argparse.Namespace, FT: Any, h: Any, n_controls: int, inline: Any) -> int:
    if inline is not None or args.preset or args.pos_file or args.neg_file:
        raise CLIError("--preset / --pos-file / --neg-file are only valid in lrh or compare mode")
    if not args.sae:
        raise CLIError("--mode sae requires --sae PATH or --sae tiny")
    if args.sae.strip().lower() == "tiny":
        if args.sae_subfolder or args.sae_revision:
            raise CLIError("--sae-subfolder and --sae-revision cannot be used with --sae tiny")
        layer_i = args.layer if args.layer is not None else min(1, h.n_layers - 1)
        sae = FT.tiny_sae(h, layer=layer_i, seed=args.seed)
    else:
        sae = FT.load_sae(args.sae, layer=args.layer, subfolder=args.sae_subfolder, revision=args.sae_revision)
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


def _features_lrh(
    args: argparse.Namespace, FT: Any, h: Any, layer_i: int, lrh_pos: str, n_controls: int, n_perm: int, inline: Any
) -> int:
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


def _features_compare(
    args: argparse.Namespace, FT: Any, h: Any, layer_i: int, lrh_pos: str, n_controls: int, inline: Any
) -> int:
    sae_obj = None
    if args.sae:
        if args.sae.strip().lower() == "tiny":
            if args.sae_subfolder or args.sae_revision:
                raise CLIError("--sae-subfolder and --sae-revision cannot be used with --sae tiny")
            sae_obj = FT.tiny_sae(h, layer=layer_i, seed=args.seed)
        else:
            sae_obj = FT.load_sae(
                args.sae, layer=layer_i, subfolder=args.sae_subfolder, revision=args.sae_revision
            )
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


def _cmd_features(args: argparse.Namespace) -> int:
    from assay.analysis import features as FT

    if not (0.0 < args.train_frac < 1.0):
        raise CLIError(f"--train-frac must lie strictly in (0, 1), got {args.train_frac!r}")
    inline = getattr(args, "inline_contrast", None)
    if args.preset and (args.pos_file or args.neg_file or inline is not None):
        raise CLIError("give either --preset or --pos-file/--neg-file, not both")
    if inline is not None and (args.pos_file or args.neg_file):
        raise CLIError("inline prompts cannot be combined with --pos-file/--neg-file")
    if bool(args.pos_file) != bool(args.neg_file):
        raise CLIError("--pos-file and --neg-file go together")

    if (args.sae_subfolder or args.sae_revision) and not args.sae:
        raise CLIError("--sae-subfolder and --sae-revision require --sae")
    n_controls = (79 if args.mode == "lrh" else 19) if args.n_controls is None else args.n_controls
    n_perm = 99 if args.n_perm is None else args.n_perm
    h = _load(args)
    if args.mode == "sae":
        return _features_sae(args, FT, h, n_controls, inline)

    layer_i = args.layer if args.layer is not None else min(1, h.n_layers - 1)
    lrh_pos = "mean" if args.position == "mean" else "last"
    if args.mode == "lrh":
        return _features_lrh(args, FT, h, layer_i, lrh_pos, n_controls, n_perm, inline)
    return _features_compare(args, FT, h, layer_i, lrh_pos, n_controls, inline)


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
            proc_s = f"  R_rot={_f(r.diag_procrustes_r_rot[L], '+.3f')}" if r.diag_procrustes_r_rot is not None else ""
            lines.append(
                f"  L{L:<3} CKA_u={_f(r.diag_debiased_cka[L], '+.4f')}  CKA_b={_f(r.diag_biased_cka[L], '+.4f')}  "
                f"peak=L{r.peak_target_layer[L]} (shift={r.depth_shifts[L]})  "
                f"p={_f(r.p_diag_cka[L], '.3g')}  holm={_f(r.p_diag_cka_holm[L], '.3g')}{proc_s}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0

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
