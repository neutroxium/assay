"""Hybrid recurrent-state, looped-depth, and routed-MoE CLI commands (v0.7.0)."""

from __future__ import annotations

import argparse

from .common import CLIError, _emit, _f, _floats, _load, _model_label


def _load_with_provider(args: argparse.Namespace, kind: str, loader):
    provider = getattr(args, "model_provider", None)
    if provider is not None:
        return provider(args, kind, loader)
    return loader(args)


def _load_hybrid(args: argparse.Namespace):
    if args.tiny:
        from assay.core.testing import tiny_hybrid_model

        return _load_with_provider(args, "single_hybrid", lambda a: tiny_hybrid_model(seed=a.seed))
    return _load(args)


def _load_looped(args: argparse.Namespace):
    if args.tiny:
        from assay.core.testing import tiny_looped_model

        def _make(a: argparse.Namespace):
            steps = a.loop_steps if a.loop_steps is not None else 3
            return tiny_looped_model(seed=a.seed, total_ut_steps=steps)

        return _load_with_provider(args, "single_looped", _make)
    return _load(args)


def _load_moe(args: argparse.Namespace):
    if args.tiny:
        from assay.core.testing import tiny_moe_model

        return _load_with_provider(args, "single_moe", lambda a: tiny_moe_model(seed=a.seed))
    return _load(args)


def _cmd_hybrid(args: argparse.Namespace) -> int:
    from assay.analysis import hybrid as HY

    mode = args.mode.replace("-", "_")
    layers = args.layer or None
    if mode == "state_transfer":
        if args.lanes:
            raise CLIError("--lanes is only valid with --mode lanes")
        scales = _floats(args.placebo_scales, "--placebo-scales") if args.placebo_scales else (1.0, 1.25, 1.5)
        if any(s <= 0.0 for s in scales):
            raise CLIError("--placebo-scales values must be > 0")
        h = _load_hybrid(args)
        r = HY.audit_state_transfer(
            h,
            layers=layers,
            placebo_scales=scales,
            n_controls=args.n_controls,
            seed=args.seed,
        )
        lbl = "tiny-hybrid (random weights)" if args.tiny else _model_label(args, h)
        lines = [
            f"Hybrid recurrent-state transfer audit on {lbl} (layers={r.layers}, {r.n_prompts} prompt(s), "
            f"{r.n_controls} Haar controls):",
            f"  donor splice: gap_rec={r.donor_logit_gap_recovery:+.4f} "
            f"(95% CI [{r.donor_logit_gap_recovery_ci_95[0]:+.4f}, {r.donor_logit_gap_recovery_ci_95[1]:+.4f}], "
            f"p={_f(r.p_gap_recovery, '.3g')}, holm={_f(r.p_gap_recovery_holm, '.3g')})",
            f"  donor KL={r.donor_kl_from_clean:.4g} (holm={_f(r.p_kl_holm, '.3g')})  "
            f"flip={r.donor_greedy_flip_rate:.1%} (holm={_f(r.p_flip_rate_holm, '.3g')})  "
            f"restored={r.restored}",
        ]
        for pe in r.placebo_results:
            lines.append(
                f"  placebo x{pe.scale:g}: gap_rec={pe.logit_gap_recovery:+.4f}  "
                f"KL={pe.kl_from_clean:.4g}  flip={pe.greedy_flip_rate:.1%}  norm_ratio={pe.norm_ratio_mean:.3f}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0 if r.restored else 1

    # lanes mode
    if args.placebo_scales:
        raise CLIError("--placebo-scales is only valid with --mode state-transfer")
    target_lanes = None
    if args.lanes:
        parts = [p.strip() for p in args.lanes.replace(";", ",").split(",") if p.strip()]
        try:
            target_lanes = [int(p) for p in parts]
        except ValueError:
            raise CLIError(f"--lanes must be comma-separated integers, got {args.lanes!r}") from None
    prompts = [t for t in (args.text or []) if t.strip()] or None
    h = _load_hybrid(args)
    r = HY.audit_residual_lanes(
        h,
        prompts=prompts,
        target_lanes=target_lanes,
        layers=layers,
        n_controls=args.n_controls,
        seed=args.seed,
    )
    lbl = "tiny-hybrid (random weights)" if args.tiny else _model_label(args, h)
    lines = [
        f"Hybrid multi-lane residual audit on {lbl} (hc_count={r.hc_count}, target_lanes={r.target_lanes}, "
        f"{r.n_prompts} prompt(s), {r.n_controls} orthogonal nulls):",
        f"  necessity KL={r.target_necessity_kl:.4g} "
        f"(95% CI [{r.target_necessity_kl_ci_95[0]:.4g}, {r.target_necessity_kl_ci_95[1]:.4g}], "
        f"p={_f(r.p_necessity, '.3g')}, holm={_f(r.p_necessity_holm, '.3g')}, p_disc={_f(r.p_discrete_necessity, '.3g')})",
        f"  sufficiency ret={r.target_sufficiency_retention:+.4f} "
        f"(KL={r.target_sufficiency_kl_to_clean:.4g}, p={_f(r.p_sufficiency, '.3g')}, "
        f"holm={_f(r.p_sufficiency_holm, '.3g')})  restored={r.restored}",
    ]
    for le in r.lane_entries:
        lines.append(
            f"  lane {le.lane}: nec_KL={le.necessity_kl:.4g}  nec_flip={le.necessity_flip_rate:.1%}  "
            f"suf_ret={le.sufficiency_retention:+.4f}  suf_top1={le.sufficiency_top1_agree:.1%}"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0 if r.restored else 1


def _cmd_loop(args: argparse.Namespace) -> int:
    from assay.analysis import looped as LP

    mode = args.mode.replace("-", "_")
    prompts = [t for t in (args.text or []) if t.strip()] or None
    h = _load_looped(args)
    layer = int(args.layer)
    if not 0 <= layer < h.n_layers:
        raise CLIError(f"--layer {layer} out of range [0, {h.n_layers})")
    neuron = int(args.neuron)
    if not 0 <= neuron < h.d_mlp:
        raise CLIError(f"--neuron {neuron} out of range [0, {h.d_mlp})")
    direction = h.adapter.w_down(layer)[:, neuron].detach().float().cpu()
    lbl = f"{h.name} (random weights)" if args.tiny else _model_label(args, h)

    if mode == "persistence":
        if args.doses:
            raise CLIError("--doses is only valid with --mode geometry")
        dose = float(args.dose)
        if dose == 0.0:
            raise CLIError("--dose must be non-zero")
        iv = LP.LoopVisitIntervention(pass_idx=args.pass_idx, layer_idx=layer, direction=direction, dose=dose)
        r = LP.audit_loop_persistence(
            h, iv, prompts=prompts, loop_steps=args.loop_steps, n_controls=args.n_controls, seed=args.seed,
        )
        lines = [
            f"Looped persistence audit on {lbl} (inject=(pass={r.inject_pass}, layer={r.inject_layer}, "
            f"rem_vis={r.inject_rem_vis}), {r.loop_steps} passes, {r.n_controls} Haar controls):",
            f"  hook-isolation causality check={r.causality_barrier_ok} (max_diff={r.causality_barrier_max_diff:.3g})  "
            f"restored={r.restored}",
            f"  final KL={r.final_kl:.4g} (holm={_f(r.p_final_kl_holm, '.3g')})  "
            f"logit_shift={r.final_logit_shift:.4g} (holm={_f(r.p_final_logit_shift_holm, '.3g')})  "
            f"cos_ret={r.final_cosine_retention:+.4f} (holm={_f(r.p_final_cosine_holm, '.3g')})",
        ]
        for pm in r.pass_metrics:
            lines.append(
                f"  pass {pm.pass_idx} (rem_vis={pm.rem_vis}): KL={pm.kl:.4g}  shift={pm.logit_shift:.4g}  "
                f"||dr||={pm.resid_l2:.4g}  ret={pm.norm_retention:.3f}  cos={pm.cosine_retention:+.3f}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0 if (r.restored and r.causality_barrier_ok) else 1

    # geometry mode
    doses = _floats(args.doses, "--doses") if args.doses else (0.5, 1.0, 2.0)
    if any(d <= 0.0 for d in doses):
        raise CLIError("--doses values must be > 0")
    r = LP.compare_loop_steering_geometries(
        h, direction, prompts=prompts, visit=(args.pass_idx, layer), doses=doses,
        loop_steps=args.loop_steps, n_controls=args.n_controls, seed=args.seed,
    )
    lines = [
        f"Looped steering geometry comparison on {lbl} (visit=(pass={r.visit_pass}, layer={r.visit_layer}), "
        f"rem_vis={r.visit_rem_vis}, {r.n_controls} Haar controls):",
        f"  Lorentz Pareto-dominates: {r.lorentz_dominates_count}/{len(r.dose_entries)} doses  "
        f"(mean eff: Lorentz={r.mean_lorentz_efficiency:+.3g} vs Euclidean={r.mean_euclidean_efficiency:+.3g})  "
        f"restored={r.restored}",
    ]
    for de in r.dose_entries:
        lines.append(
            f"  dose={de.dose:g} (||d||={de.matched_delta_norm:.3g}): "
            f"Lorentz gain={de.lorentz_target_gain:+.4f} KL={de.lorentz_collateral_kl:.4g} (holm={_f(de.p_lorentz_gain_holm, '.3g')}) | "
            f"Euclidean gain={de.euclidean_target_gain:+.4f} KL={de.euclidean_collateral_kl:.4g} (holm={_f(de.p_euclidean_gain_holm, '.3g')})"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0 if r.restored else 1


def _cmd_moe(args: argparse.Namespace) -> int:
    from assay.analysis import moe as MO

    mode = args.mode.replace("-", "_")
    prompts = [t for t in (args.text or []) if t.strip()] or None
    h = _load_moe(args)
    lbl = f"{h.name} (random weights)" if args.tiny else _model_label(args, h)

    if mode == "routing":
        if args.experts:
            raise CLIError("--experts is only valid with --mode knockout")
        if args.compile_check:
            raise CLIError("--compile-check is only valid with --mode knockout")
        layers = args.layer or None
        r = MO.audit_moe_routing(h, texts=prompts, layers=layers)
        lines = [
            f"Routed MoE diagnostics on {lbl} (layers={r.moe_layers}, {r.n_prompts} prompt(s)):",
            f"  mean norm_entropy={r.mean_normalized_entropy:.3f}  mean Gini={r.mean_load_balance_gini:.3f}  "
            f"router_lens top-1={r.mean_token_lens_top1_agreement:.1%}  cos={r.mean_token_lens_logit_cosine:+.3f}",
        ]
        for le in r.layer_entries:
            lines.append(
                f"  L{le.layer} ({le.num_experts}E top-{le.top_k}): H={le.mean_routing_entropy:.3f} "
                f"(eff={le.mean_effective_experts:.2f}, active={le.active_experts}/{le.num_experts}, Gini={le.load_balance_gini:.3f}, "
                f"CV={le.load_balance_cv:.3f}, margin={le.router_margin_mean:.3f}, p10={le.router_margin_p10:.3f})  "
                f"lens top-1={le.token_lens_top1_agreement:.1%} norm_rho={le.resid_norm_router_norm_spearman:+.3f}"
            )
        lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
        _emit(args, r, "\n".join(lines))
        return 0 if r.hooks_clean else 1

    # knockout mode
    layer = args.layer[0] if args.layer else 0
    if args.layer and len(args.layer) > 1:
        raise CLIError("--mode knockout takes a single --layer index")
    if args.experts:
        parts = [p.strip() for p in args.experts.replace(";", ",").split(",") if p.strip()]
        try:
            experts = [int(p) for p in parts]
        except ValueError:
            raise CLIError(f"--experts must be comma-separated integers, got {args.experts!r}") from None
    else:
        experts = [0]
    r = MO.audit_moe_experts(
        h, layer=layer, experts=experts, prompts=prompts,
        n_controls=args.n_controls, seed=args.seed, compile_check=bool(args.compile_check),
    )
    lines = [
        f"Routed MoE expert knockout on {lbl} (L{r.layer} experts={r.target_experts}/{r.num_experts}, "
        f"{r.n_prompts} prompt(s), unique controls: rand={r.n_unique_random_controls}, freq={r.n_unique_freq_controls}):",
        f"  KL={r.target_kl:.4g} (95% CI [{r.target_kl_ci_95[0]:.4g}, {r.target_kl_ci_95[1]:.4g}], "
        f"p_rand_holm={_f(r.p_kl_random_holm, '.3g')}, p_freq_holm={_f(r.p_kl_freq_matched_holm, '.3g')})",
        f"  logit_shift={r.target_logit_shift:.4g}  flip={r.target_greedy_flip_rate:.1%}  "
        f"coverage={r.target_token_coverage:.1%}  restored={r.restored}",
    ]
    if r.compile_check is not None:
        cc = r.compile_check
        lines.append(
            f"  compile_check: equal={cc.equal} (max_diff={cc.max_abs_diff:.3g} <= {cc.tolerance:.3g})  "
            f"weights_restored={cc.weights_restored}"
        )
    lines += [f"warning: {w}" for w in r.warnings] + ["", r.caveat]
    _emit(args, r, "\n".join(lines))
    return 0 if (r.restored and (r.compile_check is None or r.compile_check.equal)) else 1
