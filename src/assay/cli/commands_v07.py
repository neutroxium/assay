"""Hybrid recurrent-state, looped-depth, and routed-MoE CLI commands (v0.7.0)."""

from __future__ import annotations

import argparse

from .common import CLIError, _emit, _f, _floats, _load, _model_label


def _load_hybrid(args: argparse.Namespace):
    if args.tiny:
        from assay.core.testing import tiny_hybrid_model

        return tiny_hybrid_model(seed=args.seed)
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
