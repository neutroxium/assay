"""Human-readable CLI text formatters for audit, decompose, and transplant results."""

from __future__ import annotations

from .common import _f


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
        lines.append(
            f"    {t.term:<16} dose {t.dose_resid:+.4g} resid  da {t.delta_act_raw:+.4g}  natural |a| peak "
            f"{t.natural_abs_peak:.4g}  ratio {t.abs_dose_to_abs_peak_ratio:.3g}  {t.ood_regime}"
        )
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
        lines.append(
            f"(d) position split: KL from clean all {ps.kl_all_from_clean:.4g}, prefix only "
            f"{ps.kl_prefix_from_clean:.4g}, generation only {ps.kl_gen_from_clean:.4g}; prefix persistence "
            f"share {ps.prefix_persistence_share:.1%}; boundary parity {ps.boundary_parity_max_diff:.1e}"
        )
    f = r.verdict_flags
    lines.append(
        f"flags: ood_free={f['ood_free']} beats_random_neurons={f['beats_random_neurons_prompt']} "
        f"beats_rotated_mixtures={f['beats_rotated_mixtures_prompt']} "
        f"prefix_sufficient={f['prefix_sufficient']} power_sufficient={pwr}"
    )
    lines += [f"warning: {w}" for w in r.warnings]
    lines += ["", r.caveat]
    return "\n".join(lines)


def _decomp_text(name: str, r) -> str:
    from assay.analysis.interactions import remainder_label

    c = r.conditions
    auroc = "n/a" if r.heldout_auroc is None else f"{r.heldout_auroc:.2f}"
    nec = "n/a" if r.necessity_drop_fraction is None else f"{r.necessity_drop_fraction:.1%}"
    lines = [
        f"{name}: layer {r.target_layer} ({r.scope}, {r.position}) |v| {r.vector_norm:.4g}, held-out AUROC "
        f"{auroc}; MLP share {r.mlp_proj_fraction:.1%}, remainder ({remainder_label(r.scope, r.target_layer)}) "
        f"{r.rem_proj_fraction:.1%}; top {r.k_used} carry {r.top_k_proj_fraction:.1%}; privileged-basis gap "
        f"{r.privileged_basis_gap:+.3f}; necessity drop {nec}; privilege gate "
        f"{'PASS' if r.passes_privilege_gate else 'fail'}"
    ]
    for k in ("full_vector", "top_k_neurons", "rotated_top_k", "random_neurons"):
        m = c[k]
        lines.append(
            f"    {k:<15} logit cosine {m.logit_cosine:+.3f}  logit projection {m.logit_recovery:+.3f}  "
            f"KL recovery {m.kl_recovery:+.3f}  unrelated d loss {m.unrelated_loss_delta:+.4f}"
        )
    lines.append("    top neurons: " + ", ".join(n.ref for n in r.top_neurons[: min(10, r.k_used)]))
    return "\n".join(lines)


def _transplant_text(r, label_b: str, label_t: str) -> str:
    ref, wd = r.reference, r.weight_diff
    lines = [
        f"Transplant audit: base {label_b} -> target {label_t} ({r.family}, {r.n_layers} layers, d_mlp {r.d_mlp}, "
        f"{'gated' if r.gated else 'non-gated'} MLP)",
        f"  weight diff: ||dW||_F {wd.total.diff_frob:.4g} (rel {wd.total.rel_frob:.3g}); "
        f"{wd.total.n_modified:,} of {wd.total.n_params:,} parameters changed",
        f"  reference on {ref['n_target_prompts']} target prompt(s) ({ref['n_target_positions']} positions): "
        f"KL(P_T || P_B) {ref['kl_base_to_target']:.4g}, base top-1 match {ref['top1_match_base']:.1%}; "
        f"target's own drift on {ref['n_base_texts']} base text(s) KL(P_B || P_T) "
        f"{ref['collateral_reference_kl']:.4g}",
        f"  sanity: full transplant kl_recovery {_f(r.sanity['full_transplant_kl_recovery'], '.6f')}, "
        f"full revert kl_knockout {_f(r.sanity['full_revert_kl_knockout'], '.6f')} (both should be 1)",
        "",
        "Components      rel_frob  suff kl_rec  top1   collateral  nec knockout  efficiency",
    ]
    for c, a in r.components.items():
        s, n = a.sufficiency, a.necessity
        lines.append(
            f"  {c:<13} {a.rel_frob:9.3g}  {s.kl_recovery:+11.4f}  {s.top1_match_target:5.1%}  "
            f"{_f(s.collateral_kl_base, '10.4g')}  {_f(n.kl_knockout if n else None, '12.4f')}  "
            f"{a.efficiency:+10.3g}{'  (no diff)' if a.zero_diff else ''}"
        )
    nmc = r.norm_matched_channels
    if nmc is not None:
        lines.append("")
        if "skipped" in nmc:
            lines.append(f"Norm-matched SwiGLU channels: skipped ({nmc['skipped']})")
        else:
            lines.append(f"Norm-matched SwiGLU channels (each dW scaled to ||dW||_F = f_min = {nmc['f_min']:.4g}):")
            for c, a in nmc["channels"].items():
                ne = a["necessity"]
                lines.append(
                    f"  {c:<9} scale {a['scale']:.3g}  ||dW||_F {a['diff_frob']:.4g}  suff kl_rec "
                    f"{a['sufficiency']['kl_recovery']:+.4f}  nec knockout "
                    f"{_f(ne['kl_knockout'] if ne else None)}"
                )
    if r.depth_quartiles:
        lines += ["", "Depth quartiles"]
        for q in r.depth_quartiles:
            span = f"L{q.layers[0]}-{q.layers[-1]}"
            lines.append(
                f"  {q.quartile} {span:<9} rel_frob {q.rel_frob:.3g}  suff kl_rec "
                f"{q.sufficiency.kl_recovery:+.4f}  collateral {_f(q.sufficiency.collateral_kl_base, '.4g')}  "
                f"nec knockout {_f(q.necessity.kl_knockout if q.necessity else None)}"
            )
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
            lines.append(
                f"  {t.frac:6.1%}  k={t.k:<7} dW share {t.frob_fraction_of_mlp:6.1%}  kl_rec "
                f"{t.kl_recovery:+.4f}  p_rnd {t.p_random_subset:.3g}  p_perm {t.p_permuted_index:.3g}  "
                f"collateral {_f(t.collateral_kl_base, '.4g')}"
            )
    rec = r.recruitment
    if rec is not None:
        qs = ", ".join(f"{k} {_f(v, '+.3f')}" for k, v in rec.spearman_rho_quartiles.items())
        lines += [
            "",
            f"Recruitment ({rec.n_passages} Base passages, {rec.n_tokens} tokens): Spearman rho(Base peak "
            f"|a|, neuron diff norm) {_f(rec.spearman_rho, '+.3f')} ({qs}); median within-layer Base-peak "
            f"percentile of the top-1% moved {_f(rec.median_base_peak_percentile_top1pct, '.1f')}, top-5% "
            f"{_f(rec.median_base_peak_percentile_top5pct, '.1f')}",
        ]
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
    lines += [
        "",
        f"Weights restored bit for bit: base {'YES' if ig['base_restored_bit_for_bit'] else 'NO'}, target "
        f"{'YES' if ig['target_restored_bit_for_bit'] else 'NO'} (sha256 {ig['base_sha256_after'][:16]} / "
        f"{ig['target_sha256_after'][:16]})",
    ]
    lines += [f"warning: {w}" for w in r.warnings]
    lines += ["", r.caveat]
    return "\n".join(lines)
