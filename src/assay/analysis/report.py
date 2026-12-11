"""Technical report renderer for every ``assay --json`` output (Markdown).

Renders calm, understated technical summaries with GitHub-flavoured Markdown tables, exact p-values (including
Holm-Bonferroni adjusted p-values when present), cryptographic hashes/fingerprints, warnings, and caveats for all
assay result payloads: ``audit``, ``transplant``, ``phase_curve``, ``phase_landscape``, ``ablate``, ``steer``,
``verify``, ``oscilloscope``, ``decompose``, ``interactions_coupled``, ``interactions_synergy``, ``scan``,
``erasure``, ``trajectory``, and ``compare``.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from assay.core.prereg import MAX_PREREG_BYTES, _reject_constant, infer_result_kind
from assay.core.stats import json_safe

__all__ = [
    "REPORT_KINDS",
    "load_result_json",
    "detect_report_kind",
    "render_markdown_report",
    "render_html_report",
]

REPORT_KINDS: tuple[str, ...] = (
    "audit",
    "transplant",
    "phase_curve",
    "phase_landscape",
    "ablate",
    "steer",
    "verify",
    "oscilloscope",
    "decompose",
    "interactions_coupled",
    "interactions_synergy",
    "scan",
    "erasure",
    "trajectory",
    "compare",
)


def load_result_json(source: Mapping[str, Any] | str | Path | Any) -> dict[str, Any]:
    """Load an assay result from a dataclass/object with ``to_dict()``, a mapping, or a local JSON file."""
    to_dict = getattr(source, "to_dict", None)
    if callable(to_dict) and not isinstance(source, type):
        data = json_safe(to_dict())
        if not isinstance(data, dict):
            raise ValueError("to_dict() did not return a mapping")
        return data
    if isinstance(source, Mapping):
        return json_safe(dict(source))
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"result JSON file not found: {p}")
        limit = MAX_PREREG_BYTES * 8  # 16 MiB
        if p.stat().st_size > limit:
            raise ValueError(f"result file exceeds {limit}-byte limit")
        try:
            text = p.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ValueError("result file is not valid UTF-8") from e
        try:
            data = json.loads(text, parse_constant=_reject_constant)
        except json.JSONDecodeError as e:
            raise ValueError(f"result file is not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"result JSON must be an object, got {type(data).__name__}")
        return data
    raise TypeError(f"expected a result object, mapping, or JSON path, got {type(source).__name__}")


def detect_report_kind(data: Mapping[str, Any]) -> str:
    """Detect the assay report kind for ``data`` (including ``compare``; ``unknown`` fallback)."""
    if data.get("kind") == "compare" or ("metric_diffs" in data and "verdict_changes" in data and "exact_match" in data):
        return "compare"
    inferred = infer_result_kind(data)
    return inferred if inferred is not None else "unknown"


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == 0.0:
            return "0"
        if abs(v) < 1e-3 or abs(v) >= 1e4:
            return f"{v:.{digits}g}"
        return f"{v:.{digits}f}"
    return str(v).replace("|", r"\|").replace("\n", " ")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_No rows._"
    str_rows = [[_fmt(cell) for cell in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(headers)]
    hdr = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    sep = "| " + " | ".join("-" * max(3, w) for w in widths) + " |"
    body = ["| " + " | ".join(cell.ljust(w) for cell, w in zip(r, widths)) + " |" for r in str_rows]
    return "\n".join([hdr, sep, *body])


def _append_warnings_caveat(lines: list[str], data: Mapping[str, Any]) -> None:
    warns = data.get("warnings")
    if isinstance(warns, list) and warns:
        lines += ["", "## Warnings", ""]
        for w in warns:
            lines.append(f"- {w}")
    cav = data.get("caveat")
    if isinstance(cav, str) and cav.strip():
        lines += ["", "## Caveat", "", cav.strip()]


def _render_audit_md(d: Mapping[str, Any], lines: list[str]) -> None:
    rec = d.get("recipe") or {}
    da = d.get("dose_audit") or {}
    rn = d.get("random_neuron_controls") or {}
    rm = d.get("rotated_mixture_controls") or {}
    ps = d.get("position_split")
    flags = d.get("verdict_flags") or {}
    lines += [
        f"- **Model:** `{d.get('model', 'unknown')}`",
        f"- **Recipe:** `{rec.get('canonical', 'n/a')}` (`sha256`: `{str(rec.get('sha256', ''))[:16]}`)",
        f"- **Verdict flags:** ood_free={_fmt(flags.get('ood_free'))}, "
        f"beats_random_neurons_prompt={_fmt(flags.get('beats_random_neurons_prompt'))}, "
        f"beats_rotated_mixtures_prompt={_fmt(flags.get('beats_rotated_mixtures_prompt'))}, "
        f"prefix_sufficient={_fmt(flags.get('prefix_sufficient'))}",
    ]
    ci = d.get("prompt_kl_ci_95") or rn.get("prompt_kl_ci_95")
    if isinstance(ci, list) and len(ci) == 2:
        lines.append(f"- **Prompt KL 95% bootstrap CI:** [{_fmt(ci[0])}, {_fmt(ci[1])}]")

    lines += ["", "## Axis (a) Natural Range", ""]
    terms = da.get("terms") or []
    lines.append(
        _md_table(
            ["Term", "Dose (resid)", "Delta Act", "Natural |a| Peak", "|da|/Peak", "Regime"],
            [
                [
                    t.get("term"),
                    t.get("dose_resid"),
                    t.get("delta_act_raw"),
                    t.get("natural_abs_peak"),
                    t.get("abs_dose_to_abs_peak_ratio"),
                    t.get("ood_regime"),
                ]
                for t in terms
            ],
        )
    )
    lines += ["", "## Axes (b) & (c) Null-Calibrated Controls", ""]
    lines.append(
        _md_table(
            ["Axis", "Metric", "Recipe", "Rank", "p-value", "Holm p"],
            [
                ["Random neurons", "Eval KL", rn.get("kl_recipe"), rn.get("rank_eval_kl"), rn.get("p_eval_kl"), rn.get("p_eval_kl_holm")],
                ["Random neurons", "Prompt KL", rn.get("prompt_kl_recipe"), rn.get("rank_prompt_kl"), rn.get("p_prompt_kl"), rn.get("p_prompt_kl_holm")],
                ["Random neurons", "|Delta loss|", rn.get("delta_loss_recipe"), rn.get("rank_abs_delta_loss"), rn.get("p_abs_delta_loss"), rn.get("p_abs_delta_loss_holm")],
                ["Rotated mixtures", "Eval KL", rm.get("kl_recipe"), rm.get("rank_eval_kl"), rm.get("p_eval_kl"), rm.get("p_eval_kl_holm")],
                ["Rotated mixtures", "Prompt KL", rm.get("prompt_kl_recipe"), rm.get("rank_prompt_kl"), rm.get("p_prompt_kl"), rm.get("p_prompt_kl_holm")],
            ],
        )
    )
    if isinstance(ps, Mapping):
        lines += ["", "## Axis (d) Position Split", ""]
        lines.append(
            _md_table(
                ["KL all", "KL prefix", "KL gen", "Prefix share", "Boundary max diff"],
                [[
                    ps.get("kl_all_from_clean"),
                    ps.get("kl_prefix_from_clean"),
                    ps.get("kl_gen_from_clean"),
                    ps.get("prefix_persistence_share"),
                    ps.get("boundary_parity_max_diff"),
                ]],
            )
        )


def _render_transplant_md(d: Mapping[str, Any], lines: list[str]) -> None:
    wd = (d.get("weight_diff") or {}).get("total") or {}
    ig = d.get("integrity") or {}
    lines += [
        f"- **Base -> Target:** `{d.get('base_model', 'base')}` -> `{d.get('target_model', 'target')}` "
        f"(`{d.get('family', 'unknown')}`, {d.get('n_layers', '?')} layers)",
        f"- **Total weight diff:** ||dW||_F = {_fmt(wd.get('diff_frob'))}, rel_frob = {_fmt(wd.get('rel_frob'))}",
        f"- **Weights restored:** base={_fmt(ig.get('base_restored_bit_for_bit'))}, "
        f"target={_fmt(ig.get('target_restored_bit_for_bit'))} "
        f"(`{str(ig.get('base_sha256_after', ''))[:16]}` / `{str(ig.get('target_sha256_after', ''))[:16]}`)",
        "",
        "## Components",
        "",
    ]
    comps = d.get("components") or {}
    rows = []
    for name, c in comps.items():
        suff = c.get("sufficiency") or {}
        nec = c.get("necessity") or {}
        rows.append([
            name,
            c.get("rel_frob"),
            suff.get("kl_recovery"),
            suff.get("js_recovery"),
            suff.get("top1_match_target"),
            suff.get("collateral_kl_base"),
            nec.get("kl_knockout") if nec else None,
        ])
    lines.append(_md_table(["Component", "rel_frob", "Suff KL rec", "Suff JS rec", "Top-1 match", "Collateral KL", "Nec knockout"], rows))
    nts = d.get("neuron_transplants") or []
    if nts:
        lines += ["", "## Top-k% Neuron Transplants", ""]
        lines.append(
            _md_table(
                ["Frac", "k", "KL rec", "p_rand", "p_rand (Holm)", "p_perm", "p_perm (Holm)"],
                [
                    [t.get("frac"), t.get("k"), t.get("kl_recovery"), t.get("p_random_subset"),
                     t.get("p_random_subset_holm"), t.get("p_permuted_index"), t.get("p_permuted_index_holm")]
                    for t in nts
                ],
            )
        )


def _render_phase_curve_md(d: Mapping[str, Any], lines: list[str]) -> None:
    rec = d.get("recipe") or {}
    lines += [
        f"- **Model:** `{d.get('model', 'unknown')}` | **Recipe:** `{rec.get('canonical', 'n/a')}`",
        f"- **Phase regime (alpha={_fmt(d.get('regime_scale'))}):** `{d.get('phase_regime')}` | "
        f"**Best scale:** {_fmt(d.get('best_scale'))} | **p_sweep:** {_fmt(d.get('p_sweep'))}",
        "",
        "## Dose Points",
        "",
        _md_table(
            ["Scale", "Prompt KL", "Prompt JS", "Null median", "p_rot", "p_rot (Holm)", "PPL ratio", "OOD"],
            [
                [p.get("scale"), p.get("prompt_kl"), p.get("prompt_js"), p.get("null_median"),
                 p.get("p_rotated_prompt"), p.get("p_rotated_prompt_holm"), p.get("ppl_ratio"), p.get("ood_regime")]
                for p in (d.get("points") or [])
            ],
        ),
    ]


def _render_phase_landscape_md(d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Model:** `{d.get('model', 'unknown')}` | **Pair:** L{d.get('layer_a')} N{d.get('neuron_a')} x "
        f"L{d.get('layer_b')} N{d.get('neuron_b')}",
        f"- **Grid max-stat:** p_grid={_fmt(d.get('p_grid'))} (rank {d.get('rank_grid')}) | "
        f"coherent_synergy={_fmt(d.get('has_coherent_synergy'))}, "
        f"coherent_antagonism={_fmt(d.get('has_coherent_antagonism'))}",
        "",
        "## Off-Axis Grid Cells",
        "",
    ]
    rows = []
    for row in d.get("cells") or []:
        for c in row:
            if c.get("dose_a", 0.0) != 0.0 and c.get("dose_b", 0.0) != 0.0:
                rows.append([
                    c.get("dose_a"), c.get("dose_b"), c.get("kl_interaction"), c.get("normalized_kl_interaction"),
                    c.get("p_interaction"), c.get("p_interaction_holm"), c.get("p_normalized_interaction_holm"),
                    c.get("ppl_ratio"), c.get("interaction_class"),
                ])
    lines.append(_md_table(["dose_a", "dose_b", "KL_int", "Norm KL_int", "p_int", "p_int (Holm)", "p_norm (Holm)", "PPL", "Class"], rows))


def _render_ablate_md(d: Mapping[str, Any], lines: list[str]) -> None:
    ref = d.get("ref") or f"L{d.get('layer')} N{d.get('neuron')}"
    lines += [
        f"- **Neuron:** `{ref}` | **Mode:** `{d.get('mode')}` | **Focus:** `{d.get('focus_mode')}`",
        "",
        _md_table(
            ["Delta", "Rank", "p-value", "Controls", "Passages"],
            [[d.get("delta"), d.get("rank"), d.get("p"), d.get("n_controls"), d.get("n_passages")]],
        ),
    ]


def _render_steer_md(d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Neuron:** `{d.get('ref')}` | **Dose:** {_fmt(d.get('dose'))} | **Prompt:** `{d.get('prompt')}`",
        "",
        _md_table(
            ["Dose", "Top-1 Token", "Generated Continuation"],
            [
                [r.get("dose"), (r.get("top") or [["n/a", 0.0]])[0][0], str(r.get("text", ""))[:120]]
                for r in (d.get("rows") or [])
            ],
        ),
    ]


def _render_verify_md(d: Mapping[str, Any], lines: list[str]) -> None:
    eq = d.get("equality") or {}
    ctl = d.get("controls")
    lines += [
        f"- **Procedure:** `{d.get('procedure')}` | **Verified:** `{_fmt(d.get('verified'))}`",
        f"- **Fingerprints:** `{str(eq.get('fingerprint_before', ''))[:16]}` -> `{str(eq.get('fingerprint_after', ''))[:16]}`",
        "",
        _md_table(
            ["Equal", "Max |logit diff|", "Tolerance", "Edit effect", "Restored", "Dtype"],
            [[eq.get("equal"), eq.get("max_abs_diff"), eq.get("tolerance"), eq.get("edit_effect"), eq.get("restored"), eq.get("dtype")]],
        ),
    ]
    if isinstance(ctl, Mapping):
        lines += [
            "",
            "## Matched Random Controls",
            "",
            _md_table(
                ["KL", "Delta loss", "Rank", "p-value"],
                [[ctl.get("kl"), ctl.get("delta_loss"), ctl.get("rank"), ctl.get("p")]],
            ),
        ]


def _render_oscilloscope_md(d: Mapping[str, Any], lines: list[str]) -> None:
    m = d.get("unembed_meter") or {}
    lines += [
        f"- **Model:** `{d.get('model')}` ({d.get('family')}) | **Neuron:** `L{d.get('layer')} N{d.get('neuron')} {d.get('pole', '+')}`",
        f"- **Channel selectivity:** `{d.get('channel_selectivity')}` | **Reconstruction max |err|:** {_fmt(d.get('reconstruction_max_abs_err'))}",
        f"- **Pos-0 sink:** {_fmt(d.get('is_pos0_sink'))} ({_fmt(d.get('pos0_to_body_peak_ratio'))}x body peak)",
        "",
        "## Unembedding Meter",
        "",
        _md_table(
            ["Output role", "Write norm", "eta_u", "Layer pct", "Vocab kurtosis", "Radial share"],
            [[m.get("output_role"), m.get("write_norm"), m.get("eta_u"), m.get("eta_u_layer_pct"), m.get("vocab_kurtosis"), m.get("radial_share")]],
        ),
    ]


def _render_decompose_md(d: Mapping[str, Any], lines: list[str]) -> None:
    if "roles" in d and isinstance(d["roles"], Mapping):
        lines += [f"- **Multi-role decomposition:** {len(d['roles'])} roles", ""]
        rows = []
        for name, rd in d["roles"].items():
            rows.append([name, rd.get("target_layer"), rd.get("heldout_auroc"), rd.get("mlp_proj_fraction"),
                         rd.get("privileged_basis_gap"), rd.get("passes_privilege_gate")])
        lines.append(_md_table(["Role", "Layer", "Held-out AUROC", "MLP share", "Priv-basis gap", "Gate PASS"], rows))
        return
    conds = d.get("conditions") or {}
    lines += [
        f"- **Model:** `{d.get('model')}` | **Layer:** {d.get('target_layer')} ({d.get('scope')}, {d.get('position')})",
        f"- **Held-out AUROC:** {_fmt(d.get('heldout_auroc'))} | **MLP share:** {_fmt(d.get('mlp_proj_fraction'))} | "
        f"**Privilege gate:** {_fmt(d.get('passes_privilege_gate'))}",
        "",
        "## Steering Conditions",
        "",
        _md_table(
            ["Condition", "Logit cosine", "Logit recovery", "KL recovery", "Unrelated dLoss"],
            [
                [k, m.get("logit_cosine"), m.get("logit_recovery"), m.get("kl_recovery"), m.get("unrelated_loss_delta")]
                for k, m in conds.items()
            ],
        ),
    ]


def _render_interactions_md(d: Mapping[str, Any], kind: str, lines: list[str]) -> None:
    if kind == "interactions_coupled":
        lines += [
            f"- **Layers:** L{d.get('src_layer')} ({d.get('pole', '+')}) -> L{d.get('dst_layer')} | **Metric:** `{d.get('metric')}`",
            "",
            _md_table(
                ["Source", "Target", "Cos score", "z-score", "Effect"],
                [[p.get("source"), p.get("target"), p.get("cos_score"), p.get("z_score"), p.get("effect_type")]
                 for p in (d.get("pairs") or [])[:20]],
            ),
        ]
        return
    lines += [
        f"- **Pair:** `{d.get('neuron_a')}` x `{d.get('neuron_b')}` | **Classification:** `{d.get('classification')}`",
        "",
        _md_table(
            ["KL_A", "KL_B", "KL_AB", "KL_int", "p_int", "Norm KL_int", "p_norm"],
            [[d.get("kl_a"), d.get("kl_b"), d.get("kl_ab"), d.get("kl_interaction"), d.get("p_interaction"),
              d.get("normalized_kl_interaction"), d.get("p_normalized_interaction")]],
        ),
    ]


def _render_scan_md(d: Mapping[str, Any], lines: list[str]) -> None:
    mode = d.get("scan_mode", "weight")
    lines += [f"- **Model:** `{d.get('model')}` | **Mode:** `{mode}` | **Layers:** `{d.get('layers')}`", ""]
    if mode == "weight":
        lines.append("## Entropy-Null Candidates")
        lines.append("")
        lines.append(
            _md_table(
                ["Layer", "Neuron", "eta_u", "eta_u pct", "Write norm", "Write z", "Kurtosis"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("eta_u"), c.get("eta_u_layer_pct"),
                     c.get("write_norm"), c.get("write_norm_z"), c.get("vocab_kurtosis")]
                    for c in (d.get("entropy_null_candidates") or [])[:15]
                ],
            )
        )
    elif mode == "contrastive":
        lines += [
            f"- **Split:** train {d.get('n_pos_train')}+{d.get('n_neg_train')} / "
            f"eval {d.get('n_pos_eval')}+{d.get('n_neg_eval')} | **Permutations:** {d.get('n_perm')}",
            f"- **Split hashes:** train `{str(d.get('train_split_sha256', ''))[:16]}` / "
            f"eval `{str(d.get('eval_split_sha256', ''))[:16]}`",
            "",
            _md_table(
                ["Layer", "Neuron", "Pole", "Train d", "Eval d", "Eval AUROC", "p_perm", "p_perm (Holm)"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("pole"), c.get("train_cohens_d"),
                     c.get("eval_cohens_d"), c.get("eval_auroc"), c.get("p_perm"), c.get("p_perm_holm")]
                    for c in (d.get("candidates") or [])[:20]
                ],
            ),
        ]
    else:
        lines += [
            f"- **Passages:** {d.get('n_texts')} ({d.get('n_body_tokens')} body tokens) | "
            f"**Pos-0 sinks:** {len(d.get('pos0_sinks') or [])} | **Dead neurons:** {len(d.get('dead_neurons') or [])}",
            "",
            _md_table(
                ["Layer", "Neuron", "Body kurtosis", "Body crest", "Pos0/body ratio", "Pos0 sink"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("body_kurtosis"), c.get("body_crest"),
                     c.get("pos0_to_body_peak_ratio"), c.get("is_pos0_sink")]
                    for c in (d.get("heavy_tail") or [])[:15]
                ],
            ),
        ]


def _render_erasure_md(d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Model:** `{d.get('model')}` | **Layer:** {d.get('layer')} | **Strength:** {_fmt(d.get('strength'))} | "
        f"**Controls:** {d.get('n_controls')}",
        "",
        _md_table(
            ["Held-out AUROC", "Proj RMS drop", "Target KL", "p_target", "Collateral KL", "Selectivity", "p_selectivity"],
            [[d.get("heldout_auroc", d.get("heldout_auroc_before")), d.get("projection_drop_fraction"),
              d.get("target_kl"), d.get("p_target_kl"), d.get("collateral_kl"), d.get("selectivity_ratio"),
              d.get("p_selectivity")]],
        ),
    ]
    cc = d.get("compile_check")
    if isinstance(cc, Mapping):
        lines += [
            "",
            "## Compiled Weight Check",
            "",
            _md_table(
                ["Equal", "MLP hook max diff", "Leakage before", "Leakage after", "Restored"],
                [[cc.get("equal"), cc.get("mlp_hook_max_abs_diff"), cc.get("write_leakage_before"),
                  cc.get("write_leakage_after"), cc.get("restored")]],
            ),
        ]


def _render_trajectory_md(d: Mapping[str, Any], lines: list[str]) -> None:
    mode = d.get("trajectory_mode", "clean")
    lines += [f"- **Model:** `{d.get('model')}` | **Mode:** `{mode}` | **Layers:** {d.get('n_layers')}", ""]
    if mode == "steered":
        rec = d.get("recipe") or {}
        lines += [
            f"- **Recipe:** `{rec.get('canonical', 'n/a')}` | **Causality barrier (< L{d.get('min_edited_layer')}):** "
            f"`{_fmt(d.get('causality_barrier_ok'))}` (max pre-edit KL {_fmt(d.get('max_pre_edit_kl'))})",
            "",
            _md_table(
                ["Layer", "KL(clean||steered)", "JS", "dH", "dNLL", "Top-1 flip", "||dr||"],
                [
                    [p.get("layer"), p.get("kl_clean_to_steered"), p.get("js_clean_to_steered"),
                     p.get("delta_entropy"), p.get("delta_nll"), p.get("top1_flip_rate"), p.get("resid_l2_diff")]
                    for p in (d.get("layer_stats") or [])
                ],
            ),
        ]
    elif mode == "token_grid":
        tokens = d.get("tokens") or []
        grid = d.get("grid") or []
        lines += [f"- **Tokens ({len(tokens)}):** `{' '.join(str(t) for t in tokens[:24])}`", ""]
        cols = ["Layer"] + [f"t{i}" for i in range(min(8, len(tokens)))]
        rows = [[f"L{row[0].get('layer')}"] + [f"{c.get('top1_token')} ({_fmt(c.get('top1_prob'), 2)})" for c in row[:8]]
                for row in grid if row]
        lines.append(_md_table(cols, rows))
    else:
        lines.append(
            _md_table(
                ["Layer", "NLL", "Entropy", "KL->final", "JS->final", "Top-1 agree", "Median ||r||"],
                [
                    [p.get("layer"), p.get("nll"), p.get("entropy"), p.get("kl_to_final"),
                     p.get("js_to_final"), p.get("top1_agreement_with_final"), p.get("median_resid_norm")]
                    for p in (d.get("layer_stats") or [])
                ],
            )
        )


def _render_compare_md(d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Kind:** `{d.get('compared_kind')}` | **Runs:** `{d.get('label_a')}` vs `{d.get('label_b')}`",
        f"- **Exact match:** {_fmt(d.get('exact_match'))} | **Numeric match:** {_fmt(d.get('numeric_match'))} | "
        f"**Max |delta|:** {_fmt(d.get('max_abs_delta'))} | **Sign changes:** {d.get('n_sign_changes', 0)} | "
        f"**Verdict changes:** {d.get('n_verdict_changes', 0)}",
    ]
    sdiffs = d.get("setting_diffs") or []
    if sdiffs:
        lines += ["", "## Setting & Provenance Differences", ""]
        lines.append(_md_table(["Field", str(d.get("label_a", "A")), str(d.get("label_b", "B"))],
                               [[s.get("field"), s.get("a"), s.get("b")] for s in sdiffs]))
    vdiffs = d.get("verdict_changes") or []
    if vdiffs:
        lines += ["", "## Verdict Changes", ""]
        lines.append(_md_table(["Field", str(d.get("label_a", "A")), str(d.get("label_b", "B"))],
                               [[v.get("field"), v.get("a"), v.get("b")] for v in vdiffs]))
    mdiffs = d.get("metric_diffs") or []
    if mdiffs:
        lines += ["", "## Numeric Metric Diffs", ""]
        lines.append(
            _md_table(
                ["Metric", str(d.get("label_a", "A")), str(d.get("label_b", "B")), "Delta", "Rel delta", "Sign flip"],
                [[m.get("name"), m.get("a"), m.get("b"), m.get("delta"), m.get("rel_delta"), m.get("sign_changed")]
                 for m in mdiffs[:40]],
            )
        )


def render_markdown_report(
    result: Mapping[str, Any] | str | Path | Any,
    *,
    title: str | None = None,
) -> str:
    """Render any saved ``assay --json`` payload (or result object) as understated technical Markdown."""
    data = load_result_json(result)
    kind = detect_report_kind(data)
    heading = title or f"Assay Report: {kind.replace('_', ' ')}"
    lines: list[str] = [f"# {heading}", ""]

    if kind == "audit":
        _render_audit_md(data, lines)
    elif kind == "transplant":
        _render_transplant_md(data, lines)
    elif kind == "phase_curve":
        _render_phase_curve_md(data, lines)
    elif kind == "phase_landscape":
        _render_phase_landscape_md(data, lines)
    elif kind == "ablate":
        _render_ablate_md(data, lines)
    elif kind == "steer":
        _render_steer_md(data, lines)
    elif kind == "verify":
        _render_verify_md(data, lines)
    elif kind == "oscilloscope":
        _render_oscilloscope_md(data, lines)
    elif kind == "decompose":
        _render_decompose_md(data, lines)
    elif kind in ("interactions_coupled", "interactions_synergy"):
        _render_interactions_md(data, kind, lines)
    elif kind == "scan":
        _render_scan_md(data, lines)
    elif kind == "erasure":
        _render_erasure_md(data, lines)
    elif kind == "trajectory":
        _render_trajectory_md(data, lines)
    elif kind == "compare":
        _render_compare_md(data, lines)
    else:
        rows = [[k, v] for k, v in data.items() if not isinstance(v, (dict, list))]
        lines.append(_md_table(["Field", "Value"], rows))

    _append_warnings_caveat(lines, data)
    return "\n".join(lines).rstrip() + "\n"


# ============================================================================ standalone HTML renderer
_HTML_STYLE = """
:root { color-scheme: light dark; }
body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; line-height: 1.5;
       margin: 0; padding: 24px; max-width: 980px; color: #1b1f23; background: #ffffff; }
@media (prefers-color-scheme: dark) {
  body { color: #e6edf3; background: #0d1117; }
  table, th, td { border-color: #30363d; }
  th { background: #161b22; }
  code { background: #161b22; }
  .caveat { background: #161b22; border-left-color: #6e7681; }
}
h1 { font-size: 1.45rem; margin: 0 0 12px 0; border-bottom: 1px solid #d0d7de; padding-bottom: 8px; }
h2 { font-size: 1.1rem; margin: 22px 0 8px 0; }
ul { padding-left: 20px; margin: 6px 0 12px 0; }
li { margin: 3px 0; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em;
       background: #f6f8fa; padding: 1px 4px; border-radius: 3px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 16px 0; font-size: 0.9rem; }
th, td { border: 1px solid #d0d7de; padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; }
p { margin: 8px 0; }
.caveat { background: #f6f8fa; border-left: 3px solid #8c959f; padding: 10px 12px; font-size: 0.92rem; }
""".strip()

_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _inline_html(raw: str) -> str:
    """Escape raw text FIRST, then render only minimal safe inline ``code`` and **bold** spans."""
    escaped = _esc(raw)
    escaped = _INLINE_CODE_RE.sub(lambda m: f"<code>{m.group(1)}</code>", escaped)
    escaped = _INLINE_BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", escaped)
    return escaped


def _split_md_row(line: str) -> list[str]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    # Split on unescaped pipe characters
    parts = re.split(r"(?<!\\)\|", inner)
    return [p.strip().replace(r"\|", "|") for p in parts]


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return False
    cells = _split_md_row(s)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) is not None for c in cells)


def render_html_report(
    result: Mapping[str, Any] | str | Path | Any,
    *,
    title: str | None = None,
) -> str:
    """Render any saved ``assay --json`` payload as a standalone, zero-external-asset HTML5 document.

    Strictly escapes every data string with :func:`html.escape` (``quote=True``), uses inline minimal CSS only, and
    emits zero ``<script>`` tags and zero external URLs.
    """
    data = load_result_json(result)
    kind = detect_report_kind(data)
    page_title = title or f"Assay Report: {kind.replace('_', ' ')}"
    md = render_markdown_report(data, title=page_title)
    md_lines = md.splitlines()

    body: list[str] = []
    i = 0
    in_caveat = False
    while i < len(md_lines):
        ln = md_lines[i]
        stripped = ln.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("# "):
            in_caveat = False
            body.append(f"<h1>{_inline_html(stripped[2:].strip())}</h1>")
            i += 1
            continue
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            in_caveat = heading.lower() == "caveat"
            body.append(f"<h2>{_inline_html(heading)}</h2>")
            i += 1
            continue
        if stripped.startswith("- "):
            items: list[str] = []
            while i < len(md_lines) and md_lines[i].strip().startswith("- "):
                items.append(f"<li>{_inline_html(md_lines[i].strip()[2:].strip())}</li>")
                i += 1
            body.append("<ul>" + "".join(items) + "</ul>")
            continue
        if stripped.startswith("|") and i + 1 < len(md_lines) and _is_table_sep(md_lines[i + 1]):
            headers = _split_md_row(stripped)
            i += 2
            rows: list[list[str]] = []
            while i < len(md_lines) and md_lines[i].strip().startswith("|"):
                rows.append(_split_md_row(md_lines[i]))
                i += 1
            thead = "<thead><tr>" + "".join(f"<th>{_esc(h)}</th>" for h in headers) + "</tr></thead>"
            tbody_rows = [
                "<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>"
                for r in rows
            ]
            body.append(f"<table>{thead}<tbody>{''.join(tbody_rows)}</tbody></table>")
            continue
        para_cls = ' class="caveat"' if in_caveat else ""
        body.append(f"<p{para_cls}>{_inline_html(stripped)}</p>")
        i += 1

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(page_title)}</title>\n"
        f"<style>\n{_HTML_STYLE}\n</style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        + "\n".join(body)
        + "\n</main>\n"
        "</body>\n"
        "</html>\n"
    )

