"""Technical report renderer for every ``assay --json`` output (Markdown and standalone HTML).

Renders calm, understated technical summaries with GitHub-flavoured Markdown tables, exact p-values (including
Holm-Bonferroni adjusted p-values when present), SHA-256 digests and weight fingerprints, warnings, and caveats for all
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
    "patch",
    "features",
    "geometry",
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


_BLOCK_PREFIX_RE = re.compile(r"^([ \t]*)([#>*+\-|`~_=])")
_ORDERED_LIST_RE = re.compile(r"^([ \t]*)(\d+)([.)])")


class _RenderCtx:
    """Format values safely for Markdown output (neutralizing raw HTML, links, and block structure)."""

    def __init__(self, *, escape_html: bool) -> None:
        self.escape_html = escape_html

    def _clean(self, s: str, *, escape_brackets: bool = True) -> str:
        s = re.sub(r"[\r\n]+", " ", s)
        if self.escape_html:
            # Escaping '<' blocks raw HTML tag openers under CommonMark/GFM/HTML5; escaping '[' and ']' blocks
            # inline and reference-style Markdown links/images ('[x](url)', '[r]: url', '![x][r]') while keeping
            # ASCII arrows ('->') and inequalities ('>=') readable in plain Markdown.
            s = s.replace("<", "&lt;")
            if escape_brackets:
                s = s.replace("\\", "\\\\").replace("[", r"\[").replace("]", r"\]")
            else:
                s = s.replace("](", r"]\(")
            s = re.sub(r"(?m)^([ \t]*)>", r"\1&gt;", s)
        return s

    def text(self, v: Any) -> str:
        return self._clean(str(v), escape_brackets=True)

    def block(self, v: Any) -> str:
        s = self._clean(str(v), escape_brackets=True).strip()
        if self.escape_html and s:
            m = _BLOCK_PREFIX_RE.match(s)
            if m:
                lead, ch = m.group(1), m.group(2)
                repl = "&gt;" if ch == ">" else ("'" if ch == "`" else f"\\{ch}")
                s = f"{lead}{repl}{s[m.end():]}"
            else:
                om = _ORDERED_LIST_RE.match(s)
                if om:
                    s = f"{om.group(1)}{om.group(2)}\\{om.group(3)}{s[om.end():]}"
        return s

    def code(self, v: Any) -> str:
        s = self._clean(str(v), escape_brackets=False).replace("`", "'")
        return f"`{s}`"

    def fmt(self, v: Any, digits: int = 4) -> str:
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
        return self._clean(str(v), escape_brackets=True).replace("|", r"\|")

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
        if not rows:
            return "_No rows._"
        str_headers = [str(h).replace("|", r"\|").replace("\r", " ").replace("\n", " ") for h in headers]
        str_rows = [[self.fmt(cell) for cell in row] for row in rows]
        widths = [max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(str_headers)]
        hdr = "| " + " | ".join(h.ljust(w) for h, w in zip(str_headers, widths)) + " |"
        sep = "| " + " | ".join("-" * max(3, w) for w in widths) + " |"
        body = ["| " + " | ".join(cell.ljust(w) for cell, w in zip(r, widths)) + " |" for r in str_rows]
        return "\n".join([hdr, sep, *body])


def _append_warnings_caveat(ctx: _RenderCtx, lines: list[str], data: Mapping[str, Any]) -> None:
    warns = data.get("warnings")
    if isinstance(warns, list) and warns:
        lines += ["", "## Warnings", ""]
        for w in warns:
            lines.append(f"- {ctx.block(w)}")
    cav = data.get("caveat")
    if isinstance(cav, str) and cav.strip():
        lines += ["", "## Caveat", "", ctx.block(cav.strip())]


def _render_audit_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    rec = d.get("recipe") or {}
    da = d.get("dose_audit") or {}
    rn = d.get("random_neuron_controls") or {}
    rm = d.get("rotated_mixture_controls") or {}
    ps = d.get("position_split")
    flags = d.get("verdict_flags") or {}
    lines += [
        f"- **Model:** {ctx.code(d.get('model', 'unknown'))}",
        f"- **Recipe:** {ctx.code(rec.get('canonical', 'n/a'))} (`sha256`: {ctx.code(str(rec.get('sha256', ''))[:16])})",
        f"- **Verdict flags:** ood_free={ctx.fmt(flags.get('ood_free'))}, "
        f"beats_random_neurons_prompt={ctx.fmt(flags.get('beats_random_neurons_prompt'))}, "
        f"beats_rotated_mixtures_prompt={ctx.fmt(flags.get('beats_rotated_mixtures_prompt'))}, "
        f"prefix_sufficient={ctx.fmt(flags.get('prefix_sufficient'))}",
    ]
    ci = d.get("prompt_kl_ci_95") or rn.get("prompt_kl_ci_95")
    if isinstance(ci, list) and len(ci) == 2:
        lines.append(f"- **Prompt KL 95% bootstrap CI:** [{ctx.fmt(ci[0])}, {ctx.fmt(ci[1])}]")

    lines += ["", "## Axis (a) Natural Range", ""]
    terms = da.get("terms") or []
    lines.append(
        ctx.table(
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
        ctx.table(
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
            ctx.table(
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


def _render_transplant_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    wd = (d.get("weight_diff") or {}).get("total") or {}
    ig = d.get("integrity") or {}
    base_name = d.get("model_base") or d.get("base_model") or "base"
    target_name = d.get("model_target") or d.get("target_model") or "target"
    lines += [
        f"- **Base -> Target:** {ctx.code(base_name)} -> {ctx.code(target_name)} "
        f"({ctx.code(d.get('family', 'unknown'))}, {ctx.fmt(d.get('n_layers', '?'))} layers)",
        f"- **Total weight diff:** ||dW||_F = {ctx.fmt(wd.get('diff_frob'))}, rel_frob = {ctx.fmt(wd.get('rel_frob'))}",
        f"- **Weights restored:** base={ctx.fmt(ig.get('base_restored_bit_for_bit'))}, "
        f"target={ctx.fmt(ig.get('target_restored_bit_for_bit'))} "
        f"({ctx.code(str(ig.get('base_sha256_after', ''))[:16])} / {ctx.code(str(ig.get('target_sha256_after', ''))[:16])})",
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
    lines.append(ctx.table(["Component", "rel_frob", "Suff KL rec", "Suff JS rec", "Top-1 match", "Collateral KL", "Nec knockout"], rows))
    nts = d.get("neuron_transplants") or []
    if nts:
        lines += ["", "## Top-k% Neuron Transplants", ""]
        lines.append(
            ctx.table(
                ["Frac", "k", "KL rec", "p_rand", "p_rand (Holm)", "p_perm", "p_perm (Holm)"],
                [
                    [t.get("frac"), t.get("k"), t.get("kl_recovery"), t.get("p_random_subset"),
                     t.get("p_random_subset_holm"), t.get("p_permuted_index"), t.get("p_permuted_index_holm")]
                    for t in nts
                ],
            )
        )


def _render_phase_curve_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    rec = d.get("recipe") or {}
    lines += [
        f"- **Model:** {ctx.code(d.get('model', 'unknown'))} | **Recipe:** {ctx.code(rec.get('canonical', 'n/a'))}",
        f"- **Phase regime (alpha={ctx.fmt(d.get('regime_scale'))}):** {ctx.code(d.get('phase_regime'))} | "
        f"**Best scale:** {ctx.fmt(d.get('best_scale'))} | **p_sweep:** {ctx.fmt(d.get('p_sweep'))}",
        "",
        "## Dose Points",
        "",
        ctx.table(
            ["Scale", "Prompt KL", "Prompt JS", "Null median", "p_rot", "p_rot (Holm)", "PPL ratio", "OOD"],
            [
                [p.get("scale"), p.get("prompt_kl"), p.get("prompt_js"), p.get("null_median"),
                 p.get("p_rotated_prompt"), p.get("p_rotated_prompt_holm"), p.get("ppl_ratio"), p.get("ood_regime")]
                for p in (d.get("points") or [])
            ],
        ),
    ]


def _render_phase_landscape_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Model:** {ctx.code(d.get('model', 'unknown'))} | **Pair:** L{ctx.fmt(d.get('layer_a'))} N{ctx.fmt(d.get('neuron_a'))} x "
        f"L{ctx.fmt(d.get('layer_b'))} N{ctx.fmt(d.get('neuron_b'))}",
        f"- **Grid max-stat:** p_grid={ctx.fmt(d.get('p_grid'))} (rank {ctx.fmt(d.get('rank_grid'))}) | "
        f"coherent_synergy={ctx.fmt(d.get('has_coherent_synergy'))}, "
        f"coherent_antagonism={ctx.fmt(d.get('has_coherent_antagonism'))}",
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
    lines.append(ctx.table(["dose_a", "dose_b", "KL_int", "Norm KL_int", "p_int", "p_int (Holm)", "p_norm (Holm)", "PPL", "Class"], rows))


def _render_ablate_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    ref = d.get("ref") or f"L{d.get('layer')} N{d.get('neuron')}"
    lines += [
        f"- **Neuron:** {ctx.code(ref)} | **Mode:** {ctx.code(d.get('mode'))} | **Focus:** {ctx.code(d.get('focus_mode'))}",
        "",
        ctx.table(
            ["Delta", "Rank", "p-value", "Controls", "Passages"],
            [[d.get("delta"), d.get("rank"), d.get("p"), d.get("n_controls"), d.get("n_passages")]],
        ),
    ]


def _render_steer_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Neuron:** {ctx.code(d.get('ref'))} | **Dose:** {ctx.fmt(d.get('dose'))} | **Prompt:** {ctx.code(d.get('prompt'))}",
        "",
        ctx.table(
            ["Dose", "Top-1 Token", "Generated Continuation"],
            [
                [r.get("dose"), (r.get("top") or [["n/a", 0.0]])[0][0], str(r.get("text", ""))[:120]]
                for r in (d.get("rows") or [])
            ],
        ),
    ]


def _render_verify_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    eq = d.get("equality") or {}
    ctl = d.get("controls")
    lines += [
        f"- **Procedure:** {ctx.code(d.get('procedure'))} | **Verified:** {ctx.code(ctx.fmt(d.get('verified')))}",
        f"- **Fingerprints:** {ctx.code(str(eq.get('fingerprint_before', ''))[:16])} -> {ctx.code(str(eq.get('fingerprint_after', ''))[:16])}",
        "",
        ctx.table(
            ["Equal", "Max |logit diff|", "Tolerance", "Edit effect", "Restored", "Dtype"],
            [[eq.get("equal"), eq.get("max_abs_diff"), eq.get("tolerance"), eq.get("edit_effect"), eq.get("restored"), eq.get("dtype")]],
        ),
    ]
    if isinstance(ctl, Mapping):
        lines += [
            "",
            "## Matched Random Controls",
            "",
            ctx.table(
                ["KL", "Delta loss", "Rank", "p-value"],
                [[ctl.get("kl"), ctl.get("delta_loss"), ctl.get("rank"), ctl.get("p")]],
            ),
        ]


def _render_oscilloscope_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    m = d.get("unembed_meter") or {}
    neuron_tag = f"L{d.get('layer')} N{d.get('neuron')} {d.get('pole', '+')}"
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} ({ctx.text(d.get('family'))}) | **Neuron:** {ctx.code(neuron_tag)}",
        f"- **Channel selectivity:** {ctx.code(d.get('channel_selectivity'))} | **Reconstruction max |err|:** {ctx.fmt(d.get('reconstruction_max_abs_err'))}",
        f"- **Pos-0 sink:** {ctx.fmt(d.get('is_pos0_sink'))} ({ctx.fmt(d.get('pos0_to_body_peak_ratio'))}x body peak)",
        "",
        "## Unembedding Meter",
        "",
        ctx.table(
            ["Output role", "Write norm", "eta_u", "Layer pct", "Vocab kurtosis", "Radial share"],
            [[m.get("output_role"), m.get("write_norm"), m.get("eta_u"), m.get("eta_u_layer_pct"), m.get("vocab_kurtosis"), m.get("radial_share")]],
        ),
    ]


def _render_decompose_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    if "roles" in d and isinstance(d["roles"], Mapping):
        lines += [f"- **Multi-role decomposition:** {len(d['roles'])} roles", ""]
        rows = []
        for name, rd in d["roles"].items():
            rows.append([name, rd.get("target_layer"), rd.get("heldout_auroc"), rd.get("mlp_proj_fraction"),
                         rd.get("privileged_basis_gap"), rd.get("passes_privilege_gate")])
        lines.append(ctx.table(["Role", "Layer", "Held-out AUROC", "MLP share", "Priv-basis gap", "Gate PASS"], rows))
        return
    conds = d.get("conditions") or {}
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Layer:** {ctx.fmt(d.get('target_layer'))} "
        f"({ctx.text(d.get('scope'))}, {ctx.text(d.get('position'))})",
        f"- **Held-out AUROC:** {ctx.fmt(d.get('heldout_auroc'))} | **MLP share:** {ctx.fmt(d.get('mlp_proj_fraction'))} | "
        f"**Privilege gate:** {ctx.fmt(d.get('passes_privilege_gate'))}",
        "",
        "## Steering Conditions",
        "",
        ctx.table(
            ["Condition", "Logit cosine", "Logit recovery", "KL recovery", "Unrelated dLoss"],
            [
                [k, m.get("logit_cosine"), m.get("logit_recovery"), m.get("kl_recovery"), m.get("unrelated_loss_delta")]
                for k, m in conds.items()
            ],
        ),
    ]


def _render_interactions_md(ctx: _RenderCtx, d: Mapping[str, Any], kind: str, lines: list[str]) -> None:
    if kind == "interactions_coupled":
        lines += [
            f"- **Layers:** L{ctx.fmt(d.get('src_layer'))} ({ctx.text(d.get('pole', '+'))}) -> "
            f"L{ctx.fmt(d.get('dst_layer'))} | **Metric:** {ctx.code(d.get('metric'))}",
            "",
            ctx.table(
                ["Source", "Target", "Cos score", "z-score", "Effect"],
                [[p.get("source"), p.get("target"), p.get("cos_score"), p.get("z_score"), p.get("effect_type")]
                 for p in (d.get("pairs") or [])[:20]],
            ),
        ]
        return
    lines += [
        f"- **Pair:** {ctx.code(d.get('neuron_a'))} x {ctx.code(d.get('neuron_b'))} | **Classification:** {ctx.code(d.get('classification'))}",
        "",
        ctx.table(
            ["KL_A", "KL_B", "KL_AB", "KL_int", "p_int", "Norm KL_int", "p_norm"],
            [[d.get("kl_a"), d.get("kl_b"), d.get("kl_ab"), d.get("kl_interaction"), d.get("p_interaction"),
              d.get("normalized_kl_interaction"), d.get("p_normalized_interaction")]],
        ),
    ]


def _render_scan_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    mode = d.get("scan_mode", "weight")
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(mode)} | **Layers:** {ctx.code(d.get('layers'))}",
        "",
    ]
    if mode == "weight":
        lines.append("## Entropy-Null Candidates")
        lines.append("")
        lines.append(
            ctx.table(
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
            f"- **Split:** train {ctx.fmt(d.get('n_pos_train'))}+{ctx.fmt(d.get('n_neg_train'))} / "
            f"eval {ctx.fmt(d.get('n_pos_eval'))}+{ctx.fmt(d.get('n_neg_eval'))} | **Permutations:** {ctx.fmt(d.get('n_perm'))}",
            f"- **Split hashes:** train {ctx.code(str(d.get('train_split_sha256', ''))[:16])} / "
            f"eval {ctx.code(str(d.get('eval_split_sha256', ''))[:16])}",
            "",
            ctx.table(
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
            f"- **Passages:** {ctx.fmt(d.get('n_texts'))} ({ctx.fmt(d.get('n_body_tokens'))} body tokens) | "
            f"**Pos-0 sinks:** {len(d.get('pos0_sinks') or [])} | **Dead neurons:** {len(d.get('dead_neurons') or [])}",
            "",
            ctx.table(
                ["Layer", "Neuron", "Body kurtosis", "Body crest", "Pos0/body ratio", "Pos0 sink"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("body_kurtosis"), c.get("body_crest"),
                     c.get("pos0_to_body_peak_ratio"), c.get("is_pos0_sink")]
                    for c in (d.get("heavy_tail") or [])[:15]
                ],
            ),
        ]


def _render_erasure_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Layer:** {ctx.fmt(d.get('layer'))} | "
        f"**Strength:** {ctx.fmt(d.get('strength'))} | **Controls:** {ctx.fmt(d.get('n_controls'))}",
        "",
        ctx.table(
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
            ctx.table(
                ["Equal", "MLP hook max diff", "Leakage before", "Leakage after", "Restored"],
                [[cc.get("equal"), cc.get("mlp_hook_max_abs_diff"), cc.get("write_leakage_before"),
                  cc.get("write_leakage_after"), cc.get("restored")]],
            ),
        ]


def _render_trajectory_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    mode = d.get("trajectory_mode", "clean")
    lines += [f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(mode)} | **Layers:** {ctx.fmt(d.get('n_layers'))}", ""]
    if mode == "steered":
        rec = d.get("recipe") or {}
        lines += [
            f"- **Recipe:** {ctx.code(rec.get('canonical', 'n/a'))} | "
            f"**Causality barrier (< L{ctx.fmt(d.get('min_edited_layer'))}):** "
            f"{ctx.code(ctx.fmt(d.get('causality_barrier_ok')))} (max pre-edit KL {ctx.fmt(d.get('max_pre_edit_kl'))})",
            "",
            ctx.table(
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
        lines += [f"- **Tokens ({len(tokens)}):** {ctx.code(' '.join(str(t) for t in tokens[:24]))}", ""]
        cols = ["Layer"] + [f"t{i}" for i in range(min(8, len(tokens)))]
        rows = [[f"L{row[0].get('layer')}"] + [f"{c.get('top1_token')} ({ctx.fmt(c.get('top1_prob'), 2)})" for c in row[:8]]
                for row in grid if row]
        lines.append(ctx.table(cols, rows))
    else:
        lines.append(
            ctx.table(
                ["Layer", "NLL", "Entropy", "KL->final", "JS->final", "Top-1 agree", "Median ||r||"],
                [
                    [p.get("layer"), p.get("nll"), p.get("entropy"), p.get("kl_to_final"),
                     p.get("js_to_final"), p.get("top1_agreement_with_final"), p.get("median_resid_norm")]
                    for p in (d.get("layer_stats") or [])
                ],
            )
        )


def _render_patch_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    pmode = str(d.get("patch_mode", "patch"))
    meta_parts = [
        f"**Model:** {ctx.code(d.get('model'))}",
        f"**Mode:** {ctx.code(pmode)}",
        f"**Preset:** {ctx.code(d.get('preset', 'custom'))}",
        f"**Prompts:** {ctx.fmt(d.get('n_prompts'))}",
    ]
    if d.get("n_controls") is not None:
        meta_parts.append(f"**Controls:** {ctx.fmt(d.get('n_controls'))}")
    if d.get("seed") is not None:
        meta_parts.append(f"**Seed:** {ctx.fmt(d.get('seed'))}")
    lines.append("- " + " | ".join(meta_parts))

    if pmode == "dla":
        lines += ["", "## Direct Logit Attribution Summary", ""]
        lines.append(
            ctx.table(
                ["Metric", "Value"],
                [
                    ["Exact logit diff", d.get("exact_logit_diff")],
                    ["Reconstructed logit diff", d.get("reconstructed_logit_diff")],
                    ["Max |logit recon err|", d.get("reconstruction_max_abs_err")],
                    ["Max |resid recon err|", d.get("residual_reconstruction_max_abs_err")],
                    ["Embed attribution", d.get("embed_attribution")],
                    ["Bias attribution", d.get("bias_attribution")],
                ],
            )
        )
        pos_h = d.get("top_positive_heads") or []
        if pos_h:
            lines += ["", "## Top Positive Heads", ""]
            lines.append(
                ctx.table(
                    ["Head", "Attribution", "Layer z", "Global z"],
                    [[e.get("ref"), e.get("attribution"), e.get("layer_z"), e.get("global_z")] for e in pos_h[:12]],
                )
            )
        neg_h = d.get("top_negative_heads") or []
        if neg_h:
            lines += ["", "## Top Negative Heads", ""]
            lines.append(
                ctx.table(
                    ["Head", "Attribution", "Layer z", "Global z"],
                    [[e.get("ref"), e.get("attribution"), e.get("layer_z"), e.get("global_z")] for e in neg_h[:12]],
                )
            )
        return

    if pmode in ("denoise", "noise"):
        lines += ["", "## Activation Patching Summary", ""]
        lines.append(
            ctx.table(
                ["Metric", "Value"],
                [
                    ["Granularity", d.get("granularity")],
                    ["Effective positions", d.get("effective_positions")],
                    ["Clean logit diff", d.get("clean_logit_diff")],
                    ["Corrupt logit diff", d.get("corrupt_logit_diff")],
                    ["Baseline gap", d.get("baseline_gap")],
                    ["Baseline KL", d.get("baseline_kl")],
                    ["Top unit", d.get("max_stat_ref")],
                    ["Max-stat score", d.get("max_stat_score")],
                    ["Max-stat p (raw / Holm)", f"{ctx.fmt(d.get('max_stat_p'))} / {ctx.fmt(d.get('max_stat_p_holm'))}"],
                    ["Null scope", d.get("null_scope")],
                ],
            )
        )
        top_c = d.get("top_components") or []
        if top_c:
            lines += ["", "## Top Patched Components", ""]
            rows = []
            for c in top_c[:15]:
                ci = c.get("ci_95")
                ci_s = f"[{ctx.fmt(ci[0])}, {ctx.fmt(ci[1])}]" if isinstance(ci, Sequence) and len(ci) == 2 else "n/a"
                rows.append([
                    c.get("ref"),
                    c.get("effect_score"),
                    c.get("logit_diff_recovery"),
                    c.get("kl_recovery"),
                    ci_s,
                    c.get("p_raw"),
                    c.get("p_holm"),
                ])
            lines.append(
                ctx.table(["Unit", "Effect", "LD recovery", "KL recovery", "95% CI", "p_raw", "p_holm"], rows)
            )
        return

    if pmode == "atp":
        lines += ["", "## Attribution Patching Faithfulness", ""]
        lines.append(
            ctx.table(
                ["Metric", "Value"],
                [
                    ["Direction", d.get("direction")],
                    ["Effective positions", d.get("effective_positions")],
                    ["Baseline gap", d.get("baseline_gap")],
                    ["Baseline KL", d.get("baseline_kl")],
                    ["Faithfulness Spearman rho", d.get("faithfulness_spearman_rho")],
                    ["Faithfulness Pearson r", d.get("faithfulness_pearson_r")],
                    ["Max |AtP - causal|", d.get("faithfulness_max_abs_err")],
                    ["Faithfulness gate (>= 0.7)", d.get("faithfulness_passed")],
                ],
            )
        )
        top_h = d.get("top_heads") or []
        if top_h:
            lines += ["", "## Verified Top Heads (AtP vs Causal)", ""]
            lines.append(
                ctx.table(
                    ["Head", "AtP delta", "Causal delta", "Abs error", "KL to clean"],
                    [[e.get("ref"), e.get("atp_delta"), e.get("causal_delta"), e.get("abs_error"), e.get("kl_to_clean")]
                     for e in top_h[:15]],
                )
            )
        return

    if pmode == "mediators":
        lines += ["", "## Multiple-Mediator & Backup-Head Summary", ""]
        j_ci = d.get("joint_effect_ci_95")
        s_ci = d.get("surplus_ci_95")
        j_ci_s = f"[{ctx.fmt(j_ci[0])}, {ctx.fmt(j_ci[1])}]" if isinstance(j_ci, Sequence) and len(j_ci) == 2 else "n/a"
        s_ci_s = f"[{ctx.fmt(s_ci[0])}, {ctx.fmt(s_ci[1])}]" if isinstance(s_ci, Sequence) and len(s_ci) == 2 else "n/a"
        lines.append(
            ctx.table(
                ["Metric", "Value"],
                [
                    ["Direction", d.get("direction")],
                    ["Discovery", d.get("discovery")],
                    ["Train / Eval split", f"{d.get('n_train')} / {d.get('n_eval')}"],
                    ["Joint effect", d.get("joint_effect")],
                    ["Joint 95% CI", j_ci_s],
                    ["Sum of marginals", d.get("sum_of_marginals")],
                    ["Interaction surplus", d.get("interaction_surplus")],
                    ["Surplus 95% CI", s_ci_s],
                    ["Additivity ratio", d.get("additivity_ratio")],
                    ["Interaction regime", d.get("interaction_regime")],
                    ["|Surplus| rank / p", f"{d.get('rank_interaction')} / {ctx.fmt(d.get('p_interaction'))}"],
                    ["Backup pairs detected", d.get("n_backup_pairs")],
                ],
            )
        )
        pairs = d.get("pair_matrix") or []
        if pairs:
            lines += ["", "## Conditional Backup-Head Matrix", ""]
            lines.append(
                ctx.table(
                    ["A -> B", "Delta(B)", "Delta(B | !A)", "Backup amp", "Detected", "Pair surplus"],
                    [
                        [
                            f"{p.get('ref_a')} -> {p.get('ref_b')}",
                            p.get("delta_b_marginal"),
                            p.get("delta_b_given_not_a"),
                            p.get("backup_amplification"),
                            p.get("backup_detected"),
                            p.get("pair_surplus"),
                        ]
                        for p in pairs[:24]
                    ],
                )
            )
        return

    lines += ["", "## Disjoint Train/Eval Circuit Verification", ""]
    suff_ci = d.get("eval_sufficiency_ci_95")
    nec_ci = d.get("eval_necessity_ci_95")
    suff_ci_s = (
        f"[{ctx.fmt(suff_ci[0])}, {ctx.fmt(suff_ci[1])}]"
        if isinstance(suff_ci, Sequence) and len(suff_ci) == 2
        else "n/a"
    )
    nec_ci_s = (
        f"[{ctx.fmt(nec_ci[0])}, {ctx.fmt(nec_ci[1])}]"
        if isinstance(nec_ci, Sequence) and len(nec_ci) == 2
        else "n/a"
    )
    summary_rows = [
        ["Discovery", d.get("discovery")],
        ["k_heads", d.get("k_heads")],
        ["Train / Eval split", f"{d.get('n_train')} / {d.get('n_eval')}"],
        ["Train split SHA-256", str(d.get("train_split_sha256", ""))[:16]],
        ["Eval split SHA-256", str(d.get("eval_split_sha256", ""))[:16]],
        ["Layer cardinality", d.get("layer_cardinality")],
        ["Eval sufficiency recovery", d.get("eval_sufficiency_recovery")],
        ["Eval sufficiency 95% CI", suff_ci_s],
        ["Sufficiency rank / p", f"{d.get('rank_sufficiency')} / {ctx.fmt(d.get('p_sufficiency'))}"],
        ["Eval necessity drop", d.get("eval_necessity_drop")],
        ["Eval necessity 95% CI", nec_ci_s],
        ["Necessity rank / p", f"{d.get('rank_necessity')} / {ctx.fmt(d.get('p_necessity'))}"],
    ]
    cc = d.get("compile_check")
    if isinstance(cc, Mapping):
        summary_rows.append(["Compiled o_proj equal", cc.get("equal")])
        summary_rows.append(["Compiled max |diff|", cc.get("max_abs_diff")])
        summary_rows.append(["Weights restored bit-for-bit", cc.get("restored")])
    lines.append(ctx.table(["Metric", "Value"], summary_rows))
    cheads = d.get("circuit_heads") or []
    if cheads:
        lines += ["", "## Discovered Circuit Heads (Frozen on TRAIN)", ""]
        lines.append(
            ctx.table(["Head", "Train score"], [[e.get("ref"), e.get("train_score")] for e in cheads[:20]])
        )


def _render_features_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    fmode = str(d.get("features_mode", "lrh"))
    lines.append(
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(fmode)} | "
        f"**Layer:** L{ctx.fmt(d.get('layer'))} | **Seed:** {ctx.fmt(d.get('seed'))}"
    )

    if fmode == "sae":
        lines += ["", "## SAE Reconstruction & Causal Audit", ""]
        lines.append(
            ctx.table(
                ["Metric", "Value"],
                [
                    ["SAE source", d.get("sae_source")],
                    ["Activation / d_sae", f"{d.get('sae_activation')} / {d.get('sae_d_sae')}"],
                    ["Feature index", d.get("feature_idx")],
                    ["Mean L0 / Recon R^2", f"{ctx.fmt(d.get('mean_l0'))} / {ctx.fmt(d.get('explained_variance_r2'))}"],
                    ["Recon KL", d.get("recon_kl")],
                    ["Max sibling |cos| / warn", f"{ctx.fmt(d.get('max_sibling_cosine'))} / {ctx.fmt(d.get('absorption_warning'))}"],
                    ["Error-term max diff", d.get("error_term_identity_max_diff")],
                    ["Ablation target KL (p / Holm)", f"{ctx.fmt(d.get('ablation_target_kl'))} ({ctx.fmt(d.get('p_ablation_kl'))} / {ctx.fmt(d.get('p_ablation_kl_holm'))})"],
                    ["Ablation selectivity (p / Holm)", f"{ctx.fmt(d.get('ablation_selectivity'))} ({ctx.fmt(d.get('p_ablation_selectivity'))} / {ctx.fmt(d.get('p_ablation_selectivity_holm'))})"],
                    ["Steering target KL (p_sae / p_haar)", f"{ctx.fmt(d.get('steering_target_kl'))} ({ctx.fmt(d.get('p_steer_random_features'))} / {ctx.fmt(d.get('p_steer_haar_directions'))})"],
                    ["Max native MLP |cos| / eta_u", f"{ctx.fmt(d.get('max_mlp_cosine'))} / {ctx.fmt(d.get('eta_u'))}"],
                ],
            )
        )
        sibs = d.get("top_siblings") or []
        if sibs:
            lines += ["", "## Top Decoder Siblings", ""]
            lines.append(ctx.table(["Feature", "Cosine"], [[s.get("feature_idx"), s.get("cosine")] for s in sibs[:5]]))
        return

    if fmode == "lrh":
        vm = d.get("verdict_matrix") or {}
        lines += [
            f"- **Preset:** {ctx.code(d.get('preset', 'custom'))} | **Split hashes:** "
            f"{ctx.code(str(d.get('train_split_sha256', ''))[:16])} / {ctx.code(str(d.get('eval_split_sha256', ''))[:16])} | "
            f"**LRH dissociation:** {ctx.fmt(d.get('lrh_dissociation'))}",
            "",
            "## 4-Axis LRH Decomposition",
            "",
            ctx.table(
                ["Axis", "Key Metric", "Raw p", "Holm p", "Passes"],
                [
                    ["Read", f"AUROC={ctx.fmt(d.get('read_auroc'))}, d={ctx.fmt(d.get('read_cohens_d'))}", d.get("p_read"), d.get("p_read_holm"), vm.get("read_passes")],
                    ["Erase (target)", f"drop={ctx.fmt(d.get('erase_proj_drop'))}, KL={ctx.fmt(d.get('erase_target_kl'))}", d.get("p_erase_target"), d.get("p_erase_target_holm"), vm.get("erase_passes")],
                    ["Erase (selectivity)", f"sel={ctx.fmt(d.get('erase_selectivity'))}", d.get("p_erase_selectivity"), d.get("p_erase_selectivity_holm"), vm.get("erase_passes")],
                    ["Steer (KL)", f"mean KL={ctx.fmt(d.get('steer_mean_kl'))}, mono={ctx.fmt(d.get('steer_monotonic'))}", d.get("p_steer_kl"), d.get("p_steer_kl_holm"), vm.get("steer_passes")],
                    ["Steer (shift)", f"JS={ctx.fmt(d.get('steer_bidirectional_js'))}", d.get("p_steer_shift"), d.get("p_steer_shift_holm"), vm.get("steer_passes")],
                    ["Cross-template A->B", f"cos={ctx.fmt(d.get('cross_template_cosine'))}, AUROC={ctx.fmt(d.get('transfer_auroc_a_to_b'))}", d.get("p_transfer_a_to_b"), d.get("p_transfer_a_to_b_holm"), vm.get("cross_template_passes")],
                    ["Cross-template B->A", f"AUROC={ctx.fmt(d.get('transfer_auroc_b_to_a'))}", d.get("p_transfer_b_to_a"), d.get("p_transfer_b_to_a_holm"), vm.get("cross_template_passes")],
                ],
            ),
        ]
        return

    # compare (4-way basis showdown)
    lines += [
        f"- **Preset:** {ctx.code(d.get('preset', 'custom'))} | **Best AUROC:** {ctx.code(d.get('best_by_heldout_auroc'))} | "
        f"**Best Erasure Sel:** {ctx.code(d.get('best_by_erasure_selectivity'))} | **Best Steering KL:** {ctx.code(d.get('best_by_steering_kl'))}",
        "",
        "## Concept Basis Showdown (Shared TRAIN/EVAL Split)",
        "",
        ctx.table(
            ["Basis", "Selection", "Eval AUROC", "Eval d", "Erase Sel", "p_sel (Holm)", "Steer KL", "p_steer (Holm)"],
            [
                [
                    b.get("basis"),
                    b.get("selection_info"),
                    b.get("heldout_auroc"),
                    b.get("heldout_cohens_d"),
                    b.get("erasure_selectivity"),
                    b.get("p_erasure_selectivity_holm"),
                    b.get("steering_kl"),
                    b.get("p_steering_kl_holm"),
                ]
                for b in (d.get("bases") or [])
            ],
        ),
    ]
    pcos = d.get("pairwise_cosines") or {}
    if isinstance(pcos, Mapping) and pcos:
        bnames = list(pcos.keys())
        lines += ["", "## Pairwise Basis Direction Cosines", ""]
        lines.append(ctx.table(["Basis", *bnames], [[bn, *(pcos[bn].get(bj) for bj in bnames)] for bn in bnames]))


def _render_geometry_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    gmode = str(d.get("geometry_mode", "spectrum"))
    if gmode == "align":
        lines += [
            f"- **Base -> Target:** {ctx.code(d.get('model_base'))} ({ctx.fmt(d.get('n_layers_base'))}L) -> "
            f"{ctx.code(d.get('model_target'))} ({ctx.fmt(d.get('n_layers_target'))}L) | "
            f"**Tokens:** {ctx.fmt(d.get('n_tokens'))} | **Perms:** {ctx.fmt(d.get('n_perm'))}",
            "",
            "## Diagonal Representation Alignment & Depth Shifts",
            "",
        ]
        diag_d = d.get("diag_debiased_cka") or []
        diag_b = d.get("diag_biased_cka") or []
        peak_l = d.get("peak_target_layer") or []
        shifts = d.get("depth_shifts") or []
        p_raw = d.get("p_diag_cka") or []
        p_holm = d.get("p_diag_cka_holm") or []
        proc = d.get("diag_procrustes_r_rot")
        rows = []
        for L in range(len(diag_d)):
            rows.append([
                f"L{L}",
                diag_d[L],
                diag_b[L] if L < len(diag_b) else None,
                peak_l[L] if L < len(peak_l) else None,
                shifts[L] if L < len(shifts) else None,
                p_raw[L] if L < len(p_raw) else None,
                p_holm[L] if L < len(p_holm) else None,
                proc[L] if isinstance(proc, list) and L < len(proc) else None,
            ])
        lines.append(ctx.table(["Layer", "Debiased CKA", "Biased CKA", "Peak Target L", "Shift", "p_perm", "p_holm", "Procrustes R_rot"], rows))
        return

    if gmode == "tuned_lens":
        lines += [
            f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code('tuned_lens')} | "
            f"**Ridge alpha:** {ctx.fmt(d.get('ridge_alpha'))} | **Mean KL reduction:** {ctx.fmt(d.get('mean_kl_reduction'))}",
            f"- **Splits:** train {ctx.fmt(d.get('n_train_tokens'))} tok ({ctx.code(str(d.get('train_split_sha256', ''))[:16])}) / "
            f"eval {ctx.fmt(d.get('n_eval_tokens'))} tok ({ctx.code(str(d.get('eval_split_sha256', ''))[:16])})",
            "",
            "## Closed-Form Tuned Lens vs Raw Logit Lens",
            "",
        ]
        rows = []
        for ls in d.get("layers") or []:
            ci = ls.get("kl_reduction_ci_95")
            ci_s = f"[{ctx.fmt(ci[0])}, {ctx.fmt(ci[1])}]" if isinstance(ci, Sequence) and len(ci) == 2 else "n/a"
            rows.append([
                f"L{ls.get('layer')}",
                ls.get("raw_kl_to_final"),
                ls.get("tuned_kl_to_final"),
                ls.get("kl_reduction"),
                ci_s,
                ls.get("raw_top1_agree"),
                ls.get("tuned_top1_agree"),
                ls.get("p_kl_reduction"),
                ls.get("p_kl_reduction_holm"),
            ])
        lines.append(
            ctx.table(["Layer", "Raw KL", "Tuned KL", "KL Red", "95% CI", "Raw Top-1", "Tuned Top-1", "p_perm", "p_holm"], rows)
        )
        return

    # spectrum
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code('spectrum')} | "
        f"**Layers:** {ctx.fmt(d.get('n_layers'))} | **Tokens:** {ctx.fmt(d.get('n_tokens'))}",
        "",
        "## Layerwise Spectral Rank & Anisotropy",
        "",
        ctx.table(
            ["Layer", "Eff Rank", "Stable Rank", "Part Ratio", "Top-1 Share", "Mean Pair Cos", "Median ||r||"],
            [
                [
                    f"L{ls.get('layer')}",
                    ls.get("effective_rank"),
                    ls.get("stable_rank"),
                    ls.get("participation_ratio"),
                    ls.get("top1_variance_share"),
                    ls.get("mean_pairwise_cosine"),
                    ls.get("median_resid_norm"),
                ]
                for ls in (d.get("layers") or [])
            ],
        ),
    ]


def _render_compare_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    la = ctx.text(d.get("label_a", "A"))
    lb = ctx.text(d.get("label_b", "B"))
    lines += [
        f"- **Kind:** {ctx.code(d.get('compared_kind'))} | **Runs:** {ctx.code(d.get('label_a'))} vs {ctx.code(d.get('label_b'))}",
        f"- **Exact match:** {ctx.fmt(d.get('exact_match'))} | **Numeric match:** {ctx.fmt(d.get('numeric_match'))} | "
        f"**Max |delta|:** {ctx.fmt(d.get('max_abs_delta'))} | **Sign changes:** {ctx.fmt(d.get('n_sign_changes', 0))} | "
        f"**Verdict changes:** {ctx.fmt(d.get('n_verdict_changes', 0))}",
    ]
    sdiffs = d.get("setting_diffs") or []
    if sdiffs:
        lines += ["", "## Setting & Provenance Differences", ""]
        lines.append(ctx.table(["Field", la, lb], [[s.get("field"), s.get("a"), s.get("b")] for s in sdiffs]))
    vdiffs = d.get("verdict_changes") or []
    if vdiffs:
        lines += ["", "## Verdict Changes", ""]
        lines.append(ctx.table(["Field", la, lb], [[v.get("field"), v.get("a"), v.get("b")] for v in vdiffs]))
    mdiffs = d.get("metric_diffs") or []
    if mdiffs:
        lines += ["", "## Numeric Metric Diffs", ""]
        lines.append(
            ctx.table(
                ["Metric", la, lb, "Delta", "Rel delta", "Sign flip"],
                [[m.get("name"), m.get("a"), m.get("b"), m.get("delta"), m.get("rel_delta"), m.get("sign_changed")]
                 for m in mdiffs[:40]],
            )
        )


def _render_markdown_impl(
    data: Mapping[str, Any],
    kind: str,
    *,
    title: str | None = None,
    escape_html: bool = True,
) -> str:
    ctx = _RenderCtx(escape_html=escape_html)
    heading = title or f"Assay Report: {kind.replace('_', ' ')}"
    lines: list[str] = [f"# {ctx.text(heading)}", ""]

    if kind == "audit":
        _render_audit_md(ctx, data, lines)
    elif kind == "transplant":
        _render_transplant_md(ctx, data, lines)
    elif kind == "phase_curve":
        _render_phase_curve_md(ctx, data, lines)
    elif kind == "phase_landscape":
        _render_phase_landscape_md(ctx, data, lines)
    elif kind == "ablate":
        _render_ablate_md(ctx, data, lines)
    elif kind == "steer":
        _render_steer_md(ctx, data, lines)
    elif kind == "verify":
        _render_verify_md(ctx, data, lines)
    elif kind == "oscilloscope":
        _render_oscilloscope_md(ctx, data, lines)
    elif kind == "decompose":
        _render_decompose_md(ctx, data, lines)
    elif kind in ("interactions_coupled", "interactions_synergy"):
        _render_interactions_md(ctx, data, kind, lines)
    elif kind == "scan":
        _render_scan_md(ctx, data, lines)
    elif kind == "erasure":
        _render_erasure_md(ctx, data, lines)
    elif kind == "trajectory":
        _render_trajectory_md(ctx, data, lines)
    elif kind == "patch":
        _render_patch_md(ctx, data, lines)
    elif kind == "features":
        _render_features_md(ctx, data, lines)
    elif kind == "geometry":
        _render_geometry_md(ctx, data, lines)
    elif kind == "compare":
        _render_compare_md(ctx, data, lines)
    else:
        rows = [[k, v] for k, v in data.items() if not isinstance(v, (dict, list))]
        lines.append(ctx.table(["Field", "Value"], rows))

    _append_warnings_caveat(ctx, lines, data)
    return "\n".join(lines).rstrip() + "\n"


def render_markdown_report(
    result: Mapping[str, Any] | str | Path | Any,
    *,
    title: str | None = None,
) -> str:
    """Render any saved ``assay --json`` payload (or result object) as understated technical Markdown.

    Escapes raw HTML tag openers (``<``) and line-leading blockquote markers (``>``) in interpolated payload fields,
    titles, warnings, and caveats so rendered Markdown does not pass through active HTML tags when viewed in permissive
    renderers.
    """
    data = load_result_json(result)
    kind = detect_report_kind(data)
    return _render_markdown_impl(data, kind, title=title, escape_html=True)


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
    md = _render_markdown_impl(data, kind, title=page_title, escape_html=False)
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
        if in_caveat:
            body.append(f'<p class="caveat">{_inline_html(stripped)}</p>')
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
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';\">\n"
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

