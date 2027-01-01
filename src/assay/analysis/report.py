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

from assay.core.prereg import MAX_PREREG_BYTES, _no_duplicate_object_pairs, _reject_constant, infer_result_kind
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
    "hybrid",
    "loop",
    "moe",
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
            data = json.loads(
                text,
                parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicate_object_pairs,
            )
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

    def table(self, headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> str:
        if not rows:
            return "_No rows._"
        str_headers = [self.fmt(h) for h in headers]
        str_rows = [[self.fmt(cell) for cell in row] for row in rows]
        widths = [max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(str_headers)]
        hdr = "| " + " | ".join(h.ljust(w) for h, w in zip(str_headers, widths)) + " |"
        sep = "| " + " | ".join("-" * max(3, w) for w in widths) + " |"
        body = ["| " + " | ".join(cell.ljust(w) for cell, w in zip(r, widths)) + " |" for r in str_rows]
        return "\n".join([hdr, sep, *body])


def _as_map(d: Mapping[str, Any], key: str, *, required: bool = False) -> Mapping[str, Any]:
    if key not in d or d[key] is None:
        if required:
            raise ValueError(f"malformed report payload: missing required object field {key!r}")
        return {}
    val = d[key]
    if not isinstance(val, Mapping):
        raise ValueError(f"malformed report payload: field {key!r} must be an object, got {type(val).__name__}")
    return val


def _as_list(d: Mapping[str, Any], key: str, *, required: bool = False) -> list[Any]:
    if key not in d or d[key] is None:
        if required:
            raise ValueError(f"malformed report payload: missing required list field {key!r}")
        return []
    val = d[key]
    if not isinstance(val, list):
        raise ValueError(f"malformed report payload: field {key!r} must be a list, got {type(val).__name__}")
    return val


def _as_list_of_maps(d: Mapping[str, Any], key: str, *, required: bool = False) -> list[Mapping[str, Any]]:
    items = _as_list(d, key, required=required)
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"malformed report payload: field '{key}[{idx}]' must be an object, got {type(item).__name__}"
            )
    return items


def _fmt_ci(ctx: _RenderCtx, ci: Any, field_name: str = "ci_95") -> str:
    if ci is None:
        return "n/a"
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        raise ValueError(f"malformed report payload: field {field_name!r} must be a 2-element list or null")
    return f"[{ctx.fmt(ci[0])}, {ctx.fmt(ci[1])}]"


def _append_warnings_caveat(ctx: _RenderCtx, lines: list[str], data: Mapping[str, Any]) -> None:
    warns = data.get("warnings")
    if warns is not None:
        if not isinstance(warns, list):
            raise ValueError(f"malformed report payload: 'warnings' must be a list, got {type(warns).__name__}")
        if warns:
            lines += ["", "## Warnings", ""]
            for w in warns:
                lines.append(f"- {ctx.block(w)}")
    cav = data.get("caveat")
    if cav is not None and not isinstance(cav, str):
        raise ValueError(f"malformed report payload: 'caveat' must be a string, got {type(cav).__name__}")
    if isinstance(cav, str) and cav.strip():
        lines += ["", "## Caveat", "", ctx.block(cav.strip())]


def _render_audit_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    rec = _as_map(d, "recipe")
    da = _as_map(d, "dose_audit", required=True)
    rn = _as_map(d, "random_neuron_controls", required=True)
    rm = _as_map(d, "rotated_mixture_controls", required=True)
    ps = d.get("position_split")
    if ps is not None and not isinstance(ps, Mapping):
        raise ValueError(f"malformed report payload: field 'position_split' must be an object or null, got {type(ps).__name__}")
    flags = _as_map(d, "verdict_flags")
    hj = _as_map(d, "holm_p_values")
    pwr = d.get("power_sufficient") if d.get("power_sufficient") is not None else flags.get("power_sufficient")
    exp = d.get("exploratory")
    min_p_h = (
        d.get("min_attainable_p_holm")
        if d.get("min_attainable_p_holm") is not None
        else flags.get("min_attainable_p_holm")
    )
    alpha_val = flags.get("alpha", 0.05)
    lines += [
        f"- **Model:** {ctx.code(d.get('model', 'unknown'))}",
        f"- **Recipe:** {ctx.code(rec.get('canonical', 'n/a'))} (`sha256`: {ctx.code(str(rec.get('sha256', ''))[:16])})",
        f"- **Verdict flags:** ood_free={ctx.fmt(flags.get('ood_free'))}, "
        f"beats_random_neurons_prompt={ctx.fmt(flags.get('beats_random_neurons_prompt'))}, "
        f"beats_rotated_mixtures_prompt={ctx.fmt(flags.get('beats_rotated_mixtures_prompt'))}, "
        f"prefix_sufficient={ctx.fmt(flags.get('prefix_sufficient'))}",
    ]
    if pwr is False or exp is True:
        lines.append(
            f"- **Statistical power:** EXPLORATORY / UNDERPOWERED "
            f"(min attainable p_Holm (5-test joint) = {ctx.fmt(min_p_h)} > alpha = {ctx.fmt(alpha_val)})"
        )
    elif pwr is True:
        lines.append(
            f"- **Statistical power:** powered "
            f"(min attainable p_Holm (5-test joint) = {ctx.fmt(min_p_h)} <= alpha = {ctx.fmt(alpha_val)})"
        )
    ci = d.get("prompt_kl_ci_95") if d.get("prompt_kl_ci_95") is not None else rn.get("prompt_kl_ci_95")
    if ci is not None:
        lines.append(f"- **Prompt KL 95% bootstrap CI:** {_fmt_ci(ctx, ci, 'prompt_kl_ci_95')}")

    lines += ["", "## Axis (a) Natural Range", ""]
    terms = _as_list_of_maps(da, "terms", required=True)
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
            ["Axis", "Metric", "Recipe", "Rank", "p_Holm (5-test joint)", "raw p", "p_Holm (within-axis)"],
            [
                [
                    "Random neurons", "Eval KL", rn.get("kl_recipe"), rn.get("rank_eval_kl"),
                    hj.get("random_eval_kl"), rn.get("p_eval_kl"), rn.get("p_eval_kl_holm"),
                ],
                [
                    "Random neurons", "Prompt KL", rn.get("prompt_kl_recipe"), rn.get("rank_prompt_kl"),
                    hj.get("random_prompt_kl"), rn.get("p_prompt_kl"), rn.get("p_prompt_kl_holm"),
                ],
                [
                    "Random neurons", "|Delta loss|", rn.get("delta_loss_recipe"), rn.get("rank_abs_delta_loss"),
                    hj.get("random_abs_delta_loss"), rn.get("p_abs_delta_loss"), rn.get("p_abs_delta_loss_holm"),
                ],
                [
                    "Rotated mixtures", "Eval KL", rm.get("kl_recipe"), rm.get("rank_eval_kl"),
                    hj.get("mixture_eval_kl"), rm.get("p_eval_kl"), rm.get("p_eval_kl_holm"),
                ],
                [
                    "Rotated mixtures", "Prompt KL", rm.get("prompt_kl_recipe"), rm.get("rank_prompt_kl"),
                    hj.get("mixture_prompt_kl"), rm.get("p_prompt_kl"), rm.get("p_prompt_kl_holm"),
                ],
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
    wd_outer = _as_map(d, "weight_diff", required=True)
    wd = _as_map(wd_outer, "total", required=True)
    ig = _as_map(d, "integrity", required=True)
    comps = _as_map(d, "components", required=True)
    nts = _as_list_of_maps(d, "neuron_transplants")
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
    rows = []
    for name, c in comps.items():
        if not isinstance(c, Mapping):
            raise ValueError(f"malformed report payload: field 'components.{name}' must be an object")
        suff = _as_map(c, "sufficiency", required=True)
        nec = _as_map(c, "necessity")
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
    rec = _as_map(d, "recipe")
    pts = _as_list_of_maps(d, "points", required=True)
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
                for p in pts
            ],
        ),
    ]


def _render_phase_landscape_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    cells = _as_list(d, "cells", required=True)
    rows = []
    for r_idx, row in enumerate(cells):
        if not isinstance(row, list):
            raise ValueError(f"malformed report payload: 'cells[{r_idx}]' must be a list")
        for c_idx, c in enumerate(row):
            if not isinstance(c, Mapping):
                raise ValueError(f"malformed report payload: 'cells[{r_idx}][{c_idx}]' must be an object")
            if c.get("dose_a", 0.0) != 0.0 and c.get("dose_b", 0.0) != 0.0:
                rows.append([
                    c.get("dose_a"), c.get("dose_b"), c.get("kl_interaction"), c.get("normalized_kl_interaction"),
                    c.get("p_interaction"), c.get("p_interaction_holm"), c.get("p_normalized_interaction_holm"),
                    c.get("ppl_ratio"), c.get("interaction_class"),
                ])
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
    lines.append(ctx.table(["dose_a", "dose_b", "KL_int", "Norm KL_int", "p_int", "p_int (Holm)", "p_norm (Holm)", "PPL", "Class"], rows))


def _render_ablate_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    if "delta" not in d and "control_deltas" not in d:
        raise ValueError("malformed report payload: ablate payload missing 'delta' / 'control_deltas'")
    _as_list(d, "control_deltas")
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
    steer_rows = _as_list_of_maps(d, "rows", required=True)
    rendered_rows = []
    for idx, r in enumerate(steer_rows):
        top = r.get("top")
        if top is None or top == []:
            top_tok: Any = "n/a"
        else:
            if not isinstance(top, list) or not isinstance(top[0], (list, tuple)) or len(top[0]) < 1:
                raise ValueError(f"malformed report payload: 'rows[{idx}].top' must be a list of [token, prob] pairs")
            top_tok = top[0][0]
        rendered_rows.append([r.get("dose"), top_tok, str(r.get("text", ""))[:120]])
    lines += [
        f"- **Neuron:** {ctx.code(d.get('ref'))} | **Dose:** {ctx.fmt(d.get('dose'))} | **Prompt:** {ctx.code(d.get('prompt'))}",
        "",
        ctx.table(["Dose", "Top-1 Token", "Generated Continuation"], rendered_rows),
    ]


def _render_verify_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    eq = _as_map(d, "equality", required=True)
    ctl = d.get("controls")
    if ctl is not None and not isinstance(ctl, Mapping):
        raise ValueError(f"malformed report payload: field 'controls' must be an object or null, got {type(ctl).__name__}")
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
    m = _as_map(d, "unembed_meter", required=True)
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
    if "roles" in d and d["roles"] is not None:
        roles = _as_map(d, "roles", required=True)
        lines += [f"- **Multi-role decomposition:** {len(roles)} roles", ""]
        rows = []
        for name, rd in roles.items():
            if not isinstance(rd, Mapping):
                raise ValueError(f"malformed report payload: field 'roles.{name}' must be an object")
            rows.append([name, rd.get("target_layer"), rd.get("heldout_auroc"), rd.get("mlp_proj_fraction"),
                         rd.get("privileged_basis_gap"), rd.get("passes_privilege_gate")])
        lines.append(ctx.table(["Role", "Layer", "Held-out AUROC", "MLP share", "Priv-basis gap", "Gate PASS"], rows))
        return
    conds = _as_map(d, "conditions", required=True)
    cond_rows = []
    for k, m in conds.items():
        if not isinstance(m, Mapping):
            raise ValueError(f"malformed report payload: field 'conditions.{k}' must be an object")
        cond_rows.append([k, m.get("logit_cosine"), m.get("logit_recovery"), m.get("kl_recovery"), m.get("unrelated_loss_delta")])
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Layer:** {ctx.fmt(d.get('target_layer'))} "
        f"({ctx.text(d.get('scope'))}, {ctx.text(d.get('position'))})",
        f"- **Held-out AUROC:** {ctx.fmt(d.get('heldout_auroc'))} | **MLP share:** {ctx.fmt(d.get('mlp_proj_fraction'))} | "
        f"**Privilege gate:** {ctx.fmt(d.get('passes_privilege_gate'))}",
        "",
        "## Steering Conditions",
        "",
        ctx.table(["Condition", "Logit cosine", "Logit recovery", "KL recovery", "Unrelated dLoss"], cond_rows),
    ]


def _render_interactions_md(ctx: _RenderCtx, d: Mapping[str, Any], kind: str, lines: list[str]) -> None:
    if kind == "interactions_coupled":
        pairs = _as_list_of_maps(d, "pairs", required=True)
        lines += [
            f"- **Layers:** L{ctx.fmt(d.get('src_layer'))} ({ctx.text(d.get('pole', '+'))}) -> "
            f"L{ctx.fmt(d.get('dst_layer'))} | **Metric:** {ctx.code(d.get('metric'))}",
            "",
            ctx.table(
                ["Source", "Target", "Cos score", "z-score", "Effect"],
                [[p.get("source"), p.get("target"), p.get("cos_score"), p.get("z_score"), p.get("effect_type")]
                 for p in pairs[:20]],
            ),
        ]
        return
    if "kl_interaction" not in d or "neuron_a" not in d:
        raise ValueError("malformed report payload: interactions_synergy missing 'neuron_a' or 'kl_interaction'")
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
    if mode not in ("weight", "contrastive", "outliers"):
        raise ValueError(f"malformed report payload: unknown scan_mode {mode!r}")
    lines += [
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(mode)} | **Layers:** {ctx.code(d.get('layers'))}",
        "",
    ]
    if mode == "weight":
        cands = _as_list_of_maps(d, "entropy_null_candidates", required=True)
        lines.append("## Entropy-Null Candidates")
        lines.append("")
        lines.append(
            ctx.table(
                ["Layer", "Neuron", "eta_u", "eta_u pct", "Write norm", "Write z", "Kurtosis"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("eta_u"), c.get("eta_u_layer_pct"),
                     c.get("write_norm"), c.get("write_norm_z"), c.get("vocab_kurtosis")]
                    for c in cands[:15]
                ],
            )
        )
    elif mode == "contrastive":
        cands = _as_list_of_maps(d, "candidates", required=True)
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
                    for c in cands[:20]
                ],
            ),
        ]
    else:
        sinks = _as_list(d, "pos0_sinks", required=True)
        dead = _as_list(d, "dead_neurons")
        htail = _as_list_of_maps(d, "heavy_tail")
        lines += [
            f"- **Passages:** {ctx.fmt(d.get('n_texts'))} ({ctx.fmt(d.get('n_body_tokens'))} body tokens) | "
            f"**Pos-0 sinks:** {len(sinks)} | **Dead neurons:** {len(dead)}",
            "",
            ctx.table(
                ["Layer", "Neuron", "Body kurtosis", "Body crest", "Pos0/body ratio", "Pos0 sink"],
                [
                    [c.get("layer"), c.get("neuron"), c.get("body_kurtosis"), c.get("body_crest"),
                     c.get("pos0_to_body_peak_ratio"), c.get("is_pos0_sink")]
                    for c in htail[:15]
                ],
            ),
        ]


def _render_erasure_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    if "target_kl" not in d:
        raise ValueError("malformed report payload: erasure payload missing 'target_kl'")
    _as_list(d, "control_target_kls")
    cc = d.get("compile_check")
    if cc is not None and not isinstance(cc, Mapping):
        raise ValueError(f"malformed report payload: field 'compile_check' must be an object or null, got {type(cc).__name__}")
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


def _render_tuned_lens_body_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    layer_list = _as_list_of_maps(d, "layers", required=True)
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
    for idx, ls in enumerate(layer_list):
        ci_s = _fmt_ci(ctx, ls.get("kl_reduction_ci_95"), f"layers[{idx}].kl_reduction_ci_95")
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


def _render_trajectory_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    mode = d.get("trajectory_mode", "clean")
    if mode not in ("clean", "steered", "token_grid", "tuned_lens"):
        raise ValueError(f"malformed report payload: unknown trajectory_mode {mode!r}")
    if mode == "tuned_lens":
        _render_tuned_lens_body_md(ctx, d, lines)
        return
    lines += [f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(mode)} | **Layers:** {ctx.fmt(d.get('n_layers'))}", ""]
    if mode == "steered":
        rec = _as_map(d, "recipe", required=True)
        lstats = _as_list_of_maps(d, "layer_stats", required=True)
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
                    for p in lstats
                ],
            ),
        ]
    elif mode == "token_grid":
        tokens = _as_list(d, "tokens", required=True)
        grid = _as_list(d, "grid", required=True)
        rows = []
        for r_idx, row in enumerate(grid):
            if not isinstance(row, list):
                raise ValueError(f"malformed report payload: 'grid[{r_idx}]' must be a list")
            for c_idx, c in enumerate(row):
                if not isinstance(c, Mapping):
                    raise ValueError(f"malformed report payload: 'grid[{r_idx}][{c_idx}]' must be an object")
            if row:
                rows.append([f"L{row[0].get('layer')}"] + [f"{c.get('top1_token')} ({ctx.fmt(c.get('top1_prob'), 2)})" for c in row[:8]])
        lines += [f"- **Tokens ({len(tokens)}):** {ctx.code(' '.join(str(t) for t in tokens[:24]))}", ""]
        cols = ["Layer"] + [f"t{i}" for i in range(min(8, len(tokens)))]
        lines.append(ctx.table(cols, rows))
    else:
        lstats = _as_list_of_maps(d, "layer_stats", required=True)
        lines.append(
            ctx.table(
                ["Layer", "NLL", "Entropy", "KL->final", "JS->final", "Top-1 agree", "Median ||r||"],
                [
                    [p.get("layer"), p.get("nll"), p.get("entropy"), p.get("kl_to_final"),
                     p.get("js_to_final"), p.get("top1_agreement_with_final"), p.get("median_resid_norm")]
                    for p in lstats
                ],
            )
        )


def _render_patch_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    raw_pmode = d.get("patch_mode")
    if not isinstance(raw_pmode, str) or raw_pmode not in ("dla", "denoise", "noise", "atp", "mediators", "circuit"):
        raise ValueError(f"malformed report payload: invalid or missing patch_mode {raw_pmode!r}")
    pmode = raw_pmode
    if "heads" in d and d["heads"] is not None:
        _as_list_of_maps(d, "heads")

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
        if "head_attributions" in d and d["head_attributions"] is not None:
            ha = _as_list(d, "head_attributions")
            if any(not isinstance(r, list) for r in ha):
                raise ValueError("malformed report payload: 'head_attributions' must be a 2-D list")
        pos_h = _as_list_of_maps(d, "top_positive_heads", required="head_attributions" not in d)
        neg_h = _as_list_of_maps(d, "top_negative_heads")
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
        if pos_h:
            lines += ["", "## Top Positive Heads", ""]
            lines.append(
                ctx.table(
                    ["Head", "Attribution", "Layer z", "Global z"],
                    [[e.get("ref"), e.get("attribution"), e.get("layer_z"), e.get("global_z")] for e in pos_h[:12]],
                )
            )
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
        top_c = _as_list_of_maps(d, "top_components", required=True)
        _as_list_of_maps(d, "components")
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
        if top_c:
            lines += ["", "## Top Patched Components", ""]
            rows = []
            for idx, c in enumerate(top_c[:15]):
                ci_s = _fmt_ci(ctx, c.get("ci_95"), f"top_components[{idx}].ci_95")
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
        top_h = _as_list_of_maps(d, "top_heads", required=True)
        _as_list_of_maps(d, "control_heads")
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
        pairs = _as_list_of_maps(d, "pair_matrix", required=True)
        j_ci_s = _fmt_ci(ctx, d.get("joint_effect_ci_95"), "joint_effect_ci_95")
        s_ci_s = _fmt_ci(ctx, d.get("surplus_ci_95"), "surplus_ci_95")
        lines += ["", "## Multiple-Mediator & Backup-Head Summary", ""]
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

    cheads = _as_list_of_maps(d, "circuit_heads", required=True)
    cc = d.get("compile_check")
    if cc is not None and not isinstance(cc, Mapping):
        raise ValueError(f"malformed report payload: field 'compile_check' must be an object or null, got {type(cc).__name__}")
    suff_ci_s = _fmt_ci(ctx, d.get("eval_sufficiency_ci_95"), "eval_sufficiency_ci_95")
    nec_ci_s = _fmt_ci(ctx, d.get("eval_necessity_ci_95"), "eval_necessity_ci_95")
    lines += ["", "## Disjoint Train/Eval Circuit Verification", ""]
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
    if isinstance(cc, Mapping):
        summary_rows.append(["Compiled o_proj equal", cc.get("equal")])
        summary_rows.append(["Compiled max |diff|", cc.get("max_abs_diff")])
        summary_rows.append(["Weights restored bit-for-bit", cc.get("restored")])
    lines.append(ctx.table(["Metric", "Value"], summary_rows))
    if cheads:
        lines += ["", "## Discovered Circuit Heads (Frozen on TRAIN)", ""]
        lines.append(
            ctx.table(["Head", "Train score"], [[e.get("ref"), e.get("train_score")] for e in cheads[:20]])
        )


def _render_features_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    raw_fmode = d.get("features_mode")
    if not isinstance(raw_fmode, str) or raw_fmode not in ("sae", "lrh", "compare"):
        raise ValueError(f"malformed report payload: invalid or missing features_mode {raw_fmode!r}")
    fmode = raw_fmode
    lines.append(
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(fmode)} | "
        f"**Layer:** L{ctx.fmt(d.get('layer'))} | **Seed:** {ctx.fmt(d.get('seed'))}"
    )

    if fmode == "sae":
        if "sae_d_sae" not in d:
            raise ValueError("malformed report payload: features 'sae' payload missing 'sae_d_sae'")
        sibs = _as_list_of_maps(d, "top_siblings")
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
        if sibs:
            lines += ["", "## Top Decoder Siblings", ""]
            lines.append(ctx.table(["Feature", "Cosine"], [[s.get("feature_idx"), s.get("cosine")] for s in sibs[:5]]))
        return

    if fmode == "lrh":
        vm = _as_map(d, "verdict_matrix", required=True)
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
    bases = _as_list_of_maps(d, "bases", required=True)
    pcos = _as_map(d, "pairwise_cosines")
    for bn, row_map in pcos.items():
        if not isinstance(row_map, Mapping):
            raise ValueError(f"malformed report payload: 'pairwise_cosines.{bn}' must be an object")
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
                for b in bases
            ],
        ),
    ]
    if pcos:
        bnames = list(pcos.keys())
        lines += ["", "## Pairwise Basis Direction Cosines", ""]
        lines.append(ctx.table(["Basis", *bnames], [[bn, *(pcos[bn].get(bj) for bj in bnames)] for bn in bnames]))


def _render_geometry_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    raw_gmode = d.get("geometry_mode")
    if not isinstance(raw_gmode, str) or raw_gmode not in ("spectrum", "align", "tuned_lens"):
        raise ValueError(f"malformed report payload: invalid or missing geometry_mode {raw_gmode!r}")
    gmode = raw_gmode
    if gmode == "align":
        diag_d = _as_list(d, "diag_debiased_cka", required=True)
        diag_b = _as_list(d, "diag_biased_cka")
        peak_l = _as_list(d, "peak_target_layer")
        shifts = _as_list(d, "depth_shifts")
        p_raw = _as_list(d, "p_diag_cka")
        p_holm = _as_list(d, "p_diag_cka_holm")
        proc = d.get("diag_procrustes_r_rot")
        if proc is not None and not isinstance(proc, list):
            raise ValueError("malformed report payload: 'diag_procrustes_r_rot' must be a list or null")
        lines += [
            f"- **Base -> Target:** {ctx.code(d.get('model_base'))} ({ctx.fmt(d.get('n_layers_base'))}L) -> "
            f"{ctx.code(d.get('model_target'))} ({ctx.fmt(d.get('n_layers_target'))}L) | "
            f"**Tokens:** {ctx.fmt(d.get('n_tokens'))} | **Perms:** {ctx.fmt(d.get('n_perm'))}",
            "",
            "## Diagonal Representation Alignment & Depth Shifts",
            "",
        ]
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
        _render_tuned_lens_body_md(ctx, d, lines)
        return

    # spectrum
    spec_layers = _as_list_of_maps(d, "layers", required=True)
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
                for ls in spec_layers
            ],
        ),
    ]


def _render_hybrid_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    hmode = d.get("hybrid_mode")
    if not isinstance(hmode, str) or hmode not in ("state_transfer", "lanes"):
        raise ValueError(f"malformed report payload: invalid or missing hybrid_mode {hmode!r}")
    lines.append(
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(hmode)} | "
        f"**Prompts:** {ctx.fmt(d.get('n_prompts'))} | **Controls:** {ctx.fmt(d.get('n_controls'))} | "
        f"**Restored:** {ctx.fmt(d.get('restored'))}"
    )
    if hmode == "state_transfer":
        placebos = _as_list_of_maps(d, "placebo_results", required=True)
        lines += [
            "",
            "## Recurrent-State Transfer vs Haar Controls",
            "",
            ctx.table(
                ["Metric", "Donor", "95% CI", "Rank", "raw p", "p_Holm"],
                [
                    [
                        "Logit gap recovery",
                        d.get("donor_logit_gap_recovery"),
                        _fmt_ci(ctx, d.get("donor_logit_gap_recovery_ci_95"), "donor_logit_gap_recovery_ci_95"),
                        d.get("rank_gap_recovery"),
                        d.get("p_gap_recovery"),
                        d.get("p_gap_recovery_holm"),
                    ],
                    [
                        "KL from clean",
                        d.get("donor_kl_from_clean"),
                        _fmt_ci(ctx, d.get("donor_kl_from_clean_ci_95"), "donor_kl_from_clean_ci_95"),
                        d.get("rank_kl"),
                        d.get("p_kl"),
                        d.get("p_kl_holm"),
                    ],
                    [
                        "Greedy flip rate",
                        d.get("donor_greedy_flip_rate"),
                        _fmt_ci(ctx, d.get("donor_greedy_flip_rate_ci_95"), "donor_greedy_flip_rate_ci_95"),
                        d.get("rank_flip_rate"),
                        d.get("p_flip_rate"),
                        d.get("p_flip_rate_holm"),
                    ],
                ],
            ),
            "",
            "## Norm-Matched Scaled Neutral Placebos (Deterministic Point-Margin Check)",
            "",
            f"- **Point-margin check:** beats_all_placebos_gap={ctx.fmt(d.get('beats_all_placebos_gap'))} "
            f"(min margin={ctx.fmt(d.get('min_placebo_gap_margin'))}); null-calibrated significance comes from Haar p-values above.",
            "",
            ctx.table(
                ["Scale", "Gap recovery", "KL from clean", "Greedy flip", "Norm ratio"],
                [
                    [p.get("scale"), p.get("logit_gap_recovery"), p.get("kl_from_clean"),
                     p.get("greedy_flip_rate"), p.get("norm_ratio_mean")]
                    for p in placebos
                ],
            ),
        ]
        return

    lanes = _as_list_of_maps(d, "lane_entries", required=True)
    lines += [
        f"- **Lanes:** hc_count={ctx.fmt(d.get('hc_count'))}, target={ctx.code(d.get('target_lanes'))} | "
        f"**Discrete p (nec / suf):** {ctx.fmt(d.get('p_discrete_necessity'))} / {ctx.fmt(d.get('p_discrete_sufficiency'))}",
        "",
        "## Target Lane Subset vs Orthogonal Subspace Nulls",
        "",
        ctx.table(
            ["Axis", "Target", "95% CI", "Rank", "raw p", "p_Holm"],
            [
                [
                    "Necessity KL",
                    d.get("target_necessity_kl"),
                    _fmt_ci(ctx, d.get("target_necessity_kl_ci_95"), "target_necessity_kl_ci_95"),
                    d.get("rank_necessity"),
                    d.get("p_necessity"),
                    d.get("p_necessity_holm"),
                ],
                [
                    "Sufficiency retention",
                    d.get("target_sufficiency_retention"),
                    _fmt_ci(ctx, d.get("target_sufficiency_retention_ci_95"), "target_sufficiency_retention_ci_95"),
                    d.get("rank_sufficiency"),
                    d.get("p_sufficiency"),
                    d.get("p_sufficiency_holm"),
                ],
            ],
        ),
        "",
        "## Per-Lane Knockout Profile",
        "",
        ctx.table(
            ["Lane", "Necessity KL", "Nec flip", "Sufficiency KL", "Suf retention", "Suf top-1 agree"],
            [
                [le.get("lane"), le.get("necessity_kl"), le.get("necessity_flip_rate"),
                 le.get("sufficiency_kl_to_clean"), le.get("sufficiency_retention"), le.get("sufficiency_top1_agree")]
                for le in lanes
            ],
        ),
    ]


def _render_loop_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    lmode = d.get("loop_mode")
    if lmode not in ("persistence", "geometry"):
        raise ValueError(f"malformed report payload: invalid or missing loop_mode {lmode!r}")
    lines.append(
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(lmode)} | "
        f"**Passes:** {ctx.fmt(d.get('loop_steps'))} | **Controls:** {ctx.fmt(d.get('n_controls'))} | "
        f"**Restored:** {ctx.fmt(d.get('restored'))}"
    )
    if lmode == "persistence":
        pms = _as_list_of_maps(d, "pass_metrics", required=True)
        lines += [
            f"- **Injection visit:** pass={ctx.fmt(d.get('inject_pass'))}, layer={ctx.fmt(d.get('inject_layer'))}, "
            f"rem_vis={ctx.fmt(d.get('inject_rem_vis'))} | **Hook-isolation determinism check:** "
            f"{ctx.fmt(d.get('causality_barrier_ok'))} (max diff={ctx.fmt(d.get('causality_barrier_max_diff', d.get('max_pre_visit_l2')))})",
            "",
            "## Final-Pass Persistence vs Haar-Orthogonal Nulls",
            "",
            ctx.table(
                ["Metric", "Value", "95% CI", "Rank", "raw p", "p_Holm"],
                [
                    ["Final KL", d.get("final_kl"), _fmt_ci(ctx, d.get("final_kl_ci_95"), "final_kl_ci_95"),
                     d.get("rank_final_kl"), d.get("p_final_kl"), d.get("p_final_kl_holm")],
                    ["Logit shift", d.get("final_logit_shift"), _fmt_ci(ctx, d.get("final_logit_shift_ci_95"), "final_logit_shift_ci_95"),
                     d.get("rank_final_logit_shift"), d.get("p_final_logit_shift"), d.get("p_final_logit_shift_holm")],
                    ["Residual L2", d.get("final_resid_l2"), _fmt_ci(ctx, d.get("final_resid_l2_ci_95"), "final_resid_l2_ci_95"),
                     d.get("rank_final_resid_l2"), d.get("p_final_resid_l2"), d.get("p_final_resid_l2_holm")],
                    ["Cosine retention", d.get("final_cosine_retention"), _fmt_ci(ctx, d.get("final_cosine_retention_ci_95"), "final_cosine_retention_ci_95"),
                     d.get("rank_final_cosine"), d.get("p_final_cosine"), d.get("p_final_cosine_holm")],
                ],
            ),
            "",
            "## Per-Pass Persistence Trajectory",
            "",
            ctx.table(
                ["Pass", "Rem vis", "KL", "Logit shift", "||dr||", "Norm retention", "Cosine retention"],
                [[pm.get("pass_idx"), pm.get("rem_vis"), pm.get("kl"), pm.get("logit_shift"),
                  pm.get("resid_l2"), pm.get("norm_retention"), pm.get("cosine_retention")] for pm in pms],
            ),
        ]
        return

    entries = _as_list_of_maps(d, "dose_entries", required=True)
    lines += [
        f"- **Visit:** pass={ctx.fmt(d.get('visit_pass'))}, layer={ctx.fmt(d.get('visit_layer'))}, "
        f"rem_vis={ctx.fmt(d.get('visit_rem_vis'))} | **Lorentz Pareto wins:** "
        f"{ctx.fmt(d.get('lorentz_dominates_count'))}/{len(entries)} | "
        f"**Max token norm mismatch:** {ctx.fmt(d.get('max_token_norm_mismatch'))}",
        "",
        "## Euclidean vs Norm-Preserving Lorentz-Boost Pareto Frontier",
        "",
        ctx.table(
            ["Dose", "Matched ||d||", "Lorentz gain", "Lorentz KL", "p_Lor (Holm)", "Euclidean gain", "Euclidean KL", "p_Euc (Holm)", "Lorentz wins"],
            [
                [e.get("dose"), e.get("matched_delta_norm"), e.get("lorentz_target_gain"), e.get("lorentz_collateral_kl"),
                 e.get("p_lorentz_gain_holm"), e.get("euclidean_target_gain"), e.get("euclidean_collateral_kl"),
                 e.get("p_euclidean_gain_holm"), e.get("lorentz_pareto_dominates")]
                for e in entries
            ],
        ),
    ]


def _render_moe_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    mmode = d.get("moe_mode")
    if mmode not in ("routing", "knockout"):
        raise ValueError(f"malformed report payload: invalid or missing moe_mode {mmode!r}")
    lines.append(
        f"- **Model:** {ctx.code(d.get('model'))} | **Mode:** {ctx.code(mmode)} | **Prompts:** {ctx.fmt(d.get('n_prompts'))}"
    )
    if mmode == "routing":
        les = _as_list_of_maps(d, "layer_entries", required=True)
        lines += [
            f"- **Summary:** mean norm_entropy={ctx.fmt(d.get('mean_normalized_entropy'))}, "
            f"mean Gini={ctx.fmt(d.get('mean_load_balance_gini'))}, "
            f"mean router-lens top-1={ctx.fmt(d.get('mean_token_lens_top1_agreement'))}",
            "",
            "## Per-Layer Routing & Router Logit Lens",
            "",
            ctx.table(
                [
                    "Layer", "Experts", "Entropy", "Eff E", "Active", "Gini", "CV",
                    "Margin mean", "Margin p10", "Lens top-1", "Lens cos", "Norm rho",
                ],
                [
                    [e.get("layer"), f"{e.get('num_experts')} (top-{e.get('top_k')})", e.get("mean_routing_entropy"),
                     e.get("mean_effective_experts"), e.get("active_experts"), e.get("load_balance_gini"),
                     e.get("load_balance_cv"), e.get("router_margin_mean"), e.get("router_margin_p10"),
                     e.get("token_lens_top1_agreement"), e.get("token_lens_logit_cosine"),
                     e.get("resid_norm_router_norm_spearman")]
                    for e in les
                ],
            ),
        ]
        return

    lines += [
        f"- **Target:** L{ctx.fmt(d.get('layer'))} experts={ctx.code(d.get('target_experts'))} / {ctx.fmt(d.get('num_experts'))} | "
        f"**Coverage:** {ctx.fmt(d.get('target_token_coverage'))} | "
        f"**Unique controls (rand / freq):** {ctx.fmt(d.get('n_unique_random_controls', d.get('n_controls')))} / "
        f"{ctx.fmt(d.get('n_unique_freq_controls', d.get('n_controls')))} | "
        f"**Restored:** {ctx.fmt(d.get('restored'))}",
        "",
        "## Causal Expert Knockout vs Random & Frequency-Matched Nulls",
        "",
        ctx.table(
            ["Metric", "Target", "95% CI", "p_rand (Holm)", "p_freq (Holm)"],
            [
                ["KL from clean", d.get("target_kl"), _fmt_ci(ctx, d.get("target_kl_ci_95"), "target_kl_ci_95"),
                 d.get("p_kl_random_holm"), d.get("p_kl_freq_matched_holm")],
                ["Logit L2 shift", d.get("target_logit_shift"), _fmt_ci(ctx, d.get("target_logit_shift_ci_95"), "target_logit_shift_ci_95"),
                 d.get("p_shift_random_holm"), d.get("p_shift_freq_matched_holm")],
            ],
        ),
    ]
    cc = d.get("compile_check")
    if isinstance(cc, Mapping):
        lines += [
            "",
            "## Compiled W_down Zeroing Parity Check",
            "",
            ctx.table(
                ["Equal", "Max |diff|", "Tolerance", "Weights restored", "Restored"],
                [[cc.get("equal"), cc.get("max_abs_diff"), cc.get("tolerance"), cc.get("weights_restored"), cc.get("restored")]],
            ),
        ]


def _render_compare_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    la = d.get("label_a", "A")
    lb = d.get("label_b", "B")
    sdiffs = _as_list_of_maps(d, "setting_diffs", required=True)
    vdiffs = _as_list_of_maps(d, "verdict_changes", required=True)
    mdiffs = _as_list_of_maps(d, "metric_diffs", required=True)
    lines += [
        f"- **Kind:** {ctx.code(d.get('compared_kind'))} | **Runs:** {ctx.code(d.get('label_a'))} vs {ctx.code(d.get('label_b'))}",
        f"- **Exact match:** {ctx.fmt(d.get('exact_match'))} | **Numeric match:** {ctx.fmt(d.get('numeric_match'))} | "
        f"**Max |delta|:** {ctx.fmt(d.get('max_abs_delta'))} | **Sign changes:** {ctx.fmt(d.get('n_sign_changes', 0))} | "
        f"**Verdict changes:** {ctx.fmt(d.get('n_verdict_changes', 0))}",
    ]
    if sdiffs:
        lines += ["", "## Setting & Provenance Differences", ""]
        lines.append(ctx.table(["Field", la, lb], [[s.get("field"), s.get("a"), s.get("b")] for s in sdiffs]))
    if vdiffs:
        lines += ["", "## Verdict Changes", ""]
        lines.append(ctx.table(["Field", la, lb], [[v.get("field"), v.get("a"), v.get("b")] for v in vdiffs]))
    if mdiffs:
        lines += ["", "## Numeric Metric Diffs", ""]
        lines.append(
            ctx.table(
                ["Metric", la, lb, "Delta", "Rel delta", "Sign flip"],
                [[m.get("name"), m.get("a"), m.get("b"), m.get("delta"), m.get("rel_delta"), m.get("sign_changed")]
                 for m in mdiffs[:40]],
            )
        )


def _render_info_md(ctx: _RenderCtx, d: Mapping[str, Any], lines: list[str]) -> None:
    if "families" in d and d["families"] is not None:
        fams = _as_list_of_maps(d, "families", required=True)
        _as_map(d, "aliases")
        lines.append(
            ctx.table(
                ["Family", "Gated", "Conv1D", "Parallel Resid", "down_attr", "Tiny Fixture"],
                [
                    [
                        f.get("name"),
                        f.get("gated"),
                        f.get("conv1d"),
                        f.get("parallel_residual"),
                        f.get("down_attr"),
                        f.get("tiny_supported"),
                    ]
                    for f in fams
                ],
            )
        )
        return
    if "family" not in d and "name" not in d:
        raise ValueError("malformed report payload: info payload missing 'family'/'name' or 'families'")
    rows = [[k, v] for k, v in d.items() if not isinstance(v, (dict, list))]
    lines.append(ctx.table(["Field", "Value"], rows))


_UTILITY_REPORT_KINDS = frozenset({"info", "doctor", "cache"})


def _render_markdown_impl(
    data: Mapping[str, Any],
    kind: str,
    *,
    title: str | None = None,
    escape_html: bool = True,
) -> str:
    raw_kind = data.get("kind")
    utility_kind: str | None = None
    if raw_kind is not None:
        if not isinstance(raw_kind, str):
            raise ValueError(f"malformed report payload: 'kind' must be a string, got {type(raw_kind).__name__}")
        if kind == "unknown":
            norm_raw = raw_kind.strip().lower()
            if norm_raw in _UTILITY_REPORT_KINDS:
                utility_kind = norm_raw
            else:
                raise ValueError(f"malformed report payload: unrecognized report kind {raw_kind!r}")
    if kind == "unknown" and utility_kind is None and not data:
        raise ValueError("malformed report payload: empty object")
    ctx = _RenderCtx(escape_html=escape_html)
    effective_kind = utility_kind or kind
    heading = title or f"Assay Report: {effective_kind.replace('_', ' ')}"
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
    elif kind == "hybrid":
        _render_hybrid_md(ctx, data, lines)
    elif kind == "loop":
        _render_loop_md(ctx, data, lines)
    elif kind == "moe":
        _render_moe_md(ctx, data, lines)
    elif kind == "compare":
        _render_compare_md(ctx, data, lines)
    elif utility_kind == "info":
        _render_info_md(ctx, data, lines)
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
