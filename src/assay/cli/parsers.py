"""Argument parser construction for all 22 top-level CLI commands (26 subcommands)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .common import DEFAULT_MODEL, DEFAULT_TRANSPLANT_BASE, _finite_float, _int_in, _positive_float

_BATCH_HELP = "conditions per batched forward (memory grows with it; results do not)"
_CHUNK_HELP = "rows unembedded at a time (peak logits memory about 2 x rows x vocab floats; results do not change)"


def _resolve_cmd(name: str) -> Any:
    """Resolve command handler through ``assay.cli`` so monkeypatching ``assay.cli._cmd_*`` stays effective."""
    pkg = sys.modules.get("assay.cli")
    if pkg is not None and hasattr(pkg, name):
        return getattr(pkg, name)
    raise AttributeError(f"assay.cli has no command handler {name!r}")


def _add_model_flags(
    q: argparse.ArgumentParser,
    default_model: str = DEFAULT_MODEL,
    adapter_help: str = (
        "PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors) merged into the weights; never unpickled"
    ),
) -> None:
    g = q.add_argument_group("model and output")
    g.add_argument(
        "--model",
        default=default_model,
        help=f"Hugging Face id, https://huggingface.co/<owner>/<repo> URL or local checkpoint directory (default {default_model})",
    )
    g.add_argument("--revision", default=None, help="model revision (branch, tag or commit)")
    g.add_argument(
        "--tokenizer", metavar="HF_ID_URL_OR_PATH", default=None, help="load the tokenizer from here instead of from --model"
    )
    g.add_argument("--adapter", metavar="HF_ID_URL_OR_PATH", default=None, help=adapter_help)
    g.add_argument("--adapter-revision", metavar="REV", default=None, help="revision of --adapter")
    g.add_argument(
        "--family", metavar="NAME", default=None, help="architecture family (e.g. qwen3, llama, gpt2) when auto-detection fails"
    )
    g.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    g.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16", "float64"],
        help="auto (default): float32 if it fits in 60%% of RAM, else bfloat16",
    )
    g.add_argument(
        "--safetensors-only",
        action="store_true",
        help="refuse pickled .bin weights (now the default; kept for compatibility)",
    )
    g.add_argument(
        "--allow-pickle",
        action="store_true",
        help="allow pickled .bin/.pt model weights (only for checkpoints you trust)",
    )
    g.add_argument("--trust-remote-code", action="store_true", help="run the checkpoint's own Python code (off by default)")
    g.add_argument("--json", action="store_true", help="print the full result as strict JSON")
    g.add_argument("--out", metavar="PATH", help="also write the JSON result to PATH")
    g.add_argument(
        "--tiny",
        action="store_true",
        help="Run offline on a deterministic tiny random-weight model (no downloads).",
    )


def _register_core_parsers(sub: Any) -> None:
    ad = sub.add_parser("audit", help="4-axis recipe audit: natural range, random neurons, rotated mixtures, position split")
    ad.add_argument("recipe", help='e.g. "L13N7956-1.0 L14N8949+1.0", or a local Neuronary-style .json file')
    ad.add_argument("--prompt", action="append", help='steering prompt (repeatable; default "Who are you?")')
    ad.add_argument("--chat-template", action="store_true", help="wrap prompts in the model's chat template")
    ad.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="random same-layer neuron controls")
    ad.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="norm-matched Haar-rotated mixtures")
    ad.add_argument("--gen-tokens", type=_int_in(2, 1024), default=24, help="generated tokens for the position split")
    ad.add_argument("--no-position-split", action="store_true", help="skip axis (d)")
    ad.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=_BATCH_HELP)
    ad.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=_CHUNK_HELP)
    ad.add_argument("--seed", type=int, default=0)
    _add_model_flags(ad)
    ad.set_defaults(func=_resolve_cmd("_cmd_audit"))

    ab = sub.add_parser("ablate", help="ablation effect vs matched random same-layer neurons (exchangeable own-top-K null by default)")
    ab.add_argument("ref", help='e.g. "L16 N570 +" (the pole sets which side counts as firing)')
    ab.add_argument("--text", action="append", help="passage (repeatable; default: 12 built-in held-out passages)")
    ab.add_argument("--metric", choices=["kl", "loss"], default="kl")
    ab.add_argument(
        "--focus",
        choices=["own_top_k", "all"],
        default="own_top_k",
        help="own_top_k (default): every neuron scored at its own top-K firing positions; all: every next-token position",
    )
    ab.add_argument("--mode", choices=["mean", "zero"], default="mean", help="clamp to the mean (default) or zero")
    ab.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    ab.add_argument("--seed", type=int, default=0)
    _add_model_flags(ab)
    ab.set_defaults(func=_resolve_cmd("_cmd_ablate"))

    st = sub.add_parser("steer", help="signed dose steering (-dose / 0 / +dose) with the next-token top-k shift")
    st.add_argument("ref", help='e.g. "L16 N570 +1.3" (a value on the ref sets the dose)')
    st.add_argument("--prompt", default="Who are you?")
    st.add_argument(
        "--dose",
        type=_positive_float,
        default=None,
        help="dose magnitude in residual-norm units (default: the ref's value, else 1)",
    )
    st.add_argument("--chat-template", action="store_true", help="wrap the prompt in the model's chat template")
    st.add_argument("--max-new-tokens", type=_int_in(1, 1024), default=32)
    st.add_argument("--top-k", type=_int_in(1, 100), default=10)
    _add_model_flags(st)
    st.set_defaults(func=_resolve_cmd("_cmd_steer"))

    ph = sub.add_parser("phase", help="dose-response curve of a recipe, or the dose landscape of a neuron pair")
    phs = ph.add_subparsers(dest="subaction", required=True, metavar="<curve|landscape>")
    pc = phs.add_parser("curve", help="sweep one recipe over signed multipliers against rotated mixtures")
    pc.add_argument("recipe", help='e.g. "L24 N1796 +1.0" (the dose at alpha = 1)')
    pc.add_argument("--scales", help='comma-separated multipliers (default "-2,-1,-0.5,-0.25,0,0.25,0.5,1,2"; 0 is always added)')
    pc.add_argument("--prompt", action="append", help="steering prompt (repeatable; default: 3 built-in prompts)")
    pc.add_argument("--chat-template", action="store_true", help="wrap prompts in the model's chat template")
    pc.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="norm-matched rotated mixtures")
    pc.add_argument("--fluency-wall", type=_positive_float, default=1.5, help="held-out perplexity ratio wall")
    pc.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=_BATCH_HELP)
    pc.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=_CHUNK_HELP)
    pc.add_argument("--seed", type=int, default=0)
    _add_model_flags(pc)
    pc.set_defaults(func=_resolve_cmd("_cmd_phase"))

    pl = phs.add_parser("landscape", help="the double-gated synergy test at every cell of a signed 2D dose grid")
    pl.add_argument("neuron_a", help='e.g. "L9 N8 -1.0"')
    pl.add_argument("neuron_b", help='e.g. "L10 N17 +1.0"')
    pl.add_argument("--doses-a", default="-1,-0.5,0,0.5,1")
    pl.add_argument("--doses-b", default="-1,-0.5,0,0.5,1")
    pl.add_argument("--focus", choices=["all", "last"], default="all")
    pl.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    pl.add_argument("--fluency-wall", type=_positive_float, default=1.5)
    pl.add_argument("--condition-batch-size", type=_int_in(1, 256), default=8, help=_BATCH_HELP)
    pl.add_argument("--seed", type=int, default=0)
    _add_model_flags(pl)
    pl.set_defaults(func=_resolve_cmd("_cmd_phase"))

    ix = sub.add_parser("interactions", help="norm-folded weight coupling, or double-gated causal pair synergy")
    ixs = ix.add_subparsers(dest="subaction", required=True, metavar="<coupled|synergy>")
    cp = ixs.add_parser("coupled", help="top weight-space coupled pairs between two layers (weights only)")
    cp.add_argument("--src-layer", type=_int_in(0, 100_000), required=True)
    cp.add_argument("--dst-layer", type=_int_in(0, 100_000), help="default: src-layer + 1")
    cp.add_argument("--src-neurons", help='"5", "5, 9" or "5-8" (default: every neuron)')
    cp.add_argument("--pole", choices=["+", "-"], default="+")
    cp.add_argument("--metric", choices=["cosine", "product"], default="cosine")
    cp.add_argument("--k", type=_int_in(1, 100_000), default=25)
    _add_model_flags(cp)
    cp.set_defaults(func=_resolve_cmd("_cmd_interactions"))

    sy = ixs.add_parser("synergy", help="do two neuron edits add up? (against random pairs at the same doses)")
    sy.add_argument("neuron_a", help='e.g. "L0 N3 +1.5"')
    sy.add_argument("neuron_b", help='e.g. "L1 N7 +0.5"')
    sy.add_argument("--focus", choices=["all", "last"], default="all")
    sy.add_argument("--n-controls", type=_int_in(1, 10_000), default=19)
    sy.add_argument("--seed", type=int, default=0)
    _add_model_flags(sy)
    sy.set_defaults(func=_resolve_cmd("_cmd_interactions"))

    dc = sub.add_parser("decompose", help="contrastive / persona vector -> sparse MLP neurons vs a Haar-rotated basis and random neurons")
    dc.add_argument("--layer", type=_int_in(0, 100_000), required=True, help="target layer of the contrastive vector")
    dc.add_argument("--preset", choices=["injection"], help="prompt injection vs matched benign prompts")
    dc.add_argument("--pos-file", metavar="PATH", help="positive prompts, one per non-empty line")
    dc.add_argument("--neg-file", metavar="PATH", help="negative prompts, one per non-empty line")
    dc.add_argument(
        "--roles-json",
        metavar="PATH",
        help='{"role": {"pos": [...], "neg": [...]}, ...}: one decomposition per role plus the shared-vs-specific split',
    )
    dc.add_argument("--k", type=_int_in(1, 100_000), default=50)
    dc.add_argument(
        "--scale",
        type=_finite_float,
        default=1.0,
        help="median residual-norm units at the target layer (default 1.0; >= 1.5 saturates the final norm)",
    )
    dc.add_argument("--scope", choices=["up_to_layer", "single_layer"], default="up_to_layer")
    dc.add_argument("--position", choices=["last", "mean"], default="last")
    dc.add_argument("--n-rotations", type=_int_in(1, 1000), default=5)
    dc.add_argument("--n-random", type=_int_in(1, 1000), default=5)
    dc.add_argument("--gen-tokens", type=_int_in(1, 1024), default=20)
    dc.add_argument("--seed", type=int, default=0)
    _add_model_flags(dc)
    dc.set_defaults(func=_resolve_cmd("_cmd_decompose"))

    os_ = sub.add_parser(
        "oscilloscope",
        help="SwiGLU gate/up attribution, radial-projected unembedding meter and circuit neighbours of one neuron",
    )
    os_.add_argument("ref", help='e.g. "L24 N1796 +"')
    os_.add_argument("--text", default=None, help="text to trace (default: a built-in 3-sentence passage)")
    os_.add_argument("--span", type=_int_in(1, 6), default=2, help="layers searched for neighbours (1..6)")
    os_.add_argument("--k", type=_int_in(1, 20), default=5, help="neighbours per direction (1..20)")
    os_.add_argument("--max-tokens", type=_int_in(8, 256), default=96, help="token cap on the text (8..256)")
    _add_model_flags(os_)
    os_.set_defaults(func=_resolve_cmd("_cmd_oscilloscope"))

    vf = sub.add_parser("verify", help="compile a neuron procedure into down_proj; prove hook == weights and bit-for-bit SHA-256 restoration")
    vf.add_argument("ref", help='layer and neurons ("L10 N5", "L10 N5,9,12-15") or a multi-layer recipe ("L0 N3 +1 L2 N5 -0.5")')
    vf.add_argument("--mode", choices=["add", "mul", "clamp", "mean"], default="add")
    vf.add_argument(
        "--value",
        type=_finite_float,
        default=None,
        help="add: dose in residual-norm units; mul: factor; clamp: raw activation (default 1; none for mean)",
    )
    vf.add_argument("--text", action="append", help="passage (repeatable; default: 12 built-in held-out passages)")
    vf.add_argument("--n-controls", type=_int_in(0, 10_000), default=19, help="random same-size same-layer edits to rank against (0 skips)")
    vf.add_argument("--seed", type=int, default=0)
    _add_model_flags(vf)
    vf.set_defaults(func=_resolve_cmd("_cmd_verify"))

    tp = sub.add_parser(
        "transplant",
        help="diff a Base and a fine-tuned Target checkpoint; transplant components, depth quartiles and top-k%% neurons against nulls",
    )
    tp.add_argument("--target", metavar="HF_ID_URL_OR_PATH", default=None, help="the fine-tuned Target checkpoint (same architecture as --model)")
    tp.add_argument("--target-revision", metavar="REV", default=None, help="revision of --target")
    tp.add_argument(
        "--target-tokenizer",
        metavar="HF_ID_URL_OR_PATH",
        default=None,
        help="tokenizer whose chat template --chat-template uses (default: the Base tokenizer); token ids always come from the Base tokenizer",
    )
    tp.add_argument("--prompt", action="append", help="target prompt where Base and Target differ (repeatable; default: 8 built-in instructions)")
    tp.add_argument("--base-text", action="append", help="pretraining-style text for collateral drift (repeatable; default: 12 held-out passages)")
    tp.add_argument("--chat-template", action="store_true", help="wrap the prompts in the target tokenizer's chat template")
    tp.add_argument("--k-fracs", default="0.01,0.05,0.10,0.25", help='top-k%% neuron fractions (default "0.01,0.05,0.10,0.25")')
    tp.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="draws per neuron null")
    tp.add_argument("--no-necessity", action="store_true", help="skip the knockout (Target - dW) runs")
    tp.add_argument("--no-neurons", action="store_true", help="skip the top-k%% neuron transplants")
    tp.add_argument("--no-quartiles", action="store_true", help="skip the depth quartiles")
    tp.add_argument("--no-recruitment", action="store_true", help="skip the dormant-vs-active recruitment analysis")
    tp.add_argument("--layer-profile", action="store_true", help="score per-layer sufficiency (and necessity) for every decoder layer")
    tp.add_argument("--procrustes", action="store_true", help="compute held-out layerwise orthogonal Procrustes geometry on residual streams")
    tp.add_argument("--synergy", action="store_true", help="measure joint attn_all + mlp_all transplant synergy against the additive sum")
    tp.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=_CHUNK_HELP)
    tp.add_argument("--ut-step", type=_int_in(1, 128), default=None, help="recurrent pass to score on looped transformers (1..total_ut_steps; default: final pass)")
    tp.add_argument("--seed", type=int, default=0)
    _add_model_flags(
        tp,
        default_model=DEFAULT_TRANSPLANT_BASE,
        adapter_help="PEFT LoRA adapter merged onto a copy of --model to make the Target (instead of --target); never unpickled",
    )
    tp.set_defaults(func=_resolve_cmd("_cmd_transplant"))


def _register_v05_parsers(sub: Any) -> None:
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
    prc.add_argument("--threshold", action="append", metavar="KEY=VALUE", help="frozen numeric/string threshold (repeatable, e.g. alpha=0.05)")
    prc.add_argument("--thresholds-json", default=None, help='JSON object of frozen thresholds, e.g. \'{"alpha":0.05}\'')
    prc.add_argument("--n-controls", type=_int_in(0, 100_000), default=None, help="minimum control count (default 19 for null-calibrated verbs, 0 for deterministic verbs)")
    prc.add_argument("--seed", type=int, default=0, help="frozen random seed (default 0)")
    prc.add_argument("--notes", default="", help="free-text pre-registration notes")
    prc.add_argument("--created-utc", default="", help="explicit ISO-8601 UTC timestamp (default: now)")
    prc.add_argument("--json", action="store_true", help="print the frozen pre-registration as strict JSON")
    prc.add_argument("--out", metavar="PATH", help="write the frozen pre-registration JSON to PATH")
    prc.set_defaults(func=_resolve_cmd("_cmd_prereg"))

    prk = prs.add_parser("check", help="verify a saved `assay --json` output against a frozen pre-registration JSON")
    prk.add_argument("prereg", metavar="PREREG_JSON", help="path to the frozen pre-registration JSON file")
    prk.add_argument("result", metavar="RESULT_JSON", help="path to a saved `assay --json` output file")
    prk.add_argument("--json", action="store_true", help="print the verification & provenance receipt as strict JSON")
    prk.add_argument("--out", metavar="PATH", help="also write the JSON receipt to PATH")
    prk.set_defaults(func=_resolve_cmd("_cmd_prereg"))

    sc = sub.add_parser("scan", help="discover candidate neurons (weight-space, contrastive train/eval, or outliers)")
    sc.add_argument("--mode", choices=["weight", "contrastive", "outliers"], default="weight", help="weight (zero forwards), contrastive (train/eval + Holm), or outliers (one-pass record)")
    sc.add_argument("--layer", type=_int_in(0, 100_000), action="append", help="layer index to scan (repeatable; default: all layers)")
    sc.add_argument("--preset", choices=["injection", "factual_vs_math", "formal_vs_casual"], default=None, help="built-in contrastive prompt preset (contrastive mode)")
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
    _add_model_flags(sc)
    sc.set_defaults(func=_resolve_cmd("_cmd_scan"))

    er = sub.add_parser("erase", help="train/eval concept direction extraction, orthogonal-null causal erasure, and compiled weight check")
    er.add_argument("--layer", type=_int_in(0, 100_000), required=True, help="layer index for concept direction")
    er.add_argument("--preset", choices=["injection", "factual_vs_math", "formal_vs_casual"], default=None, help="built-in contrastive prompt preset")
    er.add_argument("--pos-file", metavar="PATH", help="positive prompts file, one per non-empty line")
    er.add_argument("--neg-file", metavar="PATH", help="negative prompts file, one per non-empty line")
    er.add_argument("--position", choices=["last", "mean"], default="last")
    er.add_argument("--train-frac", type=_finite_float, default=0.5)
    er.add_argument("--strength", type=_finite_float, default=1.0, help="projection erasure strength (default 1.0)")
    er.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="Haar-random orthogonal directions")
    er.add_argument("--compile-check", action="store_true", help="compile down_proj orthogonalization and verify hook parity + bit-for-bit restoration")
    er.add_argument("--seed", type=int, default=0)
    _add_model_flags(er)
    er.set_defaults(func=_resolve_cmd("_cmd_erase"))

    tr = sub.add_parser("trajectory", help="chunked layerwise logit-lens trajectory (clean, steered, token grid, or tuned lens)")
    tr.add_argument("--recipe", default=None, help='optional steering recipe to compare, e.g. "L2 N5 +1.0"')
    tr.add_argument("--text", action="append", help="passage (repeatable; default: 6 built-in held-out passages)")
    tr.add_argument("--token-grid", action="store_true", help="emit per-token layerwise top-1 probability grid for one prompt")
    tr.add_argument("--tuned-lens", action="store_true", help="fit closed-form ridge Tuned Lens on TRAIN and evaluate KL reduction vs raw logit lens on EVAL")
    tr.add_argument("--ridge-alpha", type=_positive_float, default=1.0, help="ridge regularization strength for --tuned-lens (default 1.0)")
    tr.add_argument("--n-perm", type=_int_in(0, 10_000), default=19, help="row-shuffled target permutations for --tuned-lens (default 19)")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--max-tokens", type=_int_in(1, 256), default=32, help="token cap for --token-grid (default 32)")
    tr.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=_CHUNK_HELP)
    _add_model_flags(tr)
    tr.set_defaults(func=_resolve_cmd("_cmd_trajectory"))

    rp = sub.add_parser("report", help="render any saved `assay --json` output as Markdown or standalone HTML")
    rp.add_argument("input", metavar="INPUT.json", help="path to a saved `assay --json` output file")
    rp.add_argument("--format", choices=["md", "html"], default="md", help="output format: md (default) or html")
    rp.add_argument("--title", default=None, help="optional report heading / HTML title")
    rp.add_argument("--out", metavar="PATH", help="write the rendered report to PATH")
    rp.set_defaults(func=_resolve_cmd("_cmd_report"))

    cm = sub.add_parser("compare", help="side-by-side comparison and reproducibility check of two `assay --json` runs")
    cm.add_argument("run_a", metavar="A.json", help="first saved `assay --json` output file")
    cm.add_argument("run_b", metavar="B.json", help="second saved `assay --json` output file")
    cm.add_argument("--label-a", default=None, help="display label for A (default: filename)")
    cm.add_argument("--label-b", default=None, help="display label for B (default: filename)")
    cm.add_argument("--rtol", type=_finite_float, default=1e-9, help="relative tolerance (default 1e-9)")
    cm.add_argument("--atol", type=_finite_float, default=1e-12, help="absolute tolerance (default 1e-12)")
    cm.add_argument("--json", action="store_true", help="print the comparison as strict JSON")
    cm.add_argument("--out", metavar="PATH", help="also write the comparison JSON to PATH")
    cm.set_defaults(func=_resolve_cmd("_cmd_compare"))


def _register_v06_parsers(sub: Any) -> None:
    pt = sub.add_parser(
        "patch",
        help="DLA, null-calibrated activation patching, Attribution Patching (AtP), split circuit discovery, and mediator audit",
    )
    pt.add_argument("--preset", choices=["ioi", "factual", "arithmetic", "syntax"], default=None, help="built-in counterfactual prompt suite (default: ioi when --prompts-json is omitted)")
    pt.add_argument("--prompts-json", metavar="PATH", default=None, help="local JSON file with clean_prompts, corrupt_prompts, targets, foils (2 MiB cap)")
    pt.add_argument("--mode", choices=["denoise", "noise", "atp", "circuit", "dla", "mediators"], default="circuit", help="circuit (default), denoise, noise, atp, dla, or mediators")
    pt.add_argument("--direction", choices=["denoise", "noise"], default="denoise", help="patching direction for --mode mediators (default: denoise)")
    pt.add_argument("--heads", action="append", default=None, help='explicit head ref(s) for --mode mediators, e.g. "L0 H0,L0 H1" (repeatable)')
    pt.add_argument("--granularity", choices=["head", "mlp", "resid"], default="head", help="patching unit for denoise/noise mode (default: head)")
    pt.add_argument("--layer", type=_int_in(0, 100_000), action="append", help="restrict to specific layer index(es) (repeatable; default: all attention/model layers)")
    pt.add_argument("--positions", choices=["auto", "all", "last"], default="auto", help="token alignment mode for patching (default: auto)")
    pt.add_argument("--discovery", choices=["atp", "exact"], default="atp", help="TRAIN discovery method for circuit/mediators mode (default: atp)")
    pt.add_argument("--k-heads", type=_int_in(1, 10_000), default=4, help="circuit size / top-k heads to report (default: 4)")
    pt.add_argument("--verify-top-k", type=_int_in(1, 10_000), default=6, help="top AtP heads verified by exact causal patching (default: 6)")
    pt.add_argument("--n-controls", type=_int_in(0, 10_000), default=19, help="matched random controls / random circuits (default: 19)")
    pt.add_argument("--train-frac", type=_finite_float, default=0.5, help="TRAIN split fraction for circuit/mediators mode (default: 0.5)")
    pt.add_argument("--compile-check", action="store_true", help="verify zeroing discovered circuit heads via hooks matches compiled o_proj weights")
    pt.add_argument("--seed", type=int, default=0)
    _add_model_flags(pt)
    pt.set_defaults(func=_resolve_cmd("_cmd_patch"))

    ft = sub.add_parser(
        "features",
        help="4-axis LRH decomposition, 5-axis SAE falsification audit, and 4-way concept-basis showdown (Probe/MLP/ICA/SAE)",
    )
    ft.add_argument("--mode", choices=["lrh", "sae", "compare"], default="lrh", help="lrh (default), sae, or compare")
    ft.add_argument("--layer", type=_int_in(0, 100_000), default=None, help="target decoder layer (default: inferred from SAE cfg.json in sae mode, else 1)")
    ft.add_argument("--sae", metavar="PATH_OR_TINY", default=None, help="pure-safetensors SAE path/HF repo id, or 'tiny' for an offline synthetic SAE")
    ft.add_argument("--sae-subfolder", metavar="PATH", default=None, help="optional relative subfolder inside --sae repo/directory (e.g. layer_12/width_16k)")
    ft.add_argument("--sae-revision", metavar="REV", default=None, help="optional Hugging Face revision (branch, tag, or commit) for --sae")
    ft.add_argument("--feature-idx", type=_int_in(0, 10_000_000), default=0, help="SAE feature index to audit (--mode sae, default: 0)")
    ft.add_argument("--preset", choices=["factual_vs_math", "formal_vs_casual", "sentiment", "injection"], default=None, help="built-in contrastive preset (default: factual_vs_math)")
    ft.add_argument("--pos-file", metavar="PATH", default=None, help="positive prompts file, one per non-empty line")
    ft.add_argument("--neg-file", metavar="PATH", default=None, help="negative prompts file, one per non-empty line")
    ft.add_argument("--text", action="append", help="target passage for --mode sae (repeatable)")
    ft.add_argument("--position", choices=["last", "mean", "all"], default="last")
    ft.add_argument("--dose", type=_positive_float, default=1.0, help="steering dose in residual-norm units (default 1.0)")
    ft.add_argument("--n-controls", type=_int_in(1, 10_000), default=None, help="matched random/Haar controls (default: 79 for --mode lrh, 19 for sae/compare)")
    ft.add_argument("--n-mixtures", type=_int_in(1, 10_000), default=19, help="Haar-rotated steering nulls for --mode sae")
    ft.add_argument("--n-perm", type=_int_in(1, 10_000), default=None, help="label permutations for --mode lrh (default: 99)")
    ft.add_argument("--n-ica", type=_int_in(1, 1024), default=8, help="FastICA components for --mode compare (default 8)")
    ft.add_argument("--train-frac", type=_finite_float, default=0.5, help="TRAIN split fraction (default 0.5)")
    ft.add_argument("--seed", type=int, default=0)
    _add_model_flags(ft)
    ft.set_defaults(func=_resolve_cmd("_cmd_features"))

    gm = sub.add_parser(
        "geometry",
        help="layerwise spectral anisotropy, debiased linear CKA Base x Target alignment, and closed-form Tuned Lens",
    )
    gm.add_argument("--mode", choices=["spectrum", "align", "tuned-lens", "tuned_lens"], default="spectrum", help="spectrum (default), align, or tuned-lens")
    gm.add_argument("--target", metavar="HF_ID_URL_OR_PATH", default=None, help="target checkpoint for --mode align (omitted with --tiny to build a synthetic pair)")
    gm.add_argument("--target-revision", metavar="REV", default=None, help="revision of --target")
    gm.add_argument("--target-tokenizer", metavar="HF_ID_URL_OR_PATH", default=None, help="tokenizer for --target in --mode align")
    gm.add_argument("--text", action="append", help="passage (repeatable; default: built-in held-out passages)")
    gm.add_argument("--ridge-alpha", type=_positive_float, default=1.0, help="ridge regularization for --mode tuned-lens (default 1.0)")
    gm.add_argument("--n-perm", type=_int_in(0, 10_000), default=19, help="row permutations for align / tuned-lens nulls (default 19)")
    gm.add_argument("--no-procrustes", action="store_true", help="skip diagonal Procrustes in --mode align")
    gm.add_argument("--include-bos", action="store_true", help="include position-0 BOS tokens (default: skipped)")
    gm.add_argument("--chunk-rows", type=_int_in(1, 1_000_000), default=64, help=_CHUNK_HELP)
    gm.add_argument("--seed", type=int, default=0)
    _add_model_flags(gm)
    gm.set_defaults(func=_resolve_cmd("_cmd_geometry"))


def _register_ops_parsers(sub: Any) -> None:
    sv = sub.add_parser(
        "serve",
        aliases=["ui"],
        help="local web workbench on 127.0.0.1 (alias: ui)",
        description=(
            "Serve the workbench on a loopback address only. Jobs run one at a time and the "
            "last loaded model (or Base + Target pair) stays in memory."
        ),
    )
    sv.add_argument("--port", type=_int_in(0, 65535), default=7860, help="TCP port (default 7860; 0: any free port)")
    sv.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default), ::1 or localhost; any other address is refused")
    sv.add_argument("--no-browser", action="store_true", help="do not open the default web browser")
    sv.add_argument("--preload", action="append", metavar="PATH", help="an `assay --json` output file to show in the workbench at start (repeatable)")
    sv.add_argument("--trust-remote-code", action="store_true", help="let workbench jobs run checkpoint code (off by default)")
    sv.add_argument("--allow-pickle", action="store_true", help="let workbench jobs load pickled .bin/.pt weights (off by default)")
    sv.set_defaults(func=_resolve_cmd("_cmd_serve"))

    inf = sub.add_parser("info", help="inspect model architecture, adapter layout, parameter footprint, or families")
    inf.add_argument("--list-families", action="store_true", help="list all registered model families and offline tiny fixtures without loading a model")
    _add_model_flags(inf)
    inf.set_defaults(func=_resolve_cmd("_cmd_info"))

    doc = sub.add_parser("doctor", help="offline environment, RAM, dependency, family, and cache diagnostic")
    doc.add_argument("--json", action="store_true", help="print the diagnostic report as strict JSON")
    doc.add_argument("--out", metavar="PATH", help="also write the diagnostic JSON to PATH")
    doc.set_defaults(func=_resolve_cmd("_cmd_doctor"))

    ca = sub.add_parser("cache", help="inspect or clear assay's local disk cache (strictly bounded to cache_dir())")
    cas = ca.add_subparsers(dest="subaction", required=True, metavar="<status|clear>")
    cast = cas.add_parser("status", help="report files and bytes stored in cache_dir()")
    cast.add_argument("--json", action="store_true", help="print cache status as strict JSON")
    cast.add_argument("--out", metavar="PATH", help="also write cache status JSON to PATH")
    cast.set_defaults(func=_resolve_cmd("_cmd_cache"))
    cacl = cas.add_parser("clear", help="delete cached files strictly inside cache_dir() (requires --yes)")
    cacl.add_argument("--yes", action="store_true", help="confirm deletion of cached files inside cache_dir()")
    cacl.add_argument("--json", action="store_true", help="print clear summary as strict JSON")
    cacl.add_argument("--out", metavar="PATH", help="also write clear summary JSON to PATH")
    cacl.set_defaults(func=_resolve_cmd("_cmd_cache"))


def _register_v07_parsers(sub: Any) -> None:
    hy = sub.add_parser(
        "hybrid",
        help="hybrid linear-recurrent state transfer vs norm-matched placebos/Haar nulls, and multi-lane residual auditing",
    )
    hy.add_argument(
        "--mode",
        choices=["state-transfer", "state_transfer", "lanes"],
        default="state-transfer",
        help="state-transfer (default) or lanes",
    )
    hy.add_argument("--layer", type=_int_in(0, 100_000), action="append", help="target layer index(es) (repeatable; default: all applicable layers)")
    hy.add_argument("--placebo-scales", default=None, help='norm-matched placebo Frobenius scales for state-transfer (default "1.0,1.25,1.5")')
    hy.add_argument("--lanes", default=None, help='comma-separated lane indices for --mode lanes (default "0")')
    hy.add_argument("--text", action="append", help="prompt passage for --mode lanes (repeatable)")
    hy.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="matched Haar-random state/subspace controls (default 19)")
    hy.add_argument("--seed", type=int, default=0)
    _add_model_flags(hy)
    hy.set_defaults(func=_resolve_cmd("_cmd_hybrid"))

    lp = sub.add_parser(
        "loop",
        help="looped / recurrent-depth visit persistence and Euclidean vs Lorentz-boost steering geometry",
    )
    lp.add_argument(
        "--mode",
        choices=["persistence", "geometry"],
        default="persistence",
        help="persistence (default) or geometry",
    )
    lp.add_argument("--pass-idx", type=_int_in(0, 1024), default=0, help="recurrent pass index for injection (default 0)")
    lp.add_argument("--layer", type=_int_in(0, 100_000), default=0, help="physical decoder layer index (default 0)")
    lp.add_argument("--neuron", type=_int_in(0, 1_000_000), default=0, help="MLP down_proj column index defining direction (default 0)")
    lp.add_argument("--dose", type=_finite_float, default=1.0, help="residual-unit injection dose for --mode persistence (default 1.0)")
    lp.add_argument("--doses", default=None, help='comma-separated rapidities for --mode geometry (default "0.5,1.0,2.0")')
    lp.add_argument("--loop-steps", type=_int_in(1, 1024), default=None, help="override recurrent loop steps (default: model total_ut_steps)")
    lp.add_argument("--text", action="append", help="prompt passage (repeatable)")
    lp.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="matched Haar-orthogonal controls (default 19)")
    lp.add_argument("--seed", type=int, default=0)
    _add_model_flags(lp)
    lp.set_defaults(func=_resolve_cmd("_cmd_loop"))

    mo = sub.add_parser(
        "moe",
        help="routed MoE diagnostics (entropy, load balance, router logit lens) and null-calibrated expert knockout",
    )
    mo.add_argument(
        "--mode",
        choices=["routing", "knockout"],
        default="routing",
        help="routing (default) or knockout",
    )
    mo.add_argument("--layer", type=_int_in(0, 100_000), action="append", help="target MoE layer index(es) (default: all MoE layers for routing, 0 for knockout)")
    mo.add_argument("--experts", default=None, help='comma-separated expert indices for --mode knockout (default "0")')
    mo.add_argument("--compile-check", action="store_true", help="verify hooked knockout against reversible compiled W_down zeroing with SHA-256 restore")
    mo.add_argument("--text", action="append", help="prompt passage (repeatable)")
    mo.add_argument("--n-controls", type=_int_in(1, 10_000), default=19, help="matched random & frequency-matched expert controls (default 19)")
    mo.add_argument("--seed", type=int, default=0)
    _add_model_flags(mo)
    mo.set_defaults(func=_resolve_cmd("_cmd_moe"))


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``assay`` CLI parser."""
    from assay import __version__

    p = argparse.ArgumentParser(
        prog="assay",
        description="Falsification-first mechanistic interpretability and neuron-level auditing for open-weight LLMs.",
    )
    p.add_argument("--version", action="version", version=f"assay {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")
    _register_core_parsers(sub)
    _register_ops_parsers(sub)
    _register_v05_parsers(sub)
    _register_v06_parsers(sub)
    _register_v07_parsers(sub)
    return p
