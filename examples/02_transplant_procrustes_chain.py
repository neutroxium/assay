"""Offline workflow: 3-stage Base -> Stage 1 -> Stage 2 transplant chain, Procrustes geometry, and Markdown report.

    python examples/02_transplant_procrustes_chain.py
    python examples/02_transplant_procrustes_chain.py --out-dir ./out_transplant

Constructs a synthetic three-stage training chain on ``tiny-qwen3``, runs ``audit_transplant_chain`` with
per-layer transplant profiles, orthogonal Procrustes residual geometry, and joint ``attn_all + mlp_all`` synergy,
verifies bit-for-bit weight restoration, and renders a Markdown technical report.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

import assay


def _build_synthetic_chain(seed: int = 0):
    """Build (Base, Stage 1, Stage 2) synthetic checkpoints with distinct weight perturbations."""
    h_base, h_stage1 = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, seed=seed)

    # Stage 2: add a small deterministic perturbation to attention projections and norms on top of Stage 1
    model_s2 = copy.deepcopy(h_stage1.model)
    gen = torch.Generator().manual_seed(seed + 101)
    with torch.no_grad():
        for name, param in model_s2.named_parameters():
            if any(tag in name for tag in ("q_proj", "k_proj", "v_proj", "o_proj", "norm")):
                param.add_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.015)
    h_stage2 = assay.wrap_model(model_s2, h_stage1.tokenizer, name="tiny-qwen3-stage2")
    return h_base, h_stage1, h_stage2


def run_workflow(out_dir: Path | None = None, *, n_controls: int = 3, seed: int = 0) -> dict[str, object]:
    h_base, h_stage1, h_stage2 = _build_synthetic_chain(seed=seed)

    chain = assay.audit_transplant_chain(
        [("base", h_base), ("stage1_sft", h_stage1), ("stage2_rl", h_stage2)],
        n_controls=n_controls,
        procrustes_permutations=n_controls,
        k_fracs=(0.05, 0.25),
        run_layer_profile=True,
        run_component_synergy=True,
        run_procrustes=True,
        seed=seed,
    )
    report_md = assay.render_markdown_report(
        chain.cumulative,
        title="Base -> Stage 2 Cumulative Transplant Report",
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "transplant_chain.json").write_text(
            json.dumps(chain.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "cumulative_report.md").write_text(report_md, encoding="utf-8")

    return {"chain": chain.to_dict(), "report_md": report_md, "restored": chain.restored}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-stage transplant chain + Procrustes + report example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON and Markdown")
    parser.add_argument("--n-controls", type=int, default=3, help="controls/permutations per null (default 3)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    summary = run_workflow(args.out_dir, n_controls=args.n_controls, seed=args.seed)
    chain = summary["chain"]
    assert isinstance(chain, dict)
    cum_sum = chain["cumulative_summary"]
    cum = chain["cumulative"]
    syn = cum["component_synergy"]
    proc = cum["procrustes"]

    print(f"Stages:              {' -> '.join(chain['stages'])}")
    print(f"Cancellation ratio:  {cum_sum['cancellation_ratio']:.4f}")
    print(f"All stages restored: {'YES' if summary['restored'] else 'NO'}")
    for row in chain["stage_attribution"]:
        print(
            f"  {row['from_stage']} -> {row['to_stage']}: ||dW||_F={row['diff_frob']:.4g}, "
            f"top={row['top_component']}, KL(P_T||P_B)={row['kl_base_to_target']:.4g}"
        )
    print(
        f"Cumulative synergy:  joint={syn['joint_sufficiency']['kl_recovery']:+.4f}, "
        f"additive={syn['additive_sum_kl_recovery']:+.4f}, gap={syn['synergy_gap']:+.4f}"
    )
    print(f"Layer profile:       {len(cum['layer_profile'])} decoder layers scored")
    print(f"Procrustes layers:   {len(proc['layers'])} ({proc['n_train_tokens']} train / {proc['n_test_tokens']} test tokens)")
    print(f"Markdown report:     {len(str(summary['report_md']).splitlines())} lines rendered")
    return 0 if summary["restored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
