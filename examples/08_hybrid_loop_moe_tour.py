"""Offline workflow: hybrid recurrent-state transfer, looped persistence/geometry, and routed MoE auditing.

    python examples/08_hybrid_loop_moe_tour.py
    python examples/08_hybrid_loop_moe_tour.py --out-dir ./out_v07_tour --json

Runs completely offline on deterministic tiny random-weight models (zero downloads):
1. Audits hybrid recurrent-state transfer vs. norm-matched scaled placebos and Haar state nulls.
2. Audits single-visit persistence (including pass-by-layer L2 shift matrix) and Euclidean vs. Lorentz-boost
   steering geometry on a 3-pass looped transformer.
3. Audits routed MoE layer entropy, router top-1/top-2 confidence margins, router logit lens, and causal expert
   knockout with compiled ``W_down`` zeroing parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import assay


def run_workflow(out_dir: Path | None = None, *, n_controls: int = 3, seed: int = 0) -> dict[str, object]:
    # 1. Hybrid recurrent-state transfer audit
    h_hyb = assay.tiny_hybrid_model(seed=seed, n_layers=4, d_model=32, d_mlp=64, hc_count=4)
    state_transfer = assay.audit_state_transfer(
        h_hyb,
        donor_prefixes=["Note: vault code is amber-four. ", "Ledger: parcel went to ridge. "],
        clean_prefixes=["Note: vault code is cedar-nine. ", "Ledger: parcel went to river. "],
        suffixes=["Code:", "Depot:"],
        placebo_scales=(1.0, 1.5),
        n_controls=n_controls,
        seed=seed,
    )

    # 2. Looped / recurrent-depth persistence + Euclidean vs. Lorentz-boost geometry
    h_loop = assay.tiny_looped_model(seed=seed, total_ut_steps=3, n_layers=2, d_model=32, d_mlp=64)
    loop_prompts = ["The river rose over its banks.", "Two plus two equals four."]
    direction = h_loop.adapter.w_down(0)[:, 0].detach().float().cpu()
    iv = assay.LoopVisitIntervention(pass_idx=1, layer_idx=0, direction=direction, dose=1.0)
    persistence = assay.audit_loop_persistence(
        h_loop,
        iv,
        prompts=loop_prompts,
        n_controls=n_controls,
        seed=seed,
    )
    geometry = assay.compare_loop_steering_geometries(
        h_loop,
        direction,
        prompts=loop_prompts,
        visit=(0, 0),
        doses=(0.5, 1.0),
        n_controls=n_controls,
        seed=seed,
    )

    # 3. Routed MoE diagnostics + null-calibrated causal expert knockout with compiled W_down parity
    h_moe = assay.tiny_moe_model(seed=seed, n_layers=2, d_model=32, d_expert=64, num_experts=8, top_k=2)
    moe_prompts = ["The quick brown fox jumps over the lazy dog.", "Alpha beta gamma delta."]
    moe_routing = assay.audit_moe_routing(h_moe, texts=moe_prompts)
    moe_knockout = assay.audit_moe_experts(
        h_moe,
        layer=0,
        experts=[0, 1],
        prompts=moe_prompts,
        n_controls=n_controls,
        seed=seed,
        compile_check=True,
    )

    payload: dict[str, object] = {
        "state_transfer": state_transfer.to_dict(),
        "loop_persistence": persistence.to_dict(),
        "loop_geometry": geometry.to_dict(),
        "moe_routing": moe_routing.to_dict(),
        "moe_knockout": moe_knockout.to_dict(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hybrid_loop_moe_tour.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md = assay.render_markdown_report(moe_routing, title="Routed MoE Diagnostics Report")
        (out_dir / "moe_routing_report.md").write_text(md, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline walkthrough of Assay hybrid, looped, and routed-MoE instruments."
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON + Markdown report")
    parser.add_argument("--n-controls", type=int, default=3, help="matched null controls per instrument (default 3)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--json", action="store_true", help="print strict RFC 8259 JSON summary to stdout")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir, n_controls=args.n_controls, seed=args.seed)
    st = data["state_transfer"]
    lp = data["loop_persistence"]
    lg = data["loop_geometry"]
    mr = data["moe_routing"]
    mk = data["moe_knockout"]
    assert (
        isinstance(st, dict)
        and isinstance(lp, dict)
        and isinstance(lg, dict)
        and isinstance(mr, dict)
        and isinstance(mk, dict)
    )

    if args.json:
        summary = {
            "hybrid_state_transfer": {
                "layers": st["layers"],
                "donor_kl_from_clean": st["donor_kl_from_clean"],
                "restored": st["restored"],
            },
            "loop_persistence": {
                "causality_barrier_ok": lp["causality_barrier_ok"],
                "matrix_shape": [len(lp["pass_layer_l2_matrix"]), len(lp["pass_layer_l2_matrix"][0])],
                "final_kl": lp["final_kl"],
                "restored": lp["restored"],
            },
            "loop_geometry": {
                "doses": lg["doses"],
                "lorentz_dominates_count": lg["lorentz_dominates_count"],
                "restored": lg["restored"],
            },
            "moe_routing": {
                "moe_layers": mr["moe_layers"],
                "mean_normalized_entropy": mr["mean_normalized_entropy"],
                "layer0_margin_mean": mr["layer_entries"][0]["router_margin_mean"],
                "hooks_clean": mr["hooks_clean"],
            },
            "moe_knockout": {
                "target_experts": mk["target_experts"],
                "target_kl": mk["target_kl"],
                "compile_equal": mk["compile_check"]["equal"],
                "restored": mk["restored"],
            },
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    print(
        f"Hybrid transfer (layers={st['layers']}): donor_kl={st['donor_kl_from_clean']:.4g} "
        f"restored={st['restored']}"
    )
    print(
        f"Loop persistence (3x2): barrier_ok={lp['causality_barrier_ok']} final_kl={lp['final_kl']:.4g} "
        f"restored={lp['restored']}"
    )
    print(
        f"Loop geometry (doses={lg['doses']}): lorentz_wins={lg['lorentz_dominates_count']}/{len(lg['doses'])} "
        f"restored={lg['restored']}"
    )
    print(
        f"MoE routing (layers={mr['moe_layers']}): norm_H={mr['mean_normalized_entropy']:.3f} "
        f"L0_margin={mr['layer_entries'][0]['router_margin_mean']:.3f}"
    )
    print(
        f"MoE knockout (L0 experts={mk['target_experts']}): KL={mk['target_kl']:.4g} "
        f"compile_equal={mk['compile_check']['equal']} restored={mk['restored']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
