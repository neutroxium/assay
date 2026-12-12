"""Offline workflow: DLA, AtP faithfulness, split circuit discovery with o_proj parity, and mediator audit.

    python examples/05_head_patching_and_circuit.py
    python examples/05_head_patching_and_circuit.py --out-dir ./out_patch

Runs four falsification-first head-level analyses on ``assay.tiny_model`` completely offline:
1. Exact Direct Logit Attribution (DLA) decomposing ``logit[target] - logit[foil]`` across heads, MLPs, and embed.
2. Linearized Attribution Patching (AtP) with mandatory empirical faithfulness verification against exact patching.
3. Disjoint TRAIN/EVAL circuit discovery ranked against matched per-layer-cardinality random circuits, plus
   compiled ``o_proj`` weight parity and bit-for-bit SHA-256 weight restoration.
4. Multiple-mediator interaction & conditional backup-head amplification audit (joint vs. sum of marginals).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import assay


def run_workflow(out_dir: Path | None = None, *, n_controls: int = 5, seed: int = 0) -> dict[str, object]:
    h = assay.tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")
    suite = assay.get_patching_preset("ioi")
    clean = suite["clean_prompts"]
    corrupt = suite["corrupt_prompts"]
    targets = suite["targets"]
    foils = suite["foils"]

    # 1. Direct Logit Attribution (exact additive decomposition)
    dla = assay.direct_logit_attribution(h, clean, targets, foils, top_k=4, preset="ioi")

    # 2. Attribution Patching (AtP) with empirical faithfulness check
    atp = assay.attribution_patching(
        h,
        clean,
        corrupt,
        targets,
        foils,
        verify_top_k=4,
        n_controls=n_controls,
        seed=seed,
        preset="ioi",
    )

    # 3. Disjoint TRAIN/EVAL circuit discovery + compiled o_proj weight parity check
    circuit = assay.discover_and_verify_circuit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        k_heads=3,
        train_frac=0.5,
        n_controls=n_controls,
        seed=seed,
        compile_check=True,
        preset="ioi",
    )

    # 4. Multiple-mediator interaction & backup-head audit
    mediators = assay.mediator_interaction_audit(
        h,
        clean,
        corrupt,
        targets,
        foils,
        k_heads=3,
        train_frac=0.5,
        n_controls=n_controls,
        seed=seed,
        preset="ioi",
    )

    payload: dict[str, object] = {
        "dla": dla.to_dict(),
        "atp": atp.to_dict(),
        "circuit": circuit.to_dict(),
        "mediators": mediators.to_dict(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "head_patching_and_circuit.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md = assay.render_markdown_report(circuit, title="Disjoint Train/Eval Circuit Verification Report")
        (out_dir / "circuit_report.md").write_text(md, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DLA, AtP faithfulness, circuit discovery, and mediator audit example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON + Markdown report")
    parser.add_argument("--n-controls", type=int, default=5, help="matched random controls / circuits (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir, n_controls=args.n_controls, seed=args.seed)
    dla = data["dla"]
    atp = data["atp"]
    cir = data["circuit"]
    med = data["mediators"]
    assert isinstance(dla, dict) and isinstance(atp, dict) and isinstance(cir, dict) and isinstance(med, dict)

    cc = cir["compile_check"]
    assert isinstance(cc, dict)
    heads_s = ", ".join(e["ref"] for e in cir["circuit_heads"])
    print(f"DLA reconstruction: max |logit err|={dla['reconstruction_max_abs_err']:.3e} "
          f"(exact={dla['exact_logit_diff']:+.4g})")
    print(f"AtP faithfulness:   Spearman rho={atp['faithfulness_spearman_rho']:+.3f} "
          f"(Pearson r={atp['faithfulness_pearson_r']:+.3f}, max |err|={atp['faithfulness_max_abs_err']:.3e})")
    print(f"Circuit ({cir['n_train']}/{cir['n_eval']} split): {heads_s}")
    print(f"  EVAL sufficiency: {cir['eval_sufficiency_recovery']:+.3f} (p={cir['p_sufficiency']:.3g})  "
          f"EVAL necessity: {cir['eval_necessity_drop']:+.3f} (p={cir['p_necessity']:.3g})")
    print(f"  o_proj compile:   equal={'YES' if cc['equal'] else 'NO'} (max |diff| {cc['max_abs_diff']:.3e}), "
          f"restored={'YES' if cc['restored'] else 'NO'}")
    print(f"Mediator audit:     joint={med['joint_effect']:+.4g} vs sum={med['sum_of_marginals']:+.4g} "
          f"(surplus={med['interaction_surplus']:+.4g}, regime={med['interaction_regime']}, "
          f"backup_pairs={med['n_backup_pairs']}/{len(med['pair_matrix'])})")
    return 0 if (cc["equal"] and cc["restored"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
