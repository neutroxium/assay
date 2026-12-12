"""Offline workflow: 4-Axis LRH decomposition, 5-axis SAE feature audit, and 4-way concept-basis showdown.

    python examples/06_lrh_and_sae_ica_showdown.py
    python examples/06_lrh_and_sae_ica_showdown.py --out-dir ./out_features

Runs completely offline on ``assay.tiny_model`` + ``assay.tiny_sae``:
1. 4-Axis LRH audit (arXiv:2612.06321): READ | ERASE | STEER | CROSS-TEMPLATE with Holm p-values & dissociation check.
2. 5-Axis SAE feature falsification audit: reconstruction, sibling absorption, error-term-preserving ablation,
   matched SAE & Haar steering nulls, and native MLP alignment.
3. 4-Way Concept-Basis Showdown comparing ``linear_probe``, ``native_mlp_neuron``, ``fastica``, and ``sae_feature``
   fit strictly on TRAIN and evaluated on the identical disjoint EVAL split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import assay


def run_workflow(
    out_dir: Path | None = None,
    *,
    n_controls: int = 5,
    n_perm: int = 9,
    seed: int = 0,
) -> dict[str, object]:
    h = assay.tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")
    layer = 1

    # 1. 4-Axis Linear Representation Hypothesis (LRH) decomposition audit
    lrh = assay.audit_linear_representation(
        h,
        layer=layer,
        preset="factual_vs_math",
        dose=1.0,
        n_controls=n_controls,
        n_perm=n_perm,
        seed=seed,
    )

    # 2. 5-Axis SAE feature falsification audit on synthetic tiny_sae
    sae = assay.tiny_sae(h, layer=layer, seed=seed)
    target_texts = [
        "The river rose over its banks and the old bridge held firm all night.",
        "A small creek feeds the lake below the hills, and the herons wait there.",
        "Three ships anchored outside the harbor before the morning fog lifted.",
    ]
    sae_audit = assay.audit_sae_feature(
        h,
        sae,
        feature_idx=0,
        target_texts=target_texts,
        dose=1.0,
        n_controls=n_controls,
        n_mixtures=n_controls,
        seed=seed,
    )

    # 3. 4-Way Concept-Basis Showdown on one shared zero-leakage TRAIN/EVAL split
    showdown = assay.compare_concept_bases(
        h,
        layer=layer,
        sae=sae,
        preset="factual_vs_math",
        n_ica_components=4,
        n_controls=n_controls,
        dose=1.0,
        seed=seed,
    )

    payload: dict[str, object] = {
        "lrh": lrh.to_dict(),
        "sae_audit": sae_audit.to_dict(),
        "showdown": showdown.to_dict(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "lrh_and_showdown.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md = assay.render_markdown_report(showdown, title="4-Way Concept-Basis Showdown Report")
        (out_dir / "showdown_report.md").write_text(md, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="4-Axis LRH, 5-axis SAE audit, and 4-way basis showdown example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON + Markdown report")
    parser.add_argument("--n-controls", type=int, default=5, help="matched random/Haar controls (default 5)")
    parser.add_argument("--n-perm", type=int, default=9, help="label permutations for LRH read/transfer (default 9)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir, n_controls=args.n_controls, n_perm=args.n_perm, seed=args.seed)
    lrh = data["lrh"]
    sae = data["sae_audit"]
    sh = data["showdown"]
    assert isinstance(lrh, dict) and isinstance(sae, dict) and isinstance(sh, dict)

    vm = lrh["verdict_matrix"]
    print(f"4-Axis LRH (L{lrh['layer']}): READ={vm['read_passes']} ERASE={vm['erase_passes']} "
          f"STEER={vm['steer_passes']} X-TPL={vm['cross_template_passes']} "
          f"(dissociation={lrh['lrh_dissociation']})")
    print(f"SAE audit (F{sae['feature_idx']}):  L0={sae['mean_l0']:.2f}  R^2={sae['explained_variance_r2']:+.3f}  "
          f"err_id={sae['error_term_identity_max_diff']:.2e}  max_sib={sae['max_sibling_cosine']:.3f}")
    print(f"4-Way Showdown:  best_auroc={sh['best_by_heldout_auroc']}  "
          f"best_erase={sh['best_by_erasure_selectivity']}  best_steer={sh['best_by_steering_kl']}")
    for b in sh["bases"]:
        print(f"  {b['basis']:<18} AUROC={b['heldout_auroc']:.3f}  "
              f"erase_sel={b['erasure_selectivity']:.3g} (p={b['p_erasure_selectivity_holm']:.3g})  "
              f"steer_KL={b['steering_kl']:.4g} (p={b['p_steering_kl_holm']:.3g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
