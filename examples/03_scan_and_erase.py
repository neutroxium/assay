"""Offline workflow: contrastive neuron discovery -> RecipeSpec emission -> directional concept erasure & weight check.

    python examples/03_scan_and_erase.py
    python examples/03_scan_and_erase.py --out-dir ./out_scan_erase

Runs ``scan_contrastive_neurons`` with a strict train/eval split and Holm-Bonferroni eval permutation tests,
emits a canonical ``RecipeSpec`` from the top candidates, extracts a residual concept direction on the same
preset, evaluates causal erasure against Haar-random orthogonal nulls, and verifies compiled ``down_proj``
weight parity with bit-for-bit SHA-256 restoration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import assay


def run_workflow(out_dir: Path | None = None, *, n_controls: int = 5, seed: int = 0) -> dict[str, object]:
    h = assay.tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")

    # 1. Discover contrastive neurons strictly on TRAIN and evaluate on disjoint EVAL
    scan_res = assay.scan_contrastive_neurons(
        h,
        layers=[1, 2],
        k=6,
        n_perm=n_controls,
        seed=seed,
        preset="factual_vs_math",
    )
    recipe = scan_res.to_recipe(k=3, dose=1.0)

    # 2. Extract residual concept direction (strict train/eval split) and run orthogonal-null erasure test
    direction = assay.extract_concept_direction(
        h,
        layer=1,
        position="last",
        seed=seed,
        preset="factual_vs_math",
    )
    erasure_res = assay.causal_erasure_test(
        h,
        direction,
        n_controls=n_controls,
        strength=1.0,
        seed=seed,
    )

    # 3. Verify compiled down_proj orthogonalization matches hook projection and restores bit-for-bit
    eq_res = assay.erasure_equality_check(h, layer=1, direction=direction, strength=1.0)

    payload = {
        "scan": scan_res.to_dict(),
        "emitted_recipe": recipe.to_dict(),
        "direction": direction.to_dict(),
        "erasure": erasure_res.to_dict(),
        "compile_check": eq_res.to_dict(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scan_and_erase.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Contrastive neuron scan + directional erasure offline example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON output")
    parser.add_argument("--n-controls", type=int, default=5, help="permutations & orthogonal controls (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir, n_controls=args.n_controls, seed=args.seed)
    scan = data["scan"]
    rec = data["emitted_recipe"]
    er = data["erasure"]
    cc = data["compile_check"]
    assert isinstance(scan, dict) and isinstance(rec, dict) and isinstance(er, dict) and isinstance(cc, dict)

    top = scan["candidates"][0]
    print(f"Contrastive scan:   top L{top['layer']} N{top['neuron']} {top['pole']} "
          f"(eval AUROC={top['eval_auroc']:.3f}, p_holm={top['p_perm_holm']:.3g})")
    print(f"Emitted recipe:     {rec['canonical']} (sha256 {rec['sha256'][:16]})")
    print(f"Projection drop:    {er['projection_drop_fraction']:.1%}")
    print(f"Target KL / Sel.:   {er['target_kl']:.4g} (p={er['p_target_kl']:.3g}) / "
          f"selectivity {er['selectivity_ratio']:.3g} (p={er['p_selectivity']:.3g})")
    print(f"Compile parity:     equal={'YES' if cc['equal'] else 'NO'} "
          f"(max |diff| {cc['mlp_hook_max_abs_diff']:.3e}), "
          f"restored={'YES' if cc['restored'] else 'NO'}")
    return 0 if (cc["equal"] and cc["restored"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
