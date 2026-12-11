"""Offline workflow: steered logit-lens trajectory causality barrier + multi-layer compiled recipe verification.

    python examples/04_trajectory_and_multilayer_verify.py
    python examples/04_trajectory_and_multilayer_verify.py --out-dir ./out_traj

Demonstrates ``compare_steered_trajectory`` verifying zero pre-edit drift at all layers strictly below
``min(recipe.layers)``, ``token_logit_lens_grid`` for per-token inspection, and multi-layer
``recipe_equality_check`` proving hooked edits equal compiled ``down_proj`` weight edits with bit-for-bit
SHA-256 restoration.
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import json
from pathlib import Path

import assay


def run_workflow(out_dir: Path | None = None) -> dict[str, object]:
    h = assay.tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")
    recipe = "L1 N5 +1.0 L3 N9 -0.5"
    texts = [
        "The river rose over its banks and the old bridge held firm all night.",
        "A small creek feeds the lake below the hills, and the herons wait there.",
    ]

    # 1. Steered logit-lens trajectory with exact pre-edit causality barrier check
    traj = assay.compare_steered_trajectory(h, texts, recipe)

    # 2. Per-token logit-lens grid under the same steered recipe
    grid = assay.token_logit_lens_grid(h, texts[0], max_tokens=12, recipe=recipe)

    # 3. Multi-layer compiled weight parity check + bit-for-bit restoration
    eq = assay.recipe_equality_check(h, recipe, texts)

    payload = {
        "steered_trajectory": traj.to_dict(),
        "token_grid": grid.to_dict(),
        "multilayer_verify": assay.json_safe(dc.asdict(eq)),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "trajectory_and_verify.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Steered trajectory + multi-layer recipe verification example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON output")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir)
    traj = data["steered_trajectory"]
    grid = data["token_grid"]
    eq = data["multilayer_verify"]
    assert isinstance(traj, dict) and isinstance(grid, dict) and isinstance(eq, dict)

    print(f"Recipe:             {traj['recipe']['canonical']}")
    print(f"Causality barrier:  {'PASS' if traj['causality_barrier_ok'] else 'FAIL'} "
          f"(< L{traj['min_edited_layer']}; max pre-edit KL={traj['max_pre_edit_kl']:.3e})")
    for pt in traj["layer_stats"]:
        print(f"  L{pt['layer']}: KL={pt['kl_clean_to_steered']:.4g}  JS={pt['js_clean_to_steered']:.4g}  "
              f"flip={pt['top1_flip_rate']:.1%}  ||dr||={pt['resid_l2_diff']:.4g}")
    print(f"Token grid:         {grid['n_layers']} layers x {grid['n_tokens']} tokens")
    print(f"Multi-layer verify: equal={'YES' if eq['equal'] else 'NO'} "
          f"(max |diff| {eq['max_abs_diff']:.3e} <= tol {eq['tolerance']:g}), "
          f"restored={'YES' if eq['restored'] else 'NO'}")
    ok = bool(traj["causality_barrier_ok"] and eq["equal"] and eq["restored"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
