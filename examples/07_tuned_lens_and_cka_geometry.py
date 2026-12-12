"""Offline workflow: debiased vs. biased CKA (N < d), Base x Target alignment, spectrum, and Tuned Lens.

    python examples/07_tuned_lens_and_cka_geometry.py
    python examples/07_tuned_lens_and_cka_geometry.py --out-dir ./out_geometry

Runs completely offline on synthetic arrays + ``assay.tiny_transplant_pair``:
1. Demonstrates finite-sample upward bias of biased linear CKA vs. exact Song et al. (2012) debiased linear CKA
   on independent Gaussian representations when ``N < d``.
2. Computes the full ``L x L`` Base x Target debiased CKA alignment matrix with depth-shift detection, diagonal
   row-permutation nulls (Holm-Bonferroni), and diagonal orthogonal Procrustes ``R_rot``.
3. Computes the layerwise spectral rank, participation ratio, and exact O(Nd) residual anisotropy profile.
4. Fits a closed-form ridge Tuned Lens strictly on TRAIN and evaluates KL reduction vs. Raw Logit Lens on EVAL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import assay


def run_workflow(out_dir: Path | None = None, *, n_perm: int = 5, seed: int = 0) -> dict[str, object]:
    # 1. Debiased vs. biased CKA demonstration on independent N < d Gaussians
    rng = np.random.default_rng(seed)
    x_rand = rng.standard_normal((24, 192))
    y_rand = rng.standard_normal((24, 192))
    cka_null = assay.debiased_linear_cka(x_rand, y_rand)

    # 2. Base x Target layerwise alignment matrix on tiny_transplant_pair
    hb, ht = assay.tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32", seed=seed)
    texts = [
        "The river rose over its banks and the old bridge held firm all night.",
        "A small creek feeds the lake below the hills, and the herons wait there.",
        "Three ships anchored outside the harbor before the morning fog lifted.",
        "Engineers inspected the steel cables before reopening the mountain pass.",
    ]
    alignment = assay.representation_alignment_matrix(
        hb,
        ht,
        texts=texts,
        n_perm=n_perm,
        seed=seed,
        include_procrustes=True,
    )

    # 3. Layerwise spectral effective rank & anisotropy profile
    spectrum = assay.layer_spectral_profile(hb, texts=texts)

    # 4. Closed-form train/eval Tuned Lens vs. Raw Logit Lens
    tuned_lens = assay.evaluate_tuned_lens(
        hb,
        eval_texts=texts,
        ridge_alpha=1.0,
        n_perm=n_perm,
        seed=seed,
    )

    payload: dict[str, object] = {
        "cka_independent_n_lt_d": cka_null.to_dict(),
        "alignment": alignment.to_dict(),
        "spectrum": spectrum.to_dict(),
        "tuned_lens": tuned_lens.to_dict(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tuned_lens_and_geometry.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md = assay.render_markdown_report(tuned_lens, title="Closed-Form Tuned Lens Evaluation Report")
        (out_dir / "tuned_lens_report.md").write_text(md, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Debiased CKA, spectral anisotropy, and Tuned Lens offline example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON + Markdown report")
    parser.add_argument("--n-perm", type=int, default=5, help="row permutations for align / tuned-lens nulls (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    data = run_workflow(args.out_dir, n_perm=args.n_perm, seed=args.seed)
    cka = data["cka_independent_n_lt_d"]
    aln = data["alignment"]
    spec = data["spectrum"]
    tl = data["tuned_lens"]
    assert isinstance(cka, dict) and isinstance(aln, dict) and isinstance(spec, dict) and isinstance(tl, dict)

    print(f"Independent N<d CKA ({cka['n_samples']}x{cka['d_x']}): "
          f"biased={cka['biased_cka']:+.4f} vs debiased={cka['debiased_cka']:+.4f}")
    print(f"Alignment ({aln['n_layers_base']}x{aln['n_layers_target']}): "
          f"diag debiased CKA={[round(v, 3) for v in aln['diag_debiased_cka']]}, shifts={aln['depth_shifts']}")
    print(f"Spectrum ({spec['n_tokens']} tok): "
          f"eff_rank={[round(r['effective_rank'], 2) for r in spec['layers']]}, "
          f"anisotropy={[round(r['mean_pairwise_cosine'], 3) for r in spec['layers']]}")
    print(f"Tuned Lens (alpha={tl['ridge_alpha']:g}): mean KL reduction={tl['mean_kl_reduction']:+.4g} "
          f"(train {tl['n_train_tokens']} / eval {tl['n_eval_tokens']} tok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
