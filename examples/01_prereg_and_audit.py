"""Offline end-to-end workflow: pre-registration integrity digest, 4-axis recipe audit, and provenance receipt.

    python examples/01_prereg_and_audit.py
    python examples/01_prereg_and_audit.py --out-dir ./out_prereg

Uses ``assay.tiny_model`` so it runs completely offline in a few seconds with zero downloads. Replace
``tiny_model(...)`` with ``assay.load_model("Qwen/Qwen3-0.6B")`` for real checkpoints.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import assay


def run_workflow(out_dir: Path, *, n_controls: int = 5, seed: int = 0) -> dict[str, object]:
    """Freeze a PreregSpec, run audit_recipe, verify compliance, and emit a SHA-256 provenance receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h = assay.tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")
    recipe = "L1 N5 +1.0 L2 N9 -0.5"
    prompts = ("Who are you?", "Describe a quiet river at dawn.")

    # 1. Freeze experiment parameters BEFORE running the audit
    spec = assay.PreregSpec(
        verb="audit",
        model=h.name,
        recipe=recipe,
        prompts=prompts,
        thresholds={"ood_warn_ratio": 1.0, "ood_severe_ratio": 3.0},
        n_controls=n_controls,
        seed=seed,
        notes="Offline tiny-model demonstration of pre-registered 4-axis recipe auditing.",
    )
    prereg_path = out_dir / "prereg.json"
    spec.save(prereg_path)

    # 2. Execute the 4-axis audit under the exact frozen settings
    result = assay.audit_recipe(
        h,
        recipe,
        prompts=list(prompts),
        n_controls=n_controls,
        n_mixtures=n_controls,
        gen_tokens=6,
        seed=seed,
    )
    result_dict = result.to_dict()
    result_path = out_dir / "audit_result.json"
    result_path.write_text(json.dumps(result_dict, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # 3. Verify the result in-memory and generate a SHA-256 provenance receipt binding both files
    verification = assay.verify_result_against_prereg(result_dict, spec)
    receipt = assay.provenance_receipt(prereg_path, result_path)
    receipt_path = out_dir / "provenance_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return {
        "spec": spec.to_dict(),
        "result": result_dict,
        "verification": verification.to_dict(),
        "receipt": receipt,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registration + 4-axis recipe audit offline example.")
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory to save JSON artifacts")
    parser.add_argument("--n-controls", type=int, default=5, help="controls and mixtures per null (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    if args.out_dir is not None:
        summary = run_workflow(args.out_dir, n_controls=args.n_controls, seed=args.seed)
    else:
        with tempfile.TemporaryDirectory(prefix="assay_ex01_") as tmp:
            summary = run_workflow(Path(tmp), n_controls=args.n_controls, seed=args.seed)

    res = summary["result"]
    rec = summary["receipt"]
    assert isinstance(res, dict) and isinstance(rec, dict)
    rn = res["random_neuron_controls"]
    rm = res["rotated_mixture_controls"]
    ci = res["prompt_kl_ci_95"]
    print(f"Model:          {res['model']}")
    print(f"Recipe:         {res['recipe']['canonical']}")
    print(f"Natural range:  {res['dose_audit']['overall_ood_regime']}")
    print(f"Prompt KL:      {rn['prompt_kl_recipe']:.4g} (95% bootstrap CI [{ci[0]:.4g}, {ci[1]:.4g}])")
    print(f"Random neurons: p={rn['p_prompt_kl']:.3g} (Holm p={rn['p_prompt_kl_holm']:.3g})")
    print(f"Rotated null:   p={rm['p_prompt_kl']:.3g} (Holm p={rm['p_prompt_kl_holm']:.3g})")
    print(f"Compliance:     {'COMPLIANT' if rec['passed'] else 'DEVIATION'}")
    print(f"spec_sha256:    {rec['spec_sha256']}")
    print(f"receipt_sha256: {rec['receipt_sha256']}")
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
