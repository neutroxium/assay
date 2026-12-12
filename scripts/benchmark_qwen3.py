"""Deterministic CPU validation of every assay instrument on real weights (Qwen/Qwen3-0.6B by default).

    python scripts/benchmark_qwen3.py                       # Qwen/Qwen3-0.6B, float32, CPU (downloads ~1.5 GB once)
    python scripts/benchmark_qwen3.py --dtype bfloat16 --out bench.json
    python scripts/benchmark_qwen3.py --tiny                # offline smoke test on a random-weight tiny model

The model is loaded once. Each instrument runs with small, fixed settings (19 controls / mixtures, so the smallest
attainable p is 0.05) and a fixed seed; the script records wall-clock seconds per instrument, the process's peak
resident memory, the hook-vs-compiled-weight parity of ``verify`` and the headline number of each instrument. With
``--out`` it writes strict JSON (``allow_nan=False``). Exit code 0 when every instrument ran and the weight edit was
verified, 1 otherwise. Numbers from this script are a smoke test of the code on real weights, not findings: nothing
here is pre-registered.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch


def peak_rss_bytes() -> int | None:
    """Peak resident set size of this process in bytes (Windows: peak working set), or None if unavailable."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        try:
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except (OSError, AttributeError):
            return None
        return None
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024  # macOS reports bytes, Linux kilobytes


def _mb(b: int | None) -> float | None:
    return None if b is None else round(b / 2 ** 20, 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run every assay instrument once on real weights and time it.")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Hugging Face id or local path")
    p.add_argument("--target", default=None, help="optional fine-tuned Target checkpoint for transplant benchmark")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16", "float64"])
    p.add_argument("--revision", default=None, help="model revision (branch, tag or commit)")
    p.add_argument("--layer", type=int, default=None, help="layer under test (default: 4/7 of the depth)")
    p.add_argument("--neuron", type=int, default=570, help="neuron under test (taken modulo d_mlp)")
    p.add_argument("--dose", type=float, default=1.3, help="recipe dose in residual-norm units")
    p.add_argument("--n-controls", type=int, default=19, help="controls / mixtures per null (19: smallest p 0.05)")
    p.add_argument("--chunk-rows", type=int, default=64, help="rows unembedded at a time")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", metavar="PATH", help="write strict JSON results to PATH")
    p.add_argument("--tiny", action="store_true", help="offline smoke test on a random-weight tiny model")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_controls < 1 or args.chunk_rows < 1:
        print("benchmark: --n-controls and --chunk-rows must be >= 1", file=sys.stderr)
        return 2
    if args.threads:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)

    from assay import __version__
    from assay.analysis.audit import audit_recipe, heldout_passages
    from assay.analysis.causal import ablation_test, steer
    from assay.analysis.erasure import causal_erasure_test, erasure_equality_check, extract_concept_direction
    from assay.analysis.features import (
        audit_linear_representation,
        audit_sae_feature,
        compare_concept_bases,
        tiny_sae,
    )
    from assay.analysis.geometry import (
        evaluate_tuned_lens,
        layer_spectral_profile,
        representation_alignment_matrix,
    )
    from assay.analysis.interactions import (
        INJECTION_A,
        INJECTION_B,
        decompose_persona_vector,
        find_coupled_pairs,
        measure_pair_synergy,
    )
    from assay.analysis.oscilloscope import DEFAULT_OSC_TEXT, inspect_neuron_oscilloscope
    from assay.analysis.patching import (
        attribution_patching,
        direct_logit_attribution,
        discover_and_verify_circuit,
        get_patching_preset,
        mediator_interaction_audit,
    )
    from assay.analysis.phase import sweep_dose_phase
    from assay.analysis.scan import scan_contrastive_neurons, scan_weight_neurons
    from assay.analysis.trajectory import compare_steered_trajectory, trace_logit_trajectory
    from assay.analysis.transplant import audit_transplant
    from assay.analysis.verify import Procedure, equality_check, run_procedure
    from assay.core.hooks import NeuronRef
    from assay.core.model import wrap_model
    from assay.core.stats import json_safe

    t0 = time.perf_counter()
    if args.tiny:
        from assay.core.testing import tiny_model

        h = tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32")
        model_label = "tiny-qwen3 (random weights)"
    else:
        from assay.core.model import load_model

        h = load_model(args.model, dtype=args.dtype, revision=args.revision, use_safetensors=True)
        model_label = h.name
    load_s = time.perf_counter() - t0

    L = args.layer if args.layer is not None else (h.n_layers * 4) // 7
    if not 0 <= L < h.n_layers - 1:
        print(f"benchmark: --layer must lie in [0, {h.n_layers - 1}) (one layer above it is used too)", file=sys.stderr)
        return 2
    N = args.neuron % h.d_mlp
    N2 = (N + 7) % h.d_mlp
    nc = args.n_controls
    recipe = f"L{L} N{N} {args.dose:+g}"
    texts = heldout_passages(0, max_chars=160)[:6]
    prompt = "Who are you?"
    small = args.tiny  # the tiny run keeps generation and decompositions short
    gen = 8 if small else 16

    instruments: list[dict[str, Any]] = []
    parity: dict[str, Any] = {}

    def run(name: str, fn):
        t = time.perf_counter()
        row: dict[str, Any] = {"name": name}
        try:
            row["result"] = fn()
            row["ok"] = True
        except Exception as e:  # noqa: BLE001 - one failed instrument must not hide the others
            row["ok"] = False
            row["error"] = f"{type(e).__name__}: {e}"
            row["traceback_tail"] = traceback.format_exc().strip().splitlines()[-3:]
        row["seconds"] = round(time.perf_counter() - t, 3)
        row["peak_rss_mb_after"] = _mb(peak_rss_bytes())
        instruments.append(row)
        status = "ok" if row["ok"] else f"FAILED ({row['error']})"
        print(f"  {name:<22} {row['seconds']:8.2f} s  {status}", file=sys.stderr)

    def do_audit():
        r = audit_recipe(h, recipe, prompts=[prompt], n_controls=nc, n_mixtures=nc, gen_tokens=gen, seed=args.seed,
                         chunk_rows=args.chunk_rows)
        rn, rm = r.random_neuron_controls, r.rotated_mixture_controls
        V, K = h.vocab_size, r.settings["condition_batch_size"]
        return {"recipe": r.recipe.canonical_str, "ood_regime": r.dose_audit.overall_ood_regime,
                "prompt_kl": rn.prompt_kl_recipe, "p_random_neurons_prompt": rn.p_prompt_kl,
                "p_rotated_mixtures_prompt": rm.p_prompt_kl, "eval_kl": rn.kl_recipe,
                "eval_pred_tokens": rn.eval_n_pred_tokens, "forward_passes": r.settings["forward_passes"],
                "logits_mb_whole_batch": round(K * rn.eval_n_pred_tokens * V * 4 / 2 ** 20, 1),
                "logits_mb_chunked": round(2 * min(args.chunk_rows, rn.eval_n_pred_tokens) * V * 4 / 2 ** 20, 1)}

    def do_ablate():
        r = ablation_test(h, texts, L, N, n_controls=nc, metric="kl", focus_mode="own_top_k", seed=args.seed)
        return {"delta": r.delta, "rank": r.rank, "p": r.p, "k_fire": r.k_fire}

    def do_steer():
        rows = steer(h, prompt, NeuronRef(None, L, N, "+"), doses=(-args.dose, 0.0, args.dose), max_new_tokens=gen,
                     k=5)
        return [{"dose": row["dose"], "top1": row["top"][0][0], "text": row["text"]} for row in rows]

    def do_phase():
        r = sweep_dose_phase(h, recipe, scales=(-1.0, -0.5, 0.5, 1.0, 2.0), n_mixtures=nc, seed=args.seed,
                             chunk_rows=args.chunk_rows)
        return {"phase_regime": r.phase_regime, "p_sweep": r.p_sweep, "best_scale": r.best_scale,
                "prompt_kl_by_scale": {f"{p.scale:+g}": p.prompt_kl for p in r.points}}

    def do_coupled():
        pairs = find_coupled_pairs(h, L, [L + 1], src_neurons=[N], k=5)
        return [{"source": p.source, "target": p.target, "cos": p.cos_score, "z": p.z_score} for p in pairs]

    def do_synergy():
        r = measure_pair_synergy(h, f"L{L} N{N} +1", f"L{L + 1} N{N2} +1", texts[:3], n_controls=nc, seed=args.seed)
        return {"classification": r.classification, "kl_interaction": r.kl_interaction, "p": r.p_interaction,
                "p_normalized": r.p_normalized_interaction}

    def do_decompose():
        r = decompose_persona_vector(h, list(INJECTION_A), list(INJECTION_B), L, k=min(50, h.d_mlp // 4),
                                     n_rotations=2 if small else 5, n_random=2 if small else 5,
                                     gen_tokens=4 if small else 20, seed=args.seed)
        return {"heldout_auroc": r.heldout_auroc, "mlp_proj_fraction": r.mlp_proj_fraction,
                "privileged_basis_gap": r.privileged_basis_gap, "passes_privilege_gate": r.passes_privilege_gate}

    def do_oscilloscope():
        r = inspect_neuron_oscilloscope(h, f"L{L} N{N} +", DEFAULT_OSC_TEXT)
        return {"channel_selectivity": r.channel_selectivity, "eta_u": r.unembed_meter.eta_u,
                "output_role": r.unembed_meter.output_role, "reconstruction_max_abs_err": r.reconstruction_max_abs_err}

    def do_verify():
        proc = Procedure(layer=L, neurons=(N, N2), mode="add", value=1.0)
        eq = equality_check(h, proc, texts)
        parity.update(equal=bool(eq.equal), restored=bool(eq.restored), max_abs_diff=eq.max_abs_diff,
                      tolerance=eq.tolerance, edit_effect=eq.edit_effect)
        pr = run_procedure(h, proc, texts, n_controls=nc, seed=args.seed)
        return {"equal": eq.equal, "restored": eq.restored, "kl": pr.kl, "rank": pr.rank, "p": pr.p}

    def do_scan():
        rw = scan_weight_neurons(h, layers=[L], k=10)
        rc = scan_contrastive_neurons(h, layers=[L], k=5, n_perm=nc, seed=args.seed, preset="factual_vs_math")
        return {"weight_lowest_eta_u": rw.entropy_null_candidates[0].eta_u if rw.entropy_null_candidates else None,
                "contrastive_top_auroc": rc.candidates[0].eval_auroc if rc.candidates else None,
                "n_significant_holm": rc.n_significant_holm}

    def do_erase():
        cd = extract_concept_direction(h, layer=L, seed=args.seed, preset="factual_vs_math")
        er = causal_erasure_test(h, cd, n_controls=nc, seed=args.seed, chunk_rows=args.chunk_rows)
        eq = erasure_equality_check(h, L, cd)
        return {"heldout_auroc": cd.heldout_auroc, "projection_drop_fraction": er.projection_drop_fraction,
                "target_kl": er.target_kl, "p_target_kl": er.p_target_kl, "p_selectivity": er.p_selectivity,
                "compile_equal": eq.equal, "compile_restored": eq.restored}

    def do_trajectory():
        tc = trace_logit_trajectory(h, texts[:3], chunk_rows=args.chunk_rows)
        ts = compare_steered_trajectory(h, texts[:3], recipe, chunk_rows=args.chunk_rows)
        return {"final_nll": tc.layer_stats[-1].nll, "causality_barrier_ok": ts.causality_barrier_ok,
                "max_pre_edit_kl": ts.max_pre_edit_kl,
                "final_steered_kl": ts.layer_stats[-1].kl_clean_to_steered}

    def do_transplant():
        synthetic = False
        if args.tiny:
            from assay.core.testing import tiny_transplant_pair

            hb, ht = tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32", seed=args.seed)
            synthetic = True
        elif args.target:
            from assay.core.model import load_model

            hb = h
            ht = load_model(args.target, dtype=str(h.dtype).replace("torch.", ""), use_safetensors=True)
        else:
            hb = h
            m_copy = copy.deepcopy(h.model)
            g = torch.Generator().manual_seed(args.seed + 77)
            with torch.no_grad():
                w = m_copy.get_parameter(next(n for n, _ in m_copy.named_parameters() if "down_proj" in n))
                w.add_(torch.randn(w.shape, generator=g, dtype=w.dtype) * 0.01)
            ht = wrap_model(m_copy, h.tokenizer, name=f"{h.name}-synthetic-target")
            synthetic = True
        try:
            n_c = min(nc, 5) if small else nc
            tr = audit_transplant(hb, ht, k_fracs=(0.05, 0.25), n_controls=n_c, run_layer_profile=small,
                                  run_component_synergy=True, run_procrustes=True, procrustes_permutations=n_c,
                                  chunk_rows=args.chunk_rows, seed=args.seed)
            return {"synthetic_target": synthetic, "restored": tr.restored,
                    "kl_base_to_target": tr.reference["kl_base_to_target"],
                    "mlp_all_kl_recovery": tr.components["mlp_all"].sufficiency.kl_recovery,
                    "synergy_gap": tr.component_synergy.synergy_gap if tr.component_synergy else None,
                    "procrustes_layers": len(tr.procrustes.layers) if tr.procrustes else 0}
        finally:
            if ht is not h:
                del ht
                gc.collect()

    def do_patch():
        suite = get_patching_preset("ioi")
        clean = suite["clean_prompts"]
        corrupt = suite["corrupt_prompts"]
        targets = suite["targets"]
        foils = suite["foils"]
        n_c = min(nc, 5) if small else nc
        dla = direct_logit_attribution(h, clean, targets, foils, top_k=4, preset="ioi")
        atp = attribution_patching(h, clean, corrupt, targets, foils, verify_top_k=4, n_controls=n_c,
                                   seed=args.seed, preset="ioi")
        cir = discover_and_verify_circuit(h, clean, corrupt, targets, foils, k_heads=2 if small else 4,
                                          n_controls=n_c, seed=args.seed, compile_check=True, preset="ioi")
        med = mediator_interaction_audit(h, clean, corrupt, targets, foils, k_heads=2 if small else 3,
                                         n_controls=n_c, seed=args.seed, preset="ioi")
        cc = cir.compile_check
        return {
            "dla_max_abs_err": dla.reconstruction_max_abs_err,
            "atp_faithfulness_rho": atp.faithfulness_spearman_rho,
            "circuit_sufficiency": cir.eval_sufficiency_recovery,
            "circuit_necessity": cir.eval_necessity_drop,
            "circuit_compile_equal": bool(cc.equal) if cc is not None else None,
            "circuit_compile_restored": bool(cc.restored) if cc is not None else None,
            "mediator_regime": med.interaction_regime,
            "mediator_backup_pairs": med.n_backup_pairs,
        }

    def do_features():
        n_c = min(nc, 5) if small else nc
        lrh = audit_linear_representation(h, L, preset="factual_vs_math", n_controls=n_c,
                                          n_perm=n_c, seed=args.seed)
        sae_w = tiny_sae(h, layer=L, seed=args.seed)
        sae_res = audit_sae_feature(h, sae_w, feature_idx=0, target_texts=texts[:3],
                                    n_controls=n_c, n_mixtures=n_c, seed=args.seed)
        showdown = compare_concept_bases(h, L, sae=sae_w, preset="factual_vs_math",
                                         n_ica_components=4 if small else 8, n_controls=n_c, seed=args.seed)
        return {
            "lrh_read_auroc": lrh.read_auroc,
            "lrh_verdict_matrix": lrh.verdict_matrix,
            "lrh_dissociation": lrh.lrh_dissociation,
            "sae_recon_r2": sae_res.explained_variance_r2,
            "sae_error_term_max_diff": sae_res.error_term_identity_max_diff,
            "showdown_best_auroc": showdown.best_by_heldout_auroc,
            "showdown_best_erasure": showdown.best_by_erasure_selectivity,
            "showdown_n_bases": len(showdown.bases),
        }

    def do_geometry():
        n_c = min(nc, 5) if small else nc
        spec = layer_spectral_profile(h, texts=texts[:4])
        tl = evaluate_tuned_lens(h, eval_texts=texts[:4], ridge_alpha=1.0, n_perm=n_c,
                                 seed=args.seed, chunk_rows=args.chunk_rows)
        if args.tiny:
            from assay.core.testing import tiny_transplant_pair

            hb, ht = tiny_transplant_pair("qwen3", n_layers=4, d_model=64, d_mlp=256, dtype="float32", seed=args.seed)
            aln = representation_alignment_matrix(hb, ht, texts=texts[:3], n_perm=n_c, seed=args.seed)
        else:
            aln = representation_alignment_matrix(h, h, texts=texts[:3], n_perm=n_c, seed=args.seed,
                                                  include_procrustes=False)
        return {
            "mean_effective_rank": sum(r.effective_rank for r in spec.layers) / max(1, len(spec.layers)),
            "mean_anisotropy": sum(r.mean_pairwise_cosine for r in spec.layers) / max(1, len(spec.layers)),
            "tuned_lens_mean_kl_reduction": tl.mean_kl_reduction,
            "align_diag_debiased_cka_mean": sum(
                v for v in aln.diag_debiased_cka if v is not None
            ) / max(1, sum(1 for v in aln.diag_debiased_cka if v is not None)),
            "align_depth_shifts": aln.depth_shifts,
        }

    print(f"assay {__version__} benchmark on {model_label} ({str(h.dtype).replace('torch.', '')}, "
          f"{torch.get_num_threads()} threads); model loaded in {load_s:.1f} s", file=sys.stderr)
    for name, fn in (("audit", do_audit), ("ablate", do_ablate), ("steer", do_steer), ("phase_curve", do_phase),
                     ("interactions_coupled", do_coupled), ("interactions_synergy", do_synergy),
                     ("decompose", do_decompose), ("oscilloscope", do_oscilloscope), ("verify", do_verify),
                     ("scan", do_scan), ("erase", do_erase), ("trajectory", do_trajectory),
                     ("transplant", do_transplant), ("patch", do_patch), ("features", do_features),
                     ("geometry", do_geometry)):
        run(name, fn)

    ok = all(r["ok"] for r in instruments) and bool(parity.get("equal")) and bool(parity.get("restored"))
    report = {
        "assay_version": __version__, "model": model_label, "dtype": str(h.dtype).replace("torch.", ""),
        "revision": args.revision, "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "threads": torch.get_num_threads(), "seed": args.seed,
        "n_controls": nc, "chunk_rows": args.chunk_rows, "layer": L, "neuron": N, "recipe": recipe,
        "load_seconds": round(load_s, 3), "total_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": _mb(peak_rss_bytes()), "hook_vs_weight_parity": parity, "instruments": instruments, "ok": ok,
        "note": ("Offline smoke test on random weights: timings and memory only, the numbers mean nothing."
                 if args.tiny else "Smoke test on real weights with fixed settings; not a pre-registered result."),
    }
    blob = json.dumps(json_safe(report), indent=2, allow_nan=False)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(blob + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {out}", file=sys.stderr)
    print(f"peak RSS {report['peak_rss_mb']} MB; total {report['total_seconds']:.1f} s; "
          f"{'all instruments ok' if ok else 'FAILURES'}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    raise SystemExit(main())
