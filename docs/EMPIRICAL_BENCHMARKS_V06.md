# Assay v0.6.0 Empirical Validation (`Qwen3-0.6B` & `Qwen3-1.7B`)

This document records the completed pre-registered real-model GPU validation suite for **Assay `v0.6.0`**, executed on a single **NVIDIA L4 (22.03 GB VRAM)** in `bfloat16` (`seed = 0`, `CANARY = 0`) across all five studies and both `Base -> Target` checkpoint pairs (`10/10` runs completed, `0` failed, `0` skipped, all `10/10` provenance receipts passed, `42/42` artifact SHA-256 hashes verified).

> **Scope & framing:** This suite validates Assay's instruments, matched null calibrations, reversible weight compilation, and provenance guarantees on real open-weight checkpoints. It is a **library validation benchmark**, not a standalone claim of universal mechanistic laws — every study below reports both positive signals and negative/confounded outcomes explicitly, alongside sample-size and power limits.

---

## 1. Provenance & Environment

| Item | Verified Value |
|---|---|
| Protocol | [`docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`](PREREG_V06_EMPIRICAL_BENCHMARK.md) |
| Audited code commit | `284109cf4b331a7fb0047e26e3c71c5e5c478c66` (`assay==0.6.0`) |
| Notebook (`notebooks/assay_v06_real_models_colab.ipynb`) | SHA-256 `0d83eb7e3304fd4df8eff736abdc3800168568c58e54d665855e5f33dd5b2f77` |
| Study driver (`scripts/v06_colab_study.py`) | SHA-256 `d48bc6ad8b24197352efe8c64c7150af30a06918ae26a117d13787015bdbdc08` |
| Staged wheel (`assay-0.6.0-py3-none-any.whl`) | SHA-256 `1d58127537829c50f9266df65601964ea80672a718c984d30bb297f4abe120ea` |
| Committed manifest (`benchmarks/v06_l4_manifest.json`) | SHA-256 `4cba9a38f97bea30c2f7155543ed106351f95dfa06a2b17d9b9d4560b4933793` |
| Committed summary (`benchmarks/v06_l4_summary.json`) | SHA-256 `33e39a701527ac6e738dc375e85badcd7fa83cec40afbce5a4003423a36985cb` |
| Hardware & software | `NVIDIA L4` (`22.03 GB` VRAM), `torch 2.14.1+cu130`, `transformers 5.24.1`, `numpy 2.4.6`, `bfloat16` |
| Wall time | `2,242.44 s` script (`2,303.75 s` end-to-end session, `38.4 min`) |

**Pinned Hugging Face checkpoint revisions:**
- `Qwen/Qwen3-0.6B-Base`: `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`
- `Qwen/Qwen3-0.6B`: `c1899de289a04d12100db370d81485cdf75e47ca`
- `Qwen/Qwen3-1.7B-Base`: `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`
- `Qwen/Qwen3-1.7B`: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`

---

## 2. Executive Summary (`10/10` Studies)

| Run ID | Status | Receipt | Runtime | Primary Metrics (Raw JSON) |
|---|---|---|---:|---|
| `qwen3_0.6b__study1_patching_circuits` | `ok` | `True` | `136.15 s` | IOI 4-head suff `74.5%` / nec `69.4%` (`p=0.025` vs 39 circuits & 39 token nulls); AtP `rho=+0.827`; `o_proj` exact `0.0`; `down_proj` BF16 `KL=7.60e-4` |
| `qwen3_0.6b__study2_lrh_4axis` | `ok` | `True` | `166.37 s` | L14 `factual_vs_math` (`5+5` eval): `READ=1.000` (`p_Holm=0.04`), `X-TPL=1.000` (`p_Holm=0.04`), `ERASE p_Holm=0.675`, `STEER p_Holm=0.675` (`lrh_dissociation=True`) |
| `qwen3_0.6b__study3_basis_showdown` | `ok` | `True` | `190.86 s` | L14 `factual_vs_math` (59 controls): `linear_probe` erasure sel `3.405` (`p_Holm=0.05`) vs `fastica` `1.898` (`0.30`) vs `native_mlp_neuron` `1.425` (`0.383`); steering null on all |
| `qwen3_0.6b__study4_transplant_geometry` | `ok` | `True` | `459.78 s` | `KL(T\|\|B)=1.310`; `mlp_all` suff `0.156` / nec `0.976`; norm-matched `mlp_down` suff `-0.0002` / nec `0.378`; Q4 suff `-0.364`; `diag_CKA=0.978`; neuron `min_p_Holm=1.0` |
| `qwen3_0.6b__study5_tuned_lens` | `ok` | `True` | `29.07 s` | Mean KL reduction `+1.924` nats (`6/7` layers positive, L26 regressed `-0.617` nats); `passes=True` |
| `qwen3_1.7b__study1_patching_circuits` | `ok` | `True` | `184.15 s` | IOI 4-head suff `46.2%` / nec `45.2%` (`p=0.025` vs 39 circuits & 39 token nulls); AtP `rho=+0.916`; `o_proj` exact `0.0`; `down_proj` BF16 `KL=8.02e-4` |
| `qwen3_1.7b__study2_lrh_4axis` | `ok` | `True` | `176.90 s` | L14 `factual_vs_math` (`5+5` eval): `READ=1.000` (`p_Holm=0.04`), `X-TPL=1.000` (`p_Holm=0.04`), `ERASE p_Holm=0.475`, `STEER p_Holm=0.475` (`lrh_dissociation=True`) |
| `qwen3_1.7b__study3_basis_showdown` | `ok` | `True` | `154.18 s` | L14 `factual_vs_math` (59 controls): `linear_probe` erasure sel `5.529` (`p_Holm=0.05`) vs `fastica` `3.553` (`0.067`) vs `native_mlp_neuron` `0.727` (`0.717`); steering null on all |
| `qwen3_1.7b__study4_transplant_geometry` | `ok` | `True` | `656.96 s` | `KL(T\|\|B)=1.016`; `mlp_all` suff `0.363` / nec `0.910`; norm-matched `mlp_down` suff `-0.0084` / nec `0.405`; Q4 suff `-0.264`; `diag_CKA=0.984`; top-5% neuron `kl_rec=0.1074` (`p_Holm=0.05`) |
| `qwen3_1.7b__study5_tuned_lens` | `ok` | `True` | `38.74 s` | Mean KL reduction `+3.294` nats (`7/7` layers positive); `passes=True` |

---

## 3. Study-by-Study Results & Explicit Caveats

### Study 1 — Attention-Head Patching, Circuits, Mediators & Compiled Parity

- **Disjoint IOI circuit discovery (`n_train = 6`, `n_eval = 6`, `k_heads = 4`, `n_controls = 39`):**
  - `Qwen3-0.6B` (`L19 H2`, `L21 H0`, `L23 H6`, `L17 H0`): held-out sufficiency recovery **`0.7448` (`74.5%`)**, necessity drop **`0.6938` (`69.4%`)**, `p_sufficiency = 0.025`, `p_necessity = 0.025` (exceeded all `39/39` matched per-layer-cardinality random circuits and all `39/39` random-vocabulary token contrasts). AtP faithfulness Spearman `rho = +0.827`; mediator joint-vs-marginal interaction `p_interaction = 0.025` (`6` heuristic backup-pair flags).
  - `Qwen3-1.7B` (`L23 H6`, `L25 H13`, `L27 H15`, `L19 H2`): held-out sufficiency recovery **`0.4618` (`46.2%`)**, necessity drop **`0.4523` (`45.2%`)**, `p_sufficiency = 0.025`, `p_necessity = 0.025` (exceeded all `39/39` matched circuits and `39/39` random-token contrasts). AtP faithfulness Spearman `rho = +0.916`; mediator `p_interaction = 0.025` (`0` heuristic backup-pair flags).
- **Compiled weight parity & bit-for-bit restoration:**
  - Multi-layer `o_proj` circuit compilation (`head_equality_check`): **`equal = True`**, **`max_abs_diff = 0.0`** on both models (`edit_effect = 4.59375` on `0.6B`, `9.5` on `1.7B`), **`restored = True`** (identical full-model SHA-256 before and after).
  - Single-layer `down_proj` directional erasure (`erasure_equality_check`, L14, `bfloat16`): fails the strict raw-logit `0.05` tolerance (`mlp_hook_max_abs_diff = 0.2578` on `0.6B`, `0.3125` on `1.7B`, reflecting BF16 weight-rounding ulps), while passing distributional parity (`distribution_equal = True`): `mlp_hook_kl = 7.60e-4` (`0.6B`) / `8.02e-4` (`1.7B`), top-1 agreement `98.08%` on both, write leakage suppressed **`686x`** (`2.907 -> 0.00424`) on `0.6B` and **`595x`** (`9.404 -> 0.0158`) on `1.7B`, **`restored = True`**.
- **Caveats:** The built-in IOI contrast has only `6` held-out evaluation pairs per model (`p = 0.025` is the floor `1/40` for `39` controls), and the backup-pair count (`6` vs `0`) comes from a heuristic threshold across the `6` ordered pairs (3 unordered pairs) of the selected triplet — it is an exploratory diagnostic, not evidence of six independent backup-head mechanisms.

### Study 2 — 4-Axis Linear Representation Hypothesis (`LRH`) Audit

- **Primary cell (`L14`, `factual_vs_math`, `n_pos_train = n_neg_train = 5`, `n_pos_eval = n_neg_eval = 5`, `n_controls = 79`, `n_perm = 99`, `calibration_null = "exchangeable_label_permutation"`):**
  - `Qwen3-0.6B`: `read_auroc = 1.000` (`p_read_holm = 0.04`), bidirectional template transfer `1.000 / 1.000` (`p_cross_template_holm = 0.04`), yet causal erasure fails against exchangeable label-permutation controls (`p_erase_holm = 0.675`) and causal steering fails (`p_steer_holm = 0.675`) -> **`lrh_dissociation = True`**.
  - `Qwen3-1.7B`: `read_auroc = 1.000` (`p_read_holm = 0.04`), bidirectional template transfer `1.000 / 1.000` (`p_cross_template_holm = 0.04`), yet `p_erase_holm = 0.475` and `p_steer_holm = 0.475` -> **`lrh_dissociation = True`**.
  - Across the full 6-cell secondary grid (`{L14, L21} x {factual_vs_math, formal_vs_casual, sentiment}`), `10/12` cells achieve `read_auroc = 1.000` (`p_read_holm = 0.04`) and `12/12` pass cross-template transfer (`p_cross_template_holm = 0.04`), while `0/12` cells pass Holm-adjusted erasure (`0.125..1.0`) or steering (`0.125..1.0`) against exchangeable label-permutation controls (`orthogonal_diagnostic = null`).
- **Caveats:** Each preset holds out only `5 + 5 = 10` prompts on lexically distinct built-in templates, and the erasure/steering endpoints measure generic logit KL rather than downstream behavioral task flips across a dose-response curve. `lrh_dissociation = True` is an operational flag requiring `READ` to pass and at least one causal axis (`ERASE` or `STEER`) to fail subject to causal-axis power reachability (`causal_powered`; cross-template transfer is reported separately and is not required); it does **not** falsify the Linear Representation Hypothesis globally or prove absence of causal utility.

### Study 3 — 3-Way Concept-Basis Showdown (`linear_probe`, `native_mlp_neuron`, `fastica`)

- **Primary cell (`L14`, `factual_vs_math`, `n_controls = 59`):**
  - `Qwen3-0.6B`: all three reach `heldout_auroc = 1.000`; on erasure selectivity `linear_probe` scores `3.405` (`p_Holm = 0.05`) vs `fastica` `1.898` (`p_Holm = 0.30`) and `native_mlp_neuron` `1.425` (`p_Holm = 0.383`); on steering KL none passes (`native_mlp_neuron` `4.073`, `p_Holm = 0.50`; `fastica` `3.154`, `1.0`; `linear_probe` `2.911`, `1.0`).
  - `Qwen3-1.7B`: `linear_probe` (`auroc = 1.000`, erasure selectivity `5.529`, `p_Holm = 0.05`) vs `fastica` (`1.000`, `3.553`, `p_Holm = 0.067`) vs `native_mlp_neuron` (`0.880`, `0.727`, `p_Holm = 0.717`); on steering KL none passes (`p_Holm = 0.15` for all three).
- **Caveats:** No real pretrained SAE dictionary was loaded in this run (only native bases were compared), and rankings reflect observed scores under Haar-orthogonal erasure controls and shared Haar-random steering directions without a formal pairwise superiority test between bases.

### Study 4 — Base -> Target Weight Transplantation & Representation Geometry

Baseline distribution gap (`8` target prompts, `110` target positions): `KL(P_T || P_B) = 1.3096` (`0.6B`) and `1.0162` (`1.7B`); full-transplant sanity recovery `= 1.0000` and full-revert knockout `= 1.0000` on both pairs; all weights restored bit-for-bit.

1. **Asymmetric component necessity vs. isolated sufficiency (replicated across both models):**
   | Component | `0.6B` Sufficiency | `0.6B` Necessity | `1.7B` Sufficiency | `1.7B` Necessity |
   |---|---:|---:|---:|---:|
   | `mlp_all` | `0.1557` | **`0.9757`** | `0.3632` | **`0.9097`** |
   | `attn_all` | `0.2303` | `0.2371` | `0.1633` | `0.1832` |
   | `embed_head` | `-0.2827` | `0.4779` | `-0.0901` | `0.3828` |
   | `norms` | `0.0446` | `0.0025` | `0.0073` | `0.0033` |
   | `attn_all + mlp_all` joint | `0.5339` (`+0.1479` synergy gap) | — | `0.6160` (`+0.0894` synergy gap) | — |

2. **Norm-matched SwiGLU MLP channels (controlled Frobenius norm across `down`/`gate`/`up`):**
   | Channel | `0.6B` `\|\|dW\|\|_F` | `0.6B` Suff / Nec | `1.7B` `\|\|dW\|\|_F` | `1.7B` Suff / Nec |
   |---|---:|---|---:|---|
   | `mlp_down` | `32.37` | **`-0.0002` / `0.3780`** | `61.31` | **`-0.0084` / `0.4051`** |
   | `mlp_gate` | `32.39` | `+0.1584` / `0.1417` | `61.33` | `+0.2157` / `0.1605` |
   | `mlp_up` | `32.40` | `+0.2049` / `0.1978` | `61.61` | `+0.1540` / `0.2193` |

   Across both scales at matched Frobenius norm, `down_proj` updates show near-zero isolated sufficiency when transplanted into Base yet produce the largest knockout drop when reverted from Target, consistent with strong co-adaptation between MLP write projections and upstream/downstream weights.

3. **Depth-quartile incompatibility:** Transplanting `Q1` into Base recovers `+0.2399` (`0.6B`) / `+0.3687` (`1.7B`) of Target KL, whereas transplanting the final quartile `Q4` into Base is strictly negative (`-0.3639` on `0.6B`, `-0.2641` on `1.7B`, with `L27` worst in both per-layer profiles) while showing ~`0.50` knockout necessity in Target (`0.5157` / `0.4986`).

4. **Important confounds & negative/exploratory outcomes in Study 4 (explicitly disclosed):**
   - **Neuron-subset transplants (`n_controls = 79`):** All four fractions (`1%`, `5%`, `10%`, `25%`) fail nulls on `0.6B` (`p_random_subset_holm = 1.0`). On `1.7B`, the top-`5%` (`k = 8,602`) update-norm subset recovers `0.1074` (`10.74%`) and reaches the floor `p_Holm = 0.05` against both random-subset (`max null = 0.0982`) and permuted-index nulls (`10%` recovers `0.1300` at `p_Holm = 0.075`; `1%` is negative `-0.0177`). Treat this strictly as an **exploratory single-pair lead**, not an emergent scaling law.
   - **Recruitment (Simpson's paradox warning):** Pooled `spearman_rho` is positive (`+0.4809` on `0.6B`, `+0.5291` on `1.7B`), yet the largest-update neurons sit *below* the median Base activation percentile (`40.1%–45.3%`) and within-layer correlations are near zero/slightly negative in deeper quartiles (`Q3`/`Q4`). Do not interpret pooled `rho` as evidence that post-training selectively recruits already highly active neurons.
   - **Procrustes geometry (`6` train / `6` test passages, `216` / `212` tokens, `139` drift permutations):** Although all layers hit `p_heldout_r_rot_holm = 0.05` against drift-permuted nulls, **`8/14` held-out `R_rot` point estimates are negative** (worse than keeping the unrotated Base representation), and `1.7B L27` (`0.6993`) is dominated by a mean shift (`0.6674`, centered `0.2238`). The drift-permutation null tests whether the fitted rotation beats disrupted drift correspondence, **not** whether it improves upon identity.
   - **Debiased CKA (`8` passages, `224` tokens, `599` permutations):** Mean diagonal debiased CKA is `0.9778` (`0.6B`) / `0.9839` (`1.7B`), `p_diag_cka_holm = 0.0467`. However, Study 5's spectral profile shows extreme anisotropy in intermediate Qwen3 layers (minimum `effective_rank = 1.001` at `L2`, `99.99%` top-PC variance, `bos_tokens_skipped = 0`), which can dominate linear CKA; high CKA here does not establish low-level representational identity.

### Study 5 — Closed-Form Ridge Tuned Lens (`12` train / `8` eval passages, `n_perm = 139`)

- **Aggregate:** `mean_kl_reduction = +1.924` nats on `Qwen3-0.6B` (`passes = True`) and **`+3.294` nats** on `Qwen3-1.7B` (`passes = True`).
- **Layerwise KL reduction vs. Raw Logit Lens (`raw_kl - tuned_kl`, nats):**
  - `Qwen3-0.6B`: `L0 +6.582`, `L4 +3.724`, `L9 +2.301`, `L13 +0.887`, `L17 +0.582`, `L22 +0.011`, **`L26 -0.617`** (strictly negative regression on the penultimate layer; `95%` bootstrap CI `[-0.770, -0.486]`).
  - `Qwen3-1.7B`: `L0 +7.645`, `L4 +6.096`, `L9 +3.797`, `L13 +1.917`, `L17 +1.488`, `L22 +1.936`, `L26 +0.177` (`7/7` positive).
- **Caveats:** Every layer — including the regressed `0.6B L26` (`-0.617` nats) — receives `p_kl_reduction_holm = 0.05` because the row-permutation null compares the fitted translator against translators trained on shuffled final-layer targets (a translator can beat shuffled targets while still underperforming the unmodified raw logit lens). Always inspect both the signed KL reduction and its bootstrap CI alongside `p_kl_reduction_holm`.

---

## 4. Reproducing Locally or on Colab

```bash
# Offline zero-download rehearsal (CPU, ~1 min)
python scripts/v06_colab_study.py --tiny-rehearsal --out-dir /tmp/assay_v06_tiny

# Verify notebook & driver integrity before any GPU run
python scripts/build_v06_colab_notebook.py --check
```

See [`docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`](PREREG_V06_EMPIRICAL_BENCHMARK.md) and [`notebooks/assay_v06_real_models_colab.ipynb`](../notebooks/assay_v06_real_models_colab.ipynb) for the full pinned execution protocol.
