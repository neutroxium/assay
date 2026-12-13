# Assay v0.6.0 Empirical Validation (`Qwen3-0.6B` & `Qwen3-1.7B`)

This report records the pre-registered `v0.6.0` GPU validation run on `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`.
It validates Assay's instruments, nulls, weight compilation, and receipts rather than claiming universal mechanistic laws.
Every study below reports passing results, null results, regressions, and sample-size limits.

## 1. Provenance and environment

| Item | Verified value |
|---|---|
| Protocol | [`docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`](PREREG_V06_EMPIRICAL_BENCHMARK.md) |
| Audited code commit | `284109cf4b331a7fb0047e26e3c71c5e5c478c66` (`assay==0.6.0`) |
| Notebook at L4 run (`notebooks/assay_v06_real_models_colab.ipynb`) | SHA-256 `0d83eb7e3304fd4df8eff736abdc3800168568c58e54d665855e5f33dd5b2f77` |
| Study driver (`scripts/v06_colab_study.py`) | SHA-256 `d48bc6ad8b24197352efe8c64c7150af30a06918ae26a117d13787015bdbdc08` |
| Staged wheel at L4 run (`assay-0.6.0-py3-none-any.whl`) | SHA-256 `1d58127537829c50f9266df65601964ea80672a718c984d30bb297f4abe120ea` |
| Committed full artifact bundle (`benchmarks/v06_l4/`) | `43` files (`manifest.json` + `42/42` SHA-256 verified artifacts, `10/10` receipts) |
| Committed manifest (`benchmarks/v06_l4_manifest.json`) | SHA-256 `4cba9a38f97bea30c2f7155543ed106351f95dfa06a2b17d9b9d4560b4933793` |
| Committed summary (`benchmarks/v06_l4_summary.json`) | SHA-256 `33e39a701527ac6e738dc375e85badcd7fa83cec40afbce5a4003423a36985cb` |
| Hardware and stack | `NVIDIA L4` (`22.03 GB` VRAM), `torch 2.14.1+cu130`, `transformers 5.24.1`, `numpy 2.4.6` |
| Run settings | `CANARY = 0`, `bfloat16`, `seed = 0`, `2,242.44 s` script (`2,303.75 s` session, `38.4 min`) |

> **Commit vs. notebook pin provenance:** The L4 validation run recorded here executed on audited commit `284109cf4b331a7fb0047e26e3c71c5e5c478c66` (using the staged wheel and notebook hashes listed in the table above). Subsequent maintenance commits refresh the deterministic pins inside `notebooks/assay_v06_real_models_colab.ipynb` to track current `HEAD` (verified via `python scripts/build_v06_colab_notebook.py --check`), while the committed 43-file L4 artifact bundle in [`benchmarks/v06_l4/`](../benchmarks/v06_l4/) remains verbatim and cryptographically verifiable offline.

Pinned Hugging Face checkpoint revisions:

- `Qwen/Qwen3-0.6B-Base`: `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`
- `Qwen/Qwen3-0.6B`: `c1899de289a04d12100db370d81485cdf75e47ca`
- `Qwen/Qwen3-1.7B-Base`: `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`
- `Qwen/Qwen3-1.7B`: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`

## 2. Executive summary

Pipeline health: all `10/10` jobs finished with `status = ok`, `10/10` provenance receipts passed, and `42/42` artifact SHA-256 digests matched.
The `Verdict` column separates pipeline completion from scientific and numerical test outcomes.

| Run ID | Verdict | Runtime | Primary metrics (raw JSON) |
|---|---|---:|---|
| `qwen3_0.6b__study1_patching_circuits` | `PASS` (`ioi`, `o_proj`) / `FAIL raw, PASS KL` (`down_proj`) | `136.15 s` | IOI suff `74.5%` / nec `69.4%` (`p=0.025`), AtP `rho=+0.827`, `o_proj` `0.0`, `down_proj` `KL=7.60e-4` |
| `qwen3_0.6b__study2_lrh_4axis` | `DISSOCIATED` (`READ/X-TPL PASS`, `ERASE/STEER NULL`) | `166.37 s` | L14 `factual_vs_math`: `READ=1.000`, `X-TPL=1.000` (`p_Holm=0.04`), `ERASE/STEER p_Holm=0.675` |
| `qwen3_0.6b__study3_basis_showdown` | `MIXED` (rank flip & steering hit on `formal_vs_casual`) | `190.86 s` | L14 `factual_vs_math`: probe erase `3.405` (`p_Holm=0.05`), steer null; `formal_vs_casual`: probe steer `3.154` (`p_Holm=0.05`) |
| `qwen3_0.6b__study4_transplant_geometry` | `PASS` (co-adaptation) / `NULL` (neurons) / `CAVEAT` (geom) | `459.78 s` | `KL=1.310`; `mlp_all` `0.156/0.976`; norm `down` `-0.0002/0.378`; Q4 `-0.364`; neuron `min_p_Holm=1.0` |
| `qwen3_0.6b__study5_tuned_lens` | `CAVEAT` (`6/7` improved, `L26` regressed) | `29.07 s` | Mean KL reduction `+1.924` nats (`L26 -0.617` nats); `passes=True` (`>=1` layer improved) |
| `qwen3_1.7b__study1_patching_circuits` | `PASS` (`ioi`, `o_proj`) / `FAIL raw, PASS KL` (`down_proj`) | `184.15 s` | IOI suff `46.2%` / nec `45.2%` (`p=0.025`), AtP `rho=+0.916`, `o_proj` `0.0`, `down_proj` `KL=8.02e-4` |
| `qwen3_1.7b__study2_lrh_4axis` | `DISSOCIATED` (`READ/X-TPL PASS`, `ERASE/STEER NULL`) | `176.90 s` | L14 `factual_vs_math`: `READ=1.000`, `X-TPL=1.000` (`p_Holm=0.04`), `ERASE/STEER p_Holm=0.475` |
| `qwen3_1.7b__study3_basis_showdown` | `MIXED` (steering hits on `formal_vs_casual`) | `154.18 s` | L14 `factual_vs_math`: probe erase `5.529` (`p_Holm=0.05`), steer null; `formal_vs_casual`: probe/ICA steer `p_Holm=0.05` |
| `qwen3_1.7b__study4_transplant_geometry` | `PASS` (co-adaptation) / `EXPLORATORY` (5% neuron) / `CAVEAT` | `656.96 s` | `KL=1.016`; `mlp_all` `0.363/0.910`; norm `down` `-0.0084/0.405`; Q4 `-0.264`; top-5% neuron `0.1074` (`p_Holm=0.05`) |
| `qwen3_1.7b__study5_tuned_lens` | `PASS` (`7/7` layers positive) | `38.74 s` | Mean KL reduction `+3.294` nats (`L13` 95% CI crosses zero); `passes=True` |

## 3. Study-by-study results and caveats

### Study 1: Attention-head patching, circuits, mediators, and compiled parity

Primary confirmatory preset (`ioi`) and descriptive secondary replications (`factual`, `syntax`) ran with `k_heads = 4` and `n_controls = 39`.
Every circuit below beat all `39/39` matched random circuits and all `39/39` random-vocabulary token contrasts (`p_suff = p_nec = 0.025`).

| Model | Preset (role) | Eval suff | Eval nec | `p_suff` / `p_nec` | AtP `rho` | Backup-pair flags |
|---|---|---:|---:|---|---:|---:|
| `Qwen3-0.6B` | `ioi` (primary) | `0.7448` (`74.5%`) | `0.6938` (`69.4%`) | `0.025` / `0.025` | `+0.8275` | `6` |
| `Qwen3-0.6B` | `factual` (exploratory) | `0.7729` (`77.3%`) | `0.7601` (`76.0%`) | `0.025` / `0.025` | `+0.8719` | `0` |
| `Qwen3-0.6B` | `syntax` (exploratory) | `1.0105` (`101.1%`) | `1.0459` (`104.6%`) | `0.025` / `0.025` | `+0.7492` | `0` |
| `Qwen3-1.7B` | `ioi` (primary) | `0.4618` (`46.2%`) | `0.4523` (`45.2%`) | `0.025` / `0.025` | `+0.9156` | `0` |
| `Qwen3-1.7B` | `factual` (exploratory) | `0.8261` (`82.6%`) | `0.6933` (`69.3%`) | `0.025` / `0.025` | `+0.8965` | `0` |
| `Qwen3-1.7B` | `syntax` (exploratory) | `0.9697` (`97.0%`) | `0.7551` (`75.5%`) | `0.025` / `0.025` | `+0.8427` | `0` |

- **Selected IOI circuits:** `Qwen3-0.6B` picked `L19 H2`, `L21 H0`, `L23 H6`, and `L17 H0`. `Qwen3-1.7B` picked `L23 H6`, `L25 H13`, `L27 H15`, and `L19 H2`.
- **Compiled `o_proj` parity:** Both models achieved `equal = True`, `max_abs_diff = 0.0`, and `restored = True` (`edit_effect = 4.59375` on `0.6B`, `9.5` on `1.7B`).
- **Compiled `down_proj` parity (L14, `bfloat16`):** Both models failed `0.05` raw-logit tolerance (`equal = False`, `0.2578` on `0.6B`, `0.3125` on `1.7B`). Both passed distributional parity (`distribution_equal = True`) and weight restoration (`restored = True`). Measured values were `KL = 7.60e-4` (`0.6B`) and `8.02e-4` (`1.7B`) with `98.08%` top-1 match. Write leakage dropped `686x` (`2.907 -> 0.00424`) on `0.6B` and `595x` (`9.404 -> 0.0158`) on `1.7B`.
- **Caveats:** Each preset holds out `6` evaluation pairs (`n_train = 6`), so `39` controls set a `p = 0.025` floor. The `6` backup-pair flags on `0.6B` `ioi` inspect `6` ordered pairs of `3` heads, not `6` separate mechanisms. Mediator `p_interaction = 0.025` is exploratory.

### Study 2: 4-axis Linear Representation Hypothesis (LRH) audit

Primary cell settings: `L14`, `factual_vs_math`, `5+5` train prompts, `5+5` eval prompts, `n_controls = 79`, `n_perm = 99`.
Causal axes (`ERASE` and `STEER`) use `calibration_null = "exchangeable_label_permutation"` with `orthogonal_diagnostic = null`.

| Model | `READ` AUROC (`p_Holm`) | `X-TPL` AUROC (`p_Holm`) | `ERASE` `p_Holm` | `STEER` `p_Holm` | `lrh_dissociation` |
|---|---|---|---|---|---|
| `Qwen3-0.6B` | `1.000` (`0.04`) | `1.000 / 1.000` (`0.04`) | `0.675` | `0.675` | `True` |
| `Qwen3-1.7B` | `1.000` (`0.04`) | `1.000 / 1.000` (`0.04`) | `0.475` | `0.475` | `True` |

- **Secondary 6-cell grid:** The grid tests `{L14, L21} x {factual_vs_math, formal_vs_casual, sentiment}`. Across `12` model-cells, `10/12` passed `READ` (`AUROC = 1.000`, `p_Holm = 0.04`) and `12/12` passed `X-TPL` (`p_Holm = 0.04`). Zero of `12` cells passed `ERASE` (`0.125..1.0`) or `STEER` (`0.125..1.0`).
- **Operational rule:** `lrh_dissociation = read_passes and not (erase_passes and steer_passes) and causal_powered`. Assay reports cross-template transfer separately and does not require it for dissociation.
- **Caveats:** Each preset holds out `10` lexically distinct prompts (`5+5`), and causal checks score generic logit KL at one dose. This result does not falsify the Linear Representation Hypothesis globally.

### Study 3: 3-way concept-basis showdown

All bases ran at `L14` with `n_controls = 59`, using Haar-orthogonal erasure controls and shared Haar-random steering directions.
No pretrained SAE dictionary ran in this suite.
Primary preset `factual_vs_math` and descriptive secondary preset `formal_vs_casual` both appear below.

| Model | Preset (role) | Basis | Held-out AUROC | Erasure sel (`p_Holm`) | Steering KL (`p_Holm`) |
|---|---|---|---:|---:|---:|
| `Qwen3-0.6B` | `factual_vs_math` (primary) | `linear_probe` | `1.000` | `3.4053` (`0.050`) | `2.9115` (`1.000`) |
| `Qwen3-0.6B` | `factual_vs_math` (primary) | `fastica` | `1.000` | `1.8984` (`0.300`) | `3.1537` (`1.000`) |
| `Qwen3-0.6B` | `factual_vs_math` (primary) | `native_mlp_neuron` | `1.000` | `1.4249` (`0.383`) | `4.0726` (`0.500`) |
| `Qwen3-0.6B` | `formal_vs_casual` (exploratory) | `linear_probe` | `1.000` | `0.9285` (`0.050`) | `3.1539` (`0.050`) |
| `Qwen3-0.6B` | `formal_vs_casual` (exploratory) | `native_mlp_neuron` | `0.440` | `1.4955` (`0.050`) | `1.0254` (`0.833`) |
| `Qwen3-0.6B` | `formal_vs_casual` (exploratory) | `fastica` | `0.480` | `1.4905` (`0.050`) | `2.1617` (`0.100`) |
| `Qwen3-1.7B` | `factual_vs_math` (primary) | `linear_probe` | `1.000` | `5.5285` (`0.050`) | `2.9359` (`0.150`) |
| `Qwen3-1.7B` | `factual_vs_math` (primary) | `fastica` | `1.000` | `3.5532` (`0.067`) | `2.9864` (`0.150`) |
| `Qwen3-1.7B` | `factual_vs_math` (primary) | `native_mlp_neuron` | `0.880` | `0.7274` (`0.717`) | `2.8113` (`0.150`) |
| `Qwen3-1.7B` | `formal_vs_casual` (exploratory) | `linear_probe` | `0.920` | `1.8368` (`0.050`) | `2.8347` (`0.050`) |
| `Qwen3-1.7B` | `formal_vs_casual` (exploratory) | `fastica` | `0.960` | `0.5158` (`0.833`) | `2.4807` (`0.050`) |
| `Qwen3-1.7B` | `formal_vs_casual` (exploratory) | `native_mlp_neuron` | `0.560` | `0.2639` (`0.850`) | `1.2795` (`0.167`) |

- **Primary vs. secondary contrast:** On `factual_vs_math`, only `linear_probe` passed erasure selectivity (`p_Holm = 0.05`) and steering failed on all bases. On `formal_vs_casual`, steering passed on `0.6B` (`linear_probe`) and `1.7B` (`linear_probe`, `fastica`). On `0.6B` `formal_vs_casual`, `linear_probe` placed last on erasure selectivity.
- **Caveats:** Cross-basis rankings are descriptive without a formal pairwise superiority test. On `0.6B` `formal_vs_casual`, `native_mlp_neuron` (`0.440`) and `fastica` (`0.480`) passed erasure selectivity despite below-chance held-out AUROC.

### Study 4: Base-to-Target weight transplantation and representation geometry

Baseline distribution gap across `8` prompts (`110` positions): `KL(P_T || P_B) = 1.3096` (`0.6B`) and `1.0162` (`1.7B`).
Full transplant recovery and full revert knockout both equaled `1.0000`, and both pairs restored weights bit-for-bit.

1. **Component sufficiency vs. necessity:**

   | Component | `0.6B` Sufficiency | `0.6B` Necessity | `1.7B` Sufficiency | `1.7B` Necessity |
   |---|---:|---:|---:|---:|
   | `mlp_all` | `0.1557` | `0.9757` | `0.3632` | `0.9097` |
   | `attn_all` | `0.2303` | `0.2371` | `0.1633` | `0.1832` |
   | `embed_head` | `-0.2827` | `0.4779` | `-0.0901` | `0.3828` |
   | `norms` | `0.0446` | `0.0025` | `0.0073` | `0.0033` |
   | `attn_all + mlp_all` joint | `0.5339` (`+0.1479` synergy) | `1.2853` | `0.6160` (`+0.0894` synergy) | `1.1070` |

2. **Norm-matched SwiGLU MLP channels (controlled Frobenius norm):**

   | Channel | `0.6B` Realized `\|\|dW\|\|_F` (BF16) | `0.6B` Suff / Nec | `1.7B` Realized `\|\|dW\|\|_F` (BF16) | `1.7B` Suff / Nec |
   |---|---:|---|---:|---|
   | `mlp_down` | `32.37` | `-0.0002` / `0.3780` | `61.31` | `-0.0084` / `0.4051` |
   | `mlp_gate` | `32.39` | `+0.1584` / `0.1417` | `61.33` | `+0.2157` / `0.1605` |
   | `mlp_up` | `32.40` | `+0.2049` / `0.1978` | `61.61` | `+0.1540` / `0.2193` |

   At matched Frobenius norm, `mlp_down` showed near-zero isolated sufficiency yet produced the largest knockout drop on both models.
   This asymmetry matches strong co-adaptation between `down_proj` updates and surrounding weights.

3. **Depth-quartile incompatibility:**
   Transplanting `Q1` into Base recovered `+0.2399` (`0.6B`) and `+0.3687` (`1.7B`) of Target KL.
   Transplanting `Q4` into Base went negative (`-0.3639` on `0.6B`, `-0.2641` on `1.7B`, `L27` worst).
   Yet `Q4` still showed `0.5157` (`0.6B`) and `0.4986` (`1.7B`) necessity in Target.

4. **Confounds and null/exploratory outcomes:**
   - **Neuron subsets (`n_controls = 79`):** All four fractions (`1%`, `5%`, `10%`, `25%`) failed nulls on `0.6B` (`p_Holm = 1.0`). On `1.7B`, top-`5%` (`8,602` neurons) recovered `0.1074` at `p_Holm = 0.05` (`max null = 0.0982`). Meanwhile, `10%` scored `0.1300` (`p_Holm = 0.075`) and `1%` scored `-0.0177`. Treat the `1.7B` `5%` hit as an exploratory lead, not a scaling law.
   - **Recruitment (Simpson's paradox):** Pooled `spearman_rho` was positive (`+0.4809` on `0.6B`, `+0.5291` on `1.7B`). Yet top-update neurons sat below median Base activation (`40.1%–45.3%`). Within-layer correlations turned near zero or negative in `Q3` and `Q4`.
   - **Procrustes geometry:** Procrustes fit `6` train passages (`216` tokens) and scored `6` test passages (`212` tokens) with `139` permutations. Every anchor hit `p_heldout_r_rot_holm = 0.05`, yet `8` of `14` held-out `R_rot` estimates were negative. On those `8` layers, the fitted rotation increased error relative to unrotated Base. On `1.7B L27`, a mean shift drove the `0.6993` score (`mean_shift_r2 = 0.6674`, `centered_r_rot = 0.2238`).
   - **Debiased CKA (`8` passages, `224` tokens, `599` permutations):** Mean diagonal CKA reached `0.9778` (`0.6B`) and `0.9839` (`1.7B`) at `p_Holm = 0.0467`. Study 5 spectral profiles showed extreme anisotropy at `L2` (`effective_rank = 1.001` on `0.6B`, `1.002` on `1.7B`, `99.99%` top-PC share). With `bos_tokens_skipped = 0`, high linear CKA does not imply low-level identity.

### Study 5: Closed-form ridge Tuned Lens

Tuned Lens fit on `12` train passages and scored `8` held-out passages across `7` intermediate layers with `n_perm = 139`.
Aggregate mean KL reduction (`raw_kl - tuned_kl`) reached `+1.924` nats on `0.6B` and `+3.294` nats on `1.7B`.
`TunedLensResult.passes` returns `True` when at least one layer has `kl_reduction > 0` and `p_kl_reduction_holm <= 0.05`.

| Layer | `Qwen3-0.6B` KL reduction (`95%` CI) | `0.6B` `p_Holm` | `Qwen3-1.7B` KL reduction (`95%` CI) | `1.7B` `p_Holm` |
|---|---:|---:|---:|---:|
| `L0` | `+6.582` (`[+4.930, +7.442]`) | `0.05` | `+7.645` (`[+5.305, +8.756]`) | `0.05` |
| `L4` | `+3.724` (`[+2.415, +4.454]`) | `0.05` | `+6.096` (`[+3.427, +7.408]`) | `0.05` |
| `L9` | `+2.301` (`[+1.048, +2.922]`) | `0.05` | `+3.797` (`[+1.892, +4.855]`) | `0.05` |
| `L13` | `+0.887` (`[+0.019, +1.415]`) | `0.05` | `+1.917` (`[-0.027, +2.995]`) | `0.05` |
| `L17` | `+0.582` (`[-0.010, +0.930]`) | `0.05` | `+1.488` (`[+0.159, +2.391]`) | `0.05` |
| `L22` | `+0.011` (`[-0.318, +0.374]`) | `0.05` | `+1.936` (`[+1.058, +2.686]`) | `0.05` |
| `L26` | **`-0.617`** (`[-0.770, -0.486]`) | `0.05` | `+0.177` (`[+0.136, +0.260]`) | `0.05` |

- **Caveats:** `0.6B L26` regressed strictly below the raw logit lens (`-0.617` nats). Three other layer CIs crossed zero (`0.6B L17`, `0.6B L22`, `1.7B L13`). Every layer still got `p_Holm = 0.05` because the row-permutation null compares against shuffled targets, not zero improvement. Always inspect both the signed KL reduction and its bootstrap CI.

## 4. Reproducing locally or on Colab

```bash
# Offline cryptographic verification of the committed 43-file L4 bundle (42/42 SHA-256 hashes + 10/10 receipts)
python scripts/verify_v06_benchmark_bundle.py

# Offline zero-download rehearsal (CPU, ~1 min)
python scripts/v06_colab_study.py --tiny-rehearsal --out-dir /tmp/assay_v06_tiny

# Verify current HEAD notebook, wheel, and driver SHA-256 pins before any GPU run
python scripts/build_v06_colab_notebook.py --check
```

The complete 43-file L4 output bundle (`manifest.json`, `summary.json`, `benchmark_report.md`, and all 10 studies' `prereg`, `result`, `extras`, and `receipt` JSON files) lives verbatim in [`benchmarks/v06_l4/`](../benchmarks/v06_l4/).
See [`docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`](PREREG_V06_EMPIRICAL_BENCHMARK.md) and [`notebooks/assay_v06_real_models_colab.ipynb`](../notebooks/assay_v06_real_models_colab.ipynb) for the pinned execution protocol.
