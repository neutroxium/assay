# Pre-Registration: Assay v0.6.0 Real-Model Empirical Benchmark

- **Document status:** Frozen pre-registration protocol (prior to any real-model GPU execution)
- **Target software:** `assay` `v0.6.0`
- **Driver:** [`scripts/v06_colab_study.py`](../scripts/v06_colab_study.py)
- **Notebook:** [`notebooks/assay_v06_real_models_colab.ipynb`](../notebooks/assay_v06_real_models_colab.ipynb) (pins driver SHA-256 fail-closed)

## 1. Models & Revision Pinning

All checkpoints are public, ungated, safetensors-only models loaded with `trust_remote_code=False`:

| Pair slug | Base checkpoint | Instruct / Target checkpoint | Dtype |
|---|---|---|---|
| `qwen3_0.6b` | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B` | `bfloat16` |
| `qwen3_1.7b` | `Qwen/Qwen3-1.7B-Base` | `Qwen/Qwen3-1.7B` | `bfloat16` |

Before loading any checkpoint on a live GPU run, the driver resolves the exact Hugging Face commit SHA via
`huggingface_hub.model_info(repo_id).sha`, passes `revision=sha` explicitly into `assay.load_model(...)`, freezes
`model_revision=sha` into each study's `PreregSpec`, and records every resolved SHA in `manifest.json`.

## 2. Compute-Unit & Safety Ceilings

| Mode | Scope | `CAP_CU` | `STOP_CU` | `MAX_WALL_S` | Null Budget |
|---|---|---|---|---|---|
| `TINY_REHEARSAL=1` | Synthetic `tiny_transplant_pair` (offline CPU) | `0.0` (dry run) | `0.0` | `300 s` | `n_controls=3`, `n_perm=3` |
| `CANARY=1` (default) | `qwen3_0.6b` slice only | `1.0 CU` | `0.8 CU` | `300 s` | `n_controls=3`, `n_perm=5` |
| `CANARY=0` (full) | `qwen3_0.6b` + `qwen3_1.7b` | `12.0 CU` | `9.5 CU` | `2400 s` | `n_controls=19`, `n_perm=19`, `n_perm_lrh=49` |

Hard execution invariants:

- **Hardware preflight:** `MIN_VRAM_GB = 14.0` (fits L4 24 GB, A100 40/80 GB, G4 96 GB) and `MIN_DISK_GB = 25.0`.
- **Rate table (`RATE_CU_PER_HR`):** `L4 = 2.2`, `A100 = 11.8`, `G4 / Blackwell = 17.0`, conservative default `15.0`.
- **Step watchdog:** `IDLE_WATCHDOG_S = 240 s` per study.
- **No `google.colab.userdata`:** optional `HF_TOKEN` is read strictly from `os.environ`.
- **Incremental atomic persistence & resume:** each completed `(pair, study)` atomically writes `<run_id>_prereg.json`,
  `<run_id>_result.json`, `<run_id>_extras.json`, and `<run_id>_receipt.json` (`assay.provenance_receipt`). Resuming
  skips any study whose on-disk receipt passes bit-for-bit.
- **Error isolation:** per-study exceptions are captured into `manifest.json` (`status="partial_error"`) without
  discarding already-paid artifacts, and HF caches are cleared between pairs to bound disk usage.

## 3. Pre-Registered Studies, Hypotheses & Falsification Criteria

Every claim-shaped metric uses `assay.core.stats.empirical_p_upper` (`TIE_TOL = 1e-12`) with step-down
`holm_bonferroni` adjustment across multi-test families and deterministic `seed = 0`:

1. **`study1_patching_circuits` (`verb="patch"`):**
   - **Presets:** `ioi`, `factual`, `syntax` (`ioi` only in Canary).
   - **Measurements:** exact DLA (`reconstruction_max_abs_err`), Attribution Patching faithfulness (`faithfulness_spearman_rho`,
     `faithfulness_pearson_r`, `faithfulness_max_abs_err`), disjoint 50/50 TRAIN/EVAL circuit discovery (`k_heads=4`,
     `n_controls=19` matched per-layer-cardinality random circuits, `compile_check=True` on `o_proj`), and
     multiple-mediator / conditional backup-head audit (`joint_effect` vs. `sum_of_marginals`, `interaction_regime`,
     `p_interaction`, `n_backup_pairs`).
   - **Falsification / parity gates:** `compile_check.equal` and `compile_check.restored` MUST be `True`; AtP
     faithfulness is flagged low whenever `faithfulness_spearman_rho < 0.7`; a circuit claim requires `p_sufficiency <= 0.05`
     and `p_necessity <= 0.05` on disjoint EVAL; additive-circuit assumption is falsified when `p_interaction <= 0.05`
     or `n_backup_pairs > 0`.
2. **`study2_lrh_4axis` (`verb="features"`):**
   - **Layers & presets:** middle layer `n_layers // 2` and late layer `(3 * n_layers) // 4` on `factual_vs_math`,
     `formal_vs_casual`, and `sentiment` (middle layer + `factual_vs_math` only in Canary).
   - **Measurements:** 4-axis LRH audit (`READ`, `ERASE`, `STEER`, `CROSS-TEMPLATE`) with `n_controls=19`, `n_perm=49`,
     and Holm-adjusted p-values across the 4 axes.
   - **Falsification criterion:** reports `lrh_dissociation = True` whenever linear readability (`read_passes`) holds
     without matching causal erasure (`erase_passes`) or bidirectional steering (`steer_passes`).
3. **`study3_basis_showdown` (`verb="features"`):**
   - **Layer & presets:** middle layer `n_layers // 2` on `factual_vs_math` and `formal_vs_casual` (`factual_vs_math`
     only in Canary).
   - **Measurements:** 3-way showdown (`linear_probe`, `native_mlp_neuron`, `fastica` with `n_ica=8`, `n_controls=19`)
     fit strictly on TRAIN and scored on identical held-out EVAL AUROC, erasure selectivity, and steering KL.
   - **Falsification criterion:** reports pairwise direction cosines and exact Holm-adjusted causal p-values for every
     basis rather than assuming any single basis dominates across read, erase, and steer metrics.
4. **`study4_transplant_geometry` (`verb="transplant"`):**
   - **Measurements:** Base -> Instruct `audit_transplant` (`run_layer_profile=True` in full mode, `run_procrustes=True`,
     `run_component_synergy=True`, `n_controls=19`, `k_fracs=(0.01, 0.05, 0.10, 0.25)`) plus full `L x L`
     `representation_alignment_matrix` (debiased vs. biased linear CKA, depth shifts, diagonal permutation nulls with
     Holm adjustment, and diagonal orthogonal Procrustes `R_rot`).
   - **Integrity gate:** `full_weights_sha256` restoration MUST be `True` for both Base and Target checkpoints.
5. **`study5_tuned_lens` (`verb="geometry"`):**
   - **Measurements:** closed-form ridge Tuned Lens (`ridge_alpha=1.0`, disjoint TRAIN/EVAL split, `n_perm=19`
     row-shuffled target permutations with Holm adjustment) vs. Raw Logit Lens, paired with `layer_spectral_profile`
     (effective rank, stable rank, participation ratio, top-1 variance share, exact O(Nd) mean pairwise cosine).
   - **Falsification criterion:** a Tuned Lens improvement counts only on held-out EVAL tokens where `kl_reduction > 0`
     and `p_kl_reduction_holm <= 0.05`.

## 4. Reporting Rule

All 5 studies (including negative, null, or dissociated outcomes) are logged in `summary.json`, `benchmark_report.md`,
and `manifest.json` with exact SHA-256 digests of every emitted file. No number enters a manuscript or release note
without its corresponding `receipt_sha256` and `passed == True`.
