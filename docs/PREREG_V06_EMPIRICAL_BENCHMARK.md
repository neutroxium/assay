# Pre-Registration: Assay v0.6.0 Real-Model Empirical Benchmark

- **Document status:** Frozen pre-registration protocol with Dated Pre-Execution Amendment (2026-12-11; `0.00 CU` spent, zero live GPU runs executed prior to amendment)
- **Target software:** `assay` `v0.6.0`
- **Driver:** [`scripts/v06_colab_study.py`](../scripts/v06_colab_study.py)
- **Notebook:** [`notebooks/assay_v06_real_models_colab.ipynb`](../notebooks/assay_v06_real_models_colab.ipynb) (pins driver SHA-256, deterministic wheel SHA-256, and source-inventory SHA-256 fail-closed)

---

## Dated Pre-Execution Amendment (2026-12-11, `0.00 CU` Spent Prior to Any Live GPU Run)

Prior to executing any live Colab GPU session (`0.00 CU` spent, zero real-model outputs observed), three independent blind pre-execution audits identified five protocol items requiring tightening before freezing live execution:

1. **Holm-Bonferroni statistical reachability (`m / (B + 1) <= 0.05`):** The initial v0.6 draft specified `n_controls = 19` and `n_perm = 19` (`n_perm_lrh = 49`) in `CANARY=0` full mode. Under conservative empirical calibration `p = (1 + #{c >= T - 1e-12}) / (B + 1)` with step-down Holm-Bonferroni adjustment over family size `m`, `B = 19` has a minimum attainable `p_Holm = m / 20`, making `p_Holm <= 0.05` mathematically unreachable whenever `m >= 2` (e.g., 4-axis LRH, 3-basis showdown, 4 neuron-transplant fractions, or 28-layer Procrustes/CKA/Tuned Lens profiles). Every `CANARY=0` full-run null budget `B` and canonical anchor family size `m` is amended below so that **`m / (B + 1) <= 0.05` holds strictly in every study**, while `CANARY=1` is explicitly labeled **`EXPLORATORY / TIMING, PARITY & PIPELINE CANARY ONLY`** (never used for formal `p_Holm <= 0.05` claims).
2. **Hardware preflight & calibrated Colab CU burn rates:** `MIN_VRAM_GB` is raised from `14.0 GB` to **`20.0 GB`** (blocking 15 GB T4 runtimes and preferring **L4 24 GB**, while permitting A100 40/80 GB and G4/Blackwell). `MIN_DISK_GB = 25.0 GB` is verified on **both** `OUT_DIR` and `HF_HUB_CACHE` (`default_hub_cache()`). `RATE_CU_PER_HR` is calibrated to current Colab billing rates: **`L4 = 4.8`**, **`A100 = 7.5`**, **`G4 / B200 / BLACKWELL = 16.84`**, **`DEFAULT = 15.0`** (and `0.0` for offline CPU `TINY_REHEARSAL=1` with `CAP_CU = 0.0`, `STOP_CU = 0.0`).
3. **Genuine prospective `PreregSpec` freeze & complete receipt binding:** `<run_id>_prereg.json` (including explicit `verb` and `mode` where applicable) is constructed and atomically saved to disk **strictly before** invoking each study runner `fn(...)`, never post-hoc from study return metadata. Each `<run_id>_receipt.json` binds `assay.provenance_receipt(prereg, result)` together with `extras_sha256`, `config_sha256`, the full canonical `study_config` dictionary (covering `mode`, `pair`, `base_revision`, `target_revision`, `dtype`, `seed`, `driver_sha256`, `assay_version`, presets, layers, and all control/permutation counts), and `prospective_prereg_saved_utc`. Deterministic resume requires all four artifact files (`prereg`, `result`, `extras`, `receipt`) to exist, `config_sha256` to match the active run configuration and resolved HF commit SHAs, `extras_sha256` to match on-disk `extras.json`, and a fresh `provenance_receipt` re-verification to pass bit-for-bit.
4. **Descriptive vs. inferential clarifications:** In Study 1, `k_heads_circuit = 4` and `k_heads_mediators = 3` (matching `min(k_heads, 3)` in code), and `n_backup_pairs > 0` is recorded as a descriptive backup-head diagnostic alongside the null-calibrated interaction test `p_interaction <= 0.05`. In Study 2, `lrh_dissociation = True` iff `read_passes and not (erase_passes and steer_passes)` when the causal axes (`ERASE`, `STEER`) satisfy `min_attainable_p_holm <= 0.05`. In Study 3, cross-basis comparisons (`linear_probe` vs. `native_mlp_neuron` vs. `fastica`) are explicitly descriptive across distinct search spaces (`1` fixed mean-difference direction vs. `d_mlp` neurons vs. `n_ica = 8` ICA sources selected on TRAIN).
5. **Immutable wheel staging & `--env`-safe notebook execution:** All unpinned `git clone` fallbacks and all `from __future__ import annotations` statements in notebook cells (which break `colab exec --env` prelude injection) are removed. [`scripts/build_v06_colab_notebook.py`](../scripts/build_v06_colab_notebook.py) deterministically builds a reproducible PEP-427 pure-Python wheel (`assay-0.6.0-py3-none-any.whl`) and pins `PINNED_STUDY_SHA256`, `PINNED_WHEEL_SHA256`, and `PINNED_SRC_INVENTORY_SHA256` inside Cell 1. Headless Colab runs stage the exact wheel and driver via `--upload assay-0.6.0-py3-none-any.whl --upload scripts/v06_colab_study.py` and fail closed on any SHA-256 mismatch.

---

## 1. Models & Revision Pinning

All checkpoints are public, ungated, safetensors-only models (`L = 28` decoder layers) loaded with `trust_remote_code=False`:

| Pair slug | Base checkpoint | Instruct / Target checkpoint | Layers (`L`) | Dtype |
|---|---|---|---|---|
| `qwen3_0.6b` | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B` | `28` | `bfloat16` |
| `qwen3_1.7b` | `Qwen/Qwen3-1.7B-Base` | `Qwen/Qwen3-1.7B` | `28` | `bfloat16` |

Before loading any checkpoint (and before evaluating resume eligibility) on a live GPU run, the driver resolves the exact Hugging Face commit SHA via `huggingface_hub.model_info(repo_id).sha`, passes `revision=sha` explicitly into `assay.load_model(...)`, freezes `model_revision=sha` prospectively into each study's `PreregSpec` and `config_sha256`, and records every resolved SHA in `manifest.json`.

## 2. Execution Modes, Compute-Unit Ceilings & Staging Protocol

| Mode | Label & Role | Scope | `CAP_CU` | `STOP_CU` | `MAX_WALL_S` | `rate_cu_per_hr` | Null Budgets |
|---|---|---|---|---|---|---|---|
| `TINY_REHEARSAL=1` | Offline CPU rehearsal & parity gate | Synthetic `tiny_transplant_pair` (`HF_HUB_OFFLINE=1`) | `0.0` | `0.0` | `300 s` | `0.0` | `n_controls=3`, `n_perm=3` |
| `CANARY=1` (default) | **`EXPLORATORY / TIMING, PARITY & PIPELINE CANARY ONLY`** *(NOT used for formal Holm `p <= 0.05` claims)* | `qwen3_0.6b` only; validates VRAM/disk fit, zero NaN/Inf, BF16 `o_proj` & `down_proj` compiled weight parity + SHA-256 restore, provenance receipts, and timing | `1.0 CU` | `0.8 CU` | `300 s` | GPU rate table | `n_controls=3`, `n_perm=5` |
| `CANARY=0` (full) | **Pre-registered confirmatory benchmark** | `qwen3_0.6b` + `qwen3_1.7b` (**L4 GPU preferred**; every family satisfies `m / (B + 1) <= 0.05`) | `12.0 CU` | `9.5 CU` | `2400 s` | GPU rate table | Per-study Holm-powered budgets (`B in {39, 59, 79, 99, 139, 599}`) |

Hard execution & provenance invariants:

- **Hardware preflight:** `MIN_VRAM_GB = 20.0` (blocks 15 GB T4; allows L4 24 GB [preferred], A100 40/80 GB, G4/Blackwell) and `MIN_DISK_GB = 25.0` checked independently on **both** `OUT_DIR` and `HF_HUB_CACHE` (`assay.core.model.default_hub_cache()`).
- **Calibrated rate table (`RATE_CU_PER_HR`):** `L4 = 4.8`, `A100 = 7.5`, `G4 = 16.84`, `B200 = 16.84`, `BLACKWELL = 16.84`, conservative `DEFAULT = 15.0` (`CPU = 0.0` in `TINY_REHEARSAL=1`).
- **Mid-study budget & wall-clock heartbeats + final reconciliation:** `check_budget(label)` emits flushed progress heartbeats between presets, layers, and sub-steps (preventing Colab idle disconnects) and aborts immediately with `_BudgetExceededError` (`status = "stopped_budget"`) whenever `cu_now >= STOP_CU` (when `STOP_CU > 0`), `cu_now >= CAP_CU` (when `CAP_CU > 0`), or `elapsed_s >= MAX_WALL_S` (when `MAX_WALL_S > 0`). A final budget reconciliation pass before computing `manifest["status"]` guarantees any overrun during the final study still records `status = "stopped_budget"`, never `"ok"`.
- **VRAM lifecycle (`ModelHandle.close()`):** `_release_models` invokes `.close()` on every loaded `ModelHandle` (removing forward-state pre-hooks and clearing cached tensors) before `gc.collect()` and `torch.cuda.empty_cache()`. `h_base` is loaded strictly inside Study 4's isolated `try:` block and closed/released immediately upon Study 4 completion so Study 5 holds only `h_target`.
- **Step watchdog:** `IDLE_WATCHDOG_S = 240 s` per study.
- **No `google.colab.userdata`:** optional `HF_TOKEN` is read strictly from `os.environ`.
- **Immutable wheel staging (zero unpinned `git clone`):** Operators emit the deterministic wheel via `python scripts/build_v06_colab_notebook.py --emit-wheel <scratch>/assay-0.6.0-py3-none-any.whl` and stage headless Colab runs with `--upload <scratch>/assay-0.6.0-py3-none-any.whl --upload scripts/v06_colab_study.py`. Cell 2 verifies `PINNED_STUDY_SHA256` and `PINNED_WHEEL_SHA256` (or `PINNED_SRC_INVENTORY_SHA256` for local checkouts) fail-closed before importing `assay`, and asserts `packaging.version.Version(transformers.__version__) >= Version("5.2")` without touching Colab's preinstalled CUDA `torch`.
- **Prospective `PreregSpec` freeze, full receipt binding & incremental persistence:** Before each study runs, `<run_id>_prereg.json` is frozen to disk. Upon completion, `<run_id>_result.json`, `<run_id>_extras.json`, and `<run_id>_receipt.json` (containing `provenance_receipt` plus `extras_sha256`, `config_sha256`, `study_config`, and `prospective_prereg_saved_utc`) are written atomically, and `summary.json`, `benchmark_report.md`, and `manifest.json` are updated incrementally after every study.

## 3. Pre-Registered Studies, Holm Power Budgets & Falsification Criteria

Every claim-shaped metric uses `assay.core.stats.empirical_p_upper` (`TIE_TOL = 1e-12`) with step-down `holm_bonferroni` adjustment across multi-test families and deterministic `seed = 0`. Canonical depth anchors use:

```python
def _anchor_layers(n_total: int, max_anchors: int = 7) -> list[int]:
    if n_total <= max_anchors:
        return list(range(n_total))
    return sorted(set(round(i * (n_total - 1) / (max_anchors - 1)) for i in range(max_anchors)))
```

For `L = 28`, `_anchor_layers(28, 7) == [0, 4, 9, 14, 18, 22, 27]` and `_anchor_layers(27, 7) == [0, 4, 9, 13, 17, 22, 26]`.

### Summary of `CANARY=0` Full-Run Statistical Reachability (`L = 28`)

| Study | `PreregSpec` `(verb, mode)` | Inference Family | Family Size `m` | Null Draws `B` | Min Attainable `p_Holm = m / (B + 1)` |
|---|---|---|---|---|---|
| `study1_patching_circuits` | `("patch", "circuit")` | Disjoint EVAL circuit sufficiency / necessity (& mediator interaction) | `1` (or `2` co-primary) | `n_controls = 39` | `1/40 = 0.0250` (`2/40 = 0.0500 <= 0.05`) |
| `study2_lrh_4axis` | `("features", "lrh")` | 4 primary LRH axes (`READ`, `X-TPL` via `n_perm`; `ERASE`, `STEER` via `n_controls`) | `4` | `n_perm = 99`, `n_controls = 79` | `4/100 = 0.0400`, `4/80 = 0.0500 <= 0.05` |
| `study3_basis_showdown` | `("features", "compare")` | 3 concept bases (`linear_probe`, `native_mlp_neuron`, `fastica`) | `3` | `n_controls = 59` | `3/60 = 0.0500 <= 0.05` |
| `study4_transplant_geometry` | `("transplant", None)` | Top-`k%` neuron transplants (`k_fracs`) | `4` | `n_controls = 79` | `4/80 = 0.0500 <= 0.05` |
| `study4_transplant_geometry` | `("transplant", None)` | Layerwise Procrustes drift-permutation anchors (`_anchor_layers(L, 7)`) | `7` | `procrustes_permutations = 139` | `7/140 = 0.0500 <= 0.05` |
| `study4_transplant_geometry` | *(in `extras.json`)* | Diagonal debiased linear CKA across all `L` layers | `28` | `n_perm_cka = 599` | `28/600 = 0.0467 <= 0.05` |
| `study5_tuned_lens` | `("geometry", "tuned_lens")` | Intermediate Tuned Lens KL-reduction anchors (`_anchor_layers(L - 1, 7)`) | `7` | `n_perm = 139` | `7/140 = 0.0500 <= 0.05` |

### Study Specifications

1. **`study1_patching_circuits` (`verb="patch"`, `mode="circuit"`):**
   - **Presets:** `("ioi", "factual", "syntax")` in full mode (`("ioi",)` in Canary / Tiny rehearsal).
   - **Parameters (`CANARY=0` full):** `k_heads_circuit = 4` (`k_heads = 2` in Tiny, `3` in Canary), `k_heads_mediators = 3` (`min(k_heads_circuit, 3)`, explicitly matching code), `verify_top_k = 6` (`3` in Canary / Tiny), `train_frac = 0.5`, **`n_controls = 39`** (`min p = 1/40 = 0.025 <= 0.05`; `n_controls = 3` in Canary / Tiny).
   - **Measurements:** exact DLA (`reconstruction_max_abs_err`), Attribution Patching faithfulness (`faithfulness_spearman_rho`, `faithfulness_pearson_r`, `faithfulness_max_abs_err`), disjoint 50/50 TRAIN/EVAL circuit discovery (`compile_check=True` on `o_proj`), compiled `down_proj` directional erasure parity check (`erasure_equality_check`), and multiple-mediator / backup-head interaction audit (`joint_effect` vs. `sum_of_marginals`, `interaction_regime`, `p_interaction`, `n_backup_pairs`).
   - **Falsification & parity gates:** Both `o_proj` (`compile_check.equal` and `compile_check.restored`) and `down_proj` (`down_proj_compile_check.equal` and `down_proj_compile_check.restored`) MUST be `True`. AtP faithfulness is flagged low whenever `faithfulness_spearman_rho < 0.7`. A circuit claim requires `p_sufficiency <= 0.05` and `p_necessity <= 0.05` on disjoint EVAL. Null-calibrated non-additivity is tested via `p_interaction <= 0.05`; `n_backup_pairs > 0` is reported alongside `p_interaction` as a descriptive backup-head diagnostic (not a standalone FWER-adjusted hypothesis test).

2. **`study2_lrh_4axis` (`verb="features"`, `mode="lrh"`):**
   - **Layers & presets (`CANARY=0` full):** middle layer `n_layers // 2` and late layer `(3 * n_layers) // 4` on `("factual_vs_math", "formal_vs_casual", "sentiment")` (middle layer + `("factual_vs_math",)` only in Canary / Tiny).
   - **Parameters (`CANARY=0` full):** 4 primary axes (`READ`, `ERASE`, `STEER`, `CROSS-TEMPLATE`) calibrated with exchangeable TRAIN label-permutation nulls for `ERASE` and `STEER`, `dose = 1.0`, `train_frac = 0.5`, **`n_perm = 99`**, **`n_controls = 79`** (`min p_Holm = 4/100 = 0.04 <= 0.05` and `4/80 = 0.05 <= 0.05`; `n_controls = 3`, `n_perm = 3` in Tiny and `n_perm = 5` in Canary).
   - **Falsification criterion:** `lrh_dissociation = True` iff `read_passes and not (erase_passes and steer_passes)` when the causal axes (`ERASE`, `STEER`) are statistically powered (`min_attainable_p_holm <= 0.05`).

3. **`study3_basis_showdown` (`verb="features"`, `mode="compare"`):**
   - **Layer & presets (`CANARY=0` full):** middle layer `n_layers // 2` on `("factual_vs_math", "formal_vs_casual")` (`("factual_vs_math",)` only in Canary / Tiny).
   - **Parameters (`CANARY=0` full):** 3 concept bases (`linear_probe`, `native_mlp_neuron`, `fastica` with `n_ica = 8`; `n_ica = 4` in Canary / Tiny), `dose = 1.0`, `train_frac = 0.5`, **`n_controls = 59`** (`min p_Holm = 3/60 = 0.05 <= 0.05`; `n_controls = 3` in Canary / Tiny).
   - **Falsification & descriptive interpretation:** Every basis fits/selects its direction strictly on TRAIN and is scored on identical held-out EVAL prompts against matched Haar-orthogonal erasure and Haar-direction steering nulls (`p_erasure_selectivity_holm`, `p_steering_kl_holm`). Cross-basis rankings (`best_by_heldout_auroc`, `best_by_erasure_selectivity`, `best_by_steering_kl`) and pairwise cosines are reported as descriptive comparisons across distinct search spaces (`1` mean-difference probe vs. `d_mlp` native neurons vs. `n_ica` ICA components).

4. **`study4_transplant_geometry` (`verb="transplant"`):**
   - **Parameters (`CANARY=0` full):**
     - `audit_transplant`: Base -> Target causal weight transplant with `k_fracs = (0.01, 0.05, 0.10, 0.25)` (`m = 4`), **`n_controls = 79`** (`min p_Holm = 4/80 = 0.05 <= 0.05`), `run_necessity = True`, `run_depth_quartiles = True`, `run_layer_profile = True` (skipped only in `1.0 CU` Canary), `run_component_synergy = True`, `run_neuron_transplant = True`, `run_recruitment = True`, `run_procrustes = True` over **7 canonical depth anchors** `procrustes_layers = _anchor_layers(n_layers, 7)` (`[0, 4, 9, 14, 18, 22, 27]` for `L = 28`, `m = 7`) with **`procrustes_permutations = 139`** (`min p_Holm = 7/140 = 0.05 <= 0.05`).
     - `representation_alignment_matrix`: full `L x L` debiased vs. biased linear CKA, peak-layer depth shifts, and diagonal orthogonal Procrustes `R_rot` across ALL `L` layers (`8` held-out passages in full mode, `4` in Canary / Tiny) with **`n_perm_cka = 599`** (`min p_Holm = 28/600 = 0.0467 <= 0.05`; `n_perm_cka = 3` in Tiny, `5` in Canary).
   - **Integrity gate:** `full_weights_sha256` bit-for-bit restoration (`tr.restored == True`) MUST hold for both Base and Target checkpoints, after which `h_base.close()` immediately frees Base VRAM before Study 5.

5. **`study5_tuned_lens` (`verb="geometry"`, `mode="tuned_lens"`):**
   - **Parameters (`CANARY=0` full):**
     - `evaluate_tuned_lens`: closed-form ridge Tuned Lens (`ridge_alpha = 1.0`) fit on `calibration_passages(12)` and evaluated on disjoint `heldout_passages(seed, max_chars=100)[:8]` (`[:4]` in Canary / Tiny) across **7 canonical intermediate depth anchors** `layers = _anchor_layers(n_layers - 1, 7)` (`[0, 4, 9, 13, 17, 22, 26]` for `L = 28`, `m = 7`; final layer `L - 1` captured automatically as target) with **`n_perm = 139`** (`min p_Holm = 7/140 = 0.05 <= 0.05`; `n_perm = 3` in Tiny, `5` in Canary).
     - `layer_spectral_profile`: effective rank, stable rank, participation ratio, top-1 variance share, and exact `O(N d)` mean pairwise cosine across ALL `L` layers.
   - **Falsification criterion:** A Tuned Lens improvement counts only on disjoint EVAL tokens where `kl_reduction > 0` and `p_kl_reduction_holm <= 0.05`.

## 4. Reporting Rule

All 5 studies (including negative, null, or dissociated outcomes) are logged incrementally and in final summary artifacts (`summary.json`, `benchmark_report.md`, and `manifest.json`) with exact SHA-256 digests of every emitted file. Canary timing notes are labeled strictly as order-of-magnitude heuristics (emitted only when all 5 Canary studies execute fresh without resume or budget skips). No number enters a manuscript or release note without its corresponding `CANARY=0` `receipt_sha256`, `config_sha256`, `extras_sha256`, and `passed == True`.
