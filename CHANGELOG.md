# Changelog

All notable changes to **Assay** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
contain breaking changes.

## [Unreleased]

## [0.6.0] - 2026-12-11

A major release expanding Assay to 36 Python modules, 22 CLI commands, and 18 local workbench verbs, adding
attention-head patching, Attribution Patching (AtP) with faithfulness checks, disjoint train/eval circuit discovery
with compiled `o_proj` parity and multiple-mediator backup-head audits, 4-axis LRH decomposition, 5-axis
pure-safetensors SAE feature falsification, 4-way FastICA/Probe/MLP/SAE concept-basis showdowns, exact debiased
linear CKA, spectral anisotropy profiles, closed-form ridge Tuned Lens, and a pre-registered real-model GPU
benchmark suite.

### Added

- **Attention-head hooks, DLA, activation patching, AtP, circuits & mediators (`assay patch`, `assay.analysis.patching`, `assay.core.hooks`):**
  - `HeadRef`, `HeadIntervention`, `record_heads`, and `intervene_heads` supporting `nn.Linear` and GPT-2 `Conv1D`
    `o_proj` layouts cleanly across registered attention families.
  - `compile_head_edit` and `head_equality_check`: reversible `o_proj` column zeroing/scaling proving hook-level head
    edits match compiled weights within dtype tolerance with bit-for-bit `full_weights_sha256` restoration.
  - `PATCHING_PRESETS` (`ioi`, `factual`, `arithmetic`, `syntax`), exact `direct_logit_attribution` (DLA),
    null-calibrated `activation_patching` (`denoise` / `noise` across `head`, `mlp`, `resid` with 95% CIs and Holm
    FWER control), and O(2)-forward / O(1)-backward `attribution_patching` (AtP) with mandatory empirical faithfulness
    verification (Spearman rho, Pearson r, max abs error).
  - `discover_and_verify_circuit`: strict disjoint TRAIN/EVAL circuit discovery with SHA-256 split digests, matched
    per-layer-cardinality random-circuit nulls, and optional multi-layer `o_proj` `--compile-check`.
  - `mediator_interaction_audit`: joint-vs-sum-of-marginals non-additivity audit and conditional backup-head
    amplification matrix (`Delta(B | !A)` vs `Delta(B)`).
- **4-axis LRH decomposition, 5-axis SAE falsification & 4-way basis showdown (`assay features`, `assay.analysis.features`):**
  - Pure-safetensors `SAEWeights`, `load_sae`, `save_sae`, and synthetic `tiny_sae` supporting ReLU, TopK, and JumpReLU
    activations under Assay's security boundary (source allowlist, pickle refusal, 2 MiB config cap, 100 MiB header
    preflight).
  - `audit_sae_feature`: 5-axis SAE feature falsification audit (reconstruction L0 / R^2 / KL, decoder sibling
    absorption check, error-term-preserving ablation `sae_ablate_residual` against active SAE features, matched SAE &
    Haar steering nulls, and native MLP alignment / `eta_U`).
  - `audit_linear_representation` & `LRH_PRESETS` (`factual_vs_math`, `formal_vs_casual`, `sentiment`): 4-axis LRH
    decomposition (`READ | ERASE | STEER | CROSS-TEMPLATE`) with Holm-adjusted p-values and explicit `lrh_dissociation`
    flagging.
  - Pure-NumPy `fit_fastica` and `compare_concept_bases`: 4-way concept-basis showdown (`linear_probe`,
    `native_mlp_neuron`, `fastica`, `sae_feature`) fit strictly on TRAIN and scored on the identical disjoint EVAL split.
- **Debiased linear CKA, spectral anisotropy & closed-form Tuned Lens (`assay geometry`, `assay trajectory --tuned-lens`, `assay.analysis.geometry`):**
  - `debiased_linear_cka`: exact Song et al. (2012) unbiased HSIC linear CKA alongside biased linear CKA in float64,
    eliminating finite-sample upward bias when `N < d`.
  - `layer_spectral_profile`: per-layer effective rank, stable rank, participation ratio, top-1 variance share, exact
    O(Nd) mean pairwise cosine (anisotropy), and median residual norm.
  - `representation_alignment_matrix`: full `L x L` Base x Target debiased CKA matrix with depth-shift detection,
    diagonal row-permutation nulls (Holm-adjusted), and optional held-out diagonal Procrustes `R_rot`.
  - `fit_tuned_lens`, `evaluate_tuned_lens`, and `trace_tuned_lens_trajectory`: closed-form primal/dual ridge affine
    translators fit strictly on TRAIN and evaluated on disjoint EVAL against Raw Logit Lens with 95% bootstrap CIs and
    Holm-adjusted row-permutation nulls.
- **Workbench v0.6 (`assay.web`), reports, comparison & prereg:**
  - Wired `patch`, `features`, and `geometry` into `assay.web.runner` (`15 -> 18` verbs) with strict no-file-path HTTP
    contracts (inline `pos_texts`/`neg_texts`, boolean `use_tiny_sae`, `_check_source` allowlist on `target_model`).
  - Added pure DOM/SVG workbench renderers (`charts.js`), tabs, forms, and `--tiny` quick-fill demo presets for
    `patch` (layer x head heatmap, AtP-vs-causal scatter, circuit null strip, backup-head table), `features` (4-axis
    LRH verdict badges, 4-way basis showdown bars, SAE audit cards/strips), and `geometry` (`L x L` debiased CKA
    heatmap with diagonal/depth-shift markers, spectral anisotropy curves, Tuned Lens vs Raw Logit Lens curves).
  - Extended `assay prereg`, `assay report` (MD + HTML), and `assay compare` to cover `patch`, `features`, and `geometry`.
- **Offline examples, extended benchmark & pre-registered Colab GPU benchmark suite:**
  - Added runnable offline examples `examples/05_head_patching_and_circuit.py`, `examples/06_lrh_and_sae_ica_showdown.py`,
    and `examples/07_tuned_lens_and_cka_geometry.py`.
  - Extended `scripts/benchmark_qwen3.py` from 13 to 16 instruments (`patch`, `features`, `geometry`).
  - Added `scripts/v06_colab_study.py`, deterministic builder `scripts/build_v06_colab_notebook.py`,
    `notebooks/assay_v06_real_models_colab.ipynb` (pinned driver SHA-256, zero outputs, strict LF),
    `docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`, and offline rehearsal suite `tests/test_v06_colab_rehearsal.py`.
  - Completed the pre-registered `10/10` NVIDIA L4 real-model validation suite (`Qwen/Qwen3-0.6B` and
    `Qwen/Qwen3-1.7B`, `bfloat16`, `seed=0`, `42/42` verified artifacts) and added
    `docs/EMPIRICAL_BENCHMARKS_V06.md`, `benchmarks/v06_l4_manifest.json`, and `benchmarks/v06_l4_summary.json`
    documenting exact raw metrics and caveats.

### Changed

- Updated `README.md`, `ARCHITECTURE.md`, `docs/METHODS.md`, `SECURITY.md`, `CITATION.cff`, `assets/assay-banner.svg`,
  and `assets/architecture.svg` for `v0.6.0`.

## [0.5.0] - 2026-12-11

A major release expanding Assay to 33 modules across 19 CLI commands and a full local workbench (`assay serve`), adding
statistical rigor, reversible weight transplants, orthogonal Procrustes residual geometry, pre-registration integrity
digests, neuron discovery scanning, directional concept erasure, logit-lens trajectory verification, side-by-side run
comparison, and standalone Markdown/HTML reporting.

### Added

- **Core statistics & divergences (`assay.core.stats`, `assay.core.engine`):**
  - `empirical_p_lower` and `empirical_p_two_sided` alongside `empirical_p_upper` (all sharing `TIE_TOL = 1e-12`).
  - Step-down `holm_bonferroni` FWER and step-up `benjamini_hochberg` FDR multiple-testing adjustments, attached across
    `audit_recipe`, `sweep_dose_phase`, `sweep_pair_landscape`, `audit_transplant` neuron nulls,
    `scan_contrastive_neurons`, and `layerwise_procrustes_profile`.
  - Deterministic percentile `bootstrap_ci` and `bootstrap_diff_ci`, used for prompt-level 95% CIs on `audit_recipe`
    and `audit_transplant`.
  - Effect sizes and spectral ranks: `cohens_d` (with exact Hedges `J(df)`), `cliffs_delta`, `rankdata`,
    `spearman_rho`, `effective_rank`, and `stable_rank`.
  - Bounded NaN-safe rowwise distribution metrics: `jensen_shannon_rows`, `tv_distance_rows`, `topk_overlap_rows`,
    `rank_shift_rows`, and `top1_flip_rows`.
- **Reversible Base -> Target transplants & Procrustes geometry (`assay.analysis.transplant`, `assay.analysis.procrustes`):**
  - `assay transplant` / `audit_transplant`: Base -> Target weight diff per component, layer, and neuron; sufficiency
    (`Base + dW`) and necessity (`Target - dW`) transplants of components, norm-matched SwiGLU channels (with low-precision
    bf16 post-cast realised-norm guard), depth quartiles, per-layer profiles (`--layer-profile`), joint
    `attn_all + mlp_all` component synergy (`--synergy`), top-k% neuron transplants against random-subset and
    permuted-index nulls (Holm-adjusted), dormant-vs-active recruitment, prompt-level bootstrap CIs, JS recovery,
    domain slicing, and bit-for-bit `full_weights_sha256` restoration checks.
  - `audit_transplant_chain`: multi-stage `Base -> Stage 1 -> Stage 2` transplant chains with per-stage attribution
    and cumulative weight-cancellation ratio.
  - `fit_orthogonal_procrustes`, `evaluate_procrustes`, `layerwise_procrustes_profile` (`--procrustes`): exact
    minimum-norm polar nullspace completion solving `N < d` ambiguity without materializing `d x d` matrices, scored
    uncentered and train-centered on disjoint held-out tokens against an exchangeable drift-permutation null.
  - Tabular exports (`to_csv_rows`, `format_markdown_table`) and looped-transformer support (`ouro` family,
    `Adapter.loop_steps`, `--ut-step`).
- **Pre-registration integrity digests (`assay prereg`, `assay.core.prereg`):**
  - `PreregSpec` freezing verb, model, revision, canonical recipe SHA-256, prompts, thresholds, control budget, and
    seed under a required canonical lowercase `spec_sha256` digest with unknown/derived-field rejection on load.
  - `verify_result_against_prereg` and `provenance_receipt` binding pre-registration and result files across all 14
    assay verbs with a deterministic `receipt_sha256`.
- **Neuron discovery scanner (`assay scan`, `assay.analysis.scan`):**
  - `scan_weight_neurons` (zero forward passes: `eta_u`, norm-folded write norms, streamed vocab kurtosis),
    `scan_contrastive_neurons` (disjoint train/eval split with SHA-256 split digests and Holm-adjusted shared-label
    permutation tests; built-in presets `injection`, `factual_vs_math`, `formal_vs_casual`), and
    `scan_activation_outliers` (pos-0 massive activations, heavy-tail kurtosis, dead neurons); all emit canonical
    `RecipeSpec`s via `--emit-recipe`.
- **Directional concept erasure (`assay erase`, `assay.analysis.erasure`):**
  - `ResidProjectOut` hook primitive (`assay.core.hooks`), `extract_concept_direction` (strict train/eval split),
    `causal_erasure_test` (projection RMS drop, target/collateral KL & JS, selectivity ratio vs. Haar-orthogonal nulls),
    and reversible `compile_erasure` / `erasure_equality_check` (`--compile-check`) verifying `down_proj` parity and
    bit-for-bit restoration.
- **Logit-lens trajectory profiler (`assay trajectory`, `assay.analysis.trajectory`):**
  - `trace_logit_trajectory` (chunked clean trajectory), `compare_steered_trajectory` (with exact pre-edit causality
    barrier verification below `min(recipe.layers)`), and `token_logit_lens_grid`.
- **Multi-layer recipe compilation (`assay verify`, `assay.analysis.verify`):**
  - `compile_recipe`, `recipe_equality_check`, and `run_recipe_procedure` supporting dense multi-layer recipe strings
    alongside backwards-compatible single-layer selectors.
- **Reports, comparison, inspection & diagnostics (`assay report`, `assay compare`, `assay info`, `assay doctor`, `assay cache`):**
  - `render_markdown_report` and zero-external-asset strictly escaped `render_html_report` (`assay.analysis.report`).
  - `compare_runs` / `RunComparison` for exact reproducibility checks, setting/verdict diffs, and sign-flip detection
    (`assay.analysis.compare`).
  - `assay info` (including `--list-families`), `assay doctor`, and bounded `assay cache status | clear --yes`.
- **Local web workbench (`assay serve` / `assay ui`, `assay.web`):**
  - Loopback-only stdlib HTTP server with `Host`, `Origin`/`Sec-Fetch-Site`, per-process `X-Assay-Token`, and strict
    CSP; 15 supported verbs (including `transplant` extended options, `scan`, `erase`, `trajectory`, and `info`) with
    inline prompt contracts (no file paths over HTTP).
  - New endpoints: `GET /api/health`, `POST /api/compare`, and `POST /api/report`.
  - Pure DOM/SVG chart renderers for every assay JSON payload (`scan`, `erase`, `trajectory`, extended `transplant`,
    `compare`, `info`, `prereg`), one-click JSON / Markdown / HTML / SVG export, side-by-side Run Comparison panel,
    quick-fill tiny demo presets, and ARIA keyboard tab navigation.
- **Offline runnable examples & visual assets:**
  - `examples/01_prereg_and_audit.py` through `examples/04_trajectory_and_multilayer_verify.py` (tested in CI).
  - Extended `scripts/benchmark_qwen3.py` to cover all 13 instruments (`transplant`, `scan`, `erase`, `trajectory`).
  - Precision SVG banner (`assets/assay-banner.svg`), system pipeline diagram (`assets/architecture.svg`), and live
    workbench preview (`assets/workbench-preview.png`).

### Changed

- Updated author and copyright metadata across `pyproject.toml`, `CITATION.cff`, and `LICENSE` to `neutroxium`.
- Expanded offline `tiny_model` fixtures to 11 architectures (covering every non-looped registered family) and added
  12th family `ouro`.
- Extended GitHub Actions CI to lint `examples/`, verify JS syntax with `node --check`, and pin `OMP_NUM_THREADS=1` /
  `MKL_NUM_THREADS=1`.
- Redesigned `README.md` and updated `ARCHITECTURE.md`, `docs/METHODS.md`, `CONTRIBUTING.md`, and `SECURITY.md` for
  v0.5.0.

## [0.4.0] - 2026-11-26

A rebuild around six instruments. The package, distribution and only CLI entry point are now `assay`.

### Added

- Chunked unembedding in the shared engine (`assay.core.engine`). `forward_selected_hidden` keeps only the scored
  hidden rows. `ConditionRunner.score_kl_loss` and `ConditionRunner.score_prompt_stats` run the final norm and
  `lm_head` `chunk_rows` rows at a time (`UNEMBED_ROW_CHUNK = 64`). Audit axes (b) and (c) and `sweep_dose_phase` use
  them, so `[K, N_sel, V]` logits are never built. On a 152k vocabulary the transient logits drop from about 1.7 GB
  (8 conditions × ~350 positions, float32) to about 78 MB.
- `--chunk-rows` on `assay audit` and `assay phase curve`; `settings.chunk_rows` in the audit JSON.
- `tests/test_assay_depth.py`:
  - float64 parity of the batched, chunked engine against naive `intervene()` (`< 1e-11`) and across `chunk_rows`
    and `condition_batch_size` (`< 1e-12`) on qwen3, llama, gpt2 and gemma2;
  - statistics edge cases;
  - the calibration/evaluation split over 20 seeds;
  - every CLI verb with strict JSON;
  - corrupt checkpoints (truncated, garbage, oversized header, missing layers) exiting 1 without a traceback;
  - malformed arguments exiting 2;
  - package hygiene.
- `scripts/benchmark_qwen3.py`: times every instrument on one model and reports peak RSS. `--tiny` runs it offline.
- `docs/METHODS.md`: definitions, nulls and thresholds of all six instruments.

### Changed

- Package layout consolidated into `src/assay/` (22 modules across `core/` and `analysis/`; see `ARCHITECTURE.md`) with
  the `assay` CLI entry point.
- Environment variables are `ASSAY_CACHE_DIR`, `ASSAY_HF_HOME`, `ASSAY_RAM_GB` and `ASSAY_DEBUG`.
- CLI errors from malformed recipes, neuron references and landscape or synergy terms are reported as
  `assay <command>: ...` with exit code 2. Layer and neuron indices out of range also exit 2.
- `wilson_ci` returns exactly 0 and 1 at the edges (`k = 0`, `k = n`).
- README, ARCHITECTURE, SECURITY, CITATION, CI and setup scripts were written for the `assay` layout. CI runs ruff on
  `src tests scripts` and pytest on Python 3.11 and 3.12.
- Dense MLP architectures only; routed-MoE recipes are rejected with an explicit error.
