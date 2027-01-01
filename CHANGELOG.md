# Changelog

This file documents all notable changes to **Assay**. It follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
contain breaking changes.

## [Unreleased]

### Fixed

- Snapshot and restore full cache and per-layer `__dict__`/`__slots__` state in `RecurrentStateSplice` (removing dynamically added attributes on exit) for `transformers >= 5.25` compatibility.
- Prefer the `cache` forward kwarg and `.cache` output attribute over deprecated `past_key_values` on `transformers >= 5.24`.
- Harden MoE knockout control verification in `verify_result_against_prereg` against missing, non-finite, mismatched, or truncated `control_random_kls` and `control_freq_kls`.

### Added

- Standalone `Mamba` and `Mamba2` support in the `hybrid` family (wrapping, token-by-token suffix parity, reversible state splicing, and `audit_state_transfer`).
- `ZERO_STATE_EFFECT` warning in `audit_state_transfer` when donor, placebo, and Haar state splices all produce `0.0` KL.
- Router top-1/top-2 confidence margin summary stats (`router_margin_mean`, `router_margin_std`, `router_margin_p10`) in `audit_moe_routing`, CLI output, and Markdown/HTML reports.
- Pass-by-layer residual L2 shift matrix (`pass_layer_l2_matrix`) on `LoopPersistenceResult`.
- Top-level flat JSON summary fields (`python`, `platform`, `torch`, `transformers`, `cuda_available`, `ram_gb`, `offline_env`, `cache_dir`, `version`, `families_count`, `ok`) on `assay doctor --json`.
- Offline walkthrough `examples/08_hybrid_loop_moe_tour.py` covering hybrid, looped, and routed-MoE instruments.

### Changed

- Surfaced `--tiny` in `--help` for all model commands.
- Upgraded GitHub Actions CI to Node 24-native `actions/checkout@v7.0.1` and `actions/setup-python@v7.1.0`.
- Refreshed `notebooks/assay_v06_real_models_colab.ipynb` SHA-256 pins and synced documentation.

## [0.7.0] - 2026-12-30

Adds auditing for hybrid recurrent/multi-lane models, looped transformers, and routed MoE models, plus Hub-subfolder SAE loading and Windows CI.

### Added

- **Hybrid recurrent-state and multi-lane auditing (`assay hybrid`, `assay.analysis.hybrid`):**
  - `tiny_hybrid_model()`, `HybridRecurrentCache`, and Hugging Face `transformers >= 5.2` `DynamicCache` support (`Qwen3.5`, `Jamba`, `Falcon-H1`) with token-by-token suffix scoring and `UnsupportedArchitectureError` on attention-only models.
  - `cache_state_sha256`, `cache_kv_sha256`, `cache_full_sha256`, `clone_recurrent_cache`, and reversible `splice_recurrent_state` with full recurrent and KV/conv restore checks.
  - `isolate_state_delta` (`StateDeltaResult`) with explicit `head_axis` broadcasting and float64 parity checks.
  - `audit_state_transfer` (scaled neutral placebos, Haar-random state nulls, Holm corrections, bootstrap CIs) and `audit_residual_lanes` (discrete and Haar-orthogonal lane-subspace nulls with explicit `layers` filtering).
- **Looped / recurrent-depth auditing (`assay loop`, `assay.analysis.looped`):**
  - `record_loop_visits` for visit-indexed `(pass_idx, layer_idx, rem_vis)` hidden-state capture.
  - `audit_loop_persistence` with pre-visit hook-isolation checks (`causality_barrier_max_diff == 0.0`), Haar-orthogonal nulls, and final-pass Holm exclusion.
  - `lorentz_boost_residual` (`SO+(1, d)`) and `compare_loop_steering_geometries` with per-token non-padding norm matching, direction-independent token scoring, and `bfloat16` mismatch warnings.
- **Routed Mixture-of-Experts auditing (`assay moe`, `assay.analysis.moe`):**
  - `tiny_moe_model()` and `moe` family support for `nn.ModuleList` and `transformers >= 5.2` packed 3D-tensor `Experts` (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek-V2, DeepSeek-V3).
  - `audit_moe_routing` (entropy, effective experts, Gini/CV, router logit lens, and pre-RMSNorm residual-norm correlations).
  - `audit_moe_experts` with deduplicated exchangeable non-target controls (`C != T`), unpadded frequency-matched nulls, and optional compiled `W_down` zeroing parity (`--compile-check`).
- **Hub-subfolder SAEs and CLI entrypoint:**
  - `subfolder` / `--sae-subfolder` and `revision` / `--sae-revision` on `load_sae` and `assay features --mode sae`. Keeps safetensors-only, `trust_remote_code=False`, and 100 MiB header-preflight checks (allowing local HF `snapshots -> ../../blobs` symlinks).
  - `src/assay/__main__.py` for `python -m assay`.
- **Workbench, prereg, power checks, and benchmark bundle:**
  - Wired `hybrid`, `loop`, and `moe` into `assay.web.runner` (`18 -> 21` verbs, seeded tiny-fixture cache keys), DOM/SVG charts (`charts.js`), `assay prereg`, `assay report`, and `assay compare`.
  - `assay.assess_holm_power` across all null-calibrated instruments and unified 5-test joint Holm reporting.
  - 43-file `v0.6.0` L4 benchmark bundle in `benchmarks/v06_l4/` with offline verifier `scripts/verify_v06_benchmark_bundle.py`.
  - `docs/API.md`, Sections 16–18 of `docs/METHODS.md`, and `[project.urls]` in `pyproject.toml`.
- **Windows CI:** Expanded `.github/workflows/ci.yml` to `ubuntu-latest` and `windows-latest` (Python 3.11 and 3.12), added `.gitattributes` LF rules, normalized CRLF in `scripts/build_v06_colab_notebook.py`, and wired `--use-installed` into `wheel-smoke`.

### Changed

- Split `patching.py` (9 modules), `features.py` (5 modules), and `cli.py` (10 modules) into packages while keeping all public imports intact.
- Refreshed `notebooks/assay_v06_real_models_colab.ipynb` pins for `v0.7.0` and updated `README.md`, `ARCHITECTURE.md`, `docs/API.md`, `docs/METHODS.md`, and `docs/EMPIRICAL_BENCHMARKS_V06.md`.

## [0.6.0] - 2026-12-12

Release `0.6.0` expands Assay to 36 Python modules, 22 top-level CLI commands (26 subcommands), and 18 workbench verbs.
New modules add attention-head patching, Attribution Patching faithfulness checks, disjoint circuit discovery with `o_proj` parity, and mediator audits.
Feature and geometry modules add 4-axis LRH audits, 5-axis safetensors SAE audits, basis comparisons, debiased CKA, and ridge Tuned Lens.
This release includes pre-registered NVIDIA L4 validation results on `Qwen3-0.6B` and `Qwen3-1.7B`.

### Added

- **Attention-head hooks, patching, circuits, and mediators (`assay patch`, `assay.analysis.patching`, `assay.core.hooks`):**
  - Add `HeadRef`, `HeadIntervention`, `record_heads`, and `intervene_heads` for `nn.Linear` and GPT-2 `Conv1D` `o_proj` layers.
  - Add `compile_head_edit` and `head_equality_check` to compile head edits into `o_proj` weights and verify SHA-256 restoration.
  - Add `PATCHING_PRESETS` (`ioi`, `factual`, `arithmetic`, `syntax`), exact `direct_logit_attribution`, and null-calibrated `activation_patching`.
  - Add `attribution_patching` (AtP) with mandatory empirical faithfulness checks against exact patching (`Spearman rho`, `Pearson r`, max error).
  - Add `discover_and_verify_circuit` with disjoint TRAIN/EVAL splits, random-circuit and random-token nulls, and optional `o_proj` `--compile-check`.
  - Add `mediator_interaction_audit` to test joint-vs-marginal non-additivity and conditional backup-head amplification.
- **4-axis LRH, 5-axis SAE falsification, and basis comparison (`assay features`, `assay.analysis.features`):**
  - Add safetensors-only `SAEWeights`, `load_sae`, `save_sae`, and synthetic `tiny_sae` for ReLU, TopK, and JumpReLU SAEs.
  - Add `audit_sae_feature` with reconstruction metrics, sibling absorption checks, error-term-preserving ablation, and matched steering nulls.
  - Add `audit_linear_representation` and `LRH_PRESETS` for 4-axis LRH testing (`READ`, `ERASE`, `STEER`, `CROSS-TEMPLATE`) with `lrh_dissociation` flags.
  - Add pure-NumPy `fit_fastica` and `compare_concept_bases` to score Probe, MLP, FastICA, and SAE directions on one held-out split.
- **Debiased linear CKA, spectral anisotropy, and ridge Tuned Lens (`assay geometry`, `assay trajectory --tuned-lens`, `assay.analysis.geometry`):**
  - Add `debiased_linear_cka` (Song et al. unbiased HSIC) alongside biased CKA in float64 to remove `N < d` inflation.
  - Add `layer_spectral_profile` for effective rank, stable rank, participation ratio, top-1 variance share, and `O(Nd)` anisotropy.
  - Add `representation_alignment_matrix` for `L x L` Base-to-Target debiased CKA, depth shifts, diagonal permutation nulls, and Procrustes `R_rot`.
  - Add `fit_tuned_lens`, `evaluate_tuned_lens`, and `trace_tuned_lens_trajectory` using closed-form primal/dual ridge regression on disjoint splits.
- **Workbench v0.6 (`assay.web`), reports, comparison, and prereg:**
  - Wire `patch`, `features`, and `geometry` into `assay.web.runner` (`15 -> 18` verbs) with strict no-file-path HTTP inputs.
  - Add pure DOM/SVG workbench charts, forms, and `--tiny` demo presets for `patch`, `features`, and `geometry`.
  - Extend `assay prereg`, `assay report` (Markdown and HTML), and `assay compare` to support `patch`, `features`, and `geometry`.
- **Examples and pre-registered L4 validation suite:**
  - Add offline examples `examples/05_head_patching_and_circuit.py`, `examples/06_lrh_and_sae_ica_showdown.py`, and `examples/07_tuned_lens_and_cka_geometry.py`.
  - Extend `scripts/benchmark_qwen3.py` from 13 to 16 instruments (`patch`, `features`, `geometry`).
  - Add `scripts/v06_colab_study.py`, `scripts/build_v06_colab_notebook.py`, `notebooks/assay_v06_real_models_colab.ipynb`, `docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`, and `tests/test_v06_colab_rehearsal.py`.
  - Complete the pre-registered NVIDIA L4 validation run (`Qwen3-0.6B` and `Qwen3-1.7B`, `42/42` verified artifacts) and add `docs/EMPIRICAL_BENCHMARKS_V06.md`, `benchmarks/v06_l4_manifest.json`, and `benchmarks/v06_l4_summary.json`.

### Changed

- Update `README.md`, `ARCHITECTURE.md`, `docs/METHODS.md`, `SECURITY.md`, `CITATION.cff`, `assets/assay-banner.svg`, and `assets/architecture.svg` for `v0.6.0`.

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
