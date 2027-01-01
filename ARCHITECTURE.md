# Assay architecture

The package is `assay` (Python >= 3.11, `src/` layout). It has 61 Python modules plus 4 static workbench assets.
`core/` loads checkpoints and LoRA adapters, resolves model families, hooks MLP neurons, attention heads, and residual
streams, runs the chunked forward engine, checks pre-registration integrity digests, and holds all statistical
estimators. `analysis/` contains one module or subpackage per instrument, each coded against `core.model.ModelHandle`.
`cli/` is the command line, and `web/` is a local loopback workbench that runs the same commands. Method definitions
live in [docs/METHODS.md](docs/METHODS.md) and the full Python API reference lives in [docs/API.md](docs/API.md).

## Layout

```text
src/assay/
  __init__.py          public API (lazy re-exports via __getattr__; __version__)
  __main__.py          `python -m assay` entrypoint
  cli/                 the `assay` CLI: 25 top-level commands (29 subcommands), strict RFC 8259 JSON, exit codes 0 / 1 / 2
    __init__.py        main(), public/compat re-exports, 25-command docstring
    __main__.py        `python -m assay.cli` entrypoint
    common.py          argument types, model/pair loaders, file readers, _emit()
    formatters.py      human-readable text formatters (audit, decompose, transplant)
    commands_core.py   audit, ablate, steer, phase, interactions, decompose, oscilloscope, verify, transplant
    commands_v05.py    scan, erase, trajectory, report, compare, prereg
    commands_v06.py    patch, features, geometry
    commands_v07.py    hybrid, loop, moe
    commands_ops.py    info, doctor, cache, serve
    parsers.py         build_parser() with per-group registration helpers
  core/
    __init__.py        lazy re-exports of the core names
    _passages.py       120 built-in passages; calibration slots 0-4, evaluation slots 5-9 per category
    controls.py        make_control: reinit / permute copies of a model ("legible by chance" baseline)
    corpus.py          Corpus.builtin / from_jsonl / fineweb, token windows
    engine.py          prefix cache, ConditionRunner, chunked unembedding, KL / JS / TV / top-k / flip rows
    hooks.py           record, record_heads, record_residual, intervene, intervene_heads, Intervention,
                       HeadIntervention, ResidAdd, ResidProjectOut, PositionGate, NeuronRef, HeadRef
    model.py           load_model, wrap_model, apply_lora_adapter, ModelHandle, preflight & source allowlist
    norms.py           residual_unit: median residual norm per layer (the dose unit), atomic disk cache
    prereg.py          PreregSpec, verify_result_against_prereg, provenance_receipt (canonical SHA-256 integrity digest)
    ram.py             ram_gb: RAM budget (ASSAY_RAM_GB, host total, cgroup limit, free memory)
    registry.py        FamilySpec, Adapter, 14 registered families (including `ouro`, `hybrid`, `moe`), detect_family
    stats.py           empirical_p_{upper,lower,two_sided}, holm_bonferroni, assess_holm_power, benjamini_hochberg,
                       bootstrap_ci, bootstrap_diff_ci, cohens_d, cliffs_delta, spearman_rho,
                       effective_rank, stable_rank, loo_zscores, robust_zscore, wilson_ci, auroc, json_safe
    store.py           ActivationStore: per-neuron statistics and top-k contexts for both poles
    testing.py         tiny_model (11 dense families), tiny_looped_model, tiny_hybrid_model, tiny_moe_model,
                       tiny_transplant_pair, byte tokenizer
  analysis/
    __init__.py        module index
    audit.py           parse_recipe, audit_recipe (4 axes, prompt bootstrap CIs, Holm p-values), heldout_passages
    causal.py          ablation_test (exchangeable own-top-K null), steer
    compare.py         compare_runs, RunComparison (exact reproducibility, setting/verdict/metric diffs)
    erasure.py         extract_concept_direction, causal_erasure_test (Haar orthogonal null), compile_erasure,
                       erasure_equality_check
    features/          SAE falsification, 4-axis LRH, FastICA & basis showdown (5 modules):
      __init__.py      public re-exports
      sae.py           SAEWeights / load_sae / save_sae / tiny_sae (safetensors only), sae_ablate_residual, audit_sae_feature
      lrh.py           LRH_PRESETS, get_lrh_preset, audit_linear_representation (4-axis LRH)
      ica.py           FastICAResult, fit_fastica (pure-NumPy float64)
      compare.py       BasisScoreEntry, BasisShowdownResult, compare_concept_bases (Probe / MLP / ICA / SAE)
    geometry.py        debiased_linear_cka (Song et al. unbiased HSIC), layer_spectral_profile (effective/stable rank,
                       participation ratio, O(Nd) anisotropy), representation_alignment_matrix, fit_tuned_lens,
                       evaluate_tuned_lens (closed-form primal/dual ridge)
    hybrid.py          clone_recurrent_cache, splice_recurrent_state, isolate_state_delta, audit_state_transfer
                       (norm-matched scaled placebos & Haar nulls), audit_residual_lanes (multi-lane necessity/sufficiency)
    interactions.py    find_coupled_pairs, measure_pair_synergy, decompose_persona_vector, privilege_gate
    looped.py          record_loop_visits, audit_loop_persistence (pre-visit causality barrier & Haar nulls),
                       lorentz_boost_residual, compare_loop_steering_geometries (Euclidean vs Lorentz Pareto)
    moe.py             audit_moe_routing (entropy, Gini/CV, router logit lens), audit_moe_experts (random &
                       frequency-matched nulls, reversible compiled W_down zeroing parity)
    oscilloscope.py    inspect_neuron_oscilloscope, gate/up selectivity, unembedding meter, logit_lens
    patching/          head verification, DLA, patching, AtP, circuits & mediators (9 modules):
      __init__.py      public re-exports
      presets.py       PATCHING_PRESETS, get_patching_preset, resolve_target_foil_ids
      compile.py       compile_head_edit, head_equality_check (o_proj parity)
      dla.py           direct_logit_attribution, frozen-norm linearization
      cache.py         counterfactual run caching, unit patching, deduplication, null samplers
      activation.py    activation_patching (split train/eval & exploratory)
      atp.py           attribution_patching (zero-param-grad AtP + causal faithfulness check)
      circuit.py       discover_and_verify_circuit (disjoint EVAL + dual circuit/token nulls)
      mediators.py     mediator_interaction_audit (joint vs marginals & backup-head matrix)
    phase.py           sweep_dose_phase (p_sweep, Holm, JS), sweep_pair_landscape (p_grid, Holm)
    procrustes.py      fit_orthogonal_procrustes (minimum-norm polar completion), evaluate_procrustes,
                       layerwise_procrustes_profile (drift-permutation null + Holm)
    report.py          render_markdown_report (HTML-escaped), render_html_report (zero-external-asset HTML5, CSP meta)
    scan.py            scan_weight_neurons (zero forwards), scan_contrastive_neurons (train/eval + Holm),
                       scan_activation_outliers (pos-0 sinks, heavy-tail, dead neurons)
    trajectory.py      trace_logit_trajectory, compare_steered_trajectory (causality barrier), token_logit_lens_grid,
                       trace_tuned_lens_trajectory
    transplant.py      summarize_weight_diff, patch_weights, full_weights_sha256, TransplantScorer,
                       audit_transplant (components, norm-matched SwiGLU, quartiles, layer profile, synergy,
                       Procrustes, neuron nulls, recruitment), audit_transplant_chain, CSV/Markdown exports
    verify.py          Procedure, compile_edit, compile_recipe, equality_check, recipe_equality_check,
                       run_procedure, run_recipe_procedure, weights_fingerprint
  web/
    __init__.py        package marker
    runner.py          21 verb specs -> CLI namespace, one worker thread, one-model cache, cooperative cancel
    server.py          loopback ThreadingHTTPServer: Host/Origin/token checks, strict CSP, JSON APIs, static files
    static/            index.html, app.css, charts.js, app.js (zero build step, zero external assets)
```

Dependencies point strictly one way: `web -> cli -> analysis -> core` (`cli` imports `web` only inside `assay serve`).
Inside `analysis/`, `audit` is the shared base (`interactions`, `phase`, `oscilloscope`, `transplant`, `scan`,
`erasure`, `trajectory`, `patching`, `features`, `geometry`, `hybrid`, `looped`, `moe` build on `audit` and `core`;
`report` and `compare` inspect serialized payloads via `core.prereg` and `core.stats`). `core/` never imports `analysis/`.

```text
  web (runner, server, static/)
   │
   ▼
  cli (25 top-level / 29 subcommands, strict JSON, exit 0/1/2)
   │
   ▼
  analysis (audit, causal, phase, interactions, oscilloscope, verify, transplant, procrustes,
            scan, erasure, trajectory, patching, features, geometry, hybrid, looped, moe, report, compare)
   │
   ▼
  core (model, registry, hooks, engine, norms, stats, prereg, controls, corpus, store, ram, testing)
```

## The workbench (`assay.web`)

The workbench runs entirely on the Python standard library and listens on loopback only (`127.0.0.1`, `::1`, or
`localhost`).

### Job execution & security hooks

A job request is `POST /api/run` with `{"verb": "...", "params": {...}}` across 21 supported verbs (`transplant`,
`audit`, `ablate`, `steer`, `phase_curve`, `phase_landscape`, `interactions_coupled`, `interactions_synergy`,
`decompose`, `oscilloscope`, `verify`, `scan`, `erase`, `trajectory`, `patch`, `features`, `geometry`, `hybrid`,
`loop`, `moe`, `info`).
`web.runner.build_namespace` parses a placeholder command with the CLI's own parser, then converts each parameter using
the matching `argparse` action so types, ranges, choices and defaults have one single source of truth. No argument
string is ever assembled from request data, and file path flags (`--pos-file`, `--neg-file`, `--roles-json`,
`--prompts-json`, `--sae`, `--out`) are never accepted over HTTP.

The worker thread invokes the CLI command function with five optional namespace hooks (never set by the CLI):

- `model_provider`: serves the loaded model or Base + Target pair from the one-slot cache;
- `result_sink`: captures the strict JSON payload instead of printing;
- `warn_sink`: routes warnings to the job log;
- `inline_roles`: inline role/prompt dicts for `decompose` instead of disk files;
- `inline_contrast`: inline `(pos_texts, neg_texts)` pairs for `scan`, `erase`, and `features` instead of disk files
  (plus boolean `use_tiny_sae` for synthetic SAE runs on `features`).

Cancellation and the forward-pass counter run as forward pre-hooks, removed in `finally`. After a cancelled, failed, or
non-zero-exit job, the cached model is evicted and never reused.

### HTTP API surface

| method & path | purpose | guards |
|---|---|---|
| `GET /`, `GET /static/<allowlisted>` | static SPA (`index.html`, `app.css`, `charts.js`, `app.js`) | `Host`, strict allowlist, CSP |
| `GET /api/session` | per-process token, version, registered families, defaults, preloaded runs | `Host`, `Origin`/`Sec-Fetch-Site` |
| `GET /api/health` | loopback status (`ok`, `version`, `uptime_seconds`, `queued`, `running`) | `Host`, `Origin`/`Sec-Fetch-Site` |
| `GET /api/jobs`, `GET /api/jobs/<16-hex>` | job list and job detail/result | `Host`, `Origin`/`Sec-Fetch-Site` |
| `POST /api/run` | validate and enqueue one model job (2 MiB cap, max 4 queued) | `Host`, `Origin`, `X-Assay-Token`, strict JSON |
| `POST /api/jobs/<16-hex>/cancel` | cancel queued or running job cooperatively | `Host`, `Origin`, `X-Assay-Token` |
| `POST /api/inspect-json` | sanitize legacy JSON with bare `NaN`/`Infinity` to strict RFC 8259 JSON (16 MiB cap) | `Host`, `Origin`, `X-Assay-Token` |
| `POST /api/compare` | side-by-side comparison of two job IDs or raw JSON objects (16 MiB cap, never reads paths) | `Host`, `Origin`, `X-Assay-Token`, strict JSON |
| `POST /api/report` | Markdown (`md`) or standalone HTML (`html`) export from a job ID or JSON object (16 MiB cap) | `Host`, `Origin`, `X-Assay-Token`, strict JSON |

The frontend (`charts.js`, `app.js`) builds every view as pure DOM and SVG (`document.createElement` /
`createElementNS`, `textContent` only), never uses `innerHTML` or inline styles, exports standalone `.svg` charts via
`XMLSerializer`, and supports Markdown/HTML report downloads and side-by-side run comparison.

## Core API

```python
import assay

h = assay.load_model("Qwen/Qwen3-0.6B", device="cpu", dtype="auto")   # or a local directory / HF URL
h.model, h.tokenizer, h.name, h.family, h.n_layers, h.d_model, h.d_mlp, h.vocab_size, h.dtype, h.device
h.tokenize(texts)                        # right-padded BatchEncoding on h.device
h.forward(texts)                         # logits [batch, seq, vocab], no grad
h.generate(texts, max_new_tokens=32)     # greedy; active interventions apply
h.unembed(vec)                           # final norm + lm_head (+ softcap)
h.w_in(layer)                            # (W_gate [d_mlp, d_model] or None, W_up [d_mlp, d_model])
h.w_out(layer)                           # W_down [d_model, d_mlp]

acts = assay.record(h, texts, layers=[16])                            # {layer: [B, T, d_mlp]}
resids = assay.record_residual(h, texts, layers=[16], skip_bos=True)  # {layer: [B, T, d_model]}
with assay.intervene(h, assay.Intervention(16, 570, "add", 1.3)):     # add | mul | clamp | mean
    logits = h.forward(texts)
with assay.intervene(h, assay.ResidProjectOut(16, unit_u, strength=1.0)):
    logits = h.forward(texts)
```

`load_model` refuses checkpoints whose weights do not cover every layer declared in `config.json` ("refusing to run on
random weights"). Under `dtype="auto"`, it selects `float32` if that fits within 60% of the RAM budget and `bfloat16`
otherwise.

## The forward engine (`core/engine.py`)

Every null-calibrated instrument compares one edit against many controls on the same batch:

1. **Prefix cache.** Layers below the first edited layer see no edit. They run once and are replayed (explicitly
   refused on looped transformers where `loop_steps > 1`).
2. **Condition batching.** `ConditionRunner` stacks `K` conditions as a `[K*B, T]` batch, each adding its own
   activation shift at `down_proj` input using the exact arithmetic of `intervene()`.
3. **Selected rows only.** `forward_selected_hidden` stops after the last decoder layer and keeps only scored rows
   (`[K, N_sel, d_model]`).
4. **Chunked unembedding.** `unembed_rows`, `score_kl_loss`, `score_prompt_stats`, `TransplantScorer`, `erasure`, and
   `trajectory` unembed `chunk_rows` rows at a time (default 64). Peak transient logit memory stays near
   `2 * chunk_rows * V` floats regardless of `K` or `N_sel`.

## Caches and environment

| variable | default | used for |
|---|---|---|
| `ASSAY_HF_HOME` | `HF_HOME`, else `./hf-cache` if it exists, else Hugging Face default | model downloads (`cache_dir`; `HF_HOME` is never mutated) |
| `ASSAY_CACHE_DIR` | `~/.cache/assay` | residual-norm calibration (`resid_norms/`), FineWeb samples (`corpus/`) |
| `ASSAY_RAM_GB` | detected | RAM budget behind `dtype="auto"` |
| `ASSAY_DEBUG` | unset | CLI re-raises exceptions with tracebacks |

Inspect or clean `ASSAY_CACHE_DIR` with `assay doctor` and `assay cache status | clear --yes`. Tiny models (`tiny-*`)
are cached only in memory.

## Invariants

All invariants below are enforced by automated offline tests in `tests/`:

- **Hooks equal weight edits.** Single-layer (`equality_check`), multi-layer recipe (`recipe_equality_check`),
  and attention-head zeroing/scaling (`head_equality_check` and
  `discover_and_verify_circuit(..., compile_check=True)`) compiled edits match hooked forwards within
  `verify.tolerance` across both `nn.Linear` and GPT-2 `Conv1D` layouts, and raw weight SHA-256 fingerprints match
  bit-for-bit before and after. Directional erasure (`erasure_equality_check`) orthogonalizes layer `L`'s `down_proj`
  MLP write and satisfies raw-logit `verify.tolerance` in `float32`/`float64`, while satisfying distributional parity
  (`distribution_equal`: `mlp_hook_kl <= 0.01` and `>= 98%` write-leakage drop) and bit-for-bit restoration in
  `bfloat16`.
- **Exact DLA, error-term-preserving SAE ablation, debiased CKA & closed-form Tuned Lens.** `direct_logit_attribution`
  reconstructs exact `logit[target] - logit[foil]` to float precision; `sae_ablate_residual` satisfies exact error-term
  identity `x_hat(z) + e == x` with zero drift when no feature is ablated; `debiased_linear_cka` eliminates finite-sample
  `N < d` inflation and is invariant to orthogonal rotations and isotropic scaling; `fit_tuned_lens` primal and dual
  ridge solvers agree to `< 1e-11` in float64 with strict disjoint TRAIN/EVAL separation.
- **Batching and chunking are exact.** The batched, chunked engine matches naive `intervene()` to `< 1e-11` in
  `float64` across `qwen3`, `llama`, `gpt2`, and `gemma2`, and matches itself across `chunk_rows` and
  `condition_batch_size` to `< 1e-12`.
- **Causality barrier.** On `compare_steered_trajectory`, every layer strictly below `min(recipe.layers)` has exact
  zero KL and zero residual difference.
- **Calibration and evaluation text are disjoint** by slot across every seed. Train/eval splits in `scan`, `erasure`,
  and `procrustes` run separate forward passes with SHA-256 split digests and zero leakage.
- **Transplants are reversible and exact.** `patch_weights` restores original storage (`data_ptr()` included) in
  `finally`; `full_weights_sha256` of Base and Target match before and after every audit.
- **Procrustes minimum-norm completion.** `fit_orthogonal_procrustes` produces the minimum-norm orthogonal completion
  minimizing `||Q - I_d||_F` even when `N < d` (unique whenever `U_2^T V_2` is nonsingular, which holds in general
  position), invariant to subspace representation.
- **One conservative p-value estimator.** Every empirical p-value comes from `stats.empirical_p_upper` / `_lower` /
  `_two_sided` with `TIE_TOL = 1e-12`; multiple tests carry Holm-Bonferroni or Benjamini-Hochberg adjustments.
- **Pre-registration integrity.** Loading a saved `PreregSpec` requires a lowercase 64-hex `spec_sha256` matching the
  canonical fields and rejects unknown or edited derived fields (tamper-evident once `spec_sha256` is committed
  externally); `provenance_receipt` detects verb, model, recipe, seed, control-budget, prompt, and threshold deviations.
- **Strict output & security boundaries.** Strict RFC 8259 JSON (`allow_nan=False`), zero tracebacks on CLI/HTTP
  errors, `trust_remote_code=False` and safetensors-only by default, strict CSP with zero inline scripts/styles or
  external resources in the workbench, and zero telemetry (`HF_HUB_OFFLINE=1` across the entire test suite).

## Supported model families

| family | Hugging Face `model_type` | offline tiny fixture | notes |
|---|---|---|---|
| `qwen3` | `qwen3` | `tiny_model("qwen3")` | default model `Qwen/Qwen3-0.6B`; no BOS token |
| `qwen3_5` | `qwen3_5`, `qwen3_5_text` | `tiny_model("qwen3_5")` | requires `transformers>=5.2` |
| `qwen2` | `qwen2` | `tiny_model("qwen2")` | Llama-style SwiGLU path |
| `llama` | `llama` | `tiny_model("llama")` | standard RMSNorm + SwiGLU |
| `mistral` | `mistral` | `tiny_model("mistral")` | standard RMSNorm + SwiGLU |
| `olmo` | `olmo`, `olmo2`, `olmo3` | `tiny_model("olmo")` | OLMo2/3 include a post-MLP norm |
| `gemma` | `gemma` | `tiny_model("gemma")` | gated GELU MLP |
| `gemma2` | `gemma2` | `tiny_model("gemma2")` | post-MLP norm; logit softcap |
| `gemma3` | `gemma3`, `gemma3_text` | `tiny_model("gemma3")` | post-MLP norm |
| `gpt2` | `gpt2` | `tiny_model("gpt2")` | `Conv1D` weights; non-gated MLP |
| `gpt_neox` | `gpt_neox` (Pythia) | `tiny_model("gpt_neox")` | non-gated MLP; parallel residual |
| `ouro` | `ouro` (looped transformer) | `tiny_looped_model()` | native recurrent-depth (`total_ut_steps > 1`) or wrapper-looped blocks; `assay loop` & `transplant --ut-step` |
| `hybrid` | `hybrid` (linear-recurrent + sparse attn); plus HF `qwen3_5`, `jamba`, `falcon_h1`, `mamba`, `mamba2` caches | `tiny_hybrid_model()` | recurrent-state splicing (`HybridRecurrentCache`, HF `DynamicCache` with `LinearAttentionLayer`, legacy `ssm_states`) & multi-lane (`hc_count >= 2` with `lane_gate` modules) via `assay hybrid` |
| `moe` | `moe`, `qwen2_moe`, `qwen3_moe`, `mixtral`, `olmoe`, `deepseek_v2`/`v3` | `tiny_moe_model()` | top-k routed MoE diagnostics & knockout across both `nn.ModuleList` and `transformers >= 5.2` packed 3D-tensor `Experts` via `assay moe` |

Dense recipe strings (`assay audit`, `parse_recipe`) reject routed expert terms (`L0E2N3`) explicitly; use `assay moe` for routed Mixture-of-Experts auditing.

## Adding a model family

Register a `FamilySpec` in `core/registry.py`, or call `register_family` from your own code. Name the attribute paths
for decoder layers, MLP projections, final norm, embeddings, and `lm_head`, plus flags for gating, Conv1D layout,
post-MLP norm, parallel residual, and recurrent `loop_steps`. Then add a tiny fixture to `core/testing.py` and include
the family in `tests/test_assay_depth.py`.
