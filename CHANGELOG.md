# Changelog

All notable changes to **Assay** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
contain breaking changes. Entries before 0.4.0 describe the earlier `neutrox` package.

## [Unreleased]

### Added

- `assay serve` / `assay ui`: a local web workbench (`assay.web`) for every analysis command, with a one-at-a-time job
  queue, cancellation, a one-model cache, SVG charts of every `--json` output, saved-file viewing, `--preload` and JSON
  export. Standard library only, no build step and no external assets. Loopback only, with `Host`, `Origin` and token
  checks and a strict content security policy; it is not a boundary between users of one machine.
- `assay transplant` / `assay.audit_transplant` (`assay.analysis.transplant`): Base -> Target weight diff per
  component, layer and neuron; sufficiency (Base + dW) and necessity (Target - dW) transplants of components,
  norm-matched SwiGLU channels and depth quartiles; top-k% neuron transplants against random-subset and
  permuted-index nulls; dormant-vs-active recruitment; reversible `patch_weights` and `full_weights_sha256`
  bit-for-bit restoration checks. `--target` checkpoint or `--adapter` LoRA; `--tiny` uses `tiny_transplant_pair`.
- Looped-transformer support in `assay.core.registry` (`ouro` family, `Adapter.loop_steps`) and `assay.core.engine`
  (`ut_step` multi-pass capture, prefix-cache refusal on looped models), exposed via `assay transplant --ut-step`.
  Single-pass verbs refuse looped models explicitly instead of silently stopping on pass 1.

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

- The Python package `neutrox` is now `assay`, and `src/assay/` is 22 modules (`core/` and `analysis/`; see
  `ARCHITECTURE.md`). The `neutrox` CLI entry point is gone.
- Environment variables are `ASSAY_CACHE_DIR`, `ASSAY_HF_HOME`, `ASSAY_RAM_GB` and `ASSAY_DEBUG`.
- CLI errors from malformed recipes, neuron references and landscape or synergy terms are reported as
  `assay <command>: ...` with exit code 2. Layer and neuron indices out of range also exit 2.
- `wilson_ci` returns exactly 0 and 1 at the edges (`k = 0`, `k = n`).
- README, ARCHITECTURE, SECURITY, CITATION, CI and setup scripts were rewritten for the new layout. CI runs ruff on
  `src tests scripts` and pytest on Python 3.11 and 3.12.

### Removed

- The Gradio app, the research blog and site, receipt cards, the Inkling-2-Mini atlas, MoE support, the
  pre-registration, scan and automation subsystems, the research radar, and their tests and documents. Routed-MoE
  recipes are now rejected with an error.
- The unreleased WSP clinic (`wsp-audit`) and its results, which never shipped in a release.

## [0.3.0] - 2026-11-25

### Added

- **Assay by Neutrox** identity, `assay` CLI entry point (alongside `neutrox`), hero banner
  (`docs/img/assay_hero_banner.png` / `.svg`), brand generator script (`scripts/generate_brand_graphics.py`), and the
  white-and-cobalt Swiss **Neutrox** research blog under `site/`.
- **Inkling-2-Mini Weight-Space Neuron Atlas** (`neutrox.analysis.inkling2`, `scripts/build_inkling2_atlas.py`):
  HTTP Range streaming over the pinned `thinkingmachines/Inkling-2-Mini` safetensors file (`ed40e7da`, `230.4 s`,
  `3.3 GB` peak RAM); exact MXFP8 (`L20–L23`) and NVFP4 (`L0–L19`) dequantisers (scale-chain RMS parity `0.999978`)
  with live build-time checks of `w13` gate/up layout, NVFP4 nibble order, and tokenizer probes; exact 200,058-token
  embedding and unembedding lenses; Gram-matrix unembedding energy `eta_U^wt` and layer percentiles across 1,916,928
  scanned neurons in 13 layers; loop-controller, attention-sink, and `attn_res` alignments; 512 random same-layer
  controls per layer; and a seeded 2-D map of all 3,072 MoE routers plus 2,223 profiled neurons
  (`src/neutrox/app/data/inkling2_mini_atlas.json`, `docs/app/INKLING2_MINI_ATLAS.md`; `--tiny` offline build ~1 s).
- **Neuron Atlas tab** (`app/atlas_tab.py`, `app/atlas_assets/atlas.js` / `atlas.css`, `tests/test_atlas_tab.py`):
  zoomable HiDPI vanilla Canvas/SVG/JS map (no CDN, `1.92 MB` compact payload) with live search over tokens, IDs,
  archetypes, and categories (exact Python/JS parity), point-type and zone filters, 7 colour modes, hover tooltip,
  click inspector with lenses and null strip, flagged rare-glyph / CJK-extension region labels (`8/20`, `5` CJK-ext),
  three-chart architecture anatomy strip, 24-card featured showcase, and one-click `atlas_node` receipt cards.
- **Verified 32-node exploratory GPU activation overlay** (`notebooks/inkling2_mini_gpu_activations.ipynb`,
  `src/neutrox/app/data/inkling2_mini_activations_overlay.json`, schema `neutrox.inkling2_overlay/1`, checked by
  `atlas_tab.validate_overlay`): requires at least 48 GB of VRAM (`bf16` weights take ~39 GiB and OOM on 40 GB A100;
  verified on 96 GB Blackwell / A100-80GB / H100 class GPUs). Expert-formula reconstruction relative error `0.00315`
  (< 5% gate). Records top-activating windows on 24 multilingual probe sentences (494 tokens), 3-pass looped-core
  (`L6–L17`) trajectories, and own-top-`k` zero-ablations against 19 active same-layer controls, labelled
  `GPU OVERLAY · EXPLORATORY` in the inspector.
- **Phase** tab and `assay phase curve|landscape`: recipe dose-response curves against norm-matched rotated mixtures
  (median, IQR, min/max, perplexity ratio, entropy change, flip pins) with unit-dose regime reading, pole-aware OOD
  bands, and leave-one-out max-statistic `p_sweep`; 2D pair dose landscapes with family-wise `p_grid` and perplexity
  walls.
- **Oscilloscope** tab and `assay oscilloscope`: per-neuron gate, up, and product traces (verified to reconstruct
  `act_fn(gate) * up`), mean-freeze gate/up selectivity, norm-folded weight neighbours, radial-projected unembedding
  energy `eta_U` with layer percentile, and a circuit walker (hop, step back, zero-ablation link test).
- **Receipt cards** (`--card`, `--card-theme`, `--card-png`, and `scripts/build_inkling2_atlas.py --inspect ID`):
  standalone `1200×675` SVG (light and dark) and `2400×1350` PNG cards across Audit, Synergy, Decompose, Phase,
  Oscilloscope, and `atlas_node` specimens, pinning model revision, quantization, build commit, null distribution, and
  the shell-quoted reproduce command.
- **Strange neurons & Clinic visuals (from v0.2.5):** `scripts/discover_strange_neurons.py` (including `--only
  SPECIMEN_ID`), committed `Qwen/Qwen3-0.6B` catalog (`src/neutrox/app/data/strange_neurons.json`,
  `docs/app/STRANGE_NEURONS.md`), inline light/dark SVG cards (`neutrox.app.viz`), **Models / Hub** tab (Safetensors
  with RAM fit and offline cache detection, plus allowlisted GGUF downloads), `scripts/showcase_v03_qwen3.py`,
  `scripts/capture_screenshots.py`, `scripts/export_public_release.py`, `--dtype auto`, and cgroup-aware RAM detection
  (`neutrox.core.ram`).
- Atlas screenshots (`docs/img/v030_atlas_light.png`, `docs/img/v030_atlas_dark.png`) and dark receipt PNGs
  (`docs/img/v030_receipt_{L23E85N492,L11E61N796,L23E123N853}_dark.png`).

### Changed

- **Statistics & falsification bars:** exchangeable own-top-`k` ablation null for strange-neurons confirmation
  (`beats_controls_heldout`; legacy v0.2.5 `confirmed_heldout` renders as neutral `Superseded (v0.2.5 null)`), 5-sigma
  dual-pole gates with separate held-out balance, pre-specified entropy candidates with write-matched controls, robust
  median/MAD coupling z-scores, potency-normalised synergy `max(KL_A, 1e-4) * max(KL_B, 1e-4)` at unsaturated doses,
  and a three-part privilege gate with logit-cosine scoring for persona decomposition.
- **Navigation & UI polish:** **Neuron Atlas** promoted to second tab; **Strange neurons** moved inside **Lab bench**;
  single-purpose lab instruments consolidated under **Lab bench**; `Lab.switch(dtype=...)` frees prior weights before
  reloading; KL directions labelled per instrument and documented in `ARCHITECTURE.md`.
- **Public demo & caching:** unified `public_guard` bounds every callback with per-visitor state and a shared model
  queue; importing `neutrox` no longer mutates `HF_HOME` (resolves `NEUTROX_HF_HOME`, `HF_HOME`, `./hf-cache`, or HF
  default via explicit `cache_dir`).
- **Packaging:** `readme = "README.md"`, `huggingface_hub>=0.24`, `gradio>=6.0` for `[app]`, `ruff>=0.8` for `[dev]`.

### Security

- `radar.http`: restricts initial requests and redirects to `http(s)`, caps responses at 10 MB, and rejects XML
  `DOCTYPE` / entity declarations in UTF-8, UTF-16, and UTF-32.
- `explainer.is_local`: `http(s)` only; blocks link-local (`169.254.169.254`), unspecified, multicast, and
  `fd00:ec2::254` addresses; escapes passage text inside `<passages>`.
- Receipt SVGs: escaped and defused text, content-scoped pattern IDs, and pre-save ban-list validation.
- Model Hub retains standalone `chat_template.jinja` files and confines GGUF downloads to `runs/models/gguf/`.

### Fixed

- Context tokens in the strange-neurons catalog decode whole UTF-8 characters (avoiding split-byte U+FFFD on
  Devanagari/CJK tokens) and delimit peaks with `⟦ ⟧`.
- Position-0 massive-activation neurons below the `1e-6` body median floor record `body_median_at_floor` instead of
  inflated ratios.

## [0.2.0] - 2026-11-19

### Added

- Recipe auditor (`neutrox.analysis.audit`): unified parser for Neutrox (`L10 N7757 +1.3`), Neuronary multi-neuron
  (`L13N7956-1.0 L14N8949+1.0`), MoE (`L12E12N1234+0.6`), and local JSON recipes (URLs refused); four null-calibrated
  axes (natural non-BOS peak, 19 random same-layer neurons, 19 norm-matched rotated mixtures, prefix-only vs
  generation-only split).
- Neuron interactions (`neutrox.analysis.interactions`): norm-folded weight coupling across all registered families,
  causal pairwise synergy against random pairs, persona-vector to sparse-neuron decomposition against a Haar-rotated
  basis with necessity check, and shared vs role-specific splits.
- Route-conditioned MoE expert-neuron doses (`neutrox.analysis.moe_dose`) for OLMoE and Qwen3.5-MoE, plus offline
  `tiny_moe_model` test fixtures.
- Core `PositionGate` (`all_tokens`, `prefix_only`, `generation_only`) with recorded prompt lengths; **Audit**,
  **Interactions**, and **Decompose** UI tabs and CLI subcommands (`--json`, `--out`, exit 2 on invalid input).

### Changed

- `decompose_persona_vector` captures per-token post-MLP-norm residual writes before averaging so per-neuron
  attributions sum exactly to the MLP share across all six checked families.
- Pair synergy requires both raw and potency-normalised interaction `p <= alpha`; controls spawn via `SeedSequence`.
- Parsers bound neuron ranges before expansion, enforce linear-time ASCII regexes, and reject JSON deeper than 64.
- Zero telemetry enforced (`GRADIO_ANALYTICS_ENABLED=False`, `analytics_enabled=False`); every `runs/*.jsonl` record
  logs git `commit` and `seed`; `NEUTROX_PUBLIC=1` writes nothing from any screen.

### Fixed

- `tests/test_launchers.py` handles Git Bash path comparison and skips non-functional WSL `bash` stubs; activation
  store float32 batch-order rounding tolerance added.

### Earlier foundation (before v0.2.0)

- Core model registry (Qwen3, Qwen3.5, Qwen2, Llama, Mistral, Gemma 1–3, GPT-2, Pythia, OLMo), `down_proj` hooks
  numerically equal to weight edits, calibrated median residual-norm dose units, corpora, activation store, partial
  loaders, and random-weight control models.
- Analysis & experiments: hybrid blind quiz, ablation vs 19 controls, dose sweeps, weight wiring, contrast finder,
  attribution patching, E3 band quiz, E7 cross-model matching, pre-registration freeze/verify with tamper detection,
  E1–E7 board, neuron cards, local explainer loop, research radar, HTTP-range safetensors reader with NVFP4/MXFP8
  decoders, Gradio clinic screens (Rounds, Patients, Check a neuron, Procedures, Surgery, Case notes, Journal club,
  Residency), Spaces bundle, installers, and CPU CI on Python 3.11/3.12.
