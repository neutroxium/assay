# Assay Python API Reference

`import assay` loads submodules lazily via `__getattr__`, so importing the top-level package stays fast until a symbol is accessed.
Every public name below is listed in `assay.__all__` (190 symbols total) and can be imported directly from `assay` or from its defining submodule.

## Recommended Entry Points

Start here for standard workflows. Every causal entry point accepts `seed` and null-budget parameters (`n_controls`, `n_mixtures`, or `n_perm`) and returns a JSON-serializable dataclass (via `.to_dict()`).

| Symbol & signature | Purpose |
|---|---|
| `assay.load_model(name_or_path, device=..., dtype=..., trust_remote_code=..., tokenizer=..., ...)` | Load a Hugging Face ID, URL, or local checkpoint into a `ModelHandle` (safetensors-only by default). |
| `assay.wrap_model(model, tokenizer, name=..., family=..., device=..., ...)` | Wrap an in-memory PyTorch causal LM and tokenizer in a `ModelHandle`. |
| `assay.tiny_model(family=..., seed=..., dtype=..., n_layers=..., d_model=..., ...)` | Build a deterministic random-weight tiny model offline across 11 supported families. |
| `assay.PreregSpec(verb, model, model_revision=..., recipe=..., prompts=..., ...)` | Freeze verb, mode, model, revision, prompts, thresholds, controls, and seed under canonical `spec_sha256`. |
| `assay.verify_result_against_prereg(result, prereg)` | Verify a saved `assay --json` result or dict against a frozen `PreregSpec`. |
| `assay.provenance_receipt(prereg_path, result_path)` | Produce a deterministic SHA-256 provenance receipt binding a pre-registration file and result JSON. |
| `assay.assess_holm_power(m_tests, min_n_null, alpha=...)` | Check whether an `m_tests`-test Holm-Bonferroni family can reach `alpha` with `min_n_null` draws. |
| `assay.audit_recipe(h, recipe, prompts=..., eval_texts=..., calib_texts=..., ...)` | Run the 4-axis MLP neuron recipe audit (OOD range, random neurons, Haar mixtures, position split, 5-test joint Holm). |
| `assay.ablation_test(h, texts, layer, neuron, n_controls=..., ...)` | Test single-neuron ablation against matched random same-layer controls (exchangeable own-top-K null). |
| `assay.sweep_dose_phase(h, recipe, scales=..., prompts=..., eval_texts=..., ...)` | Sweep a recipe over signed dose multipliers against a rotated-mixture null envelope (`p_sweep`, Holm). |
| `assay.audit_transplant(h_base, h_target, target_prompts=..., prompt_domains=..., base_texts=..., ...)` | Diff Base vs Target weights and score component, norm-matched SwiGLU, quartile, layer, neuron, and Procrustes transplants. |
| `assay.scan_contrastive_neurons(h, pos_texts=..., neg_texts=..., layers=..., k=..., ...)` | Discover candidate neurons on a disjoint TRAIN/EVAL split with shared-permutation Holm calibration. |
| `assay.extract_concept_direction(h, pos_texts=..., neg_texts=..., layer=..., position=..., ...)` | Extract a residual-stream concept direction on TRAIN and score held-out separation on disjoint EVAL. |
| `assay.causal_erasure_test(h, direction, layer=..., target_texts=..., collateral_texts=..., ...)` | Project out a concept direction and compare target/collateral KL and selectivity against Haar-orthogonal nulls. |
| `assay.direct_logit_attribution(h, prompts, targets, foils, top_k=..., ...)` | Exact Direct Logit Attribution decomposing `logit[target] - logit[foil]` across embed, heads, MLPs, and biases. |
| `assay.activation_patching(h, clean_prompts, corrupt_prompts, target_tokens, foil_tokens, ...)` | Null-calibrated counterfactual denoising/noising activation patching over heads, MLPs, or residual layers. |
| `assay.discover_and_verify_circuit(h, clean_prompts, corrupt_prompts, target_tokens, foil_tokens, ...)` | Discover top-`k` attention heads on TRAIN and verify sufficiency, necessity, dual nulls, and optional `o_proj` parity on EVAL. |
| `assay.audit_linear_representation(h, layer, preset=..., pos_texts=..., neg_texts=..., ...)` | Decouple Read, Erase, Steer, and Cross-Template axes for a linear concept direction with `lrh_dissociation`. |
| `assay.audit_sae_feature(h, sae, feature_idx, target_texts, collateral_texts=..., ...)` | Run a 5-axis falsification audit of a pure-safetensors SAE feature with error-term-preserving ablation. |
| `assay.compare_concept_bases(h, layer, sae=..., preset=..., pos_texts=..., ...)` | Compare Linear Probe, Native MLP Neuron, FastICA, and optional SAE on one shared TRAIN/EVAL split. |
| `assay.evaluate_tuned_lens(h, train_texts=..., eval_texts=..., layers=..., ridge_alpha=..., ...)` | Fit closed-form ridge Tuned Lens on TRAIN and evaluate KL reduction vs raw logit lens on disjoint EVAL. |
| `assay.audit_state_transfer(h, donor_prefixes=..., clean_prefixes=..., suffixes=..., *, neutral_prefixes=..., layers=..., ...)` | Audit causal recurrent-state transfer against norm-matched scaled neutral placebos and Haar-random state nulls. |
| `assay.audit_residual_lanes(h, prompts=..., *, target_lanes=..., layers=..., include_readout=..., n_controls=..., ...)` | Audit multi-lane residual streams (`hc_count > 1`) for lane necessity and sufficiency against matched nulls. |
| `assay.audit_loop_persistence(h, intervention, prompts=..., *, loop_steps=..., n_controls=..., ...)` | Measure single-visit causal persistence across recurrent passes with pre-visit hook-isolation check and Haar nulls. |
| `assay.compare_loop_steering_geometries(h, direction, prompts=..., *, visit=..., doses=..., target_token_id=..., foil_token_id=..., ...)` | Compare exact per-token norm-matched Euclidean additive vs Lorentz-boost steering against Haar controls. |
| `assay.audit_moe_routing(h, texts=..., *, layers=...)` | Compute per-layer MoE routing entropy, effective expert count, load-balance Gini/CV, router top-1/top-2 margins, pre-norm residual correlations, and exact router logit-lens metrics. |
| `assay.audit_moe_experts(h, layer, experts, prompts=..., *, n_controls=..., compile_check=..., ...)` | Run null-calibrated causal MoE expert knockout vs exchangeable non-target random & frequency-matched expert subsets with optional `W_down` compile check. |
| `assay.render_html_report(result, title=...)` | Render any saved `assay --json` output to standalone zero-script HTML5 with strict CSP. |

## Full Public API by Module

All symbols exported in `assay.__all__`, grouped by their defining module.

### Package metadata

| Symbol | Kind | Summary |
|---|---|---|
| `__version__` | constant | Installed Assay version string (`'0.7.0'`). |

### Model loading, wrapping & LoRA merging (`assay.core.model`)

| Symbol | Kind | Summary |
|---|---|---|
| `load_model` | function | Load a causal LM (hub id, `https://huggingface.co/...` URL or local directory) as a `ModelHandle`. |
| `wrap_model` | function | Wrap an already-built causal LM (e.g. your own fine-tune in memory) in a `ModelHandle`. |
| `apply_lora_adapter` | function | Merge a PEFT LoRA adapter into `h`'s weights in place: `W += scale * (B @ A)` per targeted module. |
| `ModelHandle` | class | A loaded causal LM plus everything assay needs to poke at its neurons. |

### Offline tiny model fixtures (`assay.core.testing`)

| Symbol | Kind | Summary |
|---|---|---|
| `tiny_model` | function | Deterministic random-weight tiny model of `family` wrapped in a ModelHandle. |
| `tiny_looped_model` | function | Deterministic Ouro-style looped causal LM (`n_layers` physical layers x `total_ut_steps` passes). |
| `tiny_hybrid_model` | function | Deterministic hybrid causal LM with linear-recurrent state layers, sparse attention, and multi-lane residuals. |
| `HybridRecurrentCache` | class | Mutable per-layer FP32 recurrent-state and KV cache for hybrid recurrent/attention models. |
| `tiny_moe_model` | function | Deterministic tiny top-k routed MoE causal LM (`num_experts=8`, `top_k=2`, SwiGLU experts + optional shared expert). |
| `tiny_transplant_pair` | function | A tiny Base model and a synthetic "fine-tuned" Target with a known, structured diff (no network). |

### Model-level control baselines (`assay.core.controls`)

| Symbol | Kind | Summary |
|---|---|---|
| `make_control` | function | A new handle whose transformer blocks have no learned structure (see module docstring). |

### Recording & intervention hooks (`assay.core.hooks`)

| Symbol | Kind | Summary |
|---|---|---|
| `record` | function | Record neuron activations (down_proj inputs). |
| `record_heads` | function | Capture exact `o_proj` pre-hook inputs reshaped to `[B, T, n_heads, head_dim]` on CPU. |
| `record_residual` | function | Hook-isolated capture of decoder layer residual outputs `[B, T, d_model]` (float32, CPU). |
| `intervene` | function | Context manager applying neuron, attention-head, and residual-stream edits. |
| `intervene_heads` | function | Context manager applying `HeadIntervention` (or `HeadRef`) edits; delegates to `intervene`. |
| `count_hooks` | function | Count all forward and backward PyTorch hooks currently registered on `target` (a ModelHandle or nn.Module). |
| `Intervention` | class | Edit neuron activation(s) at the down_proj input of `layer`. |
| `HeadIntervention` | class | Edit one attention head's activation slice at the `o_proj` input of `layer`. |
| `ResidAdd` | class | Add a vector to the residual stream after decoder layer `layer`. |
| `ResidProjectOut` | class | Project a direction `u = direction / \|\|direction\|\|` out of the residual stream after `layer`. |
| `PositionGate` | class | Gate an Intervention or ResidAdd by 0-based real-token ordinal r per sequence. |
| `NeuronRef` | class | Identity of one neuron pole: `NeuronRef(model, layer, neuron, pole)`. |
| `HeadRef` | class | Identity of one attention head: `HeadRef(model, layer, head)`. |

### Residual-norm dose calibration (`assay.core.norms`)

| Symbol | Kind | Summary |
|---|---|---|
| `residual_unit` | function | Median L2 norm of the residual stream after `layer` (dose unit for `add`/`ResidAdd`). |
| `residual_norms` | function | Median \|\|resid\|\| after each layer, float64 array `[n_layers]` (cached). |

### Text corpora & token windows (`assay.core.corpus`)

| Symbol | Kind | Summary |
|---|---|---|
| `Corpus` | class | An ordered list of documents. |

### Per-neuron activation summaries (`assay.core.store`)

| Symbol | Kind | Summary |
|---|---|---|
| `ActivationStore` | class | Per-neuron activation statistics and top-k contexts for a set of layers. |

### Chunked forward engine & divergences (`assay.core.engine`)

| Symbol | Kind | Summary |
|---|---|---|
| `ConditionRunner` | class | Clean and steered selected-position scores on one batch, `K` conditions per forward, prefix-cached. |
| `kl_rows` | function | Per-row `KL(P \|\| Q)` from log-probs `[..., V]` (clamped at 0). |
| `entropy_rows` | function | Per-row Shannon entropy (nats) from log-probs `[..., V]`, NaN-safe: `0 * log 0` counts as 0. |
| `jensen_shannon_rows` | function | Per-row Jensen-Shannon divergence (nats, in `[0, ln 2]`) from log-probs `[..., V]`. |
| `tv_distance_rows` | function | Per-row total variation distance `0.5 * \|\|P - Q\|\|_1` (in `[0, 1]`) from log-probs `[..., V]`. |
| `topk_overlap_rows` | function | Per-row Jaccard overlap `\|top_k(P) & top_k(Q)\| / \|top_k(P) \| top_k(Q)\|` in `[0, 1]`. |
| `rank_shift_rows` | function | Per-row 0-based rank of `P`'s greedy top-1 token inside `Q` (using `argmax` tie-breaking). |
| `top1_flip_rows` | function | Per-row boolean indicator of whether greedy top-1 differs between `P` and `Q`. |

### Null estimators, Holm/BH, power & CIs (`assay.core.stats`)

| Symbol | Kind | Summary |
|---|---|---|
| `empirical_p_upper` | function | Conservative upper-tail rank and p-value of `target` among `controls`. |
| `empirical_p_lower` | function | Conservative lower-tail rank and p-value of `target` among `controls`. |
| `empirical_p_two_sided` | function | Conservative equal-tailed two-sided rank and p-value of `target` among `controls`. |
| `holm_bonferroni` | function | Step-down Holm-Bonferroni FWER-adjusted p-values, preserving input order. |
| `assess_holm_power` | function | Assess whether an `m_tests`-test Holm-Bonferroni family can reach `alpha` with `min_n_null` null draws. |
| `benjamini_hochberg` | function | Step-up Benjamini-Hochberg FDR q-values, preserving input order. |
| `bootstrap_ci` | function | Deterministic percentile bootstrap `(1 - alpha)` confidence interval for `stat(values)`. |
| `bootstrap_diff_ci` | function | Deterministic percentile bootstrap `(1 - alpha)` CI for the difference between `a` and `b`. |
| `cohens_d` | function | Standardised mean difference `(mean(a) - mean(b)) / s_pooled` (unbiased pooled SD). |
| `cliffs_delta` | function | Non-parametric Cliff's delta in `[-1, 1]`: `P(a > b) - P(a < b) = 2 * auroc(a, b) - 1`. |
| `rankdata` | function | 1-based ranks with ties averaged (matches `scipy.stats.rankdata(..., method='average')`). |
| `spearman_rho` | function | Spearman rank correlation (average ranks for ties) in numpy; `None` when either side is constant or `n < 3`. |
| `effective_rank` | function | Shannon-entropy effective rank `exp(-sum(p_i * log p_i))` with `p_i = s_i^power / sum(s^power)`. |
| `stable_rank` | function | Stable rank `\|\|s\|\|_2^2 / s_max^2` (`0.0` when all singular values are zero). |
| `wilson_ci` | function | Wilson score interval for a pass rate `successes / total` (95% by default); `(0, 1)` when `total == 0`. |
| `json_safe` | function | A structure `json.dumps(..., allow_nan=False)` always accepts. |

### Pre-registration specs & provenance receipts (`assay.core.prereg`)

| Symbol | Kind | Summary |
|---|---|---|
| `PreregSpec` | class | Frozen pre-registration specification sealed with a canonical SHA-256 digest. |
| `PreregVerification` | class | Result of verifying a saved `assay --json` payload against a frozen `PreregSpec`. |
| `verify_result_against_prereg` | function | Verify a saved `assay --json` result against a frozen `PreregSpec`. |
| `provenance_receipt` | function | Deterministic SHA-256 provenance receipt binding a frozen pre-registration file and a result JSON file. |

### Recipe parsing & 4-axis recipe audit (`assay.analysis.audit`)

| Symbol | Kind | Summary |
|---|---|---|
| `parse_recipe` | function | Parse a recipe string; every character must belong to a term (malformed input raises `ValueError`). |
| `RecipeSpec` | class | Parsed multi-layer dense neuron steering recipe with canonical string and SHA-256 identity. |
| `RecipeTerm` | class | Single dense MLP neuron term `(layer, neuron, dose)` in a `RecipeSpec`. |
| `audit_recipe` | function | Audit a dense recipe on the four axes of the module docstring. |
| `heldout_passages` | function | Default held-out evaluation text: `per_category` passages from each of the 12 built-in categories. |

### Ablation & signed steering (`assay.analysis.causal`)

| Symbol | Kind | Summary |
|---|---|---|
| `ablation_test` | function | Does ablating `neuron` change the model more than ablating random same-layer neurons? |
| `steer` | function | Generate under add-doses (median-residual-norm units) of one neuron. |

### 1D dose curves & 2D pair landscapes (`assay.analysis.phase`)

| Symbol | Kind | Summary |
|---|---|---|
| `sweep_dose_phase` | function | 1D dose-response curve of a dense recipe against a continuous rotated-mixture null envelope. |
| `sweep_pair_landscape` | function | 2D pair dose landscape: the double-gated synergy test at every `(dose_A, dose_B)` of a signed grid. |

### Weight coupling, pair synergy & persona decomposition (`assay.analysis.interactions`)

| Symbol | Kind | Summary |
|---|---|---|
| `find_coupled_pairs` | function | Top-`k` (source, destination) neuron pairs by norm-folded weight coupling (spec section 3.2). |
| `measure_pair_synergy` | function | Is the joint effect of two neuron edits different from the sum of their logit effects? (spec sections 3.3, 6 N1) |
| `decompose_persona_vector` | function | Decompose a contrastive residual vector into MLP neurons and test whether the neuron basis is privileged. |
| `split_shared_vs_specific` | function | Neurons shared by several roles' top-k sets vs neurons specific to one role (spec section 3.4, step 5). |

### Single-neuron SwiGLU oscilloscope (`assay.analysis.oscilloscope`)

| Symbol | Kind | Summary |
|---|---|---|
| `inspect_neuron_oscilloscope` | function | Traces, selectivity, circuit neighbours and unembedding meter for one neuron on one text. |

### Compiled MLP weight edits & parity (`assay.analysis.verify`)

| Symbol | Kind | Summary |
|---|---|---|
| `Procedure` | class | Single-layer neuron edit specification `(layer, neurons, mode, value)` for compilation and parity checks. |
| `run_procedure` | function | Loss and KL of the edit, and of the same edit on `n_controls` random same-size same-layer neuron sets. |
| `compile_edit` | function | Edit the weights so the plain model computes what the hooked model computes; undo everything on exit. |
| `compile_recipe` | function | Compile an entire multi-layer `RecipeSpec` into `down_proj` biases across every touched layer. |
| `equality_check` | function | Hooked vs weight-compiled logits on every real token of `texts`, plus the bit-for-bit restoration check. |
| `recipe_equality_check` | function | Hooked vs multi-layer weight-compiled logits on every real token of `texts`, plus SHA-256 restoration. |
| `weights_fingerprint` | function | sha256 over the output projection weights and biases of `layers` (all by default). |

### Base-to-Target weight transplants (`assay.analysis.transplant`)

| Symbol | Kind | Summary |
|---|---|---|
| `audit_transplant` | function | Diff two checkpoints of one architecture and transplant parts of the diff (see the module docstring). |
| `audit_transplant_chain` | function | Diff and causally audit a multi-stage training chain `[(name_0, h_0), (name_1, h_1), ...]`. |
| `summarize_weight_diff` | function | Per-component and per-layer `\|\|dW\|\|_F`, `\|\|W_base\|\|_F`, relative Frobenius norm, and modified parameter counts. |
| `patch_weights` | function | Context manager temporarily replacing or offsetting parameters of `h` and restoring original tensors on exit. |
| `full_weights_sha256` | function | SHA-256 over the name, dtype, shape and raw bytes of every unique parameter of `h` (tied storage once). |
| `TransplantAuditResult` | class | Complete Base-to-Target weight diff, component/quartile/layer/neuron transplant, recruitment, and Procrustes audit result. |
| `TransplantChainResult` | class | Multi-stage transplant chain (e.g. Base -> SFT -> DPO -> RLVR) with cumulative diff & stage attribution. |
| `WeightDiffSummary` | class | Weight diff between two checkpoints of one architecture (see `summarize_weight_diff`). |

### Orthogonal Procrustes residual geometry (`assay.analysis.procrustes`)

| Symbol | Kind | Summary |
|---|---|---|
| `fit_orthogonal_procrustes` | function | Fit the minimum-norm orthogonal Procrustes alignment from `X` to `Y` (both `[N, d]`). |
| `evaluate_procrustes` | function | Fit uncentered and centered minimum-norm Procrustes on train, score held-out test tokens, and run a drift-permutation null. |
| `layerwise_procrustes_profile` | function | Record residuals on disjoint train/test passages and compute per-layer held-out Procrustes geometry with Holm correction. |
| `ProcrustesProfile` | class | Layerwise Base -> Target residual-stream orthogonal Procrustes geometry profile. |

### Candidate neuron scanners (`assay.analysis.scan`)

| Symbol | Kind | Summary |
|---|---|---|
| `scan_weight_neurons` | function | Zero-forward-pass weight-space scan across `layers` for candidate specialist / entropy neurons. |
| `scan_contrastive_neurons` | function | Discover contrastive neurons with a strict train/eval split and Holm-Bonferroni eval permutation tests. |
| `scan_activation_outliers` | function | One-pass `record` scan flagging position-0 massive activations, heavy-tail outliers, and dead neurons. |

### Directional concept erasure (`assay.analysis.erasure`)

| Symbol | Kind | Summary |
|---|---|---|
| `extract_concept_direction` | function | Extract a unit mean-difference concept direction at `layer` strictly on TRAIN and score it on EVAL. |
| `causal_erasure_test` | function | Measure causal erasure via `ResidProjectOut` against Haar-random orthogonal nulls. |
| `compile_erasure` | function | Reversibly orthogonalize `down_proj` weights (and bias, if present) of `layer` against unit `u`. |
| `erasure_equality_check` | function | Verify compiled `down_proj` weight orthogonalization against hooks and bit-for-bit restoration. |

### Logit-lens & Tuned-Lens trajectories (`assay.analysis.trajectory`)

| Symbol | Kind | Summary |
|---|---|---|
| `trace_logit_trajectory` | function | Chunked layerwise logit-lens profile across layers `0..n_layers-1` on next-token positions. |
| `compare_steered_trajectory` | function | Compare clean vs steered layerwise logit-lens distributions and verify the pre-edit causality barrier. |
| `token_logit_lens_grid` | function | Per-token layerwise logit-lens grid (top-1 token, probability, and entropy at every `(layer, token)`). |
| `trace_tuned_lens_trajectory` | function | Fit a closed-form ridge Tuned Lens on TRAIN and compare against raw logit-lens trajectory on disjoint EVAL. |

### Attention-head patching, DLA, AtP, circuits & mediators (`assay.analysis.patching`)

| Symbol | Kind | Summary |
|---|---|---|
| `PATCHING_PRESETS` | constant | Built-in counterfactual prompt suites (`ioi`, `factual`, `arithmetic`, `syntax`). |
| `get_patching_preset` | function | Return a copy of one built-in counterfactual prompt suite (`ioi`, `factual`, `arithmetic`, `syntax`). |
| `ResolvedTokenPairs` | class | Resolved target and foil vocabulary IDs with exact decoded tokens and multi-token fallback accounting. |
| `resolve_target_foil_ids` | function | Resolve target/foil strings (or integer token IDs) to distinct single next-token IDs. |
| `HeadEqualityResult` | class | Parity check comparing hooked `HeadIntervention` against compiled `o_proj` column scaling. |
| `compile_head_edit` | function | Temporarily compile a head zero/scale edit into `o_proj(layer).weight`; restore bit-for-bit in `finally:`. |
| `head_equality_check` | function | Verify hooked head ablation/scaling matches compiled `o_proj` weight editing and restores weights bit-for-bit. |
| `DLAHeadEntry` | class | Per-head Direct Logit Attribution entry with layer-local and global robust z-scores. |
| `DLAResult` | class | Direct Logit Attribution decomposing `logit[target] - logit[foil]` across heads, MLPs, embed, and biases. |
| `direct_logit_attribution` | function | Decompose `logit[target] - logit[foil]` at the last real token into embed, per-head, per-MLP, and biases. |
| `PatchingComponent` | class | Causal effect of patching one attention head, MLP block, or residual stream layer. |
| `PatchingResult` | class | Null-calibrated counterfactual activation patching result across heads, MLPs, or residual layers. |
| `activation_patching` | function | Run counterfactual activation patching (`denoise` or `noise`) over heads, MLPs, or resid. |
| `AtPVerificationEntry` | class | Comparison of first-order AtP prediction vs exact causal activation patching for one head. |
| `AtPResult` | class | First-order Attribution Patching (AtP) with mandatory empirical causal faithfulness verification. |
| `attribution_patching` | function | First-order Attribution Patching (AtP) across all heads and MLPs with exact causal faithfulness checks. |
| `CircuitHeadEntry` | class | Attention-head circuit member `(layer, head, ref, train_score)` selected strictly on TRAIN. |
| `CircuitCompileCheck` | class | Multi-layer `o_proj` compiled weight parity and SHA-256 restoration check for a discovered circuit. |
| `CircuitResult` | class | Train/eval-split circuit discovery with disjoint EVAL sufficiency, necessity, and dual circuit/token nulls. |
| `discover_and_verify_circuit` | function | Discover a top-`k_heads` attention-head circuit strictly on TRAIN and verify on disjoint EVAL. |
| `MediatorPairEntry` | class | Ordered pairwise conditional mediation and backup-head (Hydra / recanting-witness) interaction entry. |
| `MediatorAuditResult` | class | Multiple-mediator interaction audit: joint vs sum-of-marginals surplus, backup matrix, and null calibration. |
| `mediator_interaction_audit` | function | Audit multiple-mediator AND/OR interactions and conditional backup-head amplification. |

### SAE falsification, 4-axis LRH, FastICA & basis showdown (`assay.analysis.features`)

| Symbol | Kind | Summary |
|---|---|---|
| `SAE_ACTIVATIONS` | constant | Supported Sparse Autoencoder activation nonlinearities (`relu`, `topk`, `jumprelu`). |
| `SAEWeights` | class | Sparse Autoencoder weights in canonical Assay layout: `W_enc[d_sae, d_model]`, `W_dec[d_model, d_sae]`. |
| `load_sae` | function | Load an SAE in pure safetensors format under Assay's exact untrusted-source security boundary. |
| `save_sae` | function | Save an `SAEWeights` checkpoint as `sae_weights.safetensors` + `cfg.json`. |
| `tiny_sae` | function | Build a deterministic offline unit-norm-column `SAEWeights` fixture matching `h.d_model`. |
| `sae_ablate_residual` | function | Error-term-preserving causal SAE feature ablation: `x_abl = x - z_f * W_dec[:, f]`. |
| `SAEFeatureAuditResult` | class | Multi-axis falsification audit for one Sparse Autoencoder (SAE) feature. |
| `audit_sae_feature` | function | Run a 5-axis falsification audit of SAE feature `feature_idx` at `sae.layer`. |
| `LRH_PRESETS` | constant | Built-in two-template contrastive suites (`factual_vs_math`, `formal_vs_casual`, `sentiment`, `injection`). |
| `get_lrh_preset` | function | Return a copy of one built-in cross-template LRH preset (`factual_vs_math`, `formal_vs_casual`, `sentiment`). |
| `LRHAuditResult` | class | 4-axis Linear Representation Hypothesis decomposition: Read vs Erase vs Steer vs Cross-Template. |
| `audit_linear_representation` | function | Decouple Read vs Erase vs Steer vs Cross-Template claims for a linear concept direction at `layer`. |
| `FastICAResult` | class | Deterministic pure-NumPy float64 FastICA decomposition (`logcosh` / `tanh` contrast). |
| `fit_fastica` | function | Deterministic pure-NumPy float64 symmetric FastICA with SVD whitening (safe for `N < d`). |
| `BasisScoreEntry` | class | Held-out evaluation of one concept basis (linear probe, native MLP neuron, FastICA, or SAE feature). |
| `BasisShowdownResult` | class | Head-to-head comparison of Linear Probe vs Native MLP Neuron vs FastICA vs SAE on one shared TRAIN/EVAL split. |
| `compare_concept_bases` | function | Compare Linear Probe, Native MLP Neuron, FastICA, and (optional) SAE on one shared zero-leakage TRAIN/EVAL split. |

### Debiased CKA, spectral rank, alignment & Tuned Lens (`assay.analysis.geometry`)

| Symbol | Kind | Summary |
|---|---|---|
| `CKAResult` | class | Exact debiased (Song et al. 2012) and biased (Kornblith et al. 2019) linear CKA summary. |
| `debiased_linear_cka` | function | Compute exact scale-invariant debiased (Song et al. 2012) and biased (Kornblith et al. 2019) linear CKA in float64. |
| `LayerSpectralStats` | class | Spectral rank and directional anisotropy statistics for one decoder layer. |
| `SpectralProfileResult` | class | Layerwise spectral geometry and residual anisotropy profile. |
| `layer_spectral_profile` | function | Compute layerwise spectral rank, participation ratio, anisotropy, and residual norms across all layers. |
| `AlignmentMatrixResult` | class | Full Base x Target debiased CKA matrix with depth-shift detection, diagonal permutation nulls, and Procrustes. |
| `representation_alignment_matrix` | function | Compute the `[n_layers_base, n_layers_target]` debiased linear CKA matrix between `h_base` and `h_target`. |
| `TunedLensWeights` | class | Closed-form per-layer affine residual translator `T_L(h) = h + (h - mu_L) @ W_L + b_L`. |
| `TunedLensLayerStats` | class | Held-out raw logit lens vs closed-form Tuned Lens evaluation for one decoder layer. |
| `TunedLensResult` | class | Train/eval closed-form Tuned Lens evaluation with paired bootstrap CIs and row-shuffled target nulls. |
| `fit_tuned_lens` | function | Fit exact closed-form ridge Tuned Lens translators `T_L(h) = h + (h - mu_L) W_L + b_L` on `train_texts`. |
| `evaluate_tuned_lens` | function | Fit closed-form ridge Tuned Lens strictly on TRAIN and evaluate against raw logit lens on disjoint EVAL. |

### Hybrid recurrent-state & multi-lane residual auditing (`assay.analysis.hybrid`)

| Symbol | Kind | Summary |
|---|---|---|
| `UnsupportedArchitectureError` | class | `ValueError` subclass raised when a model lacks an inspectable recurrent-state cache or multi-lane `lane_gate` modules. |
| `HYBRID_STATE_PRESET` | constant | Built-in counterfactual prefix/neutral/suffix suite for recurrent-state transfer auditing. |
| `cache_state_sha256` | function | Deterministic SHA-256 digest over sorted `(layer, shape, dtype, raw bytes)` of recurrent/SSM states in a cache. |
| `cache_kv_sha256` | function | Deterministic SHA-256 digest over KV cache tensors, conv states, and non-recurrent cache/layer metadata. |
| `cache_full_sha256` | function | Combined deterministic SHA-256 digest over both recurrent/SSM states and KV/conv cache tensors. |
| `clone_recurrent_cache` | function | Deep-clone a recurrent/hybrid cache (both recurrent/SSM states and KV/conv tensors) with zero aliasing. |
| `RecurrentStateSplice` | class | Reversible context manager splicing per-layer FP32 recurrent states with SHA-256 restoration checks. |
| `splice_recurrent_state` | function | Return a reversible `RecurrentStateSplice` context manager for per-layer FP32 state splicing. |
| `StateDeltaResult` | class | Decay-isolated recurrent state write `delta_S = S_after - exp(log_decay_sum) * S_before` with FP64 parity metrics. |
| `isolate_state_delta` | function | Compute exact decay-isolated recurrent state write with float64 parity verification. |
| `PlaceboScaleEntry` | class | Norm-matched scaled neutral-placebo recurrent-state splice metrics at one Frobenius scale. |
| `StateTransferAuditResult` | class | Null-calibrated causal recurrent-state transfer audit result vs scaled placebos and Haar controls. |
| `audit_state_transfer` | function | Null-calibrated causal recurrent-state transfer audit with Holm-Bonferroni, power check, CIs, and restoration. |
| `LaneEntry` | class | Single-lane necessity knockout and sufficiency (keep-only) metrics for multi-lane residual streams. |
| `ResidualLanesAuditResult` | class | Null-calibrated multi-lane residual-stream (`hc_count > 1`) sufficiency and necessity audit result. |
| `audit_residual_lanes` | function | Audit multi-lane residual streams (`hc_count > 1`) for lane necessity and sufficiency against matched nulls. |

### Looped / recurrent-depth auditing (`assay.analysis.looped`)

| Symbol | Kind | Summary |
|---|---|---|
| `LoopVisitEntry` | class | Hidden-state capture at one `(pass_idx, layer_idx)` visit with remaining visits `rem_vis` to readout. |
| `LoopVisitTrace` | class | Visit-indexed hidden-state trace across all recurrent passes and physical decoder layers. |
| `record_loop_visits` | function | Capture visit-indexed `(pass_idx, layer_idx, rem_vis)` hidden states across all recurrent passes. |
| `LoopVisitIntervention` | class | Single-visit residual-stream intervention at `(pass_idx, layer_idx)` with direction and dose. |
| `LoopPassPersistenceEntry` | class | Per-pass persistence metrics (`kl`, `logit_shift`, `resid_l2`, `norm_retention`, `cosine_retention`). |
| `LoopPersistenceResult` | class | Null-calibrated causal intervention persistence across recurrent passes (with `pass_layer_l2_matrix`) vs matched Haar-orthogonal nulls. |
| `audit_loop_persistence` | function | Audit causal persistence of a single-visit injection across passes with pre-visit causality barrier and nulls. |
| `lorentz_boost_residual` | function | Exact norm-preserving `SO+(1, d)` Lorentz/Mobius boost of residual vectors along a unit direction. |
| `GeometryDoseEntry` | class | Matched-L2-norm Pareto comparison of Euclidean additive vs Lorentz-boost steering at one dose. |
| `LoopGeometryComparisonResult` | class | Null-calibrated Pareto comparison of Euclidean additive vs norm-preserving Lorentz-boost steering across doses. |
| `compare_loop_steering_geometries` | function | Compare Euclidean additive vs norm-preserving Lorentz-boost steering against Haar-orthogonal controls across doses. |

### Routed MoE auditing (`assay.analysis.moe`)

| Symbol | Kind | Summary |
|---|---|---|
| `MoELayerRoutingEntry` | class | Per-layer MoE routing entropy, effective expert count, load-balance Gini/CV, top-1/top-2 confidence margins, and router logit-lens metrics. |
| `MoERoutingAuditResult` | class | Complete per-layer routed MoE diagnostic report across all MoE layers with zero leaked hooks. |
| `audit_moe_routing` | function | Measure per-layer MoE routing entropy, load balance, and exact router logit-lens predictability. |
| `MoECompileCheckResult` | class | Reversible compiled `W_down` zeroing parity and SHA-256 weight restoration check for expert knockout. |
| `MoEExpertKnockoutResult` | class | Null-calibrated causal MoE expert knockout result vs random and frequency-matched same-layer experts. |
| `audit_moe_experts` | function | Audit causal MoE expert knockout vs matched random & frequency-matched experts with optional compiled check. |

### Markdown & HTML5 reporting (`assay.analysis.report`)

| Symbol | Kind | Summary |
|---|---|---|
| `render_markdown_report` | function | Render any saved `assay --json` payload (or result object) as understated technical Markdown. |
| `render_html_report` | function | Render any saved `assay --json` payload as a standalone, zero-external-asset HTML5 document. |

### Side-by-side run comparison (`assay.analysis.compare`)

| Symbol | Kind | Summary |
|---|---|---|
| `compare_runs` | function | Compare two saved `assay --json` runs of the same kind for reproducibility and behavioral drift. |
| `RunComparison` | class | Structured side-by-side reproducibility and behavioral diff report comparing two saved `assay --json` runs. |

## Pre-1.0 Stability Policy

Assay follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) under pre-1.0 rules (`0.x.y`):

- **Minor releases (`0.x.0`)** may add instruments, tighten statistical null defaults, or adjust result fields and CLI flags; breaking changes are called out in [CHANGELOG.md](../CHANGELOG.md).
- **Patch releases (`0.x.y`)** preserve existing public symbols in `assay.__all__`, existing submodule import paths (e.g., `assay.analysis.patching`, `assay.analysis.features`, `assay.cli`), and strict RFC 8259 JSON schema compatibility for saved runs and pre-registration receipts.
- **Private helpers (`_name`)** inside submodules are internal implementation details and are not covered by compatibility guarantees.
- **Pre-registration receipts (`schema_version: 1`)** keep canonical SHA-256 verification backward compatible so archived `PreregSpec` and result JSON files remain verifiable across upgrades.
