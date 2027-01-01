# Methods

This file defines what each Assay instrument measures, which null it uses and what its p-values mean. The code is
authoritative. Every definition below names the function that implements it, and the tests in
`tests/test_assay_depth.py` check the parts that can be checked offline.

## Shared conventions

**Hook point.** Every neuron edit is a `forward_pre_hook` on the MLP output projection (`down_proj`, `c_proj` on GPT-2,
`dense_4h_to_h` on GPT-NeoX). Its input is the activation vector `a = act_fn(gate(x)) * up(x)` (gated families) or
`a = act(c_fc(x))` (GPT-2, GPT-NeoX). Neuron `n` writes `a[n] * W_down[:, n]` into the residual stream
(`assay.core.hooks`).

**Neuron references and recipes.** `L16 N570 +` names layer 16, neuron 570, positive pole. `L16 N570 +1.3` adds a
signed dose. A recipe is one or more such terms (`"L13N7956-1.0 L14N8949+1.0"`), or a local Neuronary-style JSON file.
Dense neuron recipes (`audit_recipe`, `parse_recipe`, `verify`) apply only to dense MLPs: routed-MoE syntax (`L0E2N3`)
and routed MoE layers are rejected explicitly with `ValueError`. For routed Mixture-of-Experts diagnostics and causal
expert knockout across both legacy `nn.ModuleList` experts and `transformers >= 5.2` packed 3D-tensor `Experts` modules,
use `assay moe` (Section 18).

**Dose units.** An `add` dose `d` on neuron `n` of layer `L` adds `d * s_n` to `a[n]`, where
`s_n = residual_unit(h, L) / ||W_down[:, n]||`. `residual_unit` is the median token L2 norm of the residual stream after
layer `L`, measured over the built-in calibration passages. The first token of each passage and padding are excluded,
and all hooks are suspended during calibration (`assay.core.norms`). A dose of 1 therefore writes a vector of
median-residual norm along the neuron's write direction. On families with a post-MLP norm (Gemma2, Gemma3, OLMo2,
OLMo3), that norm is applied to the MLP output, so the dose is exact at the MLP output and only approximate in the
residual stream.

**Calibration and evaluation text.** The 120 built-in passages (12 categories × 10) are split by slot. Slots 0-4 of
each category calibrate dose units and natural activation ranges; slots 5-9 are the default held-out evaluation set
(`assay.core._passages`, `heldout_passages`). No default evaluation passage is a calibration passage.

**Divergences and token-distribution metrics (`assay.core.engine`).** Unless stated otherwise, KL is
`KL(P_clean || P_edited)` of the next-token distribution, computed per scored position as
`sum exp(lp_clean) * (lp_clean - lp_edited)`, clamped at 0, then averaged (`kl_rows`). Additional bounded, NaN-safe
rowwise metrics share the same `[..., V]` log-probability interface:

- **Jensen-Shannon divergence (`jensen_shannon_rows`):** symmetric and bounded in `[0, ln 2]` nats, computed in
  log-space via `log M = logaddexp(lp_p, lp_q) - ln 2` with zero-mass events contributing `0`.
- **Total variation distance (`tv_distance_rows`):** `0.5 * ||P - Q||_1 in [0, 1]`.
- **Top-k Jaccard overlap (`topk_overlap_rows`):** `|top_k(P) ∩ top_k(Q)| / |top_k(P) ∪ top_k(Q)| in [0, 1]`.
- **Rank shift and top-1 flip rate (`rank_shift_rows`, `top1_flip_rows`):** exact argmax rank displacement and binary
  top-1 flip indicator.

**Empirical p-values, multiple testing, effect sizes, and bootstrap CIs (`assay.core.stats`).**

- **Empirical p-values:** `p = (1 + #{controls with T_c >= T - 1e-12}) / (n_controls + 1)` (`empirical_p_upper`),
  with symmetric lower-tail `empirical_p_lower` and equal-tailed two-sided
  `p = min(1, 2 * min(p_upper, p_lower))` (`empirical_p_two_sided`). A control within `TIE_TOL = 1e-12` of the target
  counts as a tie against the target, so float rounding never creates a win. Non-finite statistics raise
  `FloatingPointError`. With the default 19 controls the smallest attainable p is 0.05 ("beat every control").
- **Multiple-testing corrections:** step-down **Holm-Bonferroni** family-wise error rate adjustment
  `q_(k) = min(1, max_{j <= k} (m - j + 1) * p_(j))` (`holm_bonferroni`) and step-up **Benjamini-Hochberg** FDR
  q-values `q_(k) = min(1, min_{j >= k} (m / j) * p_(j))` (`benjamini_hochberg`), both order-preserving and
  tie-invariant. `audit_recipe`, `sweep_dose_phase`, `sweep_pair_landscape`, `audit_transplant` neuron sweeps,
  `scan_contrastive_neurons`, and `layerwise_procrustes_profile` attach Holm-adjusted p-values alongside raw p-values.
- **Percentile bootstrap CIs:** `bootstrap_ci` and `bootstrap_diff_ci` compute deterministic `(1 - alpha)` percentile
  intervals (`n_resamples = 2000`, `alpha = 0.05`, explicit `seed`; constant or length-1 samples return `(v, v)`
  exactly). Used for prompt-level 95% CIs on `audit_recipe` (`prompt_kl_ci_95`) and `audit_transplant`
  (`kl_recovery_ci95`, `kl_knockout_ci95`).
- **Effect sizes & spectral ranks:** unbiased pooled-SD `cohens_d` (with optional exact Hedges small-sample correction
  `J(df)`), non-parametric `cliffs_delta = P(a > b) - P(a < b) = 2 * auroc - 1`, tie-averaged `spearman_rho`,
  spectral entropy `effective_rank = exp(-sum p_i log p_i)` (`p_i = s_i^p / sum s^p`), and `stable_rank = ||s||_2^2 / s_max^2`.

**Exact batched engine.** Axes (b) and (c) of the audit and the dose sweep share one engine (`assay.core.engine`):

- Layers below the first edited layer are computed once and replayed.
- `K` conditions (default 8, `--condition-batch-size`) run as one `[K*B, T]` batch, each adding its own activation
  shift at the `down_proj` input.
- The forward stops after the last decoder layer and keeps only the hidden rows of the scored positions.
- Final norm, `lm_head` and any logit softcap run `chunk_rows` rows at a time (default 64, `--chunk-rows`). Full
  `[K, N_sel, V]` logits are never built.

Each condition adds exactly the shift `intervene()` would add. Batching and chunking can change results only by float
rounding: in float64 the tests require agreement with the plain hooked forward to `< 1e-11`, and agreement across
`chunk_rows` and `condition_batch_size` settings to `< 1e-12`.

**Pre-registration.** Every result is exploratory unless the verb, model, recipe, prompts, thresholds, controls and
seed were fixed before the run. `assay prereg` (`assay.core.prereg`) freezes those fields in a JSON artifact with a
canonical SHA-256 integrity digest and verifies saved results against it; see Section 8.

## 1. Audit (`assay audit`, `audit_recipe`)

The audit asks four questions of one recipe.

- **(a) Natural range.** The activation shift each term applies is compared with that neuron's natural range on the
  calibration passages, for the given pole and with the first token excluded. The ratio of the shift to the natural
  peak sets the regime: `in_range` (ratio ≤ 1), `moderate_ood` (≤ 3) or `severe_ood` (> 3). Defaults:
  `ood_warn_ratio = 1`, `ood_severe_ratio = 3`.
- **(b) Random neurons.** The same doses are applied to `n_controls` (default 19) random neurons of the same layers.
  The statistics are prompt KL (last prompt token) and held-out KL and loss change. p-values come from
  `empirical_p_upper`.
- **(c) Rotated mixtures.** The controls are `n_mixtures` (default 19) random directions in neuron space that write
  exactly as much as the recipe at each layer. With `delta_a` the recipe's shift and `tau = ||W_down delta_a||`, each
  mixture is `tau * z / ||W_down z||` for `z ~ N(0, I)`, so `z/||z||` is Haar-uniform and the mixture's write norm
  equals `tau` to float64 precision (`rotated_mixture_deltas`). This tests whether the specific neurons matter beyond
  the amount of write.
- **(d) Token position.** A `PositionGate` applies the edit only to prompt tokens (`prefix_only`, which reaches
  generation through the KV cache) or only to generated tokens (`generation_only`). Both are scored on teacher-forced
  continuation logits after the prompt. The gate produces the same mask in a KV-cached `generate`, an uncached one and
  a teacher-forced forward of prompt + continuation; the tests check this.

The audit reports each axis separately. It does not merge them into one score.

## 2. Ablation and steering (`assay ablate`, `assay steer`; `assay.analysis.causal`)

**Ablation, `focus_mode="own_top_k"` (the CLI default).** Scoring random controls at the target's firing positions is
not exchangeable under the null: a sparse control sits near its mean there, so any active target would rank first.
Instead, every neuron `m` (target and controls alike) is scored at its own top `K_fire` body positions, ranked by
`sign * (a_m(t) - c_m)` over strictly positive deviations. `c_m` is the clamp value: the mean for `--mode mean`, 0
for `zero`. `K_fire = max(5, min(64, ceil(0.01 * n_valid)))`. The first real token and positions with no next token
are excluded. The statistic is the mean `KL(P_clean || P_ablated)` at those positions, or 0 if no position deviates.
Controls are drawn from the layer's active neurons (99th-percentile `|a|` above a floor), excluding the target.

**Steering.** `steer` generates under doses `-d`, `0` and `+d` (in residual-norm units, signed by the pole) and reports
each continuation with its next-token top-k. It is descriptive; it has no null.

## 3. Dose-response (`assay phase`; `assay.analysis.phase`)

**Curve (`sweep_dose_phase`).** The recipe is scaled by signed multipliers `alpha` (default
`-2,-1,-0.5,-0.25,0,0.25,0.5,1,2`). At every dose the recipe's last-token prompt KL is compared with 19 rotated,
write-norm-matched mixtures. The mixtures are drawn once at `alpha = 1` and scaled with `alpha`, so the null envelope
is continuous in dose. Each point also reports:

- held-out perplexity against a 1.5× fluency wall, next to the mixtures' perplexity band;
- next-token entropy and top-1 flips;
- the natural-range regime.

A dose *breaks out* when its rotated-null `p ≤ 0.05` and its prompt KL is at least `kl_floor` (`1e-3`). The recipe as
written (`alpha = 1`) gets one of five regimes: `sub_threshold`, `within_marginal_range_specific`,
`ood_specific_coherent`, `post_cliff_breakout_only` or `within_null_band`.

`p_sweep` is a leave-one-out max-statistic p-value. At each non-zero dose, the recipe's statistic is its KL divided by
the median of the other pool members' KLs plus `kl_floor`. Each mixture gets the same statistic computed against the
rest of the pool. The maximum over doses is then ranked against the mixtures' maxima. One dose that happens to break
out is therefore not read as a sweep-level result.

**Landscape (`sweep_pair_landscape`).** Two neurons are placed on a signed `(dose_A, dose_B)` grid (default `5 × 5`).
Every off-axis cell is the synergy test of section 4 at that cell's doses, and each cell agrees with a standalone
`measure_pair_synergy` call to float64 rounding. `p_grid` is a leave-one-out max statistic over all off-axis cells. It
uses the smaller of the cell's KL-interaction ratio and normalised-interaction ratio, each with a `1e-6` floor.

## 4. Interactions (`assay interactions`, `assay decompose`; `assay.analysis.interactions`)

**Weight coupling (`find_coupled_pairs`, weights only).** Neuron `n1` of layer `L1` writes `W_down[:, n1]`, scaled by
the post-MLP norm gain where one exists. Neuron `n2` of a later layer reads through that layer's pre-MLP norm gain
(plus mean-centring on LayerNorm families) and its gate and up rows. Folding the gains into the matrices gives a cosine
or bilinear score for every pair. Scores are z-scored over the destination layer. These are leads to check, never
circuits.

**Pair synergy (`measure_pair_synergy`).** Do two edits add up in logit space?

- The additive prediction is `L_lin = L_A + L_B - L_0`, and the statistic is `kl_interaction = KL(P_AB || P_lin)`.
- `normalized_kl_interaction` divides it by `max(KL_A, 1e-4) * max(KL_B, 1e-4)`, so two strong single edits are not
  called interacting just because later nonlinearities make every strong pair non-additive.
- Both statistics are ranked against random same-layer pairs at the same doses and positions.
- Classes:
  - `additive` when `kl_interaction < 1e-3` and the vector non-additivity ratio is below 0.05;
  - otherwise `indistinguishable_from_random` unless both p-values are `≤ 0.05`;
  - when both are, `synergistic` or `antagonistic` by the sign of `KL_AB - KL_lin`.
- A single edit above 0.5 nats flags the saturated regime, where the gates lose power.

(The marginal KLs here are `KL(P_edit || P_0)`.)

**Persona-vector decomposition (`decompose_persona_vector`).**

- The contrastive residual vector `v = mean(resid | pos) - mean(resid | neg)` splits exactly into the MLP writes of
  the layers in scope plus a remainder (attention and embeddings).
- On post-MLP-norm families, per-neuron attributions divide by each token's frozen post-norm RMS, so they sum exactly
  to the MLP share.
- Steering with the top-k neurons is compared, at the same write norm, against three references: the full vector, the
  top-k coordinates of a Haar-random rotation of neuron space (same per-layer counts), and random neurons.
- A green verdict needs all three parts of `privilege_gate`:
  - `kl_recovery > 0`;
  - the unrelated-text loss change stays within the full vector's, plus a tolerance;
  - the top-k edit's logit cosine beats every rotated and random draw, and its KL recovery beats both null conditions'
    means.
- `split_shared_vs_specific` separates neurons shared across roles from role-specific ones.

## 5. Oscilloscope (`assay oscilloscope`; `inspect_neuron_oscilloscope`)

One hook-isolated forward pass records, at every token, `g = gate(x)[n]`, `act_fn(g)`, `u = up(x)[n]` and the
activation `a` at the `down_proj` input. The identity `a = act_fn(g) * u` is checked to float precision and reported
as `reconstruction_max_abs_err`. Non-gated families record the pre-activation and `act(z)`.

- **Gate-versus-up selectivity.** With `phi_bar` and `u_bar` the body means:
  - `V_freeze_gate = mean((a - phi_bar * u)^2)` and `V_freeze_up = mean((a - act_fn(g) * u_bar)^2)`;
  - `S_gu = log2((V_freeze_gate + 1e-12) / (V_freeze_up + 1e-12))`, which does not change when the two channels are
    rescaled against each other.
  - Classes: `silent`; `conjunctive_and` (both freezes lose ≥ 65% of `Var(a)` and `|S_gu| ≤ 1`); `gate_selective`
    (`S_gu > 1`); `up_selective` (`S_gu < -1`); `balanced_product`. `non_gated` applies to GPT-2 and GPT-NeoX.
- **Unembedding meter.** `eta_U` is the share of the write direction's energy the vocabulary can see through the final
  norm's Jacobian. The radial component, a pure norm or temperature write, is projected out first. It is ranked within
  the layer as `eta_u_layer_pct`. Output roles:
  - `radial_norm_writer`: radial share ≥ 0.25 and layer percentile ≤ 0.15;
  - `entropy_null_candidate`: layer percentile ≤ 0.10;
  - `high_kurtosis_writer`: vocabulary-logit kurtosis ≥ 25;
  - `broad_vocab_writer`: everything else.
- **Neighbours.** Source neurons writing into the target's gate and up rows, and downstream neurons it writes into, are
  norm-folded and robust-z-scored (median/MAD) per layer.

Also reported: the share of activation energy in SiLU's negative lobe, a position-0 massive-activation check, and
per-position entropy. The traces describe one text. The weight scores are leads.

## 6. Verify (`assay verify`; `assay.analysis.verify`)

A procedure edits neurons of one layer with `add` (residual-norm dose), `mul`, `clamp` (raw activation) or `mean`.
`run_procedure` reports the loss and the KL from the unedited model, and ranks the same edit on `n_controls` random
same-size neuron sets. `compile_edit` writes the procedure into `down_proj` weights. `equality_check` compares hooked
and compiled logits on every real token. The tolerance on the largest absolute difference is `1e-9` in float64,
`1e-3` in float32 and `5e-2` otherwise, because the summation order differs. Every edit is undone on exit, and a
SHA-256 over the raw bytes of the output projections (`weights_fingerprint`) must match before and after.

**Multi-layer recipes (`compile_recipe`, `recipe_equality_check`, `run_recipe_procedure`).** Passing a dense
multi-layer recipe string (e.g. `"L0 N3 +1 L2 N5 -0.5"`) compiles all touched layers simultaneously into their
respective `down_proj` weights (converting each term's residual-norm dose via `residual_unit(h, L) / ||W_down[:, n]||`),
checks end-to-end hooked-vs-compiled logit parity across all layers simultaneously, verifies bit-for-bit restoration
of every touched projection via `weights_fingerprint`, and ranks against matched multi-layer random controls preserving
per-layer neuron counts and doses.

## 7. Transplant (`assay transplant`; `assay.analysis.transplant`)

Two checkpoints of one architecture: Base and a fine-tuned Target (`--target`), or Base with a LoRA merged onto a copy
(`--adapter`). `check_compatible` refuses differing `n_layers`, `d_model`, `d_mlp`, vocabulary, gating, parameter names
or shapes.

**Buckets.** Every unique parameter (tied `embed_tokens` / `lm_head` storage counted once, by `data_ptr()`) falls into
one of `mlp_gate`, `mlp_up`, `mlp_down`, `attn_qkv`, `attn_o`, `norms`, `embed_head`, `other`. MLP projections,
embedding, head and final norm are found through the family adapter by module identity; attention projections and
norms by module name (`q/k/v_proj`, `c_attn`, `query_key_value` → `attn_qkv`; `o_proj`, an attention `dense` / `c_proj`
→ `attn_o`; every `*norm*` / `ln_*`, including `q_norm` / `k_norm` → `norms`). `mlp_all` and `attn_all` are unions.

**Weight diff.** Per component and per layer: `diff_frob = ||ΔW||_F` (float64), `base_frob = ||W_base||_F`,
`rel_frob = diff_frob / max(base_frob, 1e-12)`, `n_params`, `n_modified`. For 2-D projection diffs, energies
`p_i = σ_i² / Σσ²`: exact singular values and effective rank `exp(-Σ p_i log p_i)` when `min(shape) ≤ 256`, else a
seeded `torch.svd_lowrank` top-32 (`niter=4`) giving only `top1/top8/top32_energy`. Per neuron,
`d[L, n] = sqrt(||Δw_gate[n]||² + ||Δw_up[n]||² + ||Δw_down[:, n]||²)` on the adapter's canonical views (no gate term
for non-gated MLPs).

**Scores.** Target prompts (default 8 instruction prompts) and `base_texts` (default the 12 held-out passages) are
tokenized once by the Base tokenizer. Every real position of a target prompt is scored; logits are built 64 rows at a
time from final hidden states.

- sufficiency, Base with the subset's Target values: `kl_recovery = 1 − KL(P_T‖P_patch) / max(KL(P_T‖P_B), 1e-12)`,
  bounded `js_recovery = 1 − JS(P_T, P_patch) / max(JS(P_T, P_B), 1e-12)`, `top1_match_target`,
  `target_nll_recovery = (NLL_B − NLL_patch) / (NLL_B − NLL_T)` of Target's greedy tokens,
  `collateral_kl_base = KL(P_B‖P_patch)` and `collateral_ratio = collateral_kl_base / max(collateral_reference_kl, 1e-12)`
  on `base_texts`, prompt-level 95% bootstrap CI `kl_recovery_ci95` when `>= 2` target prompts exist, and optional
  per-domain scores (`prompt_domains`);
- necessity, Target with the subset's Base values: `kl_knockout = KL(P_T‖P_knock) / max(KL(P_T‖P_B), 1e-12)` and
  prompt-level 95% bootstrap CI `kl_knockout_ci95`;
- `efficiency = kl_recovery / max(rel_frob, 1e-12)`.

**Extended transplant analyses.**

- *Per-layer profile (`--layer-profile`, `run_layer_profile=True`)*: transplants every decoder layer `0..n_layers-1`
  individually (all parameters belonging to that layer) for sufficiency and necessity.
- *Component synergy (`--synergy`, `run_component_synergy=True`)*: transplants `attn_all ∪ mlp_all` jointly and
  compares `joint_sufficiency.kl_recovery` against `attn_kl_recovery + mlp_kl_recovery` (`synergy_gap`, `synergy_ratio`).
- *Multi-stage training chains (`audit_transplant_chain`)*: audits every consecutive transition
  `stage[i] -> stage[i+1]` plus the cumulative `stage[0] -> stage[-1]` diff, reporting per-stage attribution and the
  weight-cancellation ratio `||W_final - W_0||_F / sum_i ||W_{i+1} - W_i||_F` (`< 1` indicates later stages partially
  cancel earlier weight moves).
- *Orthogonal Procrustes residual geometry (`--procrustes`, `assay.analysis.procrustes`)*: measures whether Base ->
  Target residual-stream drift at each layer is explained by an orthogonal rotation `Q in O(d)`. Because typical
  evaluation batches have `N < d`, a naive full `d x d` SVD leaves an arbitrary `(d - r)`-dimensional nullspace that
  corrupts held-out generalization. `fit_orthogonal_procrustes` solves the minimum-norm Procrustes problem exactly via
  the joint row-subspace factorization `Q = I_d + V (Q_m - I_m) V^T` (`V in R^{d x m}` orthonormal basis of
  `span(rows(X), rows(Y))`, `m <= min(2N, d)`), setting `Q_m = U_1 V_1^T + U_2 polar(U_2^T V_2) V_2^T` and `I` on
  `V_perp`. This minimizes `||Q - I_d||_F` among all Procrustes optima (uniquely whenever `U_2^T V_2` is nonsingular,
  which holds in general position) in `O(d m^2 + m^3)` time without materializing a `d x d` matrix. `evaluate_procrustes`
  fits both uncentered and train-centered maps strictly on
  disjoint calibration tokens and scores held-out `R_rot = 1 - E_proc / E_raw` (returning `None` whenever
  `E_raw <= 1e-12`) plus `heldout_mean_shift_r2`. Its exchangeable **drift-permutation null** permutes the training
  drift vectors `Delta_tr = Y_tr - X_tr` across Base rows `X_tr` (preserving Base activations, drift norms, and mean
  drift while breaking `Delta` vs `X` dependence), ranked via `empirical_p_upper` per layer with `holm_bonferroni`
  adjustment across layers.

A component with no modified element is not run: its scores are the unpatched model's. `sanity` reports the full
transplant (should be 1) and the full revert (should be 1).

**Controls.**

- *Norm-matched SwiGLU channels* (gated MLPs, with low-precision `bfloat16`/`float16` rounding control): with
  `f_min = min(||ΔW_gate||, ||ΔW_up||, ||ΔW_down||) > 0`, each channel's diff is scaled in float64 by `f_min / ||ΔW_c||`,
  added to Base, and cast back to the model's parameter dtype, so raw channel diff size cannot explain a ranking. Each
  row reports the *realised* post-cast Frobenius norm `||cast(W_base + s ΔW) - W_base||_F` (`realised_diff_frob`),
  computes `efficiency` against that realised norm, and emits a warning if dtype rounding (e.g. small `bfloat16`
  updates quantising toward zero) moves the realised norm by more than 1% from `f_min`.
- *Depth quartiles*: `range(n_layers)` in at most 4 contiguous blocks; all parameters of a block's layers are moved.
- *Top-k% neurons*: `k = max(1, round(frac · n_layers · d_mlp))` neurons with the largest `d[L, n]`, `k_L` per layer,
  take Target's gate/up/down vectors. Null 1: `k_L` random neurons per layer (outside the top set when the layer has
  room) carry their own real diffs. Null 2: the *same* top diff vectors are added at `k_L` random indices per layer
  (matched norms up to dtype rounding and sparsity, no alignment). Each null has `n_controls` draws; `p =
  empirical_p_upper(kl_recovery, draws)`, so the floor is `1/(1 + n_controls)`, with Holm-Bonferroni adjusted
  `p_random_subset_holm` and `p_permuted_index_holm` across all evaluated `k_fracs`.
- *Recruitment*: per-neuron Base peak `|a|` on 24 calibration passages (first token of each excluded) against `d[L, n]`:
  Spearman ρ (numpy, average ranks for ties) over all neurons, per quartile and per layer, and the median within-layer
  Base-peak percentile of the top-1% and top-5% most-moved neurons (low = dormant neurons were recruited).
- *Looped transformers (`ouro`, `total_ut_steps > 1`)*: `Adapter.loop_steps` reads `total_ut_steps`; `assay transplant`
  captures the final decoder layer on pass `ut_step` (default: the last pass, `1..loop_steps`, CLI `--ut-step`) and
  emits a warning that dynamic `early_exit_gate` routing (bucket `other`) is not exercised at a fixed exit pass.
  Single-pass instruments refuse `loop_steps > 1` explicitly.

**Integrity.** Base and Target must share one parameter dtype (resolved once from Base under `--dtype auto`, unless
`allow_dtype_mismatch=True` is passed in Python). `patch_weights` puts the original tensors back in `finally`, even
after an exception; `full_weights_sha256` (name, dtype, shape and raw bytes of every unique parameter) of both models
must match before and after, or the CLI exits 1. Components are scored one at a time and the network is nonlinear, so
recoveries are not additive.

## 8. Pre-registration integrity & provenance (`assay prereg`; `assay.core.prereg`)

`PreregSpec` freezes `verb`, `model`, optional `model_revision`, `recipe` (canonicalized with `recipe_sha256`),
`prompts`, `thresholds`, minimum `n_controls`, `seed`, `notes` and `created_utc` into a canonical sorted-key RFC 8259
JSON payload with integrity digest `spec_sha256 = SHA-256(canonical_json)`. Loading a saved pre-registration requires
a valid lowercase 64-hex `spec_sha256` matching the canonical payload and rejects unknown top-level keys or mismatched
derived fields.

`verify_result_against_prereg` checks verb identity, model name, canonical recipe and recipe SHA-256, realized control
budget (`realized_n_controls >= frozen` for null-calibrated verbs, taking `min(n_controls, n_unique_null_circuits, ...)`
on combinatorial circuit/mediator pools and `0` whenever a split-inference run falls back to `exploratory=True`), exact
seed (when stochastic), prompt count and text equality, and every frozen threshold (missing threshold keys are reported
as deviations). `provenance_receipt` binds raw file SHA-256 hashes of both files plus the canonical result JSON hash
into a deterministic `receipt_sha256` (CLI exits `0` on compliance, `1` on deviation or integrity failure).

*Caveat:* SHA-256 is unkeyed, so anyone with write access to the file can recompute `spec_sha256`. Tamper-evidence and
proof that the specification predated data inspection require committing or timestamping `spec_sha256` externally
before running experiments.

## 9. Neuron discovery scanner (`assay scan`; `assay.analysis.scan`)

Every scan emits leads to test causally (via `audit_recipe` or `ablation_test`) and supports `.to_recipe(k, dose)`
(`--emit-recipe`) to emit a canonical `RecipeSpec`:

- **Weight-space scan (`scan_weight_neurons`, zero forward passes):** uses the cached unembedding Gram matrix
  (`unembedding_gram`), post-MLP-norm-folded write norms, and streamed vocabulary-logit excess kurtosis and skewness
  (4,096-token vocabulary chunks × 256-neuron blocks, never building `[V, d_mlp]`) to rank entropy-null candidates
  (lowest `eta_u`), high-kurtosis vocabulary writers, and top write-norm neurons with within-layer robust z-scores and
  empirical percentiles.
- **Contrastive train/eval scan (`scan_contrastive_neurons`):** deterministically partitions positive and negative
  prompts into disjoint TRAIN and EVAL splits (`train_split_sha256`, `eval_split_sha256`), runs separate TRAIN forwards
  to rank every `(layer, neuron)` and orient its pole by `|Cohen's d|` (tie-broken by `|mean_diff|`), and then evaluates
  only the top-`k` candidates on disjoint EVAL forwards (zero shared padding or label leakage). Reports held-out
  oriented AUROC, Cohen's d, shared-permutation label nulls via `empirical_p_upper` (preserving cross-neuron
  correlation under the null), and `holm_bonferroni` adjusted `p_perm_holm` across the `k` candidates. Built-in presets:
  `injection`, `factual_vs_math`, `formal_vs_casual`. *Caveat:* held-out AUROC measures correlational separation, not
  causal necessity or sufficiency.
- **Activation outlier scan (`scan_activation_outliers`):** one-pass `record` scan separating position 0 (first real
  token per sequence) from body tokens (`r >= 1`), flagging position-0 massive activations
  (`pos0_abs_max > 10 * max(body_abs_max, 1e-6)`), heavy-tail body excess kurtosis and crest factor, and dead neurons
  (`body_abs_max <= 1e-8`).

## 10. Directional concept erasure (`assay erase`; `assay.analysis.erasure`)

- **Direction extraction (`extract_concept_direction`):** splits positive and negative texts into disjoint TRAIN and
  EVAL sets (`train_split_sha256`, `eval_split_sha256`), runs separate forwards, computes the unit mean-difference
  residual vector `u = (mean(R_pos_train) - mean(R_neg_train)) / ||...||_2` strictly on TRAIN, and evaluates held-out
  projection AUROC and Cohen's d on EVAL.
- **Causal erasure against orthogonal nulls (`causal_erasure_test`):** applies
  `ResidProjectOut(layer, u, strength)` (`r <- r - strength * (r · u) u`) and reports residual projection RMS drop
  `1 - rms_after / max(rms_before, 1e-12)`, held-out AUROC before/after, last-token `target_kl` and `target_js` on
  eval target texts, next-token `collateral_kl` and `collateral_js` on disjoint held-out passages, and
  `selectivity_ratio = target_kl / max(collateral_kl, 1e-8)`. Ranked via `empirical_p_upper` against `n_controls`
  Haar-uniform unit directions orthogonal to `u` (`haar_orthogonal_directions`, double Gram-Schmidt for float64-exact
  `u · w == 0`).
- **Compiled weight parity (`compile_erasure`, `erasure_equality_check`):** reversibly orthogonalizes `down_proj`
  weights (and bias, if present, transparently across Linear and Conv1D layouts) via
  `W_down <- (I - strength * u u^T) W_down`, verifies `down_proj`-hook parity within `verify.tolerance`, measures
  write leakage `||u^T W_down||_F` before vs after, and verifies bit-for-bit `full_weights_sha256` restoration.
  *Caveat:* projecting out one linear direction at layer `L` removes its linear projection at that layer only;
  downstream attention and MLP blocks can partially re-create correlated features.

## 11. Logit-lens trajectory (`assay trajectory`; `assay.analysis.trajectory`)

Captures decoder-layer residual outputs `0..n_layers-1` in one forward pass without materializing `[B, T, V]` logits,
streaming `h.adapter.unembed` `chunk_rows` rows at a time:

- **Clean trajectory (`trace_logit_trajectory`):** per-layer next-token NLL, Shannon entropy `H(P_L)`,
  `KL(P_final || P_L)`, `JS(P_final, P_L)`, top-1 agreement with the final layer, and median `||r^(L)||_2`.
- **Steered trajectory & causality barrier (`compare_steered_trajectory`):** compares clean vs recipe-steered
  layerwise distributions (`kl_clean_to_steered`, `js_clean_to_steered`, `delta_entropy`, `delta_nll`,
  `top1_flip_rate`, `resid_l2_diff`) and checks the exact **causality barrier**: every layer `L < min(recipe.layers)`
  must exhibit zero KL and zero residual difference (`causality_barrier_ok`; CLI exits `1` if violated).
- **Per-token grid (`token_logit_lens_grid`):** per-`(layer, token)` top-1 token, probability, and entropy for one
  prompt (`max_tokens <= 256`, optional recipe).
- **Tuned Lens trajectory (`trace_tuned_lens_trajectory`, `--tuned-lens`):** delegates directly to Section 15's
  closed-form train/eval ridge Tuned Lens (`evaluate_tuned_lens`).

*Caveat:* applying the final norm and unembedding to intermediate residuals assumes a shared basis; treat early-layer
logit-lens curves as descriptive probes, not causal mediation. Compare against `--tuned-lens` to separate linear basis
rotation from genuine late computation.

## 12. Run comparison and reporting (`assay compare`, `assay report`)

- **Side-by-side comparison (`assay.analysis.compare.compare_runs`):** validates that both inputs share a recognized
  assay kind, flattens nested structures into collision-free RFC-6901 pointer keys (`/seg`, preserving empty dicts and
  list lengths) paired with readable dotted display paths, checks every comparable finite scalar within
  `|b - a| <= atol + rtol * max(|a|, |b|)` (defaults `rtol = 1e-9`, `atol = 1e-12`, using exact arbitrary-precision
  rational differences above `2**53` and preserving exact original `int | float` operands on `MetricDiff`), and surfaces
  setting/provenance differences, boolean or categorical verdict changes, and scalar sign flips. `exact_match` requires
  zero setting diffs, zero verdict changes, zero sign flips, and all numeric metrics within tolerance.
- **Technical reports (`assay.analysis.report`):** `render_markdown_report` and `render_html_report` render any saved
  `assay --json` payload into GitHub-flavoured Markdown or standalone zero-external-asset HTML5 (every data string
  strictly escaped via `html.escape(..., quote=True)`, zero `<script>` tags, zero external URLs).

## 13. Attention-head patching, AtP, circuits & mediators (`assay patch`; `assay.analysis.patching`)

- **Reversible `o_proj` weight compilation (`compile_head_edit`, `head_equality_check`):** scales or zeroes the column
  block `W_o[:, head * d_head : (head + 1) * d_head]` (handling `nn.Linear` and GPT-2 `Conv1D` views transparently)
  and proves `HeadIntervention` hook parity within `verify.tolerance` with bit-for-bit `full_weights_sha256`
  restoration.
- **Direct Logit Attribution (`direct_logit_attribution`, `--mode dla`):** decomposes `logit[target] - logit[foil]` at
  the final token into embedding, per-head `o_proj` writes, per-layer MLP writes, and bias contributions projected
  through the exact final-norm linear operator (checking `reconstruction_max_abs_err` against the full forward pass).
- **Null-calibrated activation patching (`activation_patching`, `--mode denoise | noise`):** runs counterfactual
  denoising (patching clean into corrupt) or noising (corrupt into clean) across attention heads, MLPs, or residual
  streams (`--granularity head | mlp | resid`) with a single frozen patch-position policy (`positions="auto"` resolved
  once across the full dataset before any split) and strict unique-observation deduplication (`(clean, corrupt,
  target_id, foil_id)`). When `split_inference=True` (default), at least 4 unique prompt-pair observations exist (`>= 2`
  per split; duplicate collapse raises `ValueError` unless `allow_overlap=True`, which marks `exploratory=True` and omits
  p-values), and `n_controls > 0`, prompt pairs are split 50/50 deterministically via `SeedSequence(seed)` into disjoint
  TRAIN (component discovery/ranking) and EVAL sets. Each pre-selected `top_k` component is calibrated via conservative
  intersection-union `p_raw = max(p_localization_raw, p_task_raw)`: `p_localization_raw` ranks the component on EVAL
  against `n_controls` matched-layer unselected controls (falling back to cross-layer unselected controls with a warning
  when the same-layer pool is smaller), while `p_task_raw` repeats the full `TRAIN argmax -> EVAL raw signed delta`
  pipeline across `n_controls` random-vocabulary equivalence-class tuples `U^(b)` (preserving exact target/foil token
  repetition classes with zero extra forward passes via column slicing), preventing random-weight head heterogeneity from
  producing false positives. Both observed discovery and every random-vocabulary draw `U^(b)` rank TRAIN units by the
  exact same rule (`delta / train_gap` when `|train_gap| >= 1e-9` else raw signed `delta`, tie-broken by `(layer, head)`),
  while `p_task_raw` compares raw signed `delta_logit_diff` on EVAL via `empirical_p_upper` (avoiding division by
  near-zero random-token EVAL gaps). Under a reverse-signed contrast (`train_gap < -1e-9`), recovery ranking selects
  negative-`delta` units that move corrupt toward clean, whereas upper-tail `p_task_raw` tests positive
  `target - foil` shifts; clean-favored tokens should therefore be passed as `target_tokens` (`baseline_gap > 0`).
  Reports `train_effect`, `eval_effect`, `p_localization_raw`, `p_task_raw`, `p_raw`, step-down `holm_bonferroni`
  `p_holm` across `top_k`, and 95% bootstrap CIs (`inference_mode="split_train_eval"`). When `split_inference=False`,
  `< 4` unique pairs are supplied (`allow_overlap=True`), or `n_controls == 0`, runs in `exploratory_no_split` mode
  (`exploratory=True`, `p_raw=None`, `p_holm=None`, `significant=False`).
- **Attribution Patching with faithfulness verification (`attribution_patching`, `--mode atp`):** computes first-order
  linearized head and MLP attributions in O(2) forwards + O(1) backward using zero-parameter-grad `torch.autograd.grad`,
  then verifies the top-`k` heads plus matched random controls against exact causal patching and reports empirical
  faithfulness (`faithfulness_spearman_rho`, `faithfulness_pearson_r`, `faithfulness_max_abs_err`, and gate
  `faithfulness_passed = rho >= 0.7`).
- **Disjoint train/eval circuit discovery (`discover_and_verify_circuit`, `--mode circuit`):** resolves
  `positions="auto"` once across the full validated pair list (`train_effective_positions == eval_effective_positions`),
  deduplicates unique prompt-pair observations (`>= 2` unique pairs required on both TRAIN and EVAL unless
  `allow_overlap=True`), partitions pairs deterministically (`train_split_sha256`, `eval_split_sha256`), freezes the
  top-`k` heads strictly on TRAIN, and evaluates sufficiency recovery and necessity drop on disjoint EVAL with 95%
  bootstrap CIs. Calibrates via intersection-union `p_sufficiency = max(p_sufficiency_vs_random_circuits,
  p_sufficiency_vs_random_tokens)` and `p_necessity = max(p_necessity_vs_random_circuits, p_necessity_vs_random_tokens)`:
  random circuits are sampled strictly **without replacement** up to `min(n_controls, null_circuit_capacity)` unique
  matched-per-layer-cardinality circuits (recording realized `n_controls` alongside `n_controls_requested`), and
  random-token nulls repeat the full `TRAIN discovery -> EVAL raw signed sufficiency/necessity delta` pipeline on
  `n_controls` random-vocabulary equivalence-class tuples `U^(b)`. Every tuple `U^(b)` computes its own `null_train_gap`
  on TRAIN and ranks heads by the identical recovery rule (`delta / null_train_gap` when `|null_train_gap| >= 1e-9` else
  `delta`, tie-broken by `(layer, head)`) as observed discovery, then compares raw signed EVAL sufficiency/necessity
  deltas via `empirical_p_upper` (so `target_tokens` should denote the clean-favored token, `baseline_gap > 0`).
  Optionally verifies multi-layer compiled `o_proj` parity (`--compile-check`).
- **Multiple-mediator & backup-head audit (`mediator_interaction_audit`, `--mode mediators`):** freezes `positions="auto"`
  across all pairs, deduplicates unique prompt-pair observations before splitting, compares the joint circuit causal
  effect against the sum of marginal single-head effects (`interaction_surplus`, `additivity_ratio`,
  `interaction_regime`), ranks `|interaction_surplus|` against without-replacement matched random-circuit nulls
  (exploratory interaction test), and computes the pairwise conditional amplification matrix `Delta(B | !A)` vs.
  `Delta(B)` (`backup_amplification`, `backup_detected`).

## 14. Features: 4-axis LRH, 5-axis SAE audit & 4-way basis showdown (`assay features`; `assay.analysis.features`)

- **4-Axis LRH decomposition (`audit_linear_representation`, `--mode lrh`):** tests four operational axes of a
  train-fit linear concept direction at layer `L` with strictly deduplicated, unique-prompt disjoint TRAIN/EVAL splits
  (`>= 4` unique prompts per class, `>= 2` per split; Template A/B overlap rejected unless `allow_overlap=True`, which
  marks `exploratory=True` and blocks passing verdicts) and Holm-Bonferroni FWER control across the **4 primary axis
  p-values** (`read`, `erase`, `steer`, `cross_template` — 3 axes if Template B is absent; defaults `n_perm=99`,
  `n_controls=79` so `4/80 = 0.05 <= alpha` is genuinely reachable):
  1. **READ:** held-out linear AUROC and Cohen's d vs. label-permutation null (`n_perm`).
  2. **ERASE:** residual projection RMS drop, target KL, and selectivity ratio calibrated against `n_controls`
     **exchangeable TRAIN label-permutation directions** `u_perm^{(j)}` (fitted on the exact same training activations
     under permuted labels and evaluated with the identical `ResidProjectOut` intervention on EVAL; geometric
     Haar-orthogonal p-values are available strictly as optional secondary metadata via
     `include_orthogonal_diagnostic=True`).
  3. **STEER:** bidirectional `±dose` steering KL, Jensen-Shannon divergence, and monotonic projection shift calibrated
     against the same `n_controls` exchangeable TRAIN label-permutation directions under identical `ResidAdd`
     interventions on EVAL.
  4. **CROSS-TEMPLATE:** cosine similarity and cross-template transfer AUROC (`A -> B` and `B -> A`, combined via
     intersection-union `max(p_a_to_b, p_b_to_a)`) on paired disjoint template suites (`factual_vs_math`,
     `formal_vs_casual`, `sentiment`).
  Computes per-axis `min_attainable_p_holm` and `power_sufficient`, emitting an `UNDERPOWERED:` warning whenever any
  axis cannot reach `alpha`. Flags `lrh_dissociation = True` strictly as `read_passes and not (erase_passes and steer_passes)`
  only when causal axes (`erase`, `steer`) are sufficiently powered (forcing `lrh_dissociation = False` with a warning
  otherwise).
- **5-Axis SAE feature falsification (`audit_sae_feature`, `--mode sae`):** loads pure-safetensors `SAEWeights`
  (`relu`, `topk`, `jumprelu`) and audits feature `j` across five axes: (1) reconstruction L0, explained variance `R^2`,
  and reconstruction KL; (2) decoder sibling cosine absorption warning (`max_sibling_cosine`); (3) **error-term-preserving
  ablation** (`sae_ablate_residual`, keeping `e = x - x_hat(z)` intact and verifying `error_term_identity_max_diff`)
  against `n_controls` active same-SAE features (Holm-adjusted); (4) steering target KL against both random SAE
  features and Haar-random directions; and (5) alignment with native MLP neurons and `eta_U`.
- **Pure-NumPy FastICA & 4-way basis showdown (`fit_fastica`, `compare_concept_bases`, `--mode compare`):** fits
  `linear_probe`, `native_mlp_neuron`, `fastica` (symmetric decorrelation with log-cosh contrast), and optional
  `sae_feature` strictly on TRAIN and evaluates all four bases on the identical disjoint EVAL split across AUROC,
  erasure selectivity, and steering KL (all Holm-adjusted), alongside their pairwise direction cosine matrix.

## 15. Representation geometry & closed-form Tuned Lens (`assay geometry`; `assay.analysis.geometry`)

- **Debiased linear CKA (`debiased_linear_cka`):** implements the exact Song et al. (2012) unbiased HSIC estimator on
  column-centered Gram matrices in float64 alongside biased linear CKA (Kornblith et al. 2019). Eliminates the severe
  upward finite-sample bias of biased CKA when `N < d` while preserving orthogonal-rotation, isotropic-scaling, and
  translation invariance.
- **Layerwise spectral & anisotropy profile (`layer_spectral_profile`, `--mode spectrum`):** captures all decoder-layer
  residuals (skipping BOS by default) and computes centered `effective_rank`, `stable_rank`, `participation_ratio`,
  `top1_variance_share`, exact O(Nd) off-diagonal `mean_pairwise_cosine` (anisotropy), and `median_resid_norm`.
- **Base x Target alignment matrix (`representation_alignment_matrix`, `--mode align`):** computes the full
  `n_layers_base x n_layers_target` debiased (and biased) CKA matrix, identifies each base layer's peak target layer
  and `depth_shifts`, tests diagonal alignment via `n_perm` row permutations (`empirical_p_upper` + `holm_bonferroni`),
  and optionally computes held-out diagonal orthogonal Procrustes `R_rot`.
- **Closed-form ridge Tuned Lens (`fit_tuned_lens`, `evaluate_tuned_lens`, `--mode tuned-lens`):** fits per-layer
  affine residual-to-final translators `h_hat = h + (h - mu) W + b` strictly on disjoint calibration texts via closed-form
  ridge regression (automatically choosing the primal `d x d` or dual `N x N` solver, verified to agree to `< 1e-11` in
  float64), then evaluates held-out KL reduction `KL(P_final || P_raw) - KL(P_final || P_tuned)` on disjoint eval texts
  with chunked unembedding, 95% bootstrap CIs, and `n_perm` row-shuffled target permutations (Holm-adjusted).

## 16. Hybrid recurrent-state & multi-lane residual auditing (`assay hybrid`; `assay.analysis.hybrid`)

- **Supported caches & error boundary:** Recurrent-state inspection and splicing support Assay's `HybridRecurrentCache`,
  Hugging Face `transformers >= 5.2` `DynamicCache` instances containing `LinearAttentionLayer` or
  `LinearAttentionAndFullAttentionLayer` entries (`Qwen3.5`, `Jamba`, `Falcon-H1`, standalone `Mamba`, and `Mamba2`),
  legacy `HybridCache`/`MambaCache` (`ssm_states`), and plain `dict[int, Tensor]` state mappings. Forward calls prefer
  the `cache` keyword argument and `.cache` output attribute on `transformers >= 5.24` before falling back to
  `past_key_values`/`cache_params`. Suffix scoring steps token-by-token on a deep clone (matching `[B, 1]` attention
  masks on pure-SSM caches) so implementations that read cached SSM states only on `seq_len == 1` decode steps consume
  the spliced state faithfully. Attention-only models or models lacking inspectable recurrent state tensors raise
  `UnsupportedArchitectureError` (a `ValueError` subclass).
- **Deep-cloning, full-cache hashing & reversible splicing (`clone_recurrent_cache`, `splice_recurrent_state`,
  `cache_state_sha256`, `cache_kv_sha256`, `cache_full_sha256`):** Because Hugging Face `DynamicCache` mutates KV,
  conv, counter, and recurrent attributes in place even under `use_cache=False`, suffix evaluation always runs on a
  deep-cloned cache (never aliasing caller tensors). `RecurrentStateSplice` snapshots and restores all `__dict__` and
  `__slots__` entries on both the cache object and every entry in `cache.layers` (removing attributes added inside the
  context), and SHA-256 hashes both recurrent states (`cache_state_sha256`) and KV/conv/metadata (`cache_kv_sha256`,
  combined in `cache_full_sha256`) before and after splicing; `caches_restored=True` holds only when both digests match
  bit-for-bit.
- **Decay-isolated state writes (`isolate_state_delta`):** Computes `delta_S = S_after - exp(log_decay_sum) * S_before`
  in float32 alongside a float64 reference (`f64_parity_ok`, `max_abs_f64_diff`, `rel_f64_diff`). A 1-D per-head
  `log_decay_sum` tensor is broadcast strictly along `head_axis` (default `1` for `[B, H, D_k, D_v]`), never inferred
  by matching an arbitrary dimension size (preventing silent mis-alignment when `n_heads == state_dim`).
- **State transfer audit (`audit_state_transfer`, `--mode state-transfer`):** For each counterfactual tuple
  `(donor_prefix, clean_prefix, neutral_prefix, suffix)`, splices donor recurrent states `S_l` into a deep clone of
  the clean cache while preserving clean KV/conv caches intact, scoring normalized logit-gap recovery, `KL(P_clean ||
  P_spliced)`, and greedy top-1 flip rate. Compares against:
  1. **Norm-matched scaled neutral placebos** at `placebo_scales` (default `1.0, 1.25, 1.5`), where each neutral state
     is Frobenius-matched per head to `scale * ||S_donor||`. `beats_all_placebos_gap` and `min_placebo_gap_margin` are
     **deterministic point-margin checks** against these fixed placebos (not p-values).
  2. **`n_controls` Frobenius-matched Haar-random Gaussian state draws** (calibrated via `empirical_p_upper` and
     3-test `holm_bonferroni` across gap recovery, KL, and flip rate, with `assess_holm_power` metadata and 95%
     bootstrap CIs). If donor, placebo, and Haar splices all yield `0.0` KL, `warnings` records an explicit
     `ZERO_STATE_EFFECT` diagnostic.
- **Multi-lane residual auditing (`audit_residual_lanes`, `--mode lanes`):** Requires architectures with
  `hc_count >= 2` exposing hookable `lane_gate` modules (currently exercised via `tiny_hybrid_model()` or custom wrapped
  multi-lane models; single-lane models raise `UnsupportedArchitectureError`). Measures per-lane and target-subset
  necessity KL (zeroing target lanes) and sufficiency retention `1 - KL(keep-only) / max(zero_all_kl, 1e-12)` against
  both exhaustive discrete subsets of cardinality `k` (p-value floor `1 / C(hc_count, k)`) and `n_controls`
  Haar-orthogonal rotated `k`-dimensional lane subspaces (`Q P Q^T`, 2-test Holm-Bonferroni). When explicit `layers`
  are specified, only those layers' `lane_gate` modules are hooked (the final `lane_readout.lane_gate` is included only
  when `layers is None` or `include_readout=True`).

## 17. Looped / recurrent-depth auditing (`assay loop`; `assay.analysis.looped`)

- **Scope & visit indexing (`record_loop_visits`):** Applies to native recurrent-depth models (`total_ut_steps > 1`,
  such as Ouro / `tiny_looped_model()`) or wrapper-looped decoder blocks, indexing every hidden state by
  `(pass_idx, layer_idx)` with remaining visits to readout `rem_vis = (loop_steps * n_layers - 1) - (pass_idx * n_layers + layer_idx)`.
- **Single-visit persistence (`audit_loop_persistence`, `--mode persistence`):** Injects a residual shift strictly on
  active (non-padding) tokens at one visit `(inject_pass, inject_layer)` and tracks KL, logit L2 shift, residual L2,
  norm retention, and cosine retention across passes `p' >= inject_pass`, calibrated against `n_controls`
  Haar-orthogonal unit directions at the exact same visit and L2 norm. `causality_barrier_ok` and
  `causality_barrier_max_diff` (aliased as `max_pre_visit_l2`) are **hook-isolation determinism sanity checks**
  confirming earlier visits `(p, L) < (inject_pass, inject_layer)` are unperturbed (`0.0`), not empirical scientific
  claims. When injecting on the final pass (`inject_pass == loop_steps - 1`), no subsequent recurrent pass exists to
  propagate through, so degenerate same-visit `final_resid_l2` and `final_cosine_retention` are marked `None` (`N/A`)
  and excluded from the Holm-Bonferroni family (`m = 2`: `final_kl`, `final_logit_shift`; otherwise `m = 4`).
  `pass_layer_l2_matrix` (`[loop_steps, n_layers]`) exposes the mean last-token residual L2 shift at every `(pass, layer)`
  visit (`0.0` strictly before the injection visit).
- **Norm-preserving Lorentz boost vs. Euclidean steering (`lorentz_boost_residual`, `compare_loop_steering_geometries`,
  `--mode geometry`):** `lorentz_boost_residual` applies an exact `SO+(1, d)` Lorentz/Möbius boost of rapidity
  `|eta| <= 15.0` along a validated unit direction `u` (`| ||u||_2 - 1 | <= 1e-3` unless `normalize=True`) using a
  cancellation-free float64 formulation `t' = 0.5 * ((1 + c) e^eta + (1 - c) e^-eta)`,
  `p' = 0.5 * ((1 + c) e^eta - (1 - c) e^-eta)` with `1 - c = 0.5 ||x_hat - u||^2` for `c >= 0` and
  `1 + c = 0.5 ||x_hat + u||^2` for `c < 0`, preserving `||x'||_2 == ||x||_2` even for near-aligned and anti-aligned
  vectors. At every dose and for every active (non-padding) token independently, Euclidean steering scales its push
  per token to match `delta_per_tok = ||h_lor - h||_2` for both target and control directions (recording
  `max_token_norm_mismatch` across all active tokens and directions, untouched by padding or activation sinks, and
  emitting an explicit warning whenever quantization mismatch exceeds `1e-3`, e.g., in `bfloat16`). Target
  and foil tokens are NEVER selected from `direction @ W_U`: they come either from explicit caller-provided
  `(target_token_id, foil_token_id)` or from the clean forward pass's own mean next-token top-2 logit margin, removing
  circularity against Haar-orthogonal controls.

## 18. Routed Mixture-of-Experts auditing (`assay moe`; `assay.analysis.moe`)

- **Architecture support:** Supports top-k routed MoE blocks exposing `gate`/`router` and `experts` as either legacy
  `nn.ModuleList` experts (`tiny_moe_model()`) or `transformers >= 5.2` packed 3D-tensor `Experts` modules
  (`Mixtral`, `Qwen2-MoE`, `Qwen3-MoE`, `OLMoE`, `DeepSeek-V2`, `DeepSeek-V3`), capturing actual router top-k indices
  when returned by `*TopKRouter` (including group-limited and bias-corrected routing in DeepSeek-V2/V3).
- **Routing diagnostics & router logit lens (`audit_moe_routing`, `--mode routing`):** Computes per-layer token-level
  routing Shannon entropy, normalized entropy `H / ln(E)`, effective experts `mean(exp(H))`, marginal effective
  experts, active expert count, load-balance Gini and CV, router top-1 minus top-2 confidence margins
  (`router_margin_mean`, `router_margin_std`, `router_margin_p10`), and exact router logit-lens agreement (projecting
  token embeddings through each layer's pre-MLP norm and `W_router`). Residual-norm Spearman correlations
  (`resid_norm_router_norm_spearman`, `resid_norm_router_margin_spearman`, `resid_norm_router_entropy_spearman`) hook
  the **pre-RMSNorm** residual stream entering the MoE/MLP sub-block (input to `post_attention_layernorm`), never the
  constant-norm post-RMSNorm router input.
- **Null-calibrated causal expert knockout (`audit_moe_experts`, `--mode knockout`):** Zeroes the target expert subset
  `T` (`|T| = k`) via forward hooks (down-projection output zeroing on `ModuleList`; `top_k_weights` masking on packed
  3D `Experts`) and optionally checks reversible compiled `W_down` zeroing (`--compile-check`, zeroing per-expert
  `down_proj` weights or packed 3D `down_proj[e]` slices and restoring bit-for-bit with `full_weights_sha256`).
  Controls satisfy three strict invariants:
  1. **Exchangeable non-target controls:** Every random and frequency-matched control subset `C` satisfies `C != T`
     (`k < E` required). For `k = 1`, `C != T` is strictly disjoint; for `k >= 2`, allowing distinct partially
     overlapping subsets preserves permutation exchangeability so dominant single experts do not inflate false-positive
     rates.
  2. **Strictly deduplicated & capped:** Control subsets are never repeated and sampling is capped at the exact
     combinatorial pool size (`C(E, k) - 1`); `empirical_p_upper` divides strictly by `1 + n_unique`, guaranteeing
     `p_holm >= min_attainable_p_holm` always.
  3. **Honest frequency-matched null:** Sampled strictly from distinct non-target subsets whose mean routing frequency
     falls within `±max(freq_match_rtol * target_freq, 0.25 / E)` (active when `target_freq > 0`), never silently padded
     with unmatched random subsets (`freq_pool_size`, `n_unique_freq_controls`). If the frequency-matched pool is empty
     or identical to the random control pool (`freq_null_redundant_with_random=True`), the redundant null is not
     double-counted in the Holm-Bonferroni family (`m = 2` instead of `4`), and `assess_holm_power` uses exact
     `per_test_n_null` budgets.

## Controls on the whole model

`make_control(h, "reinit" | "permute")` returns a deep copy of the model with its learned structure destroyed:

- `reinit` reinitialises every block and keeps the embeddings;
- `permute` shuffles every block matrix, which preserves the weight distribution.

Running the same instrument on a control gives the "legible by chance" baseline, so a rate can be reported as
trained minus control.
