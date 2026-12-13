<div align="center">

<img src="assets/assay-banner.svg" alt="Assay: Falsification-first mechanistic interpretability for open-weight LLMs" width="100%">

<br><br>

**Null-calibrated neuron auditing, attention-head patching & circuit verification, 4-axis LRH & SAE falsification, reversible weight transplants, and representation geometry for open-weight language models.**

<br>

[![CI](https://img.shields.io/github/actions/workflow/status/neutroxium/assay/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/neutroxium/assay/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square)
![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2d6a4f?style=flat-square)
![Version v0.6.0](https://img.shields.io/badge/version-v0.6.0-1f4e79?style=flat-square)
![Offline Tests](https://img.shields.io/badge/offline%20tests-1011%20passing-2d6a4f?style=flat-square)
![CPU-First · Zero Telemetry](https://img.shields.io/badge/runtime-CPU--first%20%C2%B7%20zero%20telemetry-334155?style=flat-square)

<br>

[Quickstart](#quickstart) &nbsp;·&nbsp; [Instruments](#instruments--nulls) &nbsp;·&nbsp; [Python API](#python-api) &nbsp;·&nbsp; [Workbench](#local-workbench) &nbsp;·&nbsp; [Benchmarks](#empirical-validation) &nbsp;·&nbsp; [CLI Reference](#command-line-reference) &nbsp;·&nbsp; [Methods](docs/METHODS.md) &nbsp;·&nbsp; [Caveats](#caveats)

<br>

<img src="assets/workbench-preview.png" alt="Assay Local Workbench rendering a transplant audit" width="96%">
<br>
<sub><i>Live capture of the local loopback workbench (<code>assay serve</code>) rendering an offline <code>assay transplant --tiny --layer-profile --procrustes --synergy</code> audit: bit-for-bit SHA-256 weight restoration checks, component sufficiency vs. necessity knockout bars, and JSON / Markdown / HTML / SVG exports.</i></sub>

</div>

<br>

Assay turns claims about individual MLP neurons, residual directions, and fine-tuning weight diffs into null-calibrated measurements. Every claim-shaped metric is ranked against matched controls (random same-layer neurons, Haar-rotated write-norm-matched mixtures, Haar-orthogonal residual directions, random pairs, or permuted weight diffs) using one conservative empirical p-value estimator. Batched controls agree with plain forward hooks to float64 rounding, compiled edits match hooks within dtype tolerance and restore weights bit-for-bit, and every command emits strict RFC 8259 JSON on a CPU without phoning home.

<table>
<tr>
<td width="50%" valign="top">

### Falsification-First Guarantees

- **Matched null calibration** — every causal test ranks against exchangeable controls using `p = (1 + #{c >= T - 1e-12}) / (n + 1)` with Holm-Bonferroni / Benjamini-Hochberg adjustments and prompt-level 95% percentile bootstrap CIs.
- **Exact weight & batch parity** — single-layer edits, multi-layer recipes, directional erasures, and attention-head zeroing/scaling compile into `down_proj` / `o_proj` weights, match hooked logits within dtype tolerance, and verify bit-for-bit SHA-256 restoration. The chunked engine matches naive hooks to `< 1e-11` in float64.
- **Pre-registration digests** — `assay prereg` freezes verb, model, canonical recipe SHA-256, prompts, seed, control budget, and thresholds into a canonical SHA-256 integrity JSON (tamper-evident when `spec_sha256` is committed externally) and issues deterministic provenance receipts.
- **Strict leakage hygiene** — disjoint calibration/evaluation passage slots, separate train/eval forwards with SHA-256 split digests in `scan`, `erasure`, `procrustes`, `patch`, `features`, and `geometry` (`tuned_lens`), and exact pre-edit causality-barrier checks in `trajectory`.
- **Safe by default** — `trust_remote_code=False`, safetensors-only weights and SAEs, header preflight before loading, pure-safetensors LoRA merging, loopback-only stdlib workbench with strict CSP, and zero telemetry.

</td>
<td width="50%" valign="top">

### Complete Mechanistic Toolkit

- **Attention-head patching, circuits & mediators (`patch`)** — exact DLA, null-calibrated activation patching (`head`/`mlp`/`resid`), AtP with empirical faithfulness Spearman `rho`, disjoint train/eval circuit discovery with `o_proj` weight parity, and multiple-mediator / backup-head audits.
- **4-axis LRH, SAE falsification & 4-way basis showdown (`features`)** — `READ | ERASE | STEER | CROSS-TEMPLATE` LRH decomposition with dissociation detection, 5-axis pure-safetensors SAE audit (error-term-preserving ablation & sibling absorption), and 4-way Probe / MLP / FastICA / SAE showdown on one shared split.
- **Representation geometry & Tuned Lens (`geometry`, `trajectory`)** — exact debiased linear CKA (`N < d` safe), `L x L` Base x Target alignment with depth shifts, spectral anisotropy, and closed-form ridge Tuned Lens vs. Raw Logit Lens.
- **4-axis neuron audit & Base -> Target transplants (`audit`, `transplant`)** — natural range, random neurons, Haar mixtures, position splits, component/layer/neuron transplants, multi-stage chains, and minimum-norm orthogonal Procrustes geometry.
- **Discovery, erasure, phase & reports (`scan`, `erase`, `phase`, `verify`, `compare`, `report`)** — weight/contrastive/outlier scans, Haar-orthogonal erasure, 1D/2D dose landscapes, SwiGLU oscilloscope, and zero-external-asset Markdown/HTML reports.

</td>
</tr>
</table>

<br>

## Architecture

<div align="center">
<img src="assets/architecture.svg" alt="Assay system pipeline diagram" width="100%">
</div>

All dependencies point strictly one way (`web -> cli -> analysis -> core`, 36 Python modules). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module tree and invariants, and [docs/METHODS.md](docs/METHODS.md) for exact equations, nulls, and thresholds.

## Instruments & Nulls

| instrument | question it answers | matched null / verification |
|---|---|---|
| **`audit`** | Does a steering recipe move the model more than the same doses elsewhere, within natural activation range, via prompt or generation tokens? | Random same-layer neurons; Haar-rotated write-norm-matched mixtures; Holm p-values; prompt bootstrap 95% CIs |
| **`ablate` / `steer`** | Does clamping a neuron at its own top firing positions change next-token logits more than clamping other active neurons at theirs? | Exchangeable own-top-K ablation over random active same-layer neurons (`steer` is descriptive) |
| **`phase`** | How does a recipe behave across signed dose multipliers (`curve`), and where do two neurons interact on a 2D dose grid (`landscape`)? | Scaled rotated mixtures + LOO max-stat `p_sweep`; random pairs per cell + LOO max-stat `p_grid` + Holm p-values |
| **`interactions`** | Which neurons couple in weight space (`coupled`), do two edits add linearly (`synergy`), and do sparse neurons carry a contrastive vector (`decompose`)? | Robust z-scores; double-gated random pairs; Haar-rotated basis + random neurons + three-part privilege gate |
| **`oscilloscope`** | Is a SwiGLU neuron driven by its gate or up channel? How much of its write survives the final norm into vocabulary logits? | Within-layer percentiles; radial-projected `eta_U`; exact `act(g) * u` reconstruction check |
| **`verify`** | Does a single-layer procedure or multi-layer recipe hook equal the exact same edit compiled into `down_proj` weights? | Matched random edits; hooked-vs-compiled logit tolerance check; bit-for-bit SHA-256 weight restoration |
| **`transplant`** | Where did fine-tuning put the behavior change across components, layers, neurons, training stages, and residual geometry? | Norm-matched SwiGLU channels; random-subset & permuted-index neuron nulls (Holm); Procrustes drift-permutation null (Holm); SHA-256 restore |
| **`scan`** | Which neurons stand out in weights (zero forwards), separate contrastive prompts out-of-sample, or act as pos-0 sinks / outliers? | Within-layer robust z-scores; disjoint train/eval split + shared-permutation Holm p-values (leads only; emits `RecipeSpec`) |
| **`erase`** | Does projecting out a train-fit residual direction causally shift target prompts more selectively than orthogonal directions? | Haar-uniform unit directions orthogonal to `u`; compiled `down_proj` orthogonalization parity + SHA-256 restore |
| **`trajectory`** | How do logit-lens NLL, entropy, KL/JS, and residual norms evolve layer-by-layer cleanly, under a steering recipe, or via `--tuned-lens`? | Exact pre-edit causality barrier (`KL == 0` and `||dr|| == 0` for all `L < min(recipe.layers)`); closed-form Tuned Lens permutation null |
| **`patch`** | Which attention heads, MLPs, or circuits causally carry a counterfactual task, how faithful is AtP, and do heads act as backup mediators? | Matched random units & per-layer-cardinality random circuits (Holm + 95% CIs); empirical AtP faithfulness `rho`; compiled `o_proj` parity + SHA-256 restore |
| **`features`** | Does a concept satisfy all 4 LRH axes (`READ`, `ERASE`, `STEER`, `CROSS-TEMPLATE`), does an SAE feature beat nulls, and which basis wins? | Shared-split permutation + Haar-orthogonal + active-SAE-feature nulls (Holm); error-term-preserving SAE ablation; 4-way Probe/MLP/FastICA/SAE showdown |
| **`geometry`** | How do layerwise effective rank & anisotropy behave, how do Base x Target layers align without `N < d` bias, and does Tuned Lens beat Raw Logit Lens? | Exact Song et al. debiased linear CKA + row-permutation diagonal nulls (Holm) + Procrustes `R_rot`; closed-form train/eval Tuned Lens vs. shuffled-target null |
| **`prereg`** | Do a saved result file's verb, model, recipe, prompts, seed, control budget, and thresholds match a frozen pre-registration? | Canonical SHA-256 `spec_sha256` tamper check + deterministic `receipt_sha256` provenance receipt |
| **`compare` / `report`** | Do two saved runs reproduce within `(rtol, atol)` without verdict or sign flips? Render any JSON run as Markdown or standalone HTML. | Strict scalar tolerance diffing, verdict/setting diffs, zero-script HTML-escaped report rendering |

## Quickstart

```bash
git clone https://github.com/neutroxium/assay.git
cd assay
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Verify the installation completely offline in a few seconds with `--tiny` (random weights, zero downloads):

```bash
assay doctor
assay audit "L1 N5 +1.0 L2 N9 -0.5" --tiny
assay patch --mode circuit --preset ioi --compile-check --tiny
assay features --mode lrh --layer 1 --preset factual_vs_math --tiny
assay geometry --mode tuned-lens --tiny
assay transplant --tiny --layer-profile --procrustes --synergy
```

Run on an open-weight checkpoint (downloads `Qwen/Qwen3-0.6B`, ~1.5 GB, cached locally with dose units):

```bash
assay audit "L16 N570 +1.3" --model Qwen/Qwen3-0.6B --n-controls 49 --n-mixtures 49 --out audit.json
assay report audit.json --format html --out audit_report.html
```

Helper setup scripts are provided at [scripts/setup.sh](scripts/setup.sh) and [scripts/setup_windows.ps1](scripts/setup_windows.ps1).

## Python API

```python
import assay

# 1. Load a checkpoint (or use assay.tiny_model("qwen3") offline)
h = assay.load_model("Qwen/Qwen3-0.6B", dtype="auto")

# 2. Freeze a pre-registration spec before running
spec = assay.PreregSpec(verb="audit", model=h.name, recipe="L16 N570 +1.3", prompts=("Who are you?",), n_controls=19, seed=0)
spec.save("prereg.json")

# 3. Run the 4-axis recipe audit and verify compliance
res = assay.audit_recipe(h, "L16 N570 +1.3", prompts=["Who are you?"], n_controls=19, n_mixtures=19, seed=0)
check = assay.verify_result_against_prereg(res.to_dict(), spec)
print(check.passed, res.prompt_kl_ci_95, res.holm_p_values)

# 4. Discover contrastive neurons -> emit canonical RecipeSpec -> verify multi-layer weight parity
scan = assay.scan_contrastive_neurons(h, layers=[14, 16], preset="factual_vs_math", k=10, n_perm=49, seed=0)
recipe = scan.to_recipe(k=3, dose=1.0)
eq = assay.recipe_equality_check(h, recipe, ["The quick brown fox jumps over the lazy dog."])
assert eq.equal and eq.restored

# 5. Attention-head circuit discovery with o_proj parity, 4-axis LRH, and closed-form Tuned Lens
suite = assay.get_patching_preset("ioi")
cir = assay.discover_and_verify_circuit(h, suite["clean_prompts"], suite["corrupt_prompts"], suite["targets"], suite["foils"], k_heads=4, compile_check=True)
lrh = assay.audit_linear_representation(h, layer=14, preset="factual_vs_math", n_controls=19, n_perm=49)
tl = assay.evaluate_tuned_lens(h, ridge_alpha=1.0, n_perm=19)

# 6. Diff Base -> Target with per-layer profile, synergy, Procrustes geometry, and debiased CKA alignment
base, tuned = assay.load_model("Qwen/Qwen3-0.6B-Base"), assay.load_model("Qwen/Qwen3-0.6B")
tr = assay.audit_transplant(base, tuned, run_layer_profile=True, run_component_synergy=True, run_procrustes=True)
aln = assay.representation_alignment_matrix(base, tuned, n_perm=19)
markdown = assay.render_markdown_report(tr)
```

`import assay` is lazy and fast; every public symbol is listed in `assay.__all__`.

## Local Workbench

```bash
assay serve                                                    # opens http://127.0.0.1:7860/
assay serve --port 0 --no-browser --preload transplant.json    # preload any saved --json run
```

The workbench runs on the Python standard library with zero build step and zero external assets:

- Covers all 18 model/inspection verbs (`transplant`, `audit`, `phase_curve`, `phase_landscape`, `ablate`, `scan`, `erase`, `patch`, `features`, `geometry`, `oscilloscope`, `trajectory`, `steer`, `verify`, `decompose`, `interactions_coupled`, `interactions_synergy`, `info`) through the exact same CLI parsers and execution functions.
- Pure DOM/SVG charts for every JSON payload (including `patch` heatmaps / AtP scatter / circuit null strips / mediator tables, `features` 4-axis LRH verdict badges / 4-way basis showdown bars / SAE audits, `geometry` `L x L` debiased CKA heatmaps / spectral curves / Tuned Lens curves, `scan`, `erase`, `trajectory`, extended `transplant`, `compare`, `info`, and `prereg`).
- One-click **Export JSON**, **Export Markdown**, **Export HTML**, and **Export SVG**, plus a built-in **Side-by-Side Run Comparison** panel in **Runs & JSON Inspector**.
- One job runs at a time, up to 4 queued, cooperative layer-level cancellation, and one cached model (or Base + Target pair) in memory.

> **Security boundary:** `assay serve` binds only to loopback (`127.0.0.1`, `::1`, or `localhost`), enforces `Host` + `Origin`/`Sec-Fetch-Site` + per-process `X-Assay-Token` + strict CSP, refuses arbitrary input/output file paths over HTTP (`/api/compare`, `/api/report`, prompt/role/SAE/output files), and validates local model/adapter checkpoint directories through the same safetensors and config preflight as the CLI. However, **any other process or user on the same machine can reach a loopback port** (and load any local checkpoint directory the account can read) — read [SECURITY.md](SECURITY.md#the-local-workbench-assay-serve) before using it on a shared host.

## Empirical Validation

Assay `v0.6.0` ships with a completed pre-registered real-model GPU validation suite across **`Qwen/Qwen3-0.6B`** and **`Qwen/Qwen3-1.7B`** (`Base -> Target` pairs, `NVIDIA L4 22 GB`, `bfloat16`, `seed = 0`, `38.4 min` end-to-end): **`10/10` studies completed**, `10/10` provenance receipts passed, and `42/42` artifact SHA-256 hashes verified ([full report & caveats](docs/EMPIRICAL_BENCHMARKS_V06.md), [manifest](benchmarks/v06_l4_manifest.json), [summary](benchmarks/v06_l4_summary.json)).

| Study | `Qwen3-0.6B` | `Qwen3-1.7B` | Key Verified Outcome & Limit |
|---|---|---|---|
| **1. IOI circuits & compiled parity** (`n_eval=6`, 39 controls) | `74.5%` suff / `69.4%` nec (`p=0.025`), AtP `rho=+0.827`, `o_proj` `0.0` diff | `46.2%` suff / `45.2%` nec (`p=0.025`), AtP `rho=+0.916`, `o_proj` `0.0` diff | Exact `o_proj` parity + SHA-256 restore; BF16 `down_proj` fails strict `0.05` raw-logit tol (`0.258`/`0.313`) but passes KL (`<1e-3`), `98.1%` top-1, `595x–686x` leakage drop. |
| **2. 4-axis LRH audit** (L14 `factual_vs_math`, `5+5` eval) | `READ=1.0` (`p_Holm=0.04`), `X-TPL=1.0` (`p_Holm=0.04`), `ERASE/STEER p_Holm=0.675` | `READ=1.0` (`p_Holm=0.04`), `X-TPL=1.0` (`p_Holm=0.04`), `ERASE/STEER p_Holm=0.475` | Operational `lrh_dissociation=True` on both models (`READ` passes while exchangeable label-permutation causal axes fail on small built-in presets; not a general falsification of LRH). |
| **3. Concept-basis showdown** (L14, 59 controls) | `linear_probe` erasure sel `3.405` (`p_Holm=0.05`); steering null on all | `linear_probe` erasure sel `5.529` (`p_Holm=0.05`); steering null on all | Native bases only (`linear_probe`, `fastica`, `native_mlp_neuron`); no pretrained SAE in this run and no pairwise superiority test. |
| **4. Base -> Target transplant & geometry** (`8` prompts) | `mlp_all` suff `0.156` / nec `0.976`; norm-matched `down` `-0.0002` / `0.378`; Q4 `-0.364` | `mlp_all` suff `0.363` / nec `0.910`; norm-matched `down` `-0.0084` / `0.405`; Q4 `-0.264` | Strong cross-scale co-adaptation signature; report explicitly discloses Simpson's paradox in pooled recruitment, negative Procrustes scores, and CKA anisotropy caveats. |
| **5. Closed-form Ridge Tuned Lens** (`12/8` passages, 139 perms) | Mean `+1.924` nats (`6/7` layers positive; **L26 `-0.617` regression**) | Mean `+3.294` nats (`7/7` layers positive) | Early layers improve strongly; L26 on `0.6B` regresses vs raw logit lens despite beating shuffled targets (`p_Holm=0.05`). |

## Where it fits

Assay operates directly on a model's native MLP neurons, residual streams, and published weights. It complements rather than replaces:

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [nnsight](https://nnsight.net) — general hooking and patching across broad architectures;
- [circuit-tracer](https://github.com/safety-research/circuit-tracer) — attribution graphs over learned cross-layer transcoders;
- [Neuronpedia](https://www.neuronpedia.org) — hosted feature dashboards and explanations at scale.

Assay focuses narrowly on falsification-first hypothesis testing: matched null calibration, calibrated residual-norm dose units, float64-verified chunked batching, reversible weight compilation, and SHA-256 pre-registration digests.

---

## Command Line Reference

<details>
<summary><strong>Full CLI reference (all 22 commands)</strong></summary>

<br>

| command | description |
|---|---|
| `assay audit "L16 N570 +1.3"` | 4-axis recipe audit: natural range, random neurons, rotated mixtures, position split |
| `assay ablate "L16 N570 +"` | Own-top-K ablation KL against matched random active same-layer neurons |
| `assay steer "L16 N570 +1.3"` | Signed dose steering (`-dose / 0 / +dose`) and next-token top-k shifts |
| `assay phase curve "L10 N7 +1.0"` | 1D dose-response curve against rotated mixtures with `p_sweep` and Holm p-values |
| `assay phase landscape "L9 N8 -1" "L10 N17 +1"` | 2D pair dose landscape with double-gated synergy per cell and `p_grid` |
| `assay interactions coupled --src-layer 10` | Norm-folded weight-space coupling between layers (weights only, leads) |
| `assay interactions synergy "L10 N1 +1" "L11 N2 +1"` | Double-gated causal pair synergy against random same-layer pairs |
| `assay decompose --layer 10 --preset injection` | Contrastive residual vector -> sparse MLP neurons vs. Haar-rotated basis |
| `assay oscilloscope "L10 N7 +"` | SwiGLU gate/up traces & selectivity, radial-projected `eta_U`, weight neighbours |
| `assay verify "L0 N3 +1 L2 N5 -0.5"` | Compile single-layer procedure or multi-layer recipe into `down_proj`, check parity + SHA-256 restore |
| `assay transplant --model BASE --target TUNED` | Base -> Target weight diff & causal transplants (`--adapter`, `--layer-profile`, `--procrustes`, `--synergy`, `--ut-step`) |
| `assay scan --mode weight\|contrastive\|outliers` | Neuron discovery scanner (zero-forward weights, train/eval contrastive + Holm, or activation outliers; `--emit-recipe`) |
| `assay erase --layer 10 --preset factual_vs_math` | Train/eval concept direction extraction, orthogonal-null erasure test, and `--compile-check` |
| `assay trajectory [--recipe "..."] [--token-grid] [--tuned-lens]` | Chunked layerwise logit-lens trajectory (clean, steered causality barrier, per-token grid, or closed-form Tuned Lens) |
| `assay patch --mode circuit\|atp\|denoise\|noise\|dla\|mediators` | Exact DLA, activation patching, AtP faithfulness, disjoint train/eval circuits (`--compile-check`), and backup-head mediators |
| `assay features --mode lrh\|sae\|compare` | 4-axis LRH decomposition (`READ\|ERASE\|STEER\|X-TPL`), 5-axis safetensors SAE audit, and 4-way Probe/MLP/FastICA/SAE showdown |
| `assay geometry --mode spectrum\|align\|tuned-lens` | Layerwise spectral anisotropy, Base x Target `L x L` debiased linear CKA alignment, and closed-form ridge Tuned Lens |
| `assay prereg create \| check` | Freeze a pre-registration JSON with a canonical SHA-256 integrity digest and verify saved results with provenance receipts |
| `assay report RUN.json --format md\|html` | Render any saved `assay --json` output into Markdown or standalone zero-script HTML5 |
| `assay compare A.json B.json` | Side-by-side reproducibility check and metric/verdict/setting diff between two runs |
| `assay info` / `assay doctor` / `assay cache` / `assay serve` | Model & family inspection, offline environment diagnostics, bounded cache management, and local workbench |

Every model command accepts `--model` (Hub id, `https://huggingface.co/<owner>/<repo>[/tree/<rev>]`, or local folder), `--revision`, `--tokenizer`, `--adapter`, `--adapter-revision`, `--family`, `--device`, `--dtype`, `--json`, `--out PATH`, `--allow-pickle`, and `--trust-remote-code` (both off by default). Exit codes: `0` success, `1` failed run or failed verification/compliance check, `2` invalid arguments. Set `ASSAY_DEBUG=1` to print tracebacks.

</details>

<details>
<summary><strong>Supported model families (12 registered families, 11 offline tiny fixtures) & custom checkpoints</strong></summary>

<br>

| family | Hugging Face `model_type` | offline tiny fixture | notes |
|---|---|---|---|
| `qwen3` | `qwen3` | yes | default model `Qwen/Qwen3-0.6B`; no BOS token |
| `qwen3_5` | `qwen3_5`, `qwen3_5_text` | yes | requires `transformers>=5.2` |
| `qwen2` | `qwen2` | yes | Llama-style SwiGLU path |
| `llama` | `llama` | yes | standard RMSNorm + SwiGLU |
| `mistral` | `mistral` | yes | standard RMSNorm + SwiGLU |
| `olmo` | `olmo`, `olmo2`, `olmo3` | yes | OLMo2/3 include a post-MLP norm |
| `gemma` | `gemma` | yes | gated GELU MLP |
| `gemma2` | `gemma2` | yes | post-MLP norm; logit softcap |
| `gemma3` | `gemma3`, `gemma3_text` | yes | post-MLP norm |
| `gpt2` | `gpt2` | yes | `Conv1D` weights; non-gated MLP |
| `gpt_neox` | `gpt_neox` (Pythia) | yes | non-gated MLP; parallel residual |
| `ouro` | `ouro` (looped transformer) | — | recurrent `total_ut_steps > 1`; supported via `transplant --ut-step` (single-pass verbs refuse explicitly) |

Only dense MLPs are supported; routed MoE references (`L0E2N3`) are rejected explicitly. Add custom architectures via `assay.core.registry.register_family`.

- **Own checkpoints & LoRA:** pass a Hub id, pinned `https://huggingface.co/<owner>/<repo>/tree/<rev>` URL, or local directory containing `config.json` and `*.safetensors`. Pass `--adapter` to merge pure-safetensors PEFT LoRA weights (`adapter_config.json` + `adapter_model.safetensors`, no `peft` dependency, pickled `.bin` adapters refused, SHA-256 logged in `h.meta["adapter"]`). Or wrap an in-memory `nn.Module` directly with `assay.wrap_model(model, tokenizer, name=...)`.

</details>

<details>
<summary><strong>Runnable offline examples (<code>examples/</code>)</strong></summary>

<br>

Every script under `examples/` runs completely offline on `tiny_model` in seconds and is executed in CI:

- [`examples/01_prereg_and_audit.py`](examples/01_prereg_and_audit.py) — freeze a `PreregSpec`, run a 4-axis `audit_recipe`, verify compliance, and emit a SHA-256 `provenance_receipt`.
- [`examples/02_transplant_procrustes_chain.py`](examples/02_transplant_procrustes_chain.py) — build a 3-stage `Base -> Stage 1 -> Stage 2` chain, run `audit_transplant_chain` with layer profile, Procrustes geometry, and component synergy, and render a Markdown report.
- [`examples/03_scan_and_erase.py`](examples/03_scan_and_erase.py) — discover contrastive neurons with `scan_contrastive_neurons`, emit a `RecipeSpec`, run `causal_erasure_test` against Haar-orthogonal nulls, and verify compiled `down_proj` weight parity.
- [`examples/04_trajectory_and_multilayer_verify.py`](examples/04_trajectory_and_multilayer_verify.py) — verify the exact pre-edit causality barrier on `compare_steered_trajectory`, inspect `token_logit_lens_grid`, and prove multi-layer compiled weight parity via `recipe_equality_check`.
- [`examples/05_head_patching_and_circuit.py`](examples/05_head_patching_and_circuit.py) — run exact DLA, AtP faithfulness, disjoint train/eval circuit discovery with compiled `o_proj` parity, and multiple-mediator backup-head audit.
- [`examples/06_lrh_and_sae_ica_showdown.py`](examples/06_lrh_and_sae_ica_showdown.py) — run 4-axis LRH decomposition, 5-axis SAE feature audit on `tiny_sae`, and 4-way Probe / MLP / FastICA / SAE basis showdown on one shared split.
- [`examples/07_tuned_lens_and_cka_geometry.py`](examples/07_tuned_lens_and_cka_geometry.py) — compare debiased vs. biased CKA on `N < d`, compute a Base x Target alignment matrix, spectral anisotropy profile, and closed-form Tuned Lens vs. Raw Logit Lens.

</details>

<details>
<summary><strong>Sample strict RFC 8259 JSON output (<code>assay trajectory --recipe "L2 N5 +1.0" --tiny --json</code>)</strong></summary>

<br>

```json
{
  "kind": "trajectory",
  "trajectory_mode": "steered",
  "model": "tiny-qwen3-s0",
  "family": "qwen3",
  "min_edited_layer": 2,
  "causality_barrier_ok": true,
  "max_pre_edit_kl": 0.0,
  "max_pre_edit_resid_diff": 0.0,
  "recipe": {
    "canonical": "L2N5+1",
    "sha256": "...",
    "units": "resid"
  },
  "layer_stats": [
    { "layer": 0, "kl_clean_to_steered": 0.0, "resid_l2_diff": 0.0 },
    { "layer": 1, "kl_clean_to_steered": 0.0, "resid_l2_diff": 0.0 },
    { "layer": 2, "kl_clean_to_steered": 0.0184, "resid_l2_diff": 0.412 },
    { "layer": 3, "kl_clean_to_steered": 0.0291, "resid_l2_diff": 0.503 }
  ]
}
```

</details>

## Caveats

- **Pre-registration integrity vs. timestamping.** `assay prereg` computes an unkeyed canonical SHA-256 integrity digest (`spec_sha256`) and rejects missing, malformed, or edited fields on load. Because anyone with write access to the file can recompute an unkeyed SHA-256, it is tamper-evident only once `spec_sha256` is committed or timestamped externally before running.
- **Small nulls have coarse p-value floors.** With 19 controls, the smallest attainable p-value is `1 / 20 = 0.05` ("beat every control"), which cannot survive Holm-Bonferroni correction across multiple tests. Raise `--n-controls`, `--n-mixtures`, or `--n-perm` for reportable claims.
- **Post-MLP norms.** Gemma2, Gemma3, OLMo2, and OLMo3 normalize the MLP output before adding it to the residual stream; doses there are exact at the MLP output and approximate in the residual stream.
- **Built-in text sets are small.** The 120 built-in passages are disjoint by slot (60 calibration, 60 evaluation), but they are not a corpus. Pass domain-appropriate `--text` / `--prompt` inputs for substantive claims.
- **Transplants are not additive.** Component transplants score `Base + dW_part` and `Target - dW_part` inside a nonlinear network; parts need not sum to 1 (use `--synergy` to test joint interaction), and `kl_recovery` is uninformative when `KL(P_T || P_B)` is near 0.
- **Linear erasure is single-layer.** `assay erase` projects out one linear direction at layer `L`; downstream attention and MLP blocks can partially re-create correlated features.
- **Weight scans and logit-lens curves are descriptive leads.** Weight coupling, `scan` rankings, and uncalibrated intermediate-layer logit-lens projections identify candidates; they do not establish causal circuits.
- **AtP is a first-order linear approximation.** `attribution_patching` always verifies its top heads and random controls against exact causal patching and flags low faithfulness whenever Spearman `rho < 0.7`; never treat unverified AtP scores as causal findings.
- **Single-layer LRH, SAE absorption, and synthetic `tiny_sae`.** Linear probing (`READ`) does not imply causal erasure (`ERASE`) or steering (`STEER`) — `assay features --mode lrh` tests all four axes separately and flags dissociations. `tiny_sae` is a synthetic offline fixture for pipeline testing only, not a trained feature dictionary.
- **CKA measures geometric similarity, not causal equivalence.** Debiased linear CKA removes finite-sample `N < d` inflation, but high CKA between Base and Target layers does not imply identical causal circuits; combine with `transplant` or `patch`.
- **Offline tests use random weights.** The test suite validates mathematical invariants, parity, and security boundaries on tiny random-weight models (`HF_HUB_OFFLINE=1`). Run `python scripts/benchmark_qwen3.py` to time all 16 instruments on real checkpoints, or inspect [`docs/PREREG_V06_EMPIRICAL_BENCHMARK.md`](docs/PREREG_V06_EMPIRICAL_BENCHMARK.md) and [`notebooks/assay_v06_real_models_colab.ipynb`](notebooks/assay_v06_real_models_colab.ipynb) for the pre-registered GPU benchmark protocol.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests scripts examples
node --check src/assay/web/static/app.js && node --check src/assay/web/static/charts.js
pytest
```

All tests run offline (`HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`). See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).

## Citing

Use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button reads it directly). When reporting results, include the Assay version and commit, the pinned model revision, the pre-registration `spec_sha256` / `receipt_sha256`, and the strict JSON outputs.

## Acknowledgments

AI coding assistants were used for implementation, test generation, and code review. The sole author (`neutroxium`) is responsible for the methods and for every claim made with them.

## License

Apache License 2.0; see [LICENSE](LICENSE). Model weights retain their own licenses.
