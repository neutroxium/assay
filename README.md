<div align="center">

<img src="assets/assay-banner.svg" alt="Assay: Falsification-first mechanistic interpretability for open-weight LLMs" width="100%">

<br><br>

**Null-calibrated neuron auditing, reversible weight transplants, concept erasure, and logit-lens verification for open-weight language models.**

<br>

[![CI](https://img.shields.io/github/actions/workflow/status/neutroxium/assay/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/neutroxium/assay/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square)
![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2d6a4f?style=flat-square)
![Version v0.5.0](https://img.shields.io/badge/version-v0.5.0-1f4e79?style=flat-square)
![Offline Tests](https://img.shields.io/badge/offline%20tests-847%20passing-2d6a4f?style=flat-square)
![CPU-First · Zero Telemetry](https://img.shields.io/badge/runtime-CPU--first%20%C2%B7%20zero%20telemetry-334155?style=flat-square)

<br>

[Quickstart](#quickstart) &nbsp;·&nbsp; [Instruments](#instruments--nulls) &nbsp;·&nbsp; [Python API](#python-api) &nbsp;·&nbsp; [Workbench](#local-workbench) &nbsp;·&nbsp; [CLI Reference](#command-line-reference) &nbsp;·&nbsp; [Methods](docs/METHODS.md) &nbsp;·&nbsp; [Caveats](#caveats)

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
- **Exact weight & batch parity** — single-layer edits, multi-layer recipes, and directional erasures compile into `down_proj` weights, match hooked logits within dtype tolerance, and verify bit-for-bit SHA-256 restoration. The chunked engine matches naive hooks to `< 1e-11` in float64.
- **Pre-registration digests** — `assay prereg` freezes verb, model, canonical recipe SHA-256, prompts, seed, control budget, and thresholds into a canonical SHA-256 integrity JSON (tamper-evident when `spec_sha256` is committed externally) and issues deterministic provenance receipts.
- **Strict leakage hygiene** — disjoint calibration/evaluation passage slots, separate train/eval forwards with SHA-256 split digests in `scan`, `erasure`, and `procrustes`, and exact pre-edit causality-barrier checks in `trajectory`.
- **Safe by default** — `trust_remote_code=False`, safetensors-only weights, header preflight before loading, pure-safetensors LoRA merging, loopback-only stdlib workbench with strict CSP, and zero telemetry.

</td>
<td width="50%" valign="top">

### Complete Mechanistic Toolkit

- **4-axis recipe audit (`audit`)** — natural activation range, random same-layer neurons, Haar-rotated write-norm-matched mixtures, and prompt-vs-generation `PositionGate` split.
- **Base -> Target transplants (`transplant`)** — component, norm-matched SwiGLU channel (with bf16 rounding guard), depth-quartile, per-layer, joint `attn+mlp` synergy, top-k% neuron nulls, recruitment, multi-stage chains, and minimum-norm orthogonal Procrustes geometry.
- **Neuron discovery (`scan`)** — zero-forward weight-space (`eta_U`, vocab kurtosis), strict train/eval contrastive scans with Holm permutation p-values, and one-pass activation outlier / pos-0 sink scans; emits canonical `RecipeSpec`s.
- **Directional concept erasure (`erase`)** — train/eval concept extraction, `ResidProjectOut` against Haar-orthogonal nulls, selectivity ratio, and compiled `down_proj` weight parity.
- **Logit-lens trajectory (`trajectory`)** — chunked clean trajectories, recipe-steered layerwise divergence with causality-barrier verification, and per-token logit-lens grids.
- **Phase, synergy, oscilloscope & reports** — 1D dose curves (`p_sweep`), 2D pair landscapes (`p_grid`), SwiGLU gate/up oscilloscope, side-by-side `compare`, and zero-external-asset Markdown/HTML reports.

</td>
</tr>
</table>

<br>

## Architecture

<div align="center">
<img src="assets/architecture.svg" alt="Assay system pipeline diagram" width="100%">
</div>

All dependencies point strictly one way (`web -> cli -> analysis -> core`, 33 Python modules). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full module tree and invariants, and [docs/METHODS.md](docs/METHODS.md) for exact equations, nulls, and thresholds.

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
| **`trajectory`** | How do logit-lens NLL, entropy, KL/JS, and residual norms evolve layer-by-layer cleanly or under a steering recipe? | Exact pre-edit causality barrier (`KL == 0` and `||dr|| == 0` for all `L < min(recipe.layers)`) |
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
assay transplant --tiny --layer-profile --procrustes --synergy
assay trajectory --recipe "L2 N5 +1.0" --tiny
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

# 5. Diff Base -> Target with per-layer profile, synergy, and orthogonal Procrustes geometry
base, tuned = assay.load_model("Qwen/Qwen3-0.6B-Base"), assay.load_model("Qwen/Qwen3-0.6B")
tr = assay.audit_transplant(base, tuned, run_layer_profile=True, run_component_synergy=True, run_procrustes=True)
markdown = assay.render_markdown_report(tr)
```

`import assay` is lazy and fast; every public symbol is listed in `assay.__all__`.

## Local Workbench

```bash
assay serve                                                    # opens http://127.0.0.1:7860/
assay serve --port 0 --no-browser --preload transplant.json    # preload any saved --json run
```

The workbench runs on the Python standard library with zero build step and zero external assets:

- Covers all 15 model/inspection verbs (`transplant`, `audit`, `phase_curve`, `phase_landscape`, `ablate`, `scan`, `erase`, `oscilloscope`, `trajectory`, `steer`, `verify`, `decompose`, `interactions_coupled`, `interactions_synergy`, `info`) through the exact same CLI parsers and execution functions.
- Pure DOM/SVG charts for every JSON payload (including `scan`, `erase`, `trajectory`, `transplant` layer profile / Procrustes / synergy, `compare`, `info`, and `prereg`).
- One-click **Export JSON**, **Export Markdown**, **Export HTML**, and **Export SVG**, plus a built-in **Side-by-Side Run Comparison** panel in **Runs & JSON Inspector**.
- One job runs at a time, up to 4 queued, cooperative layer-level cancellation, and one cached model (or Base + Target pair) in memory.

> **Security boundary:** `assay serve` binds only to loopback (`127.0.0.1`, `::1`, or `localhost`), enforces `Host` + `Origin`/`Sec-Fetch-Site` + per-process `X-Assay-Token` + strict CSP, and never accepts filesystem paths over HTTP. However, **any other process or user on the same machine can reach a loopback port** — read [SECURITY.md](SECURITY.md#the-local-workbench-assay-serve) before using it on a shared host.

## Where it fits

Assay operates directly on a model's native MLP neurons, residual streams, and published weights. It complements rather than replaces:

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [nnsight](https://nnsight.net) — general hooking and patching across broad architectures;
- [circuit-tracer](https://github.com/safety-research/circuit-tracer) — attribution graphs over learned cross-layer transcoders;
- [Neuronpedia](https://www.neuronpedia.org) — hosted feature dashboards and explanations at scale.

Assay focuses narrowly on falsification-first hypothesis testing: matched null calibration, calibrated residual-norm dose units, float64-verified chunked batching, reversible weight compilation, and SHA-256 pre-registration digests.

---

## Command Line Reference

<details>
<summary><strong>Full CLI reference (all 19 commands)</strong></summary>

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
| `assay trajectory [--recipe "..."] [--token-grid]` | Chunked layerwise logit-lens trajectory (clean, steered causality barrier, or per-token grid) |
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
- **Offline tests use random weights.** The test suite validates mathematical invariants, parity, and security boundaries on tiny random-weight models (`HF_HUB_OFFLINE=1`). Run `python scripts/benchmark_qwen3.py` to time all 13 instruments on real checkpoints.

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
