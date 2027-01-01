# Assay

Assay is a Python library and CLI for mechanistic interpretability on open-weight language models.
Give it a claim about neurons, attention heads, directions, or weight diffs.
It tests the claim against matched null controls and reports p-values, Holm corrections, power checks, and 95% CIs.

Assay runs offline on CPU (or GPU when available), emits strict RFC 8259 JSON, and sends no telemetry.

[![CI](https://img.shields.io/github/actions/workflow/status/neutroxium/assay/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/neutroxium/assay/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square)
![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2d6a4f?style=flat-square)
![Offline Tests](https://img.shields.io/badge/offline%20tests-1069%20passing-2d6a4f?style=flat-square)

## Install

```bash
git clone https://github.com/neutroxium/assay.git
cd assay
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Optional setup scripts live at [scripts/setup.sh](scripts/setup.sh) and [scripts/setup_windows.ps1](scripts/setup_windows.ps1).

## Quickstart

Run these offline commands with `--tiny` to verify the install with random weights and zero downloads:

```bash
assay doctor --json                                     # or: python -m assay doctor --json
assay audit "L1 N5 +1.0 L2 N9 -0.5" --tiny
assay patch --mode circuit --preset ioi --compile-check --tiny
assay features --mode lrh --layer 1 --preset factual_vs_math --tiny
assay geometry --mode tuned-lens --tiny
assay hybrid --mode state-transfer --tiny
assay loop --mode persistence --tiny
assay moe --mode knockout --compile-check --tiny
assay transplant --tiny --layer-profile --procrustes --synergy
```

Run a real checkpoint audit on `Qwen/Qwen3-0.6B` (~1.5 GB download, cached locally):

```bash
assay audit "L16 N570 +1.3" --model Qwen/Qwen3-0.6B --n-controls 99 --n-mixtures 99 --out audit.json
assay report audit.json --format html --out audit_report.html
```

## Python API

`import assay` loads submodules lazily. See [docs/API.md](docs/API.md).

```python
import assay

# Load a checkpoint (or call assay.tiny_model("qwen3") offline)
h = assay.load_model("Qwen/Qwen3-0.6B", dtype="auto")

# 1. Freeze a pre-registration spec before running
spec = assay.PreregSpec(verb="features", mode="lrh", model=h.name, n_controls=79, seed=0)
spec.save("prereg.json")

# 2. Run a powered 4-axis LRH audit (defaults: n_controls=79, n_perm=99)
lrh = assay.audit_linear_representation(h, layer=14, preset="factual_vs_math", seed=0)
check = assay.verify_result_against_prereg(lrh.to_dict(), spec)
print(check.passed, lrh.verdict_matrix, lrh.lrh_dissociation)

# 3. Discover an IOI head circuit and check compiled o_proj weight parity
suite = assay.get_patching_preset("ioi")
cir = assay.discover_and_verify_circuit(
    h, suite["clean_prompts"], suite["corrupt_prompts"],
    suite["targets"], suite["foils"], k_heads=4, n_controls=39, compile_check=True,
)
assert cir.compile_check.equal and cir.compile_check.restored
```

Eight offline runnable scripts live in [examples/](examples/) and run in CI.

## Commands and nulls

Assay provides 25 top-level CLI commands (29 subcommands) across 61 Python modules (run via `assay ...` or `python -m assay ...`).
Model commands accept `--model` (Hub ID, HF URL, or folder), `--revision`, `--adapter`, `--family`, `--device`, `--dtype`, `--json`, and `--out`.
Exit codes are `0` for success, `1` for a failed run or check, and `2` for invalid arguments.

| Command | Purpose | Matched null or check |
|---|---|---|
| `assay audit RECIPE` | 4-axis MLP neuron recipe audit | Random neurons, Haar mixtures, 5-test joint Holm + power check, 95% CIs |
| `assay ablate SPEC` | Own-top-K neuron ablation KL | Random active same-layer neurons |
| `assay steer SPEC` | Signed dose steering and top-k shifts | Descriptive (no null) |
| `assay phase curve RECIPE` | 1D dose-response sweep | Rotated mixtures, LOO max-stat `p_sweep`, Holm + power check |
| `assay phase landscape A B` | 2D pair dose grid | Random pairs per cell, `p_grid`, Holm + power check |
| `assay interactions coupled` | Weight-space layer coupling leads | Within-layer robust z-scores |
| `assay interactions synergy A B` | Causal pair non-additivity | Double-gated random same-layer pairs |
| `assay decompose` | Sparse neuron vector decomposition | Haar-rotated basis, random neurons, privilege gate |
| `assay oscilloscope SPEC` | SwiGLU gate/up and unembedding meter | Within-layer percentiles, exact `act(g) * u` check |
| `assay verify RECIPE` | Compile MLP edits into `down_proj` | Raw-logit tolerance check, SHA-256 weight restore |
| `assay transplant` | Base-to-Target weight diff and geometry | Norm-matched channels, neuron/Procrustes nulls, SHA-256 restore |
| `assay scan` | Weight, contrastive, or outlier scan | Disjoint train/eval split, shared-permutation Holm |
| `assay erase` | Single-layer concept direction erasure | Haar-orthogonal nulls, optional `down_proj` compile check |
| `assay trajectory` | Layerwise logit-lens or Tuned Lens trace | Exact pre-edit causality barrier (`KL == 0`), Tuned Lens null |
| `assay patch` | DLA, patching, AtP, circuits, mediators | Random circuits/tokens, AtP faithfulness `rho`, `o_proj` parity |
| `assay features` | 4-axis LRH, 5-axis SAE, basis showdown | Label-perm, Haar, active-SAE nulls, Hub-subfolder SAEs, error-preserving ablation |
| `assay geometry` | Spectral rank, debiased CKA, Tuned Lens | Unbiased HSIC CKA, row-perm nulls, disjoint train/eval ridge |
| `assay hybrid` | Recurrent-state transfer & multi-lane audit | Norm-matched scaled placebos, Haar state/subspace nulls, SHA-256 restore |
| `assay loop` | Looped persistence & steering geometry | Pre-visit causality barrier (`0.0`), Euclidean vs Lorentz boost, Haar nulls |
| `assay moe` | Routed MoE entropy, logit lens & knockout | Random & frequency-matched expert nulls, compiled `W_down` zeroing parity |
| `assay prereg create \| check` | Freeze and verify run specs | Canonical `spec_sha256` and `receipt_sha256` checks |
| `assay compare A.json B.json` | Compare two saved JSON runs | Scalar `(rtol, atol)`, verdict, and setting diffs |
| `assay report RUN.json` | Export Markdown or standalone HTML5 | Escaped Markdown, zero-script CSP HTML5 |
| `assay serve` | Launch local loopback workbench | Stdlib HTTP server, 21 verbs, pure DOM/SVG charts |
| `assay info \| doctor \| cache` | Inspect models, setup, and cache | Offline diagnostics (`--json`), bounded disk cache control |

## Local workbench

Assay ships with a web UI for local use: `assay serve` (alias `assay ui`).

```bash
assay serve                                                    # opens http://127.0.0.1:7860/
assay serve --port 0 --no-browser --preload transplant.json    # preload a saved JSON run
```

It uses only the Python standard library (no npm or build step).
The UI exposes 21 analysis verbs through the CLI parsers and renders all plots as pure DOM and SVG.
You can compare saved runs side by side and export results to JSON, Markdown, HTML, or SVG.
One job runs at a time (up to 4 queued) with cooperative cancellation.

![Assay v0.5.0 local workbench rendering an offline transplant audit](assets/workbench-preview.png)

> **Security boundary:** `assay serve` binds only to loopback (`127.0.0.1`, `::1`, or `localhost`).
> It enforces `Host`/`Origin`/`Sec-Fetch-Site` checks, a per-process `X-Assay-Token`, strict CSP, path confinement, and safetensors header preflight.
> Any process on the same machine can still reach loopback. Read [SECURITY.md](SECURITY.md#the-local-workbench-assay-serve) before running on a shared host.

## L4 benchmark results

This table summarizes the pre-registered `v0.6.0` suite on `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (`NVIDIA L4 22.03 GB`, `bfloat16`, `seed = 0`, `38.4`-minute session, 10 jobs).

All 10 jobs finished, and all receipts and 42 artifact hashes verify.
That says nothing about the hypotheses: the table separates passes from nulls, regressions, and confounds.
Full tables, secondary presets, hashes, and confounds live in [docs/EMPIRICAL_BENCHMARKS_V06.md](docs/EMPIRICAL_BENCHMARKS_V06.md), and the 43-file bundle is committed in [benchmarks/v06_l4/](benchmarks/v06_l4/) (verify offline with `python scripts/verify_v06_benchmark_bundle.py`).

| Study | Verdict | `Qwen3-0.6B` | `Qwen3-1.7B` | Key caveat |
|---|---|---|---|---|
| **1. IOI circuits & parity** | `PASS` (`o_proj`) / `BF16-KL-ONLY` (`down_proj`) | `74.5%` suff / `69.4%` nec (`p=0.025`), `o_proj` `0.0` | `46.2%` suff / `45.2%` nec (`p=0.025`), `o_proj` `0.0` | `n_eval=6`; BF16 `down_proj` fails `0.05` raw tol (`0.258`/`0.313`) but passes KL (`<1e-3`). |
| **2. 4-axis LRH audit** | `DISSOCIATED` | `READ=1.0`, `X-TPL=1.0` (`p_Holm=0.04`); `ERASE/STEER p_Holm=0.675` | `READ=1.0`, `X-TPL=1.0` (`p_Holm=0.04`); `ERASE/STEER p_Holm=0.475` | Operational flag on small built-in presets (`5+5` eval); not a general LRH falsification. |
| **3. Basis showdown** | `MIXED` | `factual_vs_math`: probe erase `3.405` (`p_Holm=0.05`), steer null | `factual_vs_math`: probe erase `5.529` (`p_Holm=0.05`), steer null | Native bases only (no SAE); `formal_vs_casual` (exploratory) passes steering on both models; erasure rank flips on `0.6B` only. |
| **4. Transplant & geometry** | `PASS` (co-adaptation) / `CAVEAT` (geometry) | `mlp_all` suff `0.156` / nec `0.976`; Q4 `-0.364` | `mlp_all` suff `0.363` / nec `0.910`; Q4 `-0.264` | Neuron subsets null on `0.6B` (`p_Holm=1.0`), exploratory 5% hit on `1.7B`; Simpson's paradox; `8/14` negative Procrustes `R_rot`. |
| **5. Ridge Tuned Lens** | `CAVEAT` (`0.6B`) / `PASS` (`1.7B`) | Mean `+1.924` nats (`6/7` positive; **L26 `-0.617`**) | Mean `+3.294` nats (`7/7` positive) | `0.6B L26` regresses vs raw logit lens despite `p_Holm=0.05` vs shuffled targets. |

## Supported models and scope

Assay supports 14 model families (see the [family table, invariants, and module tree](ARCHITECTURE.md#supported-model-families)):

`qwen3`, `qwen3_5`, `qwen2`, `llama`, `mistral`, `olmo`, `gemma`, `gemma2`, `gemma3`, `gpt2`, `gpt_neox`, `ouro` (looped), `hybrid` (linear-recurrent + sparse attention + multi-lane residuals), and `moe` (top-k routed MoE).

Eleven dense families ship with `--tiny` CLI fixtures, alongside `tiny_looped_model()` (`assay loop --tiny`), `tiny_hybrid_model()` (`assay hybrid --tiny`), and `tiny_moe_model()` (`assay moe --tiny`).
Pass `--adapter` to merge safetensors PEFT LoRA weights (without installing `peft`), `--sae-subfolder` to load SAEs from Hub subfolders, or wrap an in-memory PyTorch model with `assay.wrap_model`.

Assay only tests hypotheses on native weights and activations.
It complements general hooking libraries like [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [nnsight](https://nnsight.net), transcoder tools like [circuit-tracer](https://github.com/safety-research/circuit-tracer), and dashboards like [Neuronpedia](https://www.neuronpedia.org).

![Assay architecture diagram](assets/architecture.svg)

## Limits and caveats

- **Holm attainability floor:** Empirical p-values use `p = (1 + #{c >= T - 1e-12}) / (n + 1)`. With equal budgets across `m` tests, reaching `alpha` requires `n_null >= ceil(m / alpha) - 1` (`19` controls cannot reach `0.05` when `m >= 2`). Grid attainability is not statistical power `1 - beta`; check budgets upfront with `assay.assess_holm_power` (see [docs/METHODS.md](docs/METHODS.md) for unequal budgets).
- **Compiled weight parity:** Neuron, recipe, and `o_proj` head edits match hooked logits within dtype tolerance and restore weights bit-for-bit. `compile_erasure` edits only layer `L`'s `down_proj`, so in `bfloat16` it passes KL parity (`<= 0.01`) but fails raw-logit parity (`0.05`). Run `assay erase --compile-check` in `float32` or `float64` to exit `0`.
- **Pre-registration integrity:** `assay prereg` checks an unkeyed `spec_sha256` on load. Commit or timestamp that hash externally before running.
- **Small built-in corpora:** Built-in passages split into 60 calibration and 60 evaluation slots. Pass your own prompts with `--text` or `--prompt` for real studies.
- **Dense recipes vs. MoE:** Dense recipes (`assay audit`, `parse_recipe`) reject routed expert terms (`L0E2N3`), and dense MLP tools raise `ValueError` on MoE blocks. Use `assay moe` instead. Gemma2, Gemma3, OLMo2, and OLMo3 apply norms after the MLP, so doses are exact at MLP output and approximate in the residual stream.
- **Scope (`hybrid`, `loop`, `moe`):**
  - `assay hybrid --mode state-transfer` supports `tiny_hybrid_model()`, HF `DynamicCache` hybrids (`Qwen3.5`, `Jamba`, `Falcon-H1`), standalone SSMs (`Mamba`, `Mamba2`), and legacy `HybridCache`/`MambaCache`, stepping suffixes token-by-token. Attention-only models raise `UnsupportedArchitectureError`.
  - `assay hybrid --mode lanes` requires multi-lane models (`hc_count >= 2`) with `lane_gate` modules (`tiny_hybrid_model()` or custom wrappers). Single-lane models raise `UnsupportedArchitectureError`.
  - `assay loop` targets native recurrent-depth models (`total_ut_steps > 1`, such as Ouro or `tiny_looped_model()`) or wrapper-looped blocks. Single-pass models run with `loop_steps = 1`.
  - `assay moe` supports `nn.ModuleList` and `transformers >= 5.2` packed 3D `Experts` (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek-V2, DeepSeek-V3) with deduplicated exchangeable controls (`C != T`). See [docs/METHODS.md](docs/METHODS.md) for details.
- **Descriptive vs. causal tools:** Weight scans, raw logit-lens curves, low-`rho` AtP runs, debiased CKA, placebo point margins, hook-isolation checks, and `tiny_sae` fixtures are descriptive or engineering checks. They do not prove causal circuits.
- **Security defaults:** `trust_remote_code=False` and safetensors-only loading are on by default. Pickled `.bin` adapters are refused.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests scripts examples
node --check src/assay/web/static/app.js && node --check src/assay/web/static/charts.js
python scripts/verify_v06_benchmark_bundle.py
python scripts/build_v06_colab_notebook.py --check
pytest
```

All 1,069 tests run offline on random-weight tiny models (`HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`).
Docs: [docs/API.md](docs/API.md), [ARCHITECTURE.md](ARCHITECTURE.md), [docs/METHODS.md](docs/METHODS.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## Citing and license

Cite this repository using [CITATION.cff](CITATION.cff).
Include the Assay version, git commit, pinned model revision, `spec_sha256`, `receipt_sha256`, and JSON outputs in reports.
AI coding assistants helped with implementation, tests, and review; the sole author (`neutroxium`) owns the methods and claims.
Licensed under Apache License 2.0 ([LICENSE](LICENSE)); model weights keep their own licenses.
