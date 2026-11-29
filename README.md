# Assay

**Assay — falsification-first mechanistic interpretability and neuron-level auditing for open-weight LLMs.**

Assay tests claims about individual MLP neurons in open-weight language models. A claim like "neuron `L16 N570`
steers the model toward X" becomes a measurement. Each measurement is ranked against matched controls: random neurons
of the same layer, random directions that write exactly as much into the residual stream, and random neuron pairs at
the same doses. The p-values are conservative, the batched engine agrees with plain hooks to float rounding, and the
output is strict JSON. Assay runs on a CPU and does not phone home.

Version 0.4.0. Apache-2.0. Python 3.11+.

## What it does

Assay has seven instruments, each available as a CLI command and a Python function:

| instrument | question it answers | null it uses |
|---|---|---|
| **audit** | Does a steering recipe change the model more than the same doses elsewhere? Is the push inside the neuron's natural range? Does the effect come from the prompt or from generated tokens? | 19 random same-layer neurons; 19 Haar-rotated, write-norm-matched mixtures |
| **ablate / steer** | Does clamping a neuron at its own top firing positions change the next-token distribution more than clamping other active neurons at theirs? | 19 random active same-layer neurons, each scored at its own top-K positions |
| **phase** | How does the effect grow with dose? Where does fluency break? Do two neurons interact anywhere on a 2D dose grid? | rotated mixtures scaled with the dose; random pairs per grid cell; leave-one-out max statistics (`p_sweep`, `p_grid`) |
| **interactions** | Which neurons are coupled through the weights? Do two edits add up in logit space? Which neurons carry a contrastive (persona) vector? | z-scores over the destination layer; random pairs; Haar-rotated neuron basis and random neurons |
| **oscilloscope** | Is a SwiGLU neuron driven by its gate or its up channel? How much of its write can the vocabulary see through the final norm? | within-layer percentiles; robust (median/MAD) z-scores |
| **verify** | Does a hooked edit equal the same edit compiled into `down_proj` weights? Are the weights restored bit for bit? | random same-size neuron sets; SHA-256 of the weights before and after |
| **transplant** | Where did fine-tuning put the behaviour change? Which components, depths and neurons of the Base → Target weight diff are sufficient (Base + ΔW) or necessary (Target − ΔW)? | SwiGLU channels scaled to one Frobenius norm; random same-layer neurons with their own diffs; the same top diffs moved to random neuron indices |

Definitions, thresholds and the exact form of each statistic are in [docs/METHODS.md](docs/METHODS.md).

## Where it fits

Assay works on a model's native MLP neurons and its published weights. It complements, and does not replace:

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [nnsight](https://nnsight.net), which
  offer general hooking and patching on many architectures;
- [circuit-tracer](https://github.com/safety-research/circuit-tracer), which builds attribution graphs over learned
  transcoder features;
- [Neuronpedia](https://www.neuronpedia.org), which hosts feature dashboards and explanations at scale.

What Assay adds is narrower. Every claim-shaped number comes with a matched null and a p-value. The dose unit is
calibrated (median residual norm). Batched controls agree with the plain hooked forward to float rounding. And a hooked
edit is checked against the same edit written into the weights. If you need learned dictionaries, attention-head
analysis or cross-layer transcoders, use the tools above.

## Quickstart

```bash
git clone https://github.com/neutroxium/assay.git
cd assay
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
assay audit "L16 N570 +1.3" --model Qwen/Qwen3-0.6B
```

The first run downloads `Qwen/Qwen3-0.6B` (about 1.5 GB) and calibrates dose units, then caches both. To check the
installation without downloading anything, add `--tiny`. That runs on a small random-weight model, so the numbers mean
nothing:

```bash
assay audit "L0 N3 +1.0" --tiny
```

`scripts/setup.sh` and `scripts/setup_windows.ps1` create the virtual environment and install the package with the
development tools (CPU PyTorch by default).

## Python API

```python
import assay

h = assay.load_model("Qwen/Qwen3-0.6B", dtype="float32")
res = assay.audit_recipe(h, "L16 N570 +1.3", n_controls=19, n_mixtures=19, seed=0)
print(res.to_dict()["random_neuron_controls"])   # target KL, control KLs, empirical p

curve = assay.sweep_dose_phase(h, "L16 N570 +1.0")
print(curve.phase_regime, curve.p_sweep)

base, tuned = assay.load_model("Qwen/Qwen3-0.6B-Base"), assay.load_model("Qwen/Qwen3-0.6B")
tr = assay.audit_transplant(base, tuned, n_controls=19)          # both restored bit for bit afterwards
print(tr.components["mlp_all"].sufficiency.kl_recovery, tr.neuron_transplants[0].p_permuted_index)

with assay.intervene(h, assay.Intervention(16, 570, "add", 1.3)):   # dose in residual-norm units
    print(h.generate("Who are you?", max_new_tokens=20)[0])
```

`import assay` is lazy and fast. Every public name is listed in `assay.__all__`.

## Command line

| command | what it runs |
|---|---|
| `assay audit "L16 N570 +1.3"` | natural range, random neurons, rotated mixtures, prompt-vs-generation split |
| `assay ablate "L16 N570 +"` | own-top-K ablation KL against random active same-layer neurons |
| `assay steer "L16 N570 +1.3"` | generations at `-dose`, `0` and `+dose`, with the next-token top-k |
| `assay phase curve "L10 N7 +1.0"` | dose-response curve against a rotated-mixture envelope, with `p_sweep` |
| `assay phase landscape "L9 N8 -1" "L10 N17 +1"` | 2D dose grid, with the synergy test in every cell and `p_grid` |
| `assay interactions coupled --src-layer 10` | norm-folded weight coupling between two layers (weights only) |
| `assay interactions synergy "L10 N1 +1" "L11 N2 +1"` | do two edits add up? Double-gated against random pairs |
| `assay decompose --layer 10 --preset injection` | contrastive vector to sparse neurons, against a rotated basis |
| `assay oscilloscope "L10 N7 +"` | gate/up traces and selectivity, unembedding meter, neighbours |
| `assay verify "L10 N5,9" --mode add --value 1` | hook vs compiled weights, SHA-256 restore, random controls |
| `assay transplant --model Qwen/Qwen3-0.6B-Base --target Qwen/Qwen3-0.6B` | Base → Target weight diff; component, depth-quartile and top-k% neuron transplants with nulls (`--adapter LORA` builds the Target from a LoRA) |
| `assay serve` (alias `assay ui`) | local web [workbench](#workbench) for the commands above |

Every model command takes `--model` (Hugging Face id, `https://huggingface.co/<owner>/<repo>` URL or local directory),
`--revision`, `--tokenizer`, `--adapter`, `--adapter-revision`, `--family`, `--device`, `--dtype`, `--json`,
`--out PATH`, `--allow-pickle` and `--trust-remote-code` (both off by default). Exit codes are 0 for success, 2 for bad
arguments and 1 for a failed run. Errors are a single `assay <command>: <message>` line on stderr, with no traceback;
set `ASSAY_DEBUG=1` to get the traceback. JSON output is strict: non-finite numbers become the strings `"nan"` and
`"inf"`.

Memory: audits and dose sweeps unembed `--chunk-rows` positions at a time (default 64), so logits for all controls are
never held at once. On a 152k vocabulary that cuts the transient logits from about 1.7 GB (8 conditions × ~350
positions in float32) to about 78 MB. `python scripts/benchmark_qwen3.py` times every instrument on one model and
reports peak RSS. Use `--tiny` for an offline run.

## Workbench

```bash
assay serve                                     # http://127.0.0.1:7860/ and opens a browser
assay serve --port 0 --no-browser --preload transplant.json
```

A local page over the same commands: a form per command, a job list, charts for every `--json` output and JSON export.
Each job runs the command line's own code, so its result is that of `assay <command> --json`. One job runs at a time,
at most four wait, and one model (or one Base + Target pair) stays in memory. Tick "Tiny offline model" to try it
without a download.

Drop a saved `--json` file onto the page to chart it. The browser reads the file itself. Only a file with bare `NaN`
or `Infinity` literals is sent to your own local server, which returns it as strict JSON.

The workbench runs on CPU. Flags without a form field (`--device`, `--revision`, `--tokenizer`, `--family`, file
inputs, `--out`) stay command-line only. `--trust-remote-code` and `--allow-pickle` can only be set when the server
starts. The server is standard library only and binds only to loopback, but **anything else running on the same
machine can use it**: read [SECURITY.md](SECURITY.md#the-local-workbench-assay-serve) before using it on a shared one.

## Supported models

There are 11 registered families. Nine architectures have a tiny random-weight fixture that the test suite runs
offline; Qwen2 and Gemma 1 share the Llama code path without a fixture of their own.

| family | Hugging Face `model_type` | tiny fixture | notes |
|---|---|---|---|
| `qwen3` | `qwen3` | yes | default model `Qwen/Qwen3-0.6B`; no BOS token |
| `qwen3_5` | `qwen3_5`, `qwen3_5_text` | yes | needs `transformers>=5.2` |
| `qwen2` | `qwen2` | — | Llama code path |
| `llama` | `llama` | yes | |
| `mistral` | `mistral` | yes | |
| `olmo` | `olmo`, `olmo2`, `olmo3` | yes | OLMo2/3 have a post-MLP norm |
| `gemma` | `gemma` | — | Llama code path |
| `gemma2` | `gemma2` | yes | post-MLP norm; logit softcap |
| `gemma3` | `gemma3`, `gemma3_text` | yes | post-MLP norm |
| `gpt2` | `gpt2` | yes | Conv1D weights; non-gated MLP |
| `gpt_neox` | `gpt_neox` (Pythia) | yes | non-gated MLP; parallel residual |

Only dense MLPs are supported. Routed mixture-of-experts layers are rejected with an error. To add a family, register a
`FamilySpec` with `assay.core.registry.register_family`.

## Using your own models

Any checkpoint of a supported family works, whether it is on the Hub or on your disk:

```bash
assay audit "L16 N570 +1.3" --model your-name/your-finetune            # Hub id
assay audit "L16 N570 +1.3" --model https://huggingface.co/your-name/your-finetune/tree/v2   # URL, pinned revision
assay audit "L16 N570 +1.3" --model ./my-checkpoint --tokenizer Qwen/Qwen3-0.6B --family qwen3
assay audit "L16 N570 +1.3" --model Qwen/Qwen3-0.6B --adapter your-name/your-lora    # merge a LoRA first
```

- **Hub uploads and URLs.** `--model` takes `owner/repo` or `https://huggingface.co/owner/repo` (optionally
  `/tree/<revision>`). No other URL is accepted: other hosts, `http://`, `file://`, credentials, ports, query strings
  and fragments are refused. Private repositories use your normal Hugging Face login (`HF_TOKEN` or
  `huggingface-cli login`).
- **Local directories.** Pass the folder that holds `config.json` and the `*.safetensors` files, not a single file.
- **Separate tokenizer.** `--tokenizer` (`tokenizer=` in Python: a tokenizer object, Hub id, URL or folder) loads the
  tokenizer from elsewhere, for weight-only checkpoints. A folder with no tokenizer files is refused rather than
  silently given an empty tokenizer.
- **LoRA adapters.** `--adapter` (`adapter=`, or `assay.apply_lora_adapter(h, ...)` on a loaded handle) merges a PEFT
  LoRA adapter into the weights: `W += (lora_alpha / r) · B·A` per module (`/ √r` with rsLoRA; `rank_pattern`,
  `alpha_pattern` and GPT-2's `fan_in_fan_out` are honoured). Only `adapter_config.json` and
  `adapter_model.safetensors` are read, `peft` is not needed, and pickled `adapter_model.bin` files are refused. DoRA
  and other LoRA variants are refused instead of approximated. `h.meta["adapter"]` records the adapter's SHA-256.
- **Models already in memory.** `assay.wrap_model(model, tokenizer, name="my-model")` wraps any supported
  `nn.Module` without copying it.
- **Unusual architectures.** `--family` (`family=`) picks the family when auto-detection fails.
- **Safetensors by default.** Pickled `.bin` / `.pt` weights are refused unless you pass `--allow-pickle`
  (`allow_pickle=True`), because unpickling can run code. Only use it for checkpoints you trust.

## Caveats

- **Exploratory unless pre-registered.** A result counts as a test only if the recipe, prompts, doses, thresholds,
  controls and seed were fixed before you looked. Assay records all of them in the JSON output but cannot enforce this.
- **Small nulls have coarse p-values.** With 19 controls, the smallest possible p-value is 0.05. That means "beat every
  control", and it is not significant after any multiple-comparison correction. Raise `--n-controls` and
  `--n-mixtures` for anything you plan to report.
- **Post-MLP norms.** Gemma2, Gemma3, OLMo2 and OLMo3 normalise the MLP output before it reaches the residual stream.
  There a dose is exact at the MLP output and only approximate in the residual stream.
- **Built-in text is small.** The default calibration and evaluation sets are 60 short passages each. They are disjoint,
  but neither is a corpus. Pass your own text (`--text`, `--prompt`) for anything beyond a first look.
- **Transplants are not additive.** `assay transplant` scores each part of a weight diff alone (Base + ΔW_part,
  Target − ΔW_part). In a nonlinear network the parts need not sum to the whole; read sufficiency and necessity
  together, and treat `kl_recovery` as meaningless when `KL(P_T || P_B)` on your prompts is near 0.
- **Weight-space scores are leads.** Coupling scores, neighbours and the unembedding meter rank candidates for causal
  tests. They do not establish circuits.
- **Tests run on random weights.** The suite checks code paths and invariants on tiny models. It does not re-run
  real-model results.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest
```

The tests never touch the network (`HF_HUB_OFFLINE=1`). `src/assay/` has 26 modules, described in
[ARCHITECTURE.md](ARCHITECTURE.md). For the rest, see [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md)
and [CHANGELOG.md](CHANGELOG.md).

## Citing

Use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button reads it). When you report a result, cite the
Assay version and commit, the model revision and the full JSON output, which includes the seed and settings.

## Acknowledgments

AI coding assistants were used for implementation, test generation and code review. The author is responsible for the
methods and for every claim made with them.

## License

Apache License 2.0; see [LICENSE](LICENSE). Model weights keep their own licenses.
