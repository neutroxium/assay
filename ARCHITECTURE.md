# Assay architecture

The package is `assay` (Python ≥ 3.11, src layout). It has 26 modules. `core/` loads a model, finds its MLP
neurons, hooks them and holds the statistics. `analysis/` has one module per instrument, each coded against
`core.model.ModelHandle`. `cli.py` is the command line, and `web/` is a local workbench that runs the same commands.
The method definitions are in [docs/METHODS.md](docs/METHODS.md).

## Layout

```text
src/assay/
  __init__.py          public API (lazy re-exports; __version__)
  cli.py               the `assay` command: argument parsing, strict JSON, exit codes 0 / 1 / 2
  core/
    __init__.py        lazy re-exports of the core names
    _passages.py       120 built-in passages; calibration slots 0-4, evaluation slots 5-9 per category
    controls.py        make_control: reinit / permute copies of a model (the "legible by chance" baseline)
    corpus.py          Corpus.builtin / from_jsonl / fineweb, token windows
    engine.py          prefix cache, ConditionRunner, chunked unembedding, kl_rows, entropy_rows
    hooks.py           record, intervene, Intervention, ResidAdd, PositionGate, NeuronRef
    model.py           load_model, ModelHandle, dtype and cache resolution
    norms.py           residual_unit: median residual norm per layer (the dose unit), disk cache
    ram.py             ram_gb: RAM budget (ASSAY_RAM_GB, host total, cgroup limit, free memory)
    registry.py        FamilySpec, Adapter, the 11 registered families, detect_family
    stats.py           empirical_p_upper, loo_zscores, robust_zscore, wilson_ci, json_safe
    store.py           ActivationStore: per-neuron statistics and top-k contexts for both poles
    testing.py         tiny_model: offline random-weight fixtures for 9 families, byte tokenizer;
                       tiny_transplant_pair: a Base and a Target with a known synthetic diff
  analysis/
    __init__.py        module index
    audit.py           parse_recipe, audit_recipe (4 axes), rotated_mixture_deltas, heldout_passages
    causal.py          ablation_test (own-top-K null), steer
    interactions.py    find_coupled_pairs, measure_pair_synergy, decompose_persona_vector, privilege_gate
    oscilloscope.py    inspect_neuron_oscilloscope, gate/up selectivity, unembedding meter, logit_lens
    phase.py           sweep_dose_phase (p_sweep), sweep_pair_landscape (p_grid)
    verify.py          Procedure, run_procedure, compile_edit, equality_check, weights_fingerprint
    transplant.py      summarize_weight_diff, patch_weights, full_weights_sha256, TransplantScorer,
                       audit_transplant (components, norm-matched channels, quartiles, neuron nulls)
  web/
    __init__.py        package marker
    runner.py          request -> CLI namespace, one worker thread, one-model cache, cooperative cancel
    server.py          loopback ThreadingHTTPServer: request checks, JSON endpoints, static files
    static/            index.html, app.css, charts.js, app.js (no build step, no external assets)
```

Dependencies point one way: `web → cli → analysis → core` (`cli` imports `web` only inside `assay serve`). Inside `analysis`, `audit` is the base: `interactions` imports
it, `phase` and `oscilloscope` import both, `verify` imports `causal`, and `transplant` imports `audit` (for the
held-out passages). `core` never imports `analysis`.

## The workbench

A request is `{verb, params}`. `web.runner.build_namespace` parses a placeholder command with the CLI's own parser,
then converts each parameter with the matching parser action, so types, ranges, choices and defaults have one
definition. No argument string is assembled from request data. The worker calls the command function with four optional
namespace hooks, which the command line never sets:

- `model_provider`: serve the model or Base + Target pair from the one-slot cache;
- `result_sink`: take the result payload instead of printing it;
- `warn_sink`: send warnings to the job log;
- `inline_roles`: `decompose` prompts from the request instead of from files.

Cancellation and the forward-pass counter are forward pre-hooks, removed when the job ends. After a cancelled or
failed job the model is dropped, not reused. The page draws every chart as SVG from the result JSON and writes data
only through `textContent`.

## Core API

```python
from assay.core.model import load_model
h = load_model("Qwen/Qwen3-0.6B", device="cpu", dtype="auto")   # or a local path
# also: revision=, trust_remote_code=False, use_safetensors=None|True|False, family=, max_layer=, drop_lm_head=
h.model, h.tokenizer, h.name, h.family, h.n_layers, h.d_model, h.d_mlp, h.vocab_size, h.dtype, h.device
h.tokenize(texts)            # right-padded BatchEncoding on h.device
h.forward(texts)             # logits [batch, seq, vocab], no grad
h.generate(texts, max_new_tokens=32)   # greedy; active interventions apply
h.unembed(vec)               # final norm + lm_head (+ softcap)
h.w_in(layer)                # (W_gate [d_mlp, d_model] or None, W_up [d_mlp, d_model])
h.w_out(layer)               # W_down [d_model, d_mlp]

from assay.core.hooks import record, intervene, Intervention, ResidAdd, NeuronRef, PositionGate
acts = record(h, texts, layers=[16])                        # {layer: [batch, seq, d_mlp]}, "mask", "input_ids"
with intervene(h, Intervention(16, 570, "add", 1.3)):       # add | mul | clamp | mean
    logits = h.forward(texts)
with intervene(h, Intervention(16, 570, "add", 1.3, positions=PositionGate("prefix_only"))):
    text = h.generate("Who are you?")[0]
```

A neuron reference is `NeuronRef(model, layer, neuron, pole)` and prints as `L16 N570 +`. A recipe term
(`RecipeTerm`) adds a signed dose, as in `L16 N570 +1.3`.

`load_model` refuses a checkpoint whose weights do not cover every layer its config declares ("refusing to run on
random weights"). Unless `dtype` is given, it loads float32 when that fits in 60% of the RAM budget and bfloat16
otherwise.

## The forward engine

Every null-calibrated instrument compares one edit against many controls on the same batch. `core/engine.py` makes
that cheap without changing the numbers:

1. **Prefix cache.** Layers below the first edited layer see no edit. They run once, and their output is replayed.
2. **Condition batching.** `ConditionRunner` stacks `K` conditions as a `[K*B, T]` batch. Each condition is
   `{layer: delta [d_mlp]}`, added at the `down_proj` input by a pre-hook. `intervention_delta` builds it with the
   same arithmetic `intervene()` uses.
3. **Selected rows only.** `forward_selected_hidden` stops after the last decoder layer and keeps only the scored rows
   (`[K, N_sel, d_model]`).
4. **Chunked unembedding.** `score_kl_loss` and `score_prompt_stats` unembed `chunk_rows` rows at a time (default 64).
   They unembed the clean chunk once per batch, compare every condition's chunk with it, and keep only per-row
   numbers. Peak transient memory is about `2 × chunk_rows × V` floats, whatever `K` and `N_sel` are.

Audit axes (b) and (c) and `sweep_dose_phase` use the chunked scorers. The pair landscape, synergy and ablation keep
their own streamed statistics (`interactions._pair_stats`, `causal._kl_rows`).

## Caches and environment

| variable | default | used for |
|---|---|---|
| `ASSAY_HF_HOME` | `HF_HOME`, else `./hf-cache` if it exists, else the Hugging Face default | model downloads (passed as `cache_dir`; `HF_HOME` is never changed) |
| `ASSAY_CACHE_DIR` | `~/.cache/assay` | residual-norm calibration (`resid_norms/`), FineWeb samples (`corpus/`) |
| `ASSAY_RAM_GB` | detected | the RAM budget behind `dtype="auto"` |
| `ASSAY_DEBUG` | unset | CLI re-raises exceptions with a traceback |

Tiny models (names starting `tiny-`) are cached only in memory.

## Invariants

These are enforced by tests in `tests/`:

- **Hooks equal weight edits.** For every mode, a hooked edit matches the same edit written into `down_proj` within the
  dtype tolerance of `verify.tolerance`. The weights' SHA-256 is restored bit for bit afterwards.
- **Batching is exact.** The batched and chunked engine matches naive `intervene()` to `< 1e-11` in float64 on
  qwen3, llama, gpt2 and gemma2. It matches itself across `chunk_rows` and `condition_batch_size` to `< 1e-12`.
- **Calibration and evaluation text are disjoint**, by slot, for every seed.
- **Transplants are reversible and exact.** `transplant.patch_weights` swaps new tensors in and puts the original
  storage back in `finally` (tied `embed_tokens` / `lm_head` patched once, by `data_ptr()`); `full_weights_sha256`
  of Base and Target match before and after every audit. In float64, transplanting every parameter recovers
  `kl_recovery = 1` to `1e-10`, and the reference distributions stay frozen while either model is patched.
- **One p-value function.** Every empirical p-value comes from `stats.empirical_p_upper`, with its `1e-12` tie
  tolerance.
- **Strict output.** JSON output never contains NaN or Infinity literals. The CLI never prints a traceback without
  `ASSAY_DEBUG`. Bad arguments exit 2 and failed runs exit 1.
- **Offline tests.** The tests never touch the network. They use `core.testing.tiny_model`, with `HF_HUB_OFFLINE=1`.
- **CPU first.** Nothing requires a GPU. Every random draw takes an explicit seed.
- **No remote code by default.** `trust_remote_code` is False unless the caller sets it.
- **The workbench is local and adds no numbers of its own.** It refuses non-loopback hosts, checks `Host`, `Origin`
  and a per-process token, and returns the command line's JSON unchanged (`tests/test_web_app.py`).

## Adding a model family

Register a `FamilySpec` in `core/registry.py`, or call `register_family` from your own code. It names the attribute
paths of the decoder layers, the MLP and its projections, the final norm, the embeddings and `lm_head`. It also sets
whether the MLP is gated, whether the weights are Conv1D, and the post-MLP norm attribute, if any. Then add a tiny
config to `core/testing.py` and the family to the parity tests in `tests/test_assay_depth.py`.
