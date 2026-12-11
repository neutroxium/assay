# Contributing to Assay

Thanks for helping. Assay exists to make neuron-level claims testable, so the contribution rules cover both code and
method. Read [ARCHITECTURE.md](ARCHITECTURE.md) for the layout and invariants, and [docs/METHODS.md](docs/METHODS.md)
for what each instrument measures.

## Development setup

```bash
git clone https://github.com/neutroxium/assay.git
cd assay
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Run the checks that CI runs:

```bash
ruff check src tests scripts examples
node --check src/assay/web/static/app.js
node --check src/assay/web/static/charts.js
pytest
```

CI tests Python 3.11 and 3.12 with `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`. Development never
needs a GPU.

## Tests must run offline

- No test may touch the network. `tests/conftest.py` sets `HF_HUB_OFFLINE=1` and points `ASSAY_CACHE_DIR` at a
  temporary folder.
- Use the tiny random-weight models from `assay.core.testing`:

  ```python
  from assay.core.testing import tiny_model, TINY_FAMILIES

  h = tiny_model("qwen3")   # any of TINY_FAMILIES; dtype="float64" for exact parity tests
  ```

- A check that needs a real model belongs in a script (see `scripts/benchmark_qwen3.py`), with a tiny-model test for
  the logic.
- Every random draw takes an explicit seed, in tests and in library code.

## Exactness invariants

- **Interventions & compiled weights.** Every intervention mode (`add`, `mul`, `clamp`, `mean`, `ResidAdd`,
  `ResidProjectOut`) must match editing the weights by hand. Single-layer edits (`equality_check`), multi-layer recipes
  (`recipe_equality_check`), and directional erasure (`erasure_equality_check`) must match hooked logits within
  `verify.tolerance` and restore weights bit-for-bit (SHA-256).
- **Engine.** A change to `src/assay/core/engine.py` must keep the float64 parity tests in `tests/test_assay_depth.py`
  passing (`< 1e-11` against naive `intervene()`, `< 1e-12` across `chunk_rows` and `condition_batch_size`).
- **Causality barrier & splits.** Steered trajectories (`compare_steered_trajectory`) must maintain exact zero KL and
  zero residual diff below `min(recipe.layers)`. Train/eval splits in `scan`, `erasure`, and `procrustes` must run
  separate forward passes with zero test leakage.
- **p-values & multiple testing.** Every empirical p-value goes through `assay.core.stats.empirical_p_upper` / `_lower`
  / `_two_sided`, with Holm-Bonferroni (`holm_bonferroni`) or Benjamini-Hochberg (`benjamini_hochberg`) for families
  of tests.
- **Workbench & examples.** Changes under `src/assay/web/static/` must pass all CSP, zero-inline-script/style,
  zero-external-URL, `node --check`, and form-to-API sync tests in `tests/test_web_app.py`. New scripts under
  `examples/` must run offline on `tiny_model` and have smoke tests in `tests/test_examples.py`.

## Method changes

A new statistic or null needs three things:

- a definition in `docs/METHODS.md`;
- a test that the null is attainable, meaning a control can actually beat or tie the target;
- a stated smallest possible p-value.

If a result depends on a threshold, the threshold is a named argument with a default, and it is recorded in the JSON
output.

## Code style

- Linting is [ruff](https://docs.astral.sh/ruff/) with the settings in `pyproject.toml`.
- Public functions have type hints. Docstrings state the tensor shapes in and out.
- Analysis functions take a `ModelHandle` and data and return results. They have no hidden global state.
- Never enable `trust_remote_code` by default.

## Pull requests

- Keep pull requests focused and fill in the template.
- Add a CHANGELOG entry for user-visible changes.
- By contributing you agree that your contribution is licensed under the Apache License 2.0.
- Be kind. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
