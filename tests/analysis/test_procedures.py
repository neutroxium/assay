import pytest
import torch

from assay.analysis import verify as PR
from assay.core.testing import TINY_FAMILIES, tiny_model

TEXTS = ["the river rose over its banks", "a small creek feeds the lake", "def f(x): return x + 1"]


@pytest.fixture(scope="module")
def h():
    return tiny_model("qwen3", seed=0, dtype="float64")


def test_parse_neurons():
    assert PR.parse_neurons("5") == (5,)
    assert PR.parse_neurons("N9, 5;5, 7-9") == (5, 7, 8, 9)
    assert PR.parse_neurons(" n3 ,\t4-4 ") == (3, 4)
    assert PR.parse_neurons(12) == (12,)
    assert PR.parse_neurons("0-127", max_neuron=128) == tuple(range(128))
    assert len(PR.parse_neurons("0-65535")) == PR.MAX_PARSED_NEURONS
    with pytest.raises(ValueError):
        PR.parse_neurons(" , ")


@pytest.mark.parametrize("spec,kw", [
    ("0-30000000", {}),  # used to materialise 30M ints (~17 s, ~2.5 GB) before any range check
    ("0-65535," * 10, {}),
    ("10-5", {}),
    ("-3", {}),
    ("N१२", {}),  # Devanagari digits: int() would accept them
    ("0-200", {"max_neuron": 128}),
    ("128", {"max_neuron": 128}),
    ("5--8", {}),
    ("1.5", {}),
    ("NN5", {}),
    ("N", {}),
    ("0-9," * 4, {"max_count": 8}),
    ("9" * 5000, {}),
    ("1," * 40_000, {}),  # longer than MAX_NEURON_SPEC_CHARS
])
def test_parse_neurons_bounded_and_fast(spec, kw):
    import time

    t0 = time.perf_counter()
    with pytest.raises(ValueError):
        PR.parse_neurons(spec, **kw)
    assert time.perf_counter() - t0 < 0.05


def test_parse_neurons_argument_validation():
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            PR.parse_neurons("5", max_count=bad)
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError):
            PR.parse_neurons("5", max_neuron=bad)
    for bad in (None, 1.5, ["5"], True):
        with pytest.raises(ValueError):
            PR.parse_neurons(bad)


def test_procedure_validation():
    with pytest.raises(ValueError):
        PR.Procedure(0, (1,), "melt", 1.0)
    with pytest.raises(ValueError):
        PR.Procedure(0, (), "add", 1.0)
    assert str(PR.Procedure(1, (3, 4), "mul", 0.0)) == "L1 N3,4 mul 0"
    assert str(PR.Procedure(1, (3,), "mean", None)) == "L1 N3 mean"


@pytest.mark.parametrize("mode,value", [("add", 2.0), ("mul", 0.0), ("clamp", 1.5), ("mean", None)])
def test_run_procedure_reports_loss_and_controls(h, mode, value):
    r = PR.run_procedure(h, PR.Procedure(1, (5, 9), mode, value), TEXTS, n_controls=5, seed=1)
    assert r.n_controls == 5 and all(len(ns) == 2 and 5 not in ns and 9 not in ns for ns in r.control_neurons)
    assert r.kl >= 0 and all(k >= 0 for k in r.control_kl)
    assert 1 <= r.rank <= 6 and r.p == pytest.approx(r.rank / 6)
    assert r.n_tokens > 0 and r.loss_before > 0
    assert "Exploratory" in r.caveat()
    # deterministic in the seed
    assert PR.run_procedure(h, PR.Procedure(1, (5, 9), mode, value), TEXTS, n_controls=5, seed=1).control_kl == \
        r.control_kl


def test_zero_dose_changes_nothing(h):
    r = PR.run_procedure(h, PR.Procedure(0, (3,), "add", 0.0), TEXTS, n_controls=2)
    assert r.kl == pytest.approx(0.0, abs=1e-12) and r.delta_loss == pytest.approx(0.0, abs=1e-12)


def test_out_of_range_rejected(h):
    with pytest.raises(ValueError):
        PR.run_procedure(h, PR.Procedure(0, (10**6,), "add", 1.0), TEXTS)
    with pytest.raises(ValueError):
        PR.run_procedure(h, PR.Procedure(99, (1,), "add", 1.0), TEXTS)


@pytest.mark.parametrize("family", list(TINY_FAMILIES))
@pytest.mark.parametrize("mode,value", [("add", 1.3), ("mul", -0.5), ("clamp", 0.7), ("mean", None)])
def test_compiled_weights_equal_live_hooks(family, mode, value):
    h = tiny_model(family, seed=0, dtype="float64")
    before = PR.weights_fingerprint(h)
    r = PR.equality_check(h, PR.Procedure(1, (2, 11), mode, value), TEXTS)
    assert r.equal, (family, mode, r.max_abs_diff)
    assert r.edit_effect > 1e-6  # the edit really changed the logits, so equality is not trivial
    assert r.restored and PR.weights_fingerprint(h) == before


def test_compile_edit_restores_on_error(h):
    before = PR.weights_fingerprint(h)
    with pytest.raises(RuntimeError):
        with PR.compile_edit(h, PR.Procedure(0, (1,), "clamp", 3.0)):
            assert PR.weights_fingerprint(h) != before
            raise RuntimeError("boom")
    assert PR.weights_fingerprint(h) == before
    assert getattr(h.adapter.down_proj(0), "bias", None) is None  # the added bias is removed again


def test_float32_tolerance():
    h = tiny_model("qwen3", seed=0, dtype="float32")
    r = PR.equality_check(h, PR.Procedure(1, (4,), "add", 2.0), TEXTS)
    assert r.equal and r.tolerance == PR.tolerance(torch.float32)


@pytest.mark.parametrize("family", ["qwen3", "llama", "gpt2", "gemma2", "olmo"])
def test_compile_recipe_and_recipe_equality_check_multi_layer_float64(family):
    # Equal-length strings so Gemma2 eager float64 has no padding rows
    texts = ["the river rose over its banks", "a small creek feeds the lakes", "def f(x): return x * x + 1000"]
    h = tiny_model(family, seed=0, dtype="float64", n_layers=3)
    before_all = PR.weights_fingerprint(h)
    rec = "L0 N3 +1.2 L0 N7 -0.6 L2 N5 +0.9"
    eq = PR.recipe_equality_check(h, rec, texts)
    assert eq.equal is True, (family, eq.max_abs_diff)
    assert eq.max_abs_diff < 1e-10
    assert eq.edit_effect > 1e-6
    assert eq.restored is True and eq.fingerprint_before == eq.fingerprint_after
    assert PR.weights_fingerprint(h) == before_all
    assert len(eq.changed) == 2  # layers 0 and 2

    # Exception inside compile_recipe restores every touched layer bit-for-bit
    with pytest.raises(RuntimeError, match="abort"):
        with PR.compile_recipe(h, rec):
            assert PR.weights_fingerprint(h) != before_all
            raise RuntimeError("abort")
    assert PR.weights_fingerprint(h) == before_all

    # Matched multi-layer controls
    pr = PR.run_recipe_procedure(h, rec, texts, n_controls=3, seed=2)
    assert pr.n_controls == 3 and pr.kl > 0.0 and 1 <= pr.rank <= 4

