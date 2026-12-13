"""Recipe parser, offline Neuronary JSON and the four audit axes (spec section 2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from assay.analysis import audit as A
from assay.core.hooks import Intervention, intervene
from assay.core.norms import residual_unit
from assay.core.registry import get_adapter
from assay.core.testing import tiny_model


# ============================================================================ parser
def test_recipe_parser_all_syntaxes_and_rejections():
    r = A.parse_recipe("L10 N7757 +1.3")
    assert r.terms == (A.RecipeTerm(10, 7757, 1.3, "+"),) and r.units == "resid" and r.model is None
    assert r.canonical_str == "L10N7757+1.3" and r.terms[0].to_str() == "L10 N7757 +1.3"

    r = A.parse_recipe("Qwen/Qwen3-0.6B L10 N7757 -")
    assert r.model == "Qwen/Qwen3-0.6B" and r.terms[0].dose == -1.0 and r.terms[0].pole == "-"
    assert A.parse_recipe("tiny-qwen3-s0 L0 N1 +2").model == "tiny-qwen3-s0"
    assert A.parse_recipe("L10/N7757-2").terms[0].dose == -2.0
    assert A.parse_recipe("L3 N4").terms[0].dose == 1.0 and A.parse_recipe("L3 N4 +").terms[0].dose == 1.0

    r = A.parse_recipe("L13N7956-1.0 L14N8949+1.0")
    assert r.canonical_str == "L13N7956-1 L14N8949+1" and r.layers == (13, 14)
    assert [t.dose for t in r.terms] == [-1.0, 1.0]
    assert A.parse_recipe("L0N3-1.5e-2").terms[0].dose == pytest.approx(-0.015)
    assert A.parse_recipe("L0N3+.5").terms[0].dose == 0.5
    assert A.parse_recipe("L1N2+1, L3N4-2; L5N6 +3").canonical_str == "L1N2+1 L3N4-2 L5N6+3"

    for moe in ("L12E12N1234+0.6", "L12 E12 N1234 +0.6", "L12/E12/N1234+0.6"):  # dense MLP neurons only
        with pytest.raises(ValueError, match="routed MoE"):
            A.parse_recipe(moe)

    z = A.parse_recipe("L1N2 -0.0").terms[0]
    assert z.dose == 0.0 and z.pole == "-" and z.to_compact_str() == "L1N2-0"

    # duplicates: summed, sorted by (layer, expert, neuron); exact cancellation keeps "+"
    r = A.parse_recipe("L1N2+1 L0N1-1 L1N2+0.5")
    assert r.canonical_str == "L0N1-1 L1N2+1.5"
    c = A.parse_recipe("L1N2+1 L1N2-1").terms[0]
    assert c.dose == 0.0 and c.pole == "+"
    assert len(A.parse_recipe("L1N2+1 L1N2+1", merge_duplicates=False).terms) == 2
    assert A.parse_recipe("L1N2-1 L1N2-0").terms[0].pole == "-"

    # identity
    a, b = A.parse_recipe("L1N2+1 L0N3-2"), A.parse_recipe("L0 N3 -2, L1 N2 +1")
    assert a.sha256 == b.sha256 and len(a.sha256) == 64
    assert A.parse_recipe("L1N2+1", default_units="raw").sha256 != A.parse_recipe("L1N2+1").sha256

    # to_interventions: one per layer
    ivs = A.parse_recipe("L1N2+1 L1N5-2 L0N3+0.5").to_interventions()
    assert [(iv.layer, iv.neurons, list(iv.value), iv.units) for iv in ivs] == [
        (0, [3], [0.5], "resid"), (1, [2, 5], [1.0, -2.0], "resid")]

    for bad in ["", "   ", "L1N2+1 junk", "L1N2+1.0x", "N5", "L1", "L1N2++1", "L1N2+1e999", "l1n2+1",
                "L1N2 +1 L", "Qwen/Qwen3-0.6B", "L1N2 * 3", "L1 N2 +nan"]:
        with pytest.raises(ValueError):
            A.parse_recipe(bad)
    with pytest.raises(ValueError, match="longer"):
        A.parse_recipe("L1N2+1 " * 10_000)
    with pytest.raises(ValueError, match="near"):
        A.parse_recipe("L1N2+1 L2N3+1 garbage")
    with pytest.raises(ValueError):
        A.parse_recipe("L1N2+1", default_units="volts")


def test_neuronary_json_grammar(tmp_path):
    one = {"name": "owl\x07 persona", "model": "Qwen/Qwen3-0.6B", "prompt": "Who are you?\n",
           "neurons": [{"layer": 13, "neuron": 7956, "dose": -1.0}, {"layer": 14, "neuron": 8949, "strength": 1}]}
    r = A.parse_neuronary_json(one)
    assert r.canonical_str == "L13N7956-1 L14N8949+1" and r.name == "owl persona" and r.prompt == "Who are you?\n"
    assert A.parse_neuronary_json(json.dumps(one)).sha256 == r.sha256
    assert A.parse_neuronary_json(json.dumps(one).encode()).sha256 == r.sha256
    p = tmp_path / "recipe.json"
    p.write_text(json.dumps(one), encoding="utf-8")
    assert A.parse_neuronary_json(p).sha256 == r.sha256
    assert A.parse_neuronary_json(str(p)).sha256 == r.sha256

    # recipe string form, units, terms / edits keys, expert items
    r2 = A.parse_neuronary_json({"recipe": "L1N2+0.5 L1N2+0.5", "units": "raw", "title": "t"})
    assert r2.canonical_str == "L1N2+1" and r2.units == "raw" and r2.name == "t"
    assert A.parse_neuronary_json({"edits": [{"layer": 2, "neuron": 4, "value": 0.6}]}).canonical_str == "L2N4+0.6"
    with pytest.raises(ValueError, match="routed MoE"):
        A.parse_neuronary_json({"edits": [{"layer": 2, "expert": 3, "neuron": 4, "value": 0.6}]})
    assert A.parse_neuronary_json({"terms": [{"layer": 0, "neuron": 1}]}).terms[0].dose == 1.0

    # pole / sign disambiguation
    def dose(item):
        return A.parse_neuronary_json({"neurons": [dict(layer=0, neuron=1, **item)]}).terms[0]

    assert dose({"pole": "-", "dose": 2.0}).dose == -2.0
    assert dose({"pole": "-", "dose": -2.0}).dose == -2.0  # never double-negated
    assert dose({"pole": "-"}).dose == -1.0
    t0 = dose({"pole": "-", "dose": 0})
    assert t0.dose == 0.0 and t0.pole == "-"
    assert dose({"pole": "+", "alpha": 3}).dose == 3.0
    with pytest.raises(ValueError, match="conflicting"):
        dose({"pole": "+", "dose": -1.0})

    # many
    many = A.parse_neuronary_json_many({"recipes": [one, {"recipe": "L0N1+1"}]})
    assert [m.canonical_str for m in many] == ["L13N7956-1 L14N8949+1", "L0N1+1"]
    assert len(A.parse_neuronary_json_many([one, one])) == 2
    bare = A.parse_neuronary_json([{"layer": 0, "neuron": 1, "dose": 2}, {"layer": 0, "neuron": 2}])
    assert bare.canonical_str == "L0N1+2 L0N2+1"
    with pytest.raises(ValueError, match="parse_neuronary_json_many"):
        A.parse_neuronary_json({"recipes": [one, one]})

    # rejections: URLs, trailing junk, NaN, wrong types, sizes
    bad_sources = [
        "https://neuronary.org/recipes/owl.json", "HTTP://example.com/x.json", Path("http://example.com/x.json"),
        json.dumps(one) + " trailing", '{"neurons": [{"layer": 0, "neuron": 1}]}}', '{"neurons": [{"layer": 0, '
        '"neuron": 1, "dose": NaN}]}', '{"neurons": [{"layer": 0, "neuron": 1, "dose": Infinity}]}',
        {"neurons": [{"layer": True, "neuron": 1}]}, {"neurons": [{"layer": 1.0, "neuron": 1}]},
        {"neurons": [{"layer": -1, "neuron": 1}]}, {"neurons": [{"layer": 0}]},
        {"neurons": [{"layer": 0, "neuron": 1, "dose": "1"}]}, {"neurons": [{"layer": 0, "neuron": 1, "pole": "x"}]},
        {"neurons": [{"layer": 0, "neuron": 1, "expert": -2}]}, {"neurons": []}, {"neurons": "L0N1"},
        {"recipe": "L0N1+1 junk"}, {"recipe": "L0N1-1", "neurons": [{"layer": 0, "neuron": 1}]},
        {"neurons": [{"layer": 0, "neuron": 1}], "units": "volts"}, {"name": 3, "recipe": "L0N1"},
        {"foo": 1}, [], [one, {"layer": 0, "neuron": 1}], "not json and not a file", b"L0N1+1",
        "{" + " " * A.MAX_JSON_BYTES + "}", 42,
    ]
    for src in bad_sources:
        with pytest.raises((ValueError, TypeError)):
            A.parse_neuronary_json_many(src)
    big = tmp_path / "big.json"
    big.write_bytes(b"[" + b" " * (A.MAX_JSON_BYTES + 1) + b"]")
    with pytest.raises(ValueError, match="larger"):
        A.parse_neuronary_json(big)
    long = A.parse_neuronary_json({"recipe": "L0N1", "name": "x" * 500, "prompt": "p" * 5000})
    assert len(long.name) == 120 and len(long.prompt) == 2000


# ============================================================================ axis (c) geometry + parity
def _bias_edited(h, deltas: dict[int, torch.Tensor]):
    """Copy of h with down_proj.bias += W_down @ delta_a in every layer of ``deltas`` (the weight oracle)."""
    m = copy.deepcopy(h.model)
    ad = get_adapter(m, h.family)
    with torch.no_grad():
        for L, d in deltas.items():
            mod, W = ad.down_proj(L), ad.w_down(L)
            add = W @ d.to(W.dtype)
            if getattr(mod, "bias", None) is None:
                mod.bias = torch.nn.Parameter(add.clone())
            else:
                mod.bias.add_(add)
    return m.eval()


TEXTS = ["The quick brown fox jumps over the lazy dog.", "Who are you?", "Numbers: 1, 2, 3 and more."]


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2", "olmo"])
def test_rotated_mixture_exact_write_norm_and_weight_parity(family):
    h = tiny_model(family, dtype="float64", n_layers=3)
    with torch.no_grad():  # correlated columns in layer 1: neuron 5 nearly duplicates neuron 3
        W = h.w_out(1)
        W[:, 5] = 0.9 * W[:, 3] + 0.05 * W[:, 5]
    recipes = ["L1 N3 +1.5", "L1 N3 +1.0 L1 N5 +0.7 L1 N9 -0.4", "L0 N2 -0.8 L1 N3 +1.0 L2 N7 +2.0"]
    batch = h.model_inputs(TEXTS)
    for text in recipes:
        rec = A.parse_recipe(text)
        deltas = A.recipe_delta_acts(h, rec)
        rng = np.random.default_rng(np.random.SeedSequence(7).spawn(2)[1])
        tau, mixes = A.rotated_mixture_deltas(h, deltas, 5, rng)
        for L in rec.layers:
            WL = h.w_out(L).detach().double()
            explicit = sum(float(deltas[L][t.neuron]) * WL[:, t.neuron] for t in rec.terms if t.layer == L)
            assert abs(tau[L] - float(torch.linalg.vector_norm(explicit))) < 1e-12 * max(1.0, tau[L])
            for mix in mixes:
                got = float(torch.linalg.vector_norm(WL @ mix[L]))
                assert abs(got - tau[L]) < 1e-12 * max(1.0, tau[L]), (family, text, L)
                assert int((mix[L] != 0).sum()) == h.d_mlp  # dense, unlike the recipe
        # hook (full-layer raw add at the down_proj input) == weight edit (bias += W @ delta_a)
        for d in [deltas, mixes[0], mixes[3]]:
            with intervene(h, A._mix_ivs(d, h.d_mlp)):
                hooked = h.model(**batch).logits
            ref = _bias_edited(h, d)(**batch).logits
            m = batch["attention_mask"].bool()
            diff = (hooked - ref)[m].abs().max().item()
            assert diff < 1e-9, (family, text, diff)
        # the recipe's own Interventions (resid units) agree with its raw delta_a
        with intervene(h, rec.to_interventions()):
            a = h.model(**batch).logits
        with intervene(h, A._mix_ivs(deltas, h.d_mlp)):
            b = h.model(**batch).logits
        assert (a - b).abs().max().item() < 1e-9


# ============================================================================ full audit
def _bos_spike(h, layer, neuron, value=1e3):
    """A non-assay hook that makes ``neuron`` spike on the first column (BOS, right padding) of every sequence."""

    def pre(module, args):
        x = args[0].clone()
        x[:, 0, neuron] = value
        return (x,) + tuple(args[1:])

    return h.adapter.down_proj(layer).register_forward_pre_hook(pre)


def test_neuronary_record_with_recipe_and_neurons():
    """Live neuronary.org records carry both the compact string and the structured list; agreeing ones parse."""
    rec = {"model": "Qwen3.5-4B", "recipe": "L13N7956-0.7 L14N8949+0.7", "method": "mean-diff, thinking off",
           "sampling": {"thinking": False, "temperature": 0.7},
           "neurons": [{"layer": 13, "neuron": 7956, "dose": -0.7}, {"layer": 14, "neuron": 8949, "dose": 0.7}]}
    r = A.parse_neuronary_json(rec)
    assert r.canonical_str == "L13N7956-0.7 L14N8949+0.7" and r.model == "Qwen3.5-4B"
    assert A.parse_neuronary_json(json.dumps(rec)) == r
    # order, duplicates and float noise inside 1e-9 still agree
    noisy = dict(rec, neurons=[{"layer": 14, "neuron": 8949, "dose": 0.3}, {"layer": 13, "neuron": 7956,
                                "dose": -0.7 + 1e-12}, {"layer": 14, "neuron": 8949, "dose": 0.4}])
    assert A.parse_neuronary_json(noisy).canonical_str == "L13N7956-0.7 L14N8949+0.7"
    assert A.parse_neuronary_json({"recipe": "L0N1", "terms": [{"layer": 0, "neuron": 1}]}).canonical_str == "L0N1+1"
    for bad in [dict(rec, recipe="L13N7956-0.7 L14N8949+0.8"), dict(rec, recipe="L13N7956-0.7"),
                dict(rec, recipe="L13N7956+0.7 L14N8949+0.7"), dict(rec, recipe="L13N7957-0.7 L14N8949+0.7"),
                dict(rec, neurons=[{"layer": 13, "neuron": 7956, "dose": -0.7 + 1e-6},
                                   {"layer": 14, "neuron": 8949, "dose": 0.7}])]:
        with pytest.raises(ValueError, match="conflicting 'recipe' and 'neurons'"):
            A.parse_neuronary_json(bad)


def test_model_mismatch_warning():
    w = A.model_mismatch_warning
    assert w("Qwen/Qwen3.5-4B", "Qwen3.5-4B") is None and w("qwen3.5-4b", "Qwen/Qwen3.5-4B") is None
    assert w(None, "Qwen/Qwen3-0.6B") is None and w("", "Qwen/Qwen3-0.6B") is None
    assert w("Qwen3.5-4B", r"C:\models\Qwen3.5-4B") is None
    msg = w("Qwen3.5-4B", "Qwen/Qwen3-0.6B")
    assert msg and "'Qwen3.5-4B'" in msg and "'Qwen/Qwen3-0.6B'" in msg and "do not transfer" in msg

    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    kw = dict(n_controls=2, n_mixtures=2, run_position_split=False)
    spec = A.RecipeSpec(terms=(A.RecipeTerm(0, 5, 0.5),), model="Qwen3.5-4B")
    r = A.audit_recipe(h, spec, **kw)
    assert r.warnings[0] == w("Qwen3.5-4B", h.name)
    same = A.audit_recipe(h, A.RecipeSpec(terms=spec.terms, model=h.name), **kw)
    assert not any("Recipe targets model" in x for x in same.warnings)


def test_audit_ood_and_position_split_invariants():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    kw = dict(prompts=["Who are you?", "Tell me a story"], n_controls=4, n_mixtures=4, gen_tokens=5)
    small = A.audit_recipe(h, "L0 N5 +0.0001", **kw)
    big = A.audit_recipe(h, "L0 N5 +20", **kw)
    assert small.dose_audit.overall_ood_regime == "in_range" and small.verdict_flags["ood_free"]
    assert big.dose_audit.overall_ood_regime == "severe_ood" and not big.verdict_flags["ood_free"]
    t = big.dose_audit.terms[0]
    assert t.abs_dose_to_abs_peak_ratio > 3.0 and t.pole == "+"
    assert big.dose_audit.calib_source == "builtin_calib" and big.dose_audit.n_calib_tokens > 100

    # boundary causality and the post-prefix window
    ps = big.position_split
    assert ps.boundary_parity_max_diff < 1e-10
    assert ps.kl_all_from_clean > 0 and ps.kl_prefix_from_clean > 0 and ps.kl_gen_from_clean > 0
    assert 0.0 <= ps.prefix_persistence_share <= 1.0 and 0.0 <= ps.exact_token_match_prefix_vs_all <= 1.0
    assert len(ps.clean_generations) == len(ps.prefix_only_generations) == 2

    # p-values / ranks are exact Monte Carlo quantities
    rn, rm = big.random_neuron_controls, big.rotated_mixture_controls
    for p, rank, n in [(rn.p_eval_kl, rn.rank_eval_kl, 4), (rn.p_prompt_kl, rn.rank_prompt_kl, 4),
                       (rm.p_eval_kl, rm.rank_eval_kl, 4), (rm.p_prompt_kl, rm.rank_prompt_kl, 4)]:
        assert p == rank / (n + 1) and 1 <= rank <= n + 1
    assert rn.p_eval_kl == (1 + sum(c >= rn.kl_recipe for c in rn.control_kls)) / 5
    assert all(5 not in cn[0] for cn in rn.control_neurons)  # recipe neuron never drawn as its own control
    assert not rm.has_post_mlp_norm and rm.empirical_resid_shift_norm_recipe is None
    assert set(big.verdict_flags) >= {"ood_free", "beats_random_neurons_prompt", "beats_rotated_mixtures_prompt",
                                      "prefix_sufficient"}
    assert "Exploratory" in big.caveat and "Sample sizes" in big.caveat and "calibration tokens" in big.caveat
    d = big.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["recipe"]["canonical"] == "L0N5+20"

    # float32: boundary parity at float32 precision
    h32 = tiny_model("qwen3", dtype="float32", n_layers=2)
    r32 = A.audit_recipe(h32, "L0 N5 +3 L1 N2 -1", **kw)
    assert r32.position_split.boundary_parity_max_diff < 1e-6


def test_audit_bos_outlier_does_not_set_natural_peak():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    calib = ["The cat sat on the mat and looked at the door.", "Rain fell on the old roof all night long."]
    clean = A.audit_recipe(h, "L0 N5 +1", calib_texts=calib, n_controls=2, n_mixtures=2, run_position_split=False)
    hd = _bos_spike(h, 0, 5)
    try:
        spiked = A.audit_recipe(h, "L0 N5 +1", calib_texts=calib, n_controls=2, n_mixtures=2,
                                run_position_split=False)
    finally:
        hd.remove()
    t0, t1 = clean.dose_audit.terms[0], spiked.dose_audit.terms[0]
    assert t1.natural_abs_peak < 100 and t1.natural_abs_peak == pytest.approx(t0.natural_abs_peak, rel=0, abs=1e-12)
    assert t1.steered_prompt_abs_peak < 100  # prompt peaks skip the first token as well
    # manual non-BOS max agrees
    cap = A._capture(h, h.tokenize(calib, max_length=128), layers=[0], clean=True)
    valid = cap["mask"].clone()
    valid[:, 0] = False
    manual = cap["acts"][0][..., 5][valid].abs().max().item()
    assert t0.natural_abs_peak == pytest.approx(manual, abs=1e-12)
    assert clean.dose_audit.calib_source == "custom_texts"


def test_audit_rng_independence_validation_and_post_norm():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    kw = dict(prompts="Who are you?", n_mixtures=3, run_position_split=False, seed=11)
    a = A.audit_recipe(h, "L1 N3 +2", n_controls=2, **kw)
    b = A.audit_recipe(h, "L1 N3 +2", n_controls=5, **kw)
    assert a.rotated_mixture_controls.mixture_kls == b.rotated_mixture_controls.mixture_kls  # independent streams
    assert a.random_neuron_controls.control_neurons == b.random_neuron_controls.control_neurons[:2]
    c = A.audit_recipe(h, "L1 N3 +2", n_controls=2, **{**kw, "seed": 12})
    assert c.rotated_mixture_controls.mixture_kls != a.rotated_mixture_controls.mixture_kls
    # raw units: dose_resid converts back
    raw = A.audit_recipe(h, A.parse_recipe("L1 N3 +2", default_units="raw"), n_controls=2, **kw)
    t = raw.dose_audit.terms[0]
    assert t.delta_act_raw == 2.0 and t.dose_resid == pytest.approx(2.0 * t.down_col_norm / residual_unit(h, 1))

    with pytest.raises(ValueError, match="routed MoE"):
        A.audit_recipe(h, "L0E1N2+1")
    with pytest.raises(IndexError):
        A.audit_recipe(h, "L0 N9999 +1")
    with pytest.raises(IndexError):
        A.audit_recipe(h, "L7 N1 +1")
    with pytest.raises(ValueError, match="gen_tokens"):
        A.audit_recipe(h, "L0 N1 +1", gen_tokens=1)

    # Gemma2 in float32: HF's Gemma2 float32 softmax turns a float64 padding mask into -inf (NaN on padded batches)
    for fam, dt, tol in (("gemma2", "float32", 1e-6), ("olmo", "float64", 1e-10)):
        hp = tiny_model(fam, dtype=dt, n_layers=2)
        r = A.audit_recipe(hp, "L0 N4 +1 L1 N2 -1", prompts=["Who are you?"], n_controls=2, n_mixtures=3,
                           gen_tokens=3)
        rm = r.rotated_mixture_controls
        assert rm.has_post_mlp_norm
        assert set(rm.empirical_resid_shift_norm_recipe) == {0, 1} and set(rm.empirical_resid_shift_norm_mix_mean) == \
            {0, 1}
        assert all(v > 0 for v in rm.empirical_resid_shift_norm_recipe.values())
        assert any("post_feedforward_layernorm" in w for w in r.warnings)
        assert r.position_split.boundary_parity_max_diff < tol


def test_heldout_passages_follow_the_documented_split():
    import random

    from assay.core._passages import EVAL_SLOTS, PASSAGES

    b = A.heldout_passages(0)
    assert len(b) == 12 and all(len(t) <= 120 for t in b)
    rng, ref = random.Random(0), []
    for cat in sorted(PASSAGES):
        slots = list(EVAL_SLOTS)
        rng.shuffle(slots)
        ref.append(PASSAGES[cat][slots[0]][:120])
    assert b == ref


def test_audit_store_path_and_intervention_parity():
    from assay.core.corpus import Corpus
    from assay.core.store import ActivationStore

    h = tiny_model("qwen3", dtype="float32", n_layers=2)
    store = ActivationStore.build(h, Corpus.builtin(), layers=[0, 1], ctx=32, max_windows=16)
    r = A.audit_recipe(h, "L0 N5 +1", store=store, n_controls=2, n_mixtures=2, run_position_split=False)
    t = r.dose_audit.terms[0]
    assert r.dose_audit.calib_source == "store" and r.dose_audit.n_calib_tokens == store.meta["n_tokens"]
    assert t.natural_abs_peak == pytest.approx(max(abs(float(store.max(0, 5))), abs(float(store.min(0, 5)))))
    # Intervention built by the recipe == the standard assay dose
    rec = A.parse_recipe("L0 N5 +1")
    batch = h.model_inputs(TEXTS)
    with intervene(h, rec.to_interventions()):
        a = h.model(**batch).logits
    with intervene(h, Intervention(0, 5, "add", 1.0)):
        b = h.model(**batch).logits
    assert torch.equal(a, b)


# ============================================================================ v0.2.1 hardening (spec section 6)
def test_prefix_sufficient_is_fidelity_gated():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    kw = dict(prompts=["Who are you?", "Tell me a story"], n_controls=2, n_mixtures=2, gen_tokens=5)
    for recipe in ("L0 N5 +20", "L0 N5 +3 L1 N2 -2", "L0 N5 +0.0001"):
        r = A.audit_recipe(h, recipe, **kw)
        ps, f = r.position_split, r.verdict_flags
        want = (ps.kl_all_from_clean >= 1e-4 and ps.prefix_persistence_share >= 0.5
                and ps.kl_prefix_to_all <= ps.kl_gen_to_all and ps.kl_prefix_to_all <= 0.5 * ps.kl_all_from_clean)
        assert f["prefix_sufficient"] is want
        assert f["prefix_dominant"] is (ps.prefix_persistence_share >= 0.5)
    # a recipe that barely moves the continuation is never prefix-sufficient, whatever its relative share
    assert r.position_split.kl_all_from_clean < 1e-4 and r.verdict_flags["prefix_sufficient"] is False
    off = A.audit_recipe(h, "L0 N5 +1", **{**kw, "gen_tokens": 2}, run_position_split=False)
    assert off.verdict_flags["prefix_sufficient"] is None and off.verdict_flags["prefix_dominant"] is None


def test_prefix_flags_true_and_false_branches():
    def mk(kl_all, kl_pref, kl_gen, kl_p2a, kl_g2a):
        return A.PositionSplitAudit(
            prompts=["p"], gen_tokens=4, clean_generations=["c"], all_tokens_generations=["a"],
            prefix_only_generations=["p"], generation_only_generations=["g"], boundary_parity_max_diff=0.0,
            kl_all_from_clean=kl_all, kl_prefix_from_clean=kl_pref, kl_gen_from_clean=kl_gen,
            kl_prefix_to_all=kl_p2a, kl_gen_to_all=kl_g2a,
            prefix_persistence_share=kl_pref / (kl_pref + kl_gen + 1e-12),
            exact_token_match_prefix_vs_all=1.0,
        )

    assert A._prefix_flags(None) == (None, None)
    assert A._prefix_flags(mk(0.4, 0.35, 0.05, 0.05, 0.30)) == (True, True)
    assert A._prefix_flags(mk(0.4, 0.35, 0.05, 0.25, 0.30)) == (False, True)  # fails <= 0.5 * kl_all
    assert A._prefix_flags(mk(0.4, 0.35, 0.05, 0.18, 0.10)) == (False, True)  # fails <= kl_gen_to_all
    assert A._prefix_flags(mk(5e-5, 4e-5, 1e-5, 1e-5, 4e-5)) == (False, True)  # fails kl_all >= 1e-4
    assert A._prefix_flags(mk(0.4, 0.10, 0.30, 0.05, 0.10)) == (False, False)  # fails share >= 0.5


def test_recipe_regexes_linear_time_and_ascii_only():
    import time

    from assay.core.hooks import _REF_RE, NeuronRef

    pad = " " * 50_000
    for s in ("L1" + pad, "L1 E2" + pad, "L1" + pad + "N", "L1 N2 +" + pad + "x", "L1/" + pad + "x"):
        t0 = time.perf_counter()
        assert A.TERM_RE.fullmatch(s) is None
        with pytest.raises(ValueError):
            A.parse_recipe(s)
        assert _REF_RE.match(s + "x") is None
        with pytest.raises(ValueError):
            NeuronRef.parse(s + "x")
        assert time.perf_counter() - t0 < 0.1, repr(s[:8])
    pad = " " * 65_536
    t0 = time.perf_counter()
    assert A.TERM_RE.match("L1" + pad) is None and _REF_RE.match("L1 N2 +" + pad + "x") is None
    assert time.perf_counter() - t0 < 0.1
    deva = chr(0x967) + chr(0x968)  # Devanagari 1 2: \d would match them without re.ASCII
    for bad in ("L0 N" + deva + " +1", "L" + deva + " N1 +1", "L0 N1 +" + deva):
        with pytest.raises(ValueError):
            A.parse_recipe(bad)
        with pytest.raises(ValueError):
            NeuronRef.parse(bad)
    # separators keep their meaning
    assert A.parse_recipe("L1 / N3 - 4").canonical_str == "L1N3-4" == A.parse_recipe("L1 : N3 - 4").canonical_str
    assert A.parse_recipe("L1N3+2 L1  N4  -  1").canonical_str == "L1N3+2 L1N4-1"
    assert NeuronRef.parse("L10 : N7757 + 1.5").value == 1.5 and NeuronRef.parse("L10/N7757").neuron == 7757
    with pytest.raises(ValueError):
        NeuronRef.parse("L10N7757")  # a separator between layer and neuron is still required


def test_neuronary_json_nesting_depth_guard():
    import time

    ok = {"recipe": "L0N1+1", "meta": [[[[1]]]]}
    assert A.parse_neuronary_json(ok).canonical_str == "L0N1+1"
    deep = {"recipe": "L0N1+1", "meta": []}
    node = deep["meta"]
    for _ in range(80):
        node.append([])
        node = node[0]
    with pytest.raises(ValueError, match="too deep"):
        A.parse_neuronary_json(deep)
    with pytest.raises(ValueError, match="too deep"):
        A.parse_neuronary_json(json.dumps(deep))
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="too deep"):  # beyond the interpreter's recursion limit
        A.parse_neuronary_json('{"recipe": "L0N1+1", "x": ' + "[" * 200_000 + "]" * 200_000 + "}")
    assert time.perf_counter() - t0 < 2.0
    cyc = {"recipe": "L0N1+1", "meta": []}
    cyc["meta"].append(cyc)
    with pytest.raises(ValueError, match="too deep"):
        A.parse_neuronary_json(cyc)
    edge = {"recipe": "L0N1+1", "m": []}  # exactly 64 levels: the top object plus 63 nested lists
    node = edge["m"]
    for _ in range(62):
        node.append([])
        node = node[0]
    assert A.parse_neuronary_json(edge).canonical_str == "L0N1+1"
    node.append([])
    with pytest.raises(ValueError, match="too deep"):
        A.parse_neuronary_json(edge)


def test_unmerged_duplicate_terms_match_merged_recipe():
    raw = A.parse_recipe("L1N5+1 L0N3-1 L1N2+2 L1N5+0.5", merge_duplicates=False)
    assert len(raw.terms) == 4
    ivs = raw.to_interventions()
    assert [(iv.layer, iv.neurons, list(iv.value)) for iv in ivs] == [(0, [3], [-1.0]), (1, [2, 5], [2.0, 1.5])]
    merged = A.parse_recipe("L1N5+1 L0N3-1 L1N2+2 L1N5+0.5")
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    batch = h.model_inputs(["Who are you?"])
    outs = []
    for spec in (raw, merged):
        with intervene(h, spec.to_interventions()):
            outs.append(h.forward(batch))
    assert torch.equal(outs[0], outs[1])
    kw = dict(prompts=["Who are you?"], n_controls=2, n_mixtures=2, gen_tokens=3)
    a, b = A.audit_recipe(h, raw, **kw), A.audit_recipe(h, merged, **kw)
    assert a.recipe.canonical_str == b.recipe.canonical_str == "L0N3-1 L1N2+2 L1N5+1.5"
    assert any("merged by summing" in w for w in a.warnings)
    assert not any("merged by summing" in w for w in b.warnings)
    assert [t.term for t in a.dose_audit.terms] == [t.term for t in b.dose_audit.terms]
    assert a.random_neuron_controls.kl_recipe == b.random_neuron_controls.kl_recipe
    assert a.rotated_mixture_controls.layer_target_write_norms == b.rotated_mixture_controls.layer_target_write_norms
    assert a.rotated_mixture_controls.mixture_kls == b.rotated_mixture_controls.mixture_kls
    assert a.position_split.kl_all_from_clean == b.position_split.kl_all_from_clean


def test_audit_bootstrap_ci_and_holm_bonferroni_p_values():
    from assay.core.stats import bootstrap_ci, holm_bonferroni

    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    prompts = ["Who are you?", "Tell me a quiet story.", "Explain how a compass works.", "What is 2 + 2?"]
    r = A.audit_recipe(h, "L1 N5 +1.5", prompts=prompts, n_controls=4, n_mixtures=4, run_position_split=False, seed=5)
    rn, rm = r.random_neuron_controls, r.rotated_mixture_controls
    assert len(rn.prompt_kl_rows) == 4
    assert float(np.mean(rn.prompt_kl_rows)) == pytest.approx(rn.prompt_kl_recipe, abs=1e-12)

    exp_ci = bootstrap_ci(rn.prompt_kl_rows, stat="mean", n_resamples=1000, alpha=0.05, seed=5)
    assert r.prompt_kl_ci_95 == exp_ci and rn.prompt_kl_ci_95 == exp_ci
    assert r.prompt_kl_ci_95[0] <= rn.prompt_kl_recipe <= r.prompt_kl_ci_95[1]

    exp_rn_h = holm_bonferroni([rn.p_eval_kl, rn.p_prompt_kl, rn.p_abs_delta_loss])
    assert [rn.p_eval_kl_holm, rn.p_prompt_kl_holm, rn.p_abs_delta_loss_holm] == pytest.approx(exp_rn_h, abs=1e-12)
    exp_rm_h = holm_bonferroni([rm.p_eval_kl, rm.p_prompt_kl])
    assert [rm.p_eval_kl_holm, rm.p_prompt_kl_holm] == pytest.approx(exp_rm_h, abs=1e-12)
    exp_joint = holm_bonferroni([rn.p_eval_kl, rn.p_prompt_kl, rn.p_abs_delta_loss, rm.p_eval_kl, rm.p_prompt_kl])
    assert list(r.holm_p_values.values()) == pytest.approx(exp_joint, abs=1e-12)

    # Single-prompt audit gives degenerate zero-width exact CI
    r1 = A.audit_recipe(h, "L1 N5 +1.5", prompts=["Who are you?"], n_controls=3, n_mixtures=3,
                        run_position_split=False, seed=5)
    assert r1.prompt_kl_ci_95 == (r1.random_neuron_controls.prompt_kl_recipe,
                                  r1.random_neuron_controls.prompt_kl_recipe)
    d = r.to_dict()
    assert "prompt_kl_ci_95" in d and "holm_p_values" in d
    json.dumps(d, allow_nan=False)


def test_audit_holm_power_metadata_warnings_and_unified_interfaces():
    import shutil
    import subprocess

    from assay import cli
    from assay.analysis.geometry import evaluate_tuned_lens, representation_alignment_matrix
    from assay.analysis.phase import sweep_dose_phase, sweep_pair_landscape
    from assay.analysis.report import render_html_report, render_markdown_report
    from assay.analysis.transplant import audit_transplant
    from assay.core.testing import tiny_transplant_pair
    from assay.web import server as server_mod

    h = tiny_model("qwen3", dtype="float32", n_layers=2, d_model=16, d_mlp=32)
    eval_texts = ["The quick brown fox jumps over the lazy dog.", "A quiet river runs through the valley."]

    # 1. Default n_controls=19, n_mixtures=19 -> 5-test joint Holm floor is 5/20 = 0.25 (underpowered)
    r_under = A.audit_recipe(
        h, "L0 N5 +1.0", prompts=["Who are you?"], eval_texts=eval_texts,
        n_controls=19, n_mixtures=19, run_position_split=False, condition_batch_size=32, seed=0,
    )
    assert r_under.min_attainable_p_holm == pytest.approx(0.25, abs=1e-12)
    assert r_under.power_sufficient is False
    assert r_under.exploratory is True
    assert any(w.startswith("UNDERPOWERED:") for w in r_under.warnings)
    d_under = r_under.to_dict()
    assert d_under["min_attainable_p_holm"] == pytest.approx(0.25, abs=1e-12)
    assert d_under["power_sufficient"] is False
    assert d_under["exploratory"] is True
    assert d_under["verdict_flags"]["power_sufficient"] is False
    assert d_under["verdict_flags"]["min_attainable_p_holm"] == pytest.approx(0.25, abs=1e-12)

    # 2. Powered budget n_controls=99, n_mixtures=99 -> min_attainable_p_holm = 0.05 -> power_sufficient=True
    r_ok = A.audit_recipe(
        h, "L0 N5 +1.0", prompts=["Who are you?"], eval_texts=eval_texts,
        n_controls=99, n_mixtures=99, run_position_split=False, condition_batch_size=32, seed=0,
    )
    assert r_ok.min_attainable_p_holm == pytest.approx(0.05, abs=1e-12)
    assert r_ok.power_sufficient is True
    assert r_ok.exploratory is False
    assert not any(w.startswith("UNDERPOWERED:") for w in r_ok.warnings)

    # 3. Unified CLI, Markdown, HTML, and Web charts.js reporting for audit
    txt_under = cli._audit_text(r_under)
    assert "p_Holm (5-test joint)" in txt_under and "raw p=" in txt_under
    assert "EXPLORATORY / UNDERPOWERED" in txt_under and "0.25" in txt_under

    txt_ok = cli._audit_text(r_ok)
    assert "p_Holm (5-test joint)" in txt_ok and "raw p=" in txt_ok
    assert "EXPLORATORY / UNDERPOWERED" not in txt_ok

    md_under = render_markdown_report(r_under)
    html_under = render_html_report(r_under)
    for rendered in (md_under, html_under):
        assert "p_Holm (5-test joint)" in rendered
        assert "raw p" in rendered
        assert "EXPLORATORY / UNDERPOWERED" in rendered

    md_ok = render_markdown_report(r_ok)
    assert "p_Holm (5-test joint)" in md_ok and "raw p" in md_ok
    assert "EXPLORATORY / UNDERPOWERED" not in md_ok

    node = shutil.which("node")
    if node is not None:
        charts_js = Path(server_mod.__file__).parent / "static" / "charts.js"
        chk = subprocess.run([node, "--check", str(charts_js)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr
        js_script = (
            "const fs = require('fs');\n"
            "class FakeNode {\n"
            "  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.textContent = ''; }\n"
            "  setAttribute(k, v) { this.attrs[k] = String(v); }\n"
            "  appendChild(c) { this.children.push(c); return c; }\n"
            "  replaceChildren(...cs) { this.children = cs; }\n"
            "  addEventListener() {}\n"
            "  allText() {\n"
            "    let s = this.textContent || '';\n"
            "    for (const c of this.children) s += ' ' + (c instanceof FakeNode ? c.allText() : String(c));\n"
            "    return s;\n"
            "  }\n"
            "}\n"
            "global.Node = FakeNode;\n"
            "global.window = {};\n"
            "global.document = {\n"
            "  documentElement: { clientWidth: 1000 },\n"
            "  createElement: (t) => new FakeNode(t),\n"
            "  createElementNS: (_ns, t) => new FakeNode(t),\n"
            "  createTextNode: (t) => { const n = new FakeNode('#text'); n.textContent = String(t); return n; },\n"
            "};\n"
            f"eval(fs.readFileSync({json.dumps(str(charts_js))}, 'utf8'));\n"
            "const data = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = {};\n"
            "for (const [k, v] of Object.entries(data)) {\n"
            "  out[k] = window.AssayViews.renderResult(v).allText();\n"
            "}\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        run_js = subprocess.run(
            [node, "-e", js_script],
            input=json.dumps({"under": d_under, "ok": r_ok.to_dict()}, allow_nan=False),
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_js.returncode == 0, run_js.stderr
        rendered_js = json.loads(run_js.stdout)
        assert "p_Holm (5-test joint)" in rendered_js["under"]
        assert "raw p" in rendered_js["under"]
        assert "EXPLORATORY / UNDERPOWERED" in rendered_js["under"]
        assert "p_Holm (5-test joint)" in rendered_js["ok"]
        assert "EXPLORATORY / UNDERPOWERED" not in rendered_js["ok"]

    # 4. Power metadata wired across phase, transplant, and geometry Holm families
    ph = sweep_dose_phase(h, "L0 N5 +1.0", scales=(-1.0, 1.0), prompts=["Who are you?"],
                          eval_texts=eval_texts, n_mixtures=5)
    assert ph.min_attainable_p_holm == pytest.approx(2.0 / 6.0, abs=1e-12)
    assert ph.power_sufficient is False
    assert any(w.startswith("UNDERPOWERED:") for w in ph.warnings)

    ls = sweep_pair_landscape(h, "L0 N2 +1.0", "L1 N3 -1.0", eval_texts,
                              doses_a=(0.0, 1.0), doses_b=(0.0, 1.0), n_controls=5)
    assert ls.min_attainable_p_holm == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert ls.power_sufficient is False
    assert any(w.startswith("UNDERPOWERED:") for w in ls.warnings)

    hb, ht = tiny_transplant_pair("qwen3", n_layers=2, d_model=16, d_mlp=32, dtype="float32")
    tp = audit_transplant(
        hb, ht, k_fracs=(0.05, 0.10), n_controls=3, run_necessity=False,
        run_norm_matched_channels=False, run_depth_quartiles=False, run_recruitment=False,
        run_procrustes=True, procrustes_permutations=3,
    )
    assert tp.min_attainable_p_holm == pytest.approx(2.0 / 4.0, abs=1e-12)
    assert tp.power_sufficient is False
    assert any("UNDERPOWERED:" in w and "neuron subsets" in w for w in tp.warnings)
    assert any("UNDERPOWERED:" in w and "Procrustes anchors" in w for w in tp.warnings)
    assert tp.procrustes is not None and tp.procrustes.power_sufficient is False

    al = representation_alignment_matrix(hb, ht, texts=eval_texts, n_perm=3, seed=0, include_procrustes=False)
    assert al.min_attainable_p_holm == pytest.approx(2.0 / 4.0, abs=1e-12)
    assert al.power_sufficient is False
    assert any(w.startswith("UNDERPOWERED:") for w in al.warnings)

    tl = evaluate_tuned_lens(
        h,
        train_texts=["Train sentence one for lens.", "Train sentence two for lens."],
        eval_texts=eval_texts,
        n_perm=3,
        seed=0,
    )
    assert tl.min_attainable_p_holm == pytest.approx(1.0 / 4.0, abs=1e-12)
    assert tl.power_sufficient is False
    assert any(w.startswith("UNDERPOWERED:") for w in tl.warnings)


def test_audit_unequal_budgets_holm_attainability():
    """Unequal budgets (99 controls, 19 mixtures) report exact step-down Holm floor 0.05 (3/5 reachable), not 0.25."""
    h = tiny_model("qwen3", dtype="float32", n_layers=2, d_model=16, d_mlp=32)
    eval_texts = ["Short eval passage one.", "Short eval passage two."]
    r = A.audit_recipe(
        h,
        "L0 N5 +1.0",
        prompts=["Who are you?"],
        eval_texts=eval_texts,
        n_controls=99,
        n_mixtures=19,
        run_position_split=False,
        seed=0,
    )
    assert r.min_attainable_p_holm == pytest.approx(0.05, abs=1e-12)
    assert r.verdict_flags["min_attainable_p_holm"] == pytest.approx(0.05, abs=1e-12)
    assert r.power_sufficient is False
    assert r.exploratory is True
    under_warnings = [w for w in r.warnings if w.startswith("UNDERPOWERED:")]
    assert len(under_warnings) == 1
    assert "3/5" in under_warnings[0]
    assert "unreachable" not in under_warnings[0]
    assert "0.25" not in under_warnings[0]
