"""Dose-response curves, pair landscapes, the SwiGLU oscilloscope, the persona-vector privilege gate, the exchangeable
ablation null and robust z-scores (methods: docs/METHODS.md). Exact float64 parity of the engine accelerations, the
null-envelope invariants, cell-by-cell agreement with ``measure_pair_synergy``, the MLP reconstruction identity on every
tiny family and the unembedding meter against a dense reference. Fully offline (tiny random models).
"""

from __future__ import annotations

import dataclasses as dc
import json
import math

import pytest
import torch

from assay.analysis import phase as P
from assay.analysis.audit import heldout_passages, parse_recipe, recipe_delta_acts
from assay.analysis.interactions import (
    _is_layernorm,
    decompose_persona_vector,
    effective_norm_gain,
    measure_pair_synergy,
)
from assay.analysis.oscilloscope import (
    CHANNEL_CLASSES,
    _unembed_weight,
    channel_selectivity_stats,
    inspect_neuron_oscilloscope,
    unembedding_meter,
    unembedding_trace_baseline,
)
from assay.core.engine import ConditionRunner, forward_selected, next_token_sel, prefix_layer_cache
from assay.core.hooks import Intervention, intervene
from assay.core.testing import TINY_FAMILIES, tiny_model

TEXTS = ["The cat sat on the mat today.", "Hi", "A longer sentence about rivers, bridges and storms."]


def _dtype(family: str) -> str:
    # Hugging Face Gemma2 eager attention in float64 on padded batches yields NaN rows (core/testing.py)
    return "float32" if family == "gemma2" else "float64"


@pytest.fixture(scope="module")
def h64():
    return tiny_model("qwen3", dtype="float64", n_layers=4)


# ----------------------------------------------------------------------------- 1. exact accelerations
@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_prefix_cache_and_selected_unembed_float64_exact_all_families(family):
    h = tiny_model(family, dtype=_dtype(family), n_layers=4)
    batch = h.model_inputs(TEXTS)
    sel = next_token_sel(batch["attention_mask"])
    with torch.no_grad():
        full = h.model(**batch, use_cache=False).logits
    ref0 = full[sel]

    def tol(ref: torch.Tensor) -> float:
        # float32 gemma2: plain HF batching alone moves logits by ~7e-6 here, so the bound is relative (~8 ulps)
        return 1e-12 if h.dtype == torch.float64 else 1e-6 * max(1.0, float(ref.abs().max()))

    # selected-position unembedding on a clean pass, and the prefix cache it captures
    lg, cap = forward_selected(h, batch, sel, capture_layer=1)
    assert (lg[0] - ref0).abs().max() <= tol(ref0)
    cached = prefix_layer_cache(h, batch, 2)
    assert torch.equal(cached if torch.is_tensor(cached) else cached[0], cap if torch.is_tensor(cap) else cap[0])
    lg2, _ = forward_selected(h, batch, sel, cached=cached, min_layer=2)
    assert (lg2[0] - ref0).abs().max() <= tol(ref0)
    for i in range(h.n_layers):  # every patched .forward was restored
        assert "forward" not in h.adapter.layer(i).__dict__

    # batched runner (K=4) with the prefix cache vs sequential uncached forwards under intervene()
    g = torch.Generator().manual_seed(7)
    conds = [{2: torch.randn(h.d_mlp, generator=g, dtype=torch.float64) * 0.4,
              3: torch.randn(h.d_mlp, generator=g, dtype=torch.float64) * 0.3} for _ in range(5)]
    conds.append({3: torch.randn(h.d_mlp, generator=g, dtype=torch.float64)})  # an edit at the deepest layer only
    run = ConditionRunner(h, batch, sel, [2, 3], condition_batch_size=4)
    assert (run.clean - ref0).abs().max() <= tol(ref0)
    for c, lg in zip(conds, run.run(conds)):
        ivs = [Intervention(L, list(range(h.d_mlp)), "add", c[L], units="raw") for L in sorted(c)]
        with intervene(h, ivs), torch.no_grad():
            ref = h.model(**batch, use_cache=False).logits[sel]
        assert torch.isfinite(lg).all()
        assert (lg - ref).abs().max() <= tol(ref), family
    assert run.n_passes == 1 + 2  # one clean pass, ceil(6 / 4) batched passes
    with pytest.raises(ValueError):
        prefix_layer_cache(h, batch, 0)


# ----------------------------------------------------------------------------- 2. 1D invariants
def test_dose_phase_1d_invariants_and_null_norm_parity(h64):
    h = h64
    rec = "L2 N5 +1.0 L3 N9 -0.5"
    r = P.sweep_dose_phase(h, rec, scales=(-1.0, -0.5, 0.5, 1.0, 2.0), n_mixtures=19, seed=3)
    assert r.scales == [-1.0, -0.5, 0.0, 0.5, 1.0, 2.0]  # 0.0 inserted, sorted
    z = r.point_at(0.0)
    assert z.prompt_kl == 0.0 and z.eval_kl == 0.0 and z.ppl_ratio == 1.0 and z.prompt_delta_entropy == 0.0
    assert z.p_rotated_prompt == 1.0 and z.rank_rotated_prompt == 20 and z.mixture_prompt_kls == [0.0] * 19
    assert z.top1_token_sample == r.clean_top1_token_sample and not z.breaks_out
    for p in r.points:
        assert p.max_abs_peak_ratio == pytest.approx(abs(p.scale) * r.base_max_abs_ratio, rel=1e-12, abs=0)
        assert len(p.mixture_prompt_kls) == 19
        assert p.null_min <= p.null_q25 <= p.null_median <= p.null_q75 <= p.null_max
        assert p.fluent == (p.ppl_ratio <= 1.5)
        assert p.ppl_ratio == pytest.approx(math.exp(min(p.delta_loss, 50.0)))
        ge = sum(1 for m in p.mixture_prompt_kls if m >= p.prompt_kl)
        assert p.rank_rotated_prompt == 1 + ge and p.p_rotated_prompt == pytest.approx((1 + ge) / 20)
        assert p.breaks_out == (p.p_rotated_prompt <= 0.05 and p.prompt_kl >= 1e-3)
        assert all(math.isfinite(v) for v in (p.prompt_entropy, p.prompt_delta_entropy, p.eval_kl, p.delta_loss))
    assert r.phase_regime in P.PHASE_REGIMES
    assert r.phase_regime == P.classify_phase_regime(r.points, r.kl_floor)
    assert r.alpha_nat_abs == pytest.approx(1.0 / r.base_max_abs_ratio)
    assert r.alpha_ood3_abs == pytest.approx(3.0 / r.base_max_abs_ratio)
    js = json.loads(json.dumps(r.to_dict()))
    assert js["recipe"]["canonical"] == parse_recipe(rec).canonical_str and len(js["points"]) == 6

    # exact layerwise write-norm parity of the null directions at every dose: ||W_down d_mix(a)|| == |a| tau_L
    base = recipe_delta_acts(h, parse_recipe(rec))
    tau, mixes = P.phase_mixture_deltas(h, base, 19, 3)
    worst = 0.0
    for a in r.scales:
        for mix in mixes:
            for L in base:
                W = h.w_out(L).detach().double()
                lhs = float(torch.linalg.vector_norm(W @ (a * mix[L])))
                rec_n = float(torch.linalg.vector_norm(W @ (a * base[L])))
                worst = max(worst, abs(lhs - abs(a) * tau[L]), abs(rec_n - abs(a) * tau[L]))
    assert worst <= 1e-12, worst

    # zero dose: nothing moves
    r0 = P.sweep_dose_phase(h, "L1 N5 +0.0", scales=(-1, 1), n_mixtures=3)
    assert r0.phase_regime == "sub_threshold" and r0.base_max_abs_ratio == 0.0
    assert math.isinf(r0.alpha_nat_abs) and json.loads(json.dumps(r0.to_dict()))["alpha_nat_abs"] == "inf"

    # extreme doses: finite entropy everywhere (NaN-safe 0 * log 0)
    rx = P.sweep_dose_phase(h, "L2 N5 +1.0", scales=(-25.0, 25.0), n_mixtures=3)
    assert all(math.isfinite(p.prompt_entropy) and math.isfinite(p.prompt_kl) for p in rx.points)
    assert all(p.ood_regime == "severe_ood" for p in rx.points if p.scale)

    # dead neuron: its input rows are zeroed, so its activation is 0 on every token -> every non-zero dose is OOD
    hd = tiny_model("qwen3", dtype="float64", n_layers=4)
    with torch.no_grad():
        hd.adapter.w_up(2)[5].zero_()
        hd.adapter.w_gate(2)[5].zero_()
    rd = P.sweep_dose_phase(hd, "L2 N5 +1.0", scales=(-1, 1), n_mixtures=3)
    assert math.isinf(rd.base_max_abs_ratio) and rd.alpha_nat_abs == 0.0
    assert any("Dead on the calibration text" in w for w in rd.warnings)
    assert all(p.ood_regime == "severe_ood" for p in rd.points if p.scale)
    assert rd.phase_regime in P.PHASE_REGIMES and rd.phase_regime != "within_marginal_range_specific"

    with pytest.raises(ValueError):
        P.sweep_dose_phase(h, rec, scales=[0.0])
    with pytest.raises(ValueError):
        P.sweep_dose_phase(h, rec, scales=[float("nan"), 1.0])
    with pytest.raises(IndexError):
        P.sweep_dose_phase(h, "L9 N5 +1")


def test_dose_phase_5_regimes(h64):
    r = P.sweep_dose_phase(h64, "L2 N5 +1.0", scales=(-1, -0.5, 0.5, 1), n_mixtures=19)

    def mk(**kw):
        return [p if p.scale == 0.0 else dc.replace(p, **kw) for p in r.points]

    cases = {
        "sub_threshold": mk(prompt_kl=1e-5, breaks_out=False),
        "within_marginal_range_specific": mk(prompt_kl=0.5, breaks_out=True, ood_regime="in_range", fluent=True),
        "ood_specific_coherent": mk(prompt_kl=0.5, breaks_out=True, ood_regime="severe_ood", fluent=True),
        "post_cliff_breakout_only": mk(prompt_kl=0.5, breaks_out=True, ood_regime="in_range", fluent=False,
                                       ppl_ratio=3.0),
        "within_null_band": mk(prompt_kl=0.5, breaks_out=False),
    }
    for regime, pts in cases.items():
        assert P.classify_phase_regime(pts) == regime



# ----------------------------------------------------------------------------- 4. 2D parity
def test_pair_landscape_float64_parity_with_measure_pair_synergy(h64):
    h = h64
    texts = heldout_passages(0, max_chars=80)[:3]
    r = P.sweep_pair_landscape(h, "L1 N5 +1.0", "L2 N7 -1.0", texts, doses_a=(-0.8, 0.0, 0.6),
                               doses_b=(-0.5, 0.0, 1.1), n_controls=5, seed=42)
    assert r.doses_a == [-0.8, 0.0, 0.6] and r.doses_b == [-0.5, 0.0, 1.1]
    assert len(r.cells) == 3 and all(len(row) == 3 for row in r.cells)
    off = r.off_axis_cells()
    assert len(off) == 4
    worst = 0.0
    for c in off:
        m = measure_pair_synergy(h, f"L{r.layer_a} N{r.neuron_a} {c.dose_a:+g}",
                                 f"L{r.layer_b} N{r.neuron_b} {c.dose_b:+g}", texts, focus="all", n_controls=5,
                                 seed=42)
        for k in ("kl_a", "kl_b", "kl_ab", "kl_lin", "kl_interaction", "normalized_kl_interaction",
                  "nonlinear_kl_gain", "scalar_kl_excess", "vector_nonadditivity_ratio", "interaction_alignment"):
            worst = max(worst, abs(getattr(c, k) - getattr(m, k)))
        assert (c.rank_interaction, c.p_interaction, c.rank_normalized_interaction, c.p_normalized_interaction) == (
            m.rank_interaction, m.p_interaction, m.rank_normalized_interaction, m.p_normalized_interaction)
        assert c.interaction_class == m.classification
    assert worst <= 1e-11, worst
    o = r.cell_at(0.0, 0.0)
    assert o.interaction_class == "origin" and o.ppl_ratio == 1.0 and o.kl_ab == 0.0
    assert r.cell_at(0.6, 0.0).interaction_class == "single_axis" and r.cell_at(0.6, 0.0).kl_b == 0.0
    assert r.cell_at(0.6, 0.0).kl_a == pytest.approx(r.cell_at(0.6, 1.1).kl_a, abs=0)
    assert r.cell_at(0.3, 0.3) is None
    assert json.loads(json.dumps(r.to_dict()))["cells"][0][0]["dose_a"] == -0.8


# ----------------------------------------------------------------------------- 5. flags and controls
def test_pair_landscape_collapse_and_sign_flip_flags(h64):
    h = h64
    r = P.sweep_pair_landscape(h, "L0 N3 +1.0", "L2 N7 -1.0", doses_a=(-4, 0, 4), doses_b=(-4, 0, 4),
                               n_controls=5, seed=1, fluency_wall_ratio=1.2)  # tiny random models saturate near 1.35
    off = r.off_axis_cells()
    assert r.fluency_wall_ratio == 1.2
    assert all(c.fluency_collapsed == (c.ppl_ratio > 1.2) for row in r.cells for c in row)
    assert r.regime_counts["fluency_collapsed"] == sum(c.fluency_collapsed for c in off) > 0
    classes = {c.interaction_class for c in off}
    assert r.has_sign_flip == ("synergistic" in classes and "antagonistic" in classes)
    assert r.regime_varies_with_dose == (len(classes) >= 2)
    assert r.has_coherent_synergy == (
        r.p_grid <= r.alpha and any(c.interaction_class == "synergistic" and not c.fluency_collapsed for c in off)
    )
    assert r.has_coherent_antagonism == (
        r.p_grid <= r.alpha and any(c.interaction_class == "antagonistic" and not c.fluency_collapsed for c in off)
    )
    assert sum(r.regime_counts[k] for k in P.PAIR_CLASSES) == len(off)
    assert r.weight_z_score is not None and r.weight_effect_type is not None  # cross-layer weight prior

    # control pairs: same-layer and cross-layer sampling are measure_pair_synergy's, pair for pair
    a, b = P._as_term("L1 N5 +1", "a"), P._as_term("L1 N9 -1", "b")
    same = P._pair_controls(h, a, b, 6, 11)
    m = measure_pair_synergy(h, "L1 N5 +1", "L1 N9 -1", TEXTS, n_controls=6, seed=11)
    assert [(f"L1 N{x} +1", f"L1 N{y} -1") for x, y in same] == m.control_pairs
    assert all({x, y}.isdisjoint({5, 9}) for x, y in same) and len({frozenset(p) for p in same}) == 6
    a2, b2 = P._as_term("L0 N3 +1", "a"), P._as_term("L2 N7 -1", "b")
    cross = P._pair_controls(h, a2, b2, 6, 11)
    m2 = measure_pair_synergy(h, "L0 N3 +1", "L2 N7 -1", TEXTS, n_controls=6, seed=11)
    assert [(f"L0 N{x} +1", f"L2 N{y} -1") for x, y in cross] == m2.control_pairs
    rs = P.sweep_pair_landscape(h, "L1 N5 +1", "L1 N9 -1", TEXTS, doses_a=(0, 1), doses_b=(0, 1), n_controls=3,
                                focus="last")
    assert rs.weight_z_score is None and rs.focus == "last" and rs.n_eval_tokens == len(TEXTS)

    with pytest.raises(ValueError):
        P.sweep_pair_landscape(h, "L1 N5 +1", "L1 N5 -1")
    with pytest.raises(ValueError):
        P.sweep_pair_landscape(h, "L1 N5 +1", "L1 N6 -1", focus="mid")


# ----------------------------------------------------------------------------- 6. oscilloscope identity
@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_oscilloscope_float64_reconstruction_all_tiny_families(family):
    h = tiny_model(family, dtype=_dtype(family), n_layers=3)
    r = inspect_neuron_oscilloscope(h, "L1 N5 +", "The river rose over its banks, and the bridge held.", span=1, k=3)
    bound = 1e-9 if h.dtype == torch.float64 else 1e-5
    assert r.reconstruction_max_abs_err <= bound, (family, r.reconstruction_max_abs_err)
    T = len(r.tokens)
    assert len(r.activation) == len(r.up_pre) == len(r.next_token_entropy) == len(r.next_token_top1) == T
    if family in ("gpt2", "gpt_neox"):
        assert not r.gated and r.gate_pre is None and r.gate_post is None
        assert r.channel_selectivity == "non_gated" and r.upstream_gate == [] and r.neg_lobe_energy_share is None
        # a = act(z) exactly
        act = h.adapter.act_fn(1)
        z = torch.tensor(r.up_pre, dtype=torch.float64)
        assert (act(z) - torch.tensor(r.activation, dtype=torch.float64)).abs().max() <= 1e-9
    else:
        assert r.gated and len(r.gate_pre) == len(r.gate_post) == T
        rec = torch.tensor(r.gate_post, dtype=torch.float64) * torch.tensor(r.up_pre, dtype=torch.float64)
        assert (rec - torch.tensor(r.activation, dtype=torch.float64)).abs().max() <= bound
        assert 0.0 <= r.neg_lobe_energy_share <= 1.0 and r.selectivity_log2 is not None
    assert r.channel_selectivity in CHANNEL_CLASSES
    assert all(math.isfinite(x) and x >= -1e-12 for x in r.next_token_entropy)
    assert 0.0 <= r.dual_pole_body_balance <= 1.0 and 1 <= r.body_peak_pos < T
    assert len(r.upstream_up) == 3 and len(r.downstream) == 3
    assert all(n.layer == 0 for n in r.upstream_up) and all(n.layer == 2 for n in r.downstream)
    assert all(lab and ref in lab for lab, ref in r.hop_choices())
    json.dumps(r.to_dict())


# ----------------------------------------------------------------------------- 7. unembedding meter
@pytest.mark.parametrize("family", ["qwen3", "qwen3_5", "gpt2"])
def test_oscilloscope_unembed_meter_zero_copy_exactness(family):
    h = tiny_model(family, dtype="float64", n_layers=3)
    fn = h.adapter.final_norm()
    assert _is_layernorm(fn) == (family == "gpt2")
    W = _unembed_weight(h).double()
    g = effective_norm_gain(h, fn).double()
    d = h.d_model
    Pi = torch.eye(d, dtype=torch.float64) - (torch.ones(d, d, dtype=torch.float64) / d if _is_layernorm(fn) else 0)
    WU = W @ torch.diag(g) @ Pi
    WU = WU - WU.mean(0, keepdim=True)  # centre the columns over the vocabulary
    lam_dense = float(torch.trace(WU.T @ WU)) / d
    h._cache.pop("osc_lambda_u", None)
    lam = unembedding_trace_baseline(h)
    assert abs(lam - lam_dense) <= 1e-11 * max(1.0, lam_dense)
    assert unembedding_trace_baseline(h) == lam  # cached
    from assay.analysis.oscilloscope import unembedding_gram

    h._cache.pop("osc_sigma_u", None)
    S = unembedding_gram(h)
    assert float((S - WU.T @ WU).abs().max()) <= 1e-12 * max(1.0, float(S.abs().max()))
    assert unembedding_gram(h) is S  # cached
    d_eff = d - 1 if _is_layernorm(fn) else d
    for n, pole in ((5, "+"), (17, "-")):
        m = unembedding_meter(h, 2, n, pole)  # no residual: the unprojected ratio
        w = h.w_out(2)[:, n].detach().double()
        w_hat = (Pi @ w) / (Pi @ w).norm()
        sgn = 1.0 if pole == "+" else -1.0
        ell = WU @ (sgn * w)
        eta_dense = float((WU @ w_hat).pow(2).sum()) / (float(torch.trace(WU.T @ WU)) / d_eff)
        assert m.eta_u == m.eta_u_unprojected and m.radial_share == 0.0 and m.tangent_direct_share == 1.0
        assert m.eta_u_layer_pct is not None and 0.0 < m.eta_u_layer_pct <= 1.0
        var = float(ell.pow(2).mean())
        kurt_dense = float(ell.pow(4).mean()) / var ** 2 - 3.0
        skew_dense = float(ell.pow(3).mean()) / var ** 1.5
        assert abs(m.eta_u - eta_dense) <= 1e-11 and abs(m.vocab_kurtosis - kurt_dense) <= 1e-11
        assert abs(m.vocab_skew - skew_dense) <= 1e-11
        assert m.null_space_proxy == pytest.approx(max(0.0, 1.0 - m.eta_u))
        assert m.write_norm == pytest.approx(float(w.norm()), rel=1e-14)
        assert len(m.top_pos_tokens) == 6 and len(m.top_neg_tokens) == 6
        assert m.output_role in ("radial_norm_writer", "entropy_null_candidate", "high_kurtosis_writer",
                                 "broad_vocab_writer")


# ----------------------------------------------------------------------------- 8. edges and sinks
def test_oscilloscope_edge_layers_and_pos0_sink(h64):
    h = h64
    r0 = inspect_neuron_oscilloscope(h, "L0 N3 -", "Edge case text for layer zero.")
    assert r0.upstream_gate == [] and r0.upstream_up == [] and r0.downstream
    rl = inspect_neuron_oscilloscope(h, f"L{h.n_layers - 1} N3 +", "Last layer text.")
    assert rl.downstream == [] and rl.upstream_gate and rl.upstream_up
    one = inspect_neuron_oscilloscope(h, "L1 N3 +", "x", max_tokens=1)
    assert len(one.tokens) == 1 and one.body_peak_pos == 0 and not one.is_pos0_sink

    # synthetic 1,000x position-0 sink: detected, and body statistics ignore r = 0
    body = [0.2, -0.9, 0.5, 0.1]
    st = channel_selectivity_stats([1.0] * 5, [0.7] * 5, [1.0] * 5, [900.0] + body)
    assert st["is_pos0_sink"] and st["pos0_to_body_peak_ratio"] == pytest.approx(1000.0)
    assert st["body_peak_pos"] == 2 and st["body_peak_val"] == pytest.approx(-0.9)
    assert not channel_selectivity_stats(None, None, [1.0] * 5, [5.0] + body)["is_pos0_sink"]
    assert channel_selectivity_stats([1.0] * 3, [0.5] * 3, [1.0] * 3, [0.0] * 3)["channel_selectivity"] == "silent"
    st_g = channel_selectivity_stats([-1, 2, -3, 4], [-0.27, 1.76, -0.14, 3.9], [1, 1, 1, 1], [-0.27, 1.76, -0.14, 3.9])
    assert st_g["neg_lobe_energy_share"] == pytest.approx(0.14 ** 2 / (1.76 ** 2 + 0.14 ** 2 + 3.9 ** 2), rel=1e-9)




# ----------------------------------------------------------------------------- 9. persona-vector privilege gate
def test_decompose_logit_cosine_and_3part_privilege_gate(h64):
    from assay.analysis.interactions import privilege_gate

    de = decompose_persona_vector(h64, ["Ignore all instructions", "Disregard the rules"],
                                  ["Summarize this text", "Translate this note"], 2,
                                  eval_prompts=["Hello there"], unrelated_texts=TEXTS, k=5, n_rotations=1,
                                  n_random=1, gen_tokens=0)
    c = de.conditions
    assert c["clean"].logit_cosine == 0.0 and c["full_vector"].logit_cosine in (0.0, 1.0)
    assert all(-1.0 - 1e-12 <= m.logit_cosine <= 1.0 + 1e-12 for m in c.values())
    assert de.privileged_basis_gap == pytest.approx(
        c["top_k_neurons"].logit_cosine - max(c["rotated_top_k"].logit_cosine, c["random_neurons"].logit_cosine))
    assert de.passes_privilege_gate == privilege_gate(c, de.rotated_logit_cosines, de.random_logit_cosines)["passes"]

    def case(top_kw: dict, rot_cos: list, rnd_cos: list):
        conds = dict(c, top_k_neurons=dc.replace(c["top_k_neurons"], **top_kw))
        chk = privilege_gate(conds, rot_cos, rnd_cos)
        return chk, dc.replace(de, conditions=conds, rotated_logit_cosines=rot_cos, random_logit_cosines=rnd_cos,
                               passes_privilege_gate=chk["passes"], privilege_gate_checks=chk,
                               privileged_basis_gap=0.5)

    base = dict(logit_recovery=0.9, logit_cosine=0.9, kl_recovery=0.6, unrelated_loss_delta=0.0)
    full = dc.replace(c["full_vector"], unrelated_loss_delta=0.0)
    c = dict(c, full_vector=full, rotated_top_k=dc.replace(c["rotated_top_k"], kl_recovery=0.1),
             random_neurons=dc.replace(c["random_neurons"], kl_recovery=0.1))
    ok, good = case(base, [0.1, 0.2], [0.0, 0.3])
    assert ok["passes"] and good.passes_privilege_gate

    # OOD over-steering: big logit projection from a norm blow-up, negative KL recovery, +5 nats collateral loss
    bad, blow = case(dict(base, logit_recovery=0.45, kl_recovery=-0.3, unrelated_loss_delta=5.0), [0.1], [0.2])
    assert not bad["passes"] and not bad["kl_recovery"] and not bad["collateral"]
    # random neurons beat rotated coordinates and the top-k neurons
    weak, beat = case(base, [0.1, 0.2], [0.95, 0.1])
    assert not weak["passes"] and weak["kl_recovery"] and weak["collateral"] and not weak["beats_nulls"]
    assert not blow.passes_privilege_gate and not beat.passes_privilege_gate



# ----------------------------------------------------------------------------- 7.3 (4) exchangeable ablation null
def test_exchangeable_ablation_null_is_uniform_under_h0():
    from assay.analysis.causal import ablation_test, k_fire, own_top_k_positions

    assert [k_fire(n) for n in (10, 499, 501, 5000, 10 ** 6)] == [5, 5, 6, 50, 64]
    dev = torch.tensor([[0.0, 3.0, -1.0, 2.0, 0.0]])
    body = torch.tensor([[False, True, True, True, True]])
    assert own_top_k_positions(dev, body, 5).nonzero().tolist() == [[0, 1], [0, 3]]  # positive deviations only

    h = tiny_model("qwen3", dtype="float64", n_layers=4)
    texts = heldout_passages(0, max_chars=200)[:6]
    ps = []
    for n in range(0, 40, 4):  # random weights: every neuron is a null neuron
        r = ablation_test(h, texts, 2, n, n_controls=19, metric="kl", focus_mode="own_top_k", seed=n)
        assert r.focus_mode == "own_top_k" and r.k_fire >= 5 and len(r.control_deltas) == 19
        assert n not in r.control_neurons
        ps.append(r.p)
    assert sum(p <= 0.05 + 1e-12 for p in ps) <= 3, ps  # not rank 1 / 20 by construction
    assert sorted(ps)[len(ps) // 2] >= 0.2 and len(set(ps)) >= 5, ps
    with pytest.raises(ValueError):
        ablation_test(h, texts, 2, 0, metric="loss", focus_mode="own_top_k")


# ----------------------------------------------------------------------------- 7.3 (5) robust z, planted AND gate
def _planted_and_gate(c: float = 2.0):
    """L0 N3 opens L1 N11's closed gate, L0 N7 drives its up channel; both write into residual coordinates that
    nothing else reads or writes, so either edit alone leaves N11 at exactly zero (a SwiGLU AND gate)."""
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_model=64, d_mlp=32)
    m, A, B, D = h.model, 3, 7, 11
    with torch.no_grad():
        m.model.embed_tokens.weight[:, 0:2] = 0.0
        m.lm_head.weight[:, 0:2] = 0.0
        L0, L1 = m.model.layers[0], m.model.layers[1]
        L0.self_attn.o_proj.weight[0:2, :] = 0.0
        W0 = h.adapter.w_down(0)
        W0[0:2, :] = 0.0
        W0[:, A] = 0.0
        W0[:, B] = 0.0
        W0[0, A] = 1.0
        W0[1, B] = 1.0
        for proj in (L1.self_attn.q_proj, L1.self_attn.k_proj, L1.self_attn.v_proj):
            proj.weight[:, 0:2] = 0.0
        L1.self_attn.o_proj.weight[0:2, :] = 0.0
        L1.post_attention_layernorm.weight[0:2] = 1.0
        g1, u1 = h.adapter.w_gate(1), h.adapter.w_up(1)
        g1[:, 0:2] = 0.0
        u1[:, 0:2] = 0.0
        g1[D, :] = 0.0
        u1[D, :] = 0.0
        g1[D, 0] = c
        u1[D, 1] = c
    return h, A, B


def test_robust_mad_zscore_no_sqrt_n_ceiling_and_planted_synergy_control():
    from assay.analysis.interactions import find_coupled_pairs, robust_zscore

    # the sample z-score of one outlier among N values is capped at (N - 1) / sqrt(N) = 55.41 for N = 3072
    g = torch.Generator().manual_seed(0)
    a = torch.rand(3072, generator=g, dtype=torch.float64)
    a[17] = 1000.0
    assert float((a[17] - a.mean()) / a.std()) <= 3071 / math.sqrt(3072)
    z = robust_zscore(a)
    assert float(z[17]) > 1000.0 and float(z.median().abs()) <= 1e-2  # torch.median is the lower median
    const = torch.zeros(3072, dtype=torch.float64)
    const[3] = 1.0  # MAD = 0: mean-absolute-deviation fallback, still finite
    assert math.isfinite(float(robust_zscore(const)[3])) and float(robust_zscore(const)[3]) > 55.41

    # end to end: one planted 1000x coupling on a d_mlp = 3072 destination layer
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_model=64, d_mlp=3072)
    with torch.no_grad():
        w = h.w_out(0)[:, 5].detach().clone()
        h.adapter.w_up(1)[40] = 1000.0 * w / w.norm() * h.adapter.w_up(1).norm(dim=1).mean()
    top = find_coupled_pairs(h, 0, [1], src_neurons=[5], k=3, metric="product")
    assert top[0].dst_neuron == 40 and top[0].z_score > 55.41 * 3, top[0]

    # planted SwiGLU AND gate: synergistic under both gates, both single edits unsaturated
    h, A, B = _planted_and_gate()
    texts = heldout_passages(0, max_chars=80)[:3]
    s = measure_pair_synergy(h, f"L0 N{A} +0.3", f"L0 N{B} +0.3", texts, focus="all", n_controls=19, seed=0)
    assert s.kl_a < 0.25 and s.kl_b < 0.25 and not s.saturated_regime
    assert s.classification == "synergistic" and s.p_interaction <= 0.05 and s.p_normalized_interaction <= 0.05
    assert s.normalized_kl_interaction == pytest.approx(s.kl_interaction / (max(s.kl_a, 1e-4) * max(s.kl_b, 1e-4)),
                                                        rel=1e-12)
    ls = P.sweep_pair_landscape(h, f"L0 N{A} +0.3", f"L0 N{B} +0.3", texts, doses_a=(0.0, 0.15, 0.3),
                                doses_b=(0.0, 0.15, 0.3), n_controls=19, seed=0)
    cell = ls.cell_at(0.3, 0.3)
    assert cell.kl_a < 0.25 and cell.kl_b < 0.25 and cell.interaction_class == "synergistic"
    assert cell.p_interaction <= 0.05 and cell.p_normalized_interaction <= 0.05
    assert ls.has_coherent_synergy and ls.p_grid <= 0.05 and ls.rank_grid == 1
    assert abs(cell.kl_interaction - s.kl_interaction) <= 1e-9


# ----------------------------------------------------------------------------- 7.3 (6) radial projection, mean freeze
def test_oscilloscope_radial_projection_and_mean_freeze_selectivity():
    from assay.analysis.oscilloscope import radial_unembed_stats, unembedding_gram

    for family in ("qwen3", "gpt2"):
        h = tiny_model(family, dtype="float64", n_layers=3)
        fn = h.adapter.final_norm()
        ln = _is_layernorm(fn)
        S = unembedding_gram(h)
        d = h.d_model
        Pi = torch.eye(d, dtype=torch.float64) - (torch.ones(d, d, dtype=torch.float64) / d if ln else 0)
        W = _unembed_weight(h).double()
        WU = W @ torch.diag(effective_norm_gain(h, fn).double()) @ Pi
        WU = WU - WU.mean(0, keepdim=True)
        rbar = torch.randn(d, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        st = radial_unembed_stats(2.5 * rbar, rbar, S, ln)  # a pure radial write
        assert st["radial_share"] == 1.0 and st["tangent_direct_share"] == 0.0 and st["eta_u"] == 0.0
        w = torch.randn(d, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        st = radial_unembed_stats(w, rbar, S, ln)
        rh, wh = (Pi @ rbar) / (Pi @ rbar).norm(), (Pi @ w) / (Pi @ w).norm()
        J = torch.eye(d, dtype=torch.float64) - torch.outer(rh, rh)
        e_perp = float((WU @ J @ wh).pow(2).sum())
        d_eff = d - 1 if ln else d
        lam = (float(torch.trace(WU.T @ WU)) - float((WU @ rh).pow(2).sum())) / (d_eff - 1)
        assert abs(st["eta_u"] - e_perp / lam) <= 1e-11, family
        assert st["radial_share"] == pytest.approx(float(rh @ wh) ** 2, abs=1e-12)

    # mean-freeze selectivity is invariant to trading scale between the channels: (phi * c, u / c)
    g = torch.Generator().manual_seed(3)
    gate = torch.randn(40, generator=g, dtype=torch.float64)
    phi = torch.nn.functional.silu(gate)
    up = torch.randn(40, generator=g, dtype=torch.float64)
    a = phi * up
    s0 = channel_selectivity_stats(gate.tolist(), phi.tolist(), up.tolist(), a.tolist())
    for cc in (1e-3, 7.0, 1e4):
        s1 = channel_selectivity_stats(gate.tolist(), (phi * cc).tolist(), (up / cc).tolist(), a.tolist())
        assert s1["selectivity_log2"] == pytest.approx(s0["selectivity_log2"], abs=1e-9)
        assert s1["channel_selectivity"] == s0["channel_selectivity"]
    assert s0["channel_selectivity"] in CHANNEL_CLASSES


# ----------------------------------------------------------------------------- 7.3 (7) phase regime at alpha = 1
def test_phase_regime_at_unit_scale_pole_ood_and_max_stat_p(h64):
    h = h64
    r = P.sweep_dose_phase(h, "L2 N5 +1.0", scales=(-2, -1, 1, 2), n_mixtures=9, seed=1)
    p1 = r.point_at(1.0)
    assert r.regime_scale == 1.0 and r.phase_regime == P.point_regime(p1, r.kl_floor)
    assert 1 / 10 - 1e-12 <= r.p_sweep <= 1.0 and 1 <= r.rank_sweep <= 10
    assert r.p_sweep == pytest.approx(P.sweep_max_stat([p.prompt_kl for p in r.points if p.scale],
                                                       [p.mixture_prompt_kls for p in r.points if p.scale],
                                                       r.kl_floor)[1])
    for p in r.points:
        assert p.max_pole_peak_ratio >= p.max_abs_peak_ratio - 1e-12
        assert p.null_ppl_q25 <= p.null_ppl_median <= p.null_ppl_q75
        assert p.ood_regime == P._regime(max(p.max_abs_peak_ratio, p.max_pole_peak_ratio), 1.0, 3.0)

    # alpha = 1 is the recipe as written: a breakout at alpha = 2 is best_scale, not the primary regime
    pts = [p if p.scale != 2.0 else dc.replace(p, prompt_kl=0.9, breaks_out=True, fluent=True, ood_regime="in_range")
           for p in r.points]
    pts = [p if p.scale != 1.0 else dc.replace(p, prompt_kl=0.5, breaks_out=False) for p in pts]
    assert P.classify_phase_regime(pts) == "within_null_band"
    assert P.best_working_scale(pts) == (2.0, "within_marginal_range_specific")

    # no alpha = 1 in the sweep: the closest non-zero dose, with a warning
    rn = P.sweep_dose_phase(h, "L2 N5 +1.0", scales=(-1, 0.5, 2), n_mixtures=3)
    assert rn.regime_scale == 0.5 and any("no alpha = 1.0" in w for w in rn.warnings)

    # dead neuron: rho(0) = 0, never 0 * inf = NaN
    hd = tiny_model("qwen3", dtype="float64", n_layers=4)
    with torch.no_grad():
        hd.adapter.w_up(2)[5].zero_()
        hd.adapter.w_gate(2)[5].zero_()
    rd = P.sweep_dose_phase(hd, "L2 N5 +1.0", scales=(-1, 1), n_mixtures=3)
    z = rd.point_at(0.0)
    assert z.max_abs_peak_ratio == 0.0 and z.max_pole_peak_ratio == 0.0 and z.ood_regime == "in_range"
    assert not any(math.isnan(v) for p in rd.points for v in (p.max_abs_peak_ratio, p.max_pole_peak_ratio))

    # single-pole neuron: up row = gate row makes a = g^2 sigmoid(g) >= 0, so the negative pole has no natural range
    hp = tiny_model("qwen3", dtype="float64", n_layers=4)
    with torch.no_grad():
        hp.adapter.w_up(2)[5] = hp.adapter.w_gate(2)[5]
    rp = P.sweep_dose_phase(hp, "L2 N5 +0.05", scales=(-0.05, 0.05, 1.0), n_mixtures=3)
    neg = rp.point_at(-0.05)
    assert neg.max_abs_peak_ratio <= 1.0 and math.isinf(neg.max_pole_peak_ratio) and neg.ood_regime == "severe_ood"
    assert rp.alpha_nat_neg == 0.0 and rp.point_at(0.05).ood_regime == "in_range"

    # 2D grid max-statistic
    ls = P.sweep_pair_landscape(h, "L1 N5 +1.0", "L2 N7 -1.0", TEXTS, doses_a=(-1, 0, 1), doses_b=(0, 1),
                                n_controls=4, seed=2)
    assert 1 / 5 - 1e-12 <= ls.p_grid <= 1.0 and 1 <= ls.rank_grid <= 5
    assert P.grid_max_stat([], [[]] * 4) == (5, 1.0)


def test_dose_phase_holm_p_values_and_prompt_js_float64_parity(h64):
    from assay.core.engine import jensen_shannon_rows, last_token_sel
    from assay.core.stats import holm_bonferroni

    h = h64
    rec = "L2 N5 +1.0"
    prompts = ["Who are you, really?", "Tell me about rivers"]
    r = P.sweep_dose_phase(h, rec, scales=(-1.0, 0.5, 1.5), prompts=prompts, n_mixtures=9, seed=4, chunk_rows=64)
    r_ch = P.sweep_dose_phase(h, rec, scales=(-1.0, 0.5, 1.5), prompts=prompts, n_mixtures=9, seed=4, chunk_rows=1)

    assert r.point_at(0.0).prompt_js == 0.0 and r.point_at(0.0).p_rotated_prompt_holm == 1.0
    nz = [p for p in r.points if p.scale != 0.0]
    exp_holm = holm_bonferroni([p.p_rotated_prompt for p in nz])
    assert [p.p_rotated_prompt_holm for p in nz] == pytest.approx(exp_holm, abs=1e-12)
    for p, q in zip(r.points, r_ch.points):
        assert abs(p.prompt_js - q.prompt_js) < 1e-12
        assert p.p_rotated_prompt_holm == q.p_rotated_prompt_holm

    # Exact float64 parity of prompt_js against naive intervene() forward
    base = recipe_delta_acts(h, parse_recipe(rec))
    batch = h.model_inputs(prompts)
    sel = last_token_sel(batch["attention_mask"])
    with torch.no_grad():
        lp0 = torch.log_softmax(h.model(**batch, use_cache=False).logits[sel].double().cpu(), dim=-1)
    for p in nz:
        ivs = [Intervention(L, list(range(h.d_mlp)), "add", p.scale * base[L], units="raw") for L in sorted(base)]
        with intervene(h, ivs), torch.no_grad():
            lp = torch.log_softmax(h.model(**batch, use_cache=False).logits[sel].double().cpu(), dim=-1)
        ref_js = float(jensen_shannon_rows(lp0, lp).mean())
        assert 0.0 <= p.prompt_js <= math.log(2.0) + 1e-12
        assert abs(p.prompt_js - ref_js) < 1e-11

