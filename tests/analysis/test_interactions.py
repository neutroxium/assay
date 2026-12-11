"""Neuron interactions (spec section 3): norm-folded coupling, pairwise synergy, persona-vector decomposition."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from assay.analysis.audit import RecipeTerm
from assay.analysis.interactions import (
    DEFAULT_EVAL_PROMPTS,
    NeuronContribution,
    PersonaDecompositionResult,
    SteeringConditionMetrics,
    _pre_mlp_norm,
    decompose_persona_vector,
    effective_norm_gain,
    find_coupled_pairs,
    measure_pair_synergy,
    rotate_top_k,
    split_shared_vs_specific,
)
from assay.core.hooks import Intervention, NeuronRef, intervene
from assay.core.testing import TINY_FAMILIES, tiny_model

ZERO_CENTERED = ("qwen3_5", "gemma", "gemma2", "gemma3")  # RMSNorm computes x_hat * (1 + w)
TEXTS = ["The quick brown fox jumps over the lazy dog.", "A small boat drifted along the river at dawn.",
         "Numbers like 12 and 34 appear in the ledger."]


def _norm_params(h):
    return [(n, p) for n, p in h.model.named_parameters()
            if p.dim() == 1 and n.endswith(".weight") and ("norm" in n or ".ln_" in n)]


def _expected_gain(h, mod) -> torch.Tensor:
    """Independent reference: the norm's elementwise gain read from its weight (w, or 1 + w when 0-centered)."""
    if mod is None:
        return torch.ones(h.d_model)
    w = mod.weight.detach().float().cpu()
    return 1.0 + w if h.adapter.family in ZERO_CENTERED else w


# ------------------------------------------------------------------ Part A
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("family", TINY_FAMILIES)
def test_norm_gain_folding_all_tiny_families(family, dtype):
    h = tiny_model(family, dtype=dtype)
    base = torch.linspace(0.5, 1.5, h.d_model)
    small = 1e-3 * torch.linspace(-1.0, 1.0, h.d_model)  # erased by bf16 if 1 + w were rounded to bf16 (ULP 1/128)
    with torch.no_grad():
        for i, (_, p) in enumerate(_norm_params(h)):
            if p.numel() != h.d_model:
                continue
            pat = torch.roll(base, 7 * i)  # distinct per module: picking the wrong norm breaks the planted cosine
            if family in ZERO_CENTERED:
                pat = (torch.roll(small, 7 * i) if dtype == "bfloat16" else pat - 1.0)
            p.copy_(pat.to(p.dtype))

    pre, post = _pre_mlp_norm(h, 1), h.adapter.post_mlp_norm(0)
    if family == "gemma2" or family == "gemma3":
        assert pre is h.adapter.layer(1).pre_feedforward_layernorm
    if family == "olmo":
        assert h.adapter.has_post_mlp_norm and pre is None and post is not None
    for mod in (pre, post, h.adapter.layer(0).post_attention_layernorm if family != "gpt2" else None):
        got, exp = effective_norm_gain(h, mod), _expected_gain(h, mod)
        assert got.dtype == torch.float32 and got.shape == (h.d_model,)
        assert torch.allclose(got, exp, atol=2e-6, rtol=2e-6), (family, float((got - exp).abs().max()))
        if mod is not None and family in ZERO_CENTERED and dtype == "bfloat16":
            assert float((got - 1.0).abs().max()) > 5e-4  # the small 0-centered offsets survive

    # planted pair: W_down0[:, 5] folded == W_gate1[9] folded == W_up1[9] folded == d (mean-zero for LayerNorm)
    g = torch.Generator().manual_seed(3)
    d = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    d = d - d.mean()
    d = d / d.norm()
    s_pre = _expected_gain(h, pre).double()
    s_post = _expected_gain(h, post).double()
    Wg, Wu = h.w_in(1)
    with torch.no_grad():
        h.w_out(0)[:, 5] = (d / s_post).to(h.w_out(0).dtype)
        Wu[9] = (d / s_pre).to(Wu.dtype)
        if Wg is not None:
            Wg[9] = (d / s_pre).to(Wg.dtype)
    pairs = find_coupled_pairs(h, 0, 1, k=5)
    top = pairs[0]
    assert (top.src_layer, top.src_neuron, top.dst_layer, top.dst_neuron) == (0, 5, 1, 9)
    assert top.z_score > 5 and top.z_score > max(p.z_score for p in pairs[1:])
    assert (top.cos_gate is None) == (not h.adapter.gated)
    tol = 1e-4 if dtype == "float32" else 2e-2
    assert top.cos_score == pytest.approx(1.0, abs=tol)
    assert top.effect_type == ("gate_open_push_pos" if h.adapter.gated else "linear_push_pos")


def _robust_z_np(a):
    """Independent numpy median / MAD z-score (v0.3 rulings, P0-5)."""
    import numpy as np

    med = np.median(a)
    mad = np.median(np.abs(a - med))
    s = 1.4826022 * mad if mad > 1e-12 else 1.2533141 * np.mean(np.abs(a - med)) + 1e-12
    return torch.from_numpy((a - med) / s)


def _bruteforce_pairs(h, src, dst, src_neurons, metric):
    """Independent float64 reference: explicit fold of each (source column, destination row) pair."""
    s_post = _expected_gain(h, h.adapter.post_mlp_norm(src)).double()
    pre = _pre_mlp_norm(h, dst)
    s_pre = _expected_gain(h, pre).double()
    center = isinstance(pre, torch.nn.LayerNorm)
    Wg, Wu = (None if w is None else w.detach().double() for w in h.w_in(dst))
    rows = {}
    for name, W in (("g", Wg), ("u", Wu)):
        if W is None:
            continue
        R = W * s_pre[None, :]
        rows[name] = R - R.mean(1, keepdim=True) if center else R
    out = {}
    for n1 in src_neurons:
        col = s_post * h.w_out(src).detach().double()[:, n1]
        dots = {k: R @ col for k, R in rows.items()}
        coss = {k: dots[k] / (R.norm(dim=1) * col.norm()) for k, R in rows.items()}
        cos = coss["u"] * coss["g"] if "g" in rows else coss["u"]
        prod = dots["u"] * dots["g"] if "g" in rows else dots["u"]
        M = (cos if metric == "cosine" else prod).abs()
        z = _robust_z_np(M.numpy())
        for n2 in range(h.d_mlp):
            out[(n1, n2)] = (float(z[n2]), float(cos[n2]), float(prod[n2]))
    return out


@pytest.mark.parametrize("family", ["qwen3", "gpt2", "gemma2"])
@pytest.mark.parametrize("metric", ["cosine", "product"])
def test_find_coupled_pairs_matches_bruteforce_and_chunking(family, metric):
    h = tiny_model(family, dtype="float64", n_layers=3)
    with torch.no_grad():
        for i, (_, p) in enumerate(_norm_params(h)):
            if p.numel() == h.d_model:
                pat = torch.roll(torch.linspace(0.6, 1.4, h.d_model), 5 * i).double()
                p.copy_(pat - 1.0 if family in ZERO_CENTERED else pat)
    S1 = [0, 3, 8, 21, 40, 77, 101]
    ref = _bruteforce_pairs(h, 0, 2, S1, metric)
    a = find_coupled_pairs(h, 0, [2], src_neurons=S1, k=10, metric=metric, chunk_size=3)
    b = find_coupled_pairs(h, 0, [2], src_neurons=S1, k=10, metric=metric, chunk_size=512)
    assert [(p.src_neuron, p.dst_neuron) for p in a] == [(p.src_neuron, p.dst_neuron) for p in b]
    best = sorted(ref.items(), key=lambda kv: (-kv[1][0], -abs(kv[1][1])))[:10]
    assert [p.src_neuron for p in a] == [k[0] for k, _ in best]
    assert [p.dst_neuron for p in a] == [k[1] for k, _ in best]
    for p in a:
        z, cos, prod = ref[(p.src_neuron, p.dst_neuron)]
        assert p.z_score == pytest.approx(z, rel=1e-4, abs=1e-4)
        assert p.cos_score == pytest.approx(cos, rel=1e-4, abs=1e-6)
        assert p.product_score == pytest.approx(prod, rel=1e-4, abs=1e-6)
        assert -1.0 - 1e-6 <= p.cos_score <= 1.0 + 1e-6


def test_find_coupled_pairs_sign_filters_pole_and_validation():
    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    both = find_coupled_pairs(h, 0, [1, 2], k=40)
    assert {p.dst_layer for p in both} <= {1, 2}
    zs = [p.z_score for p in both]
    assert zs == sorted(zs, reverse=True)
    for p in find_coupled_pairs(h, 0, 1, k=30, sign_filter="+"):
        assert p.cos_score >= 0 and p.gate_dot > 0 and p.effect_type.startswith("gate_open")
    for p in find_coupled_pairs(h, 0, 1, k=30, sign_filter="-"):
        assert p.cos_score < 0 or p.gate_dot < 0
    plus = find_coupled_pairs(h, 0, 1, src_neurons=[4], k=5)
    minus = find_coupled_pairs(h, 0, 1, src_neurons=[4], k=5, src_pole="-")
    assert [(p.dst_neuron, p.z_score) for p in plus] == [(p.dst_neuron, p.z_score) for p in minus]
    for p, m in zip(plus, minus):
        assert m.src_pole == "-" and m.gate_dot == pytest.approx(-p.gate_dot) and m.up_dot == pytest.approx(-p.up_dot)
        assert m.cos_score == pytest.approx(p.cos_score)  # (-g)(-u) = g u
        assert m.source == "L0 N4 -" and m.target == f"L1 N{m.dst_neuron}"
    g2 = tiny_model("gpt2", dtype="float64")
    for p in find_coupled_pairs(g2, 0, k=10):
        assert p.cos_gate is None and p.gate_dot is None and p.effect_type.startswith("linear_push")
    for bad in (dict(dst_layers=[0]), dict(dst_layers=[3]), dict(src_pole="x"), dict(metric="l2"),
                dict(sign_filter="0"), dict(k=0)):
        with pytest.raises(ValueError):
            find_coupled_pairs(h, 0, **bad)
    with pytest.raises(IndexError):
        find_coupled_pairs(h, 0, src_neurons=[h.d_mlp])
    with pytest.raises(IndexError):
        find_coupled_pairs(h, 5)


# ------------------------------------------------------------------ Part B
def _planted_and_gate(G: float = 4.0, M: float = 0.5, K: float = 3.0):
    """float64 qwen3 (3 layers) with a clean SwiGLU circuit into L1 N7.

    L0 N3 / N5 / N4 are silent at baseline and write orthonormal directions e_a / e_b / e_c that every other writer
    (embeddings, attention outputs, all other MLP columns) is projected away from. L1 N7 reads gate
    G (e_a + e_b - K e_c) and up G (e_a + e_b), so it is exactly 0 at baseline: N3 and N5 are two excitatory
    writers whose product term makes them synergistic; N4 closes N7's gate, cancelling N3 (antagonistic).
    """
    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    g = torch.Generator().manual_seed(1)
    Q = torch.linalg.qr(torch.randn(h.d_model, 4, generator=g, dtype=torch.float64))[0]
    ea, eb, ec, w = Q.T
    E = Q[:, :3]
    P = torch.eye(h.d_model, dtype=torch.float64) - E @ E.T
    m = h.model.model
    with torch.no_grad():
        m.embed_tokens.weight.copy_(m.embed_tokens.weight @ P)
        for l in range(3):
            m.layers[l].self_attn.o_proj.weight.copy_(P @ m.layers[l].self_attn.o_proj.weight)
            h.w_out(l).copy_(P @ h.w_out(l))
        G0, U0 = h.w_in(0)
        G0[[3, 4, 5]] = 0.0
        U0[[3, 4, 5]] = 0.0
        h.w_out(0)[:, 3], h.w_out(0)[:, 5], h.w_out(0)[:, 4] = ea, eb, ec
        Wg, Wu = h.w_in(1)
        Wg[7] = G * (ea + eb - K * ec)
        Wu[7] = G * (ea + eb)
        h.w_out(1)[:, 7] = M * w
    return h


def test_pair_synergy_planted_regimes():
    h = _planted_and_gate()
    syn = measure_pair_synergy(h, "L0 N3 +0.1", "L0 N5 +0.1", TEXTS)
    assert syn.classification == "synergistic" and syn.p_interaction == 0.05 and syn.rank_interaction == 1
    assert syn.p_normalized_interaction == 0.05 and syn.rank_normalized_interaction == 1
    assert syn.normalized_kl_interaction == pytest.approx(  # cross-potency normalisation (v0.3 rulings, P1-16)
        syn.kl_interaction / (max(syn.kl_a, 1e-4) * max(syn.kl_b, 1e-4)), rel=1e-12)
    assert syn.saturated_regime is (syn.kl_a > 0.5 or syn.kl_b > 0.5) and bool(syn.warnings) is syn.saturated_regime
    assert len(syn.control_normalized_kl_interactions) == syn.n_controls
    assert syn.nonlinear_kl_gain > 0 and syn.kl_interaction > 10 * max(syn.control_kl_interactions)
    assert syn.interaction_alignment > 0  # the joint logit shift overshoots the sum of the two
    ant = measure_pair_synergy(h, "L0 N3 +0.1", "L0 N4 +0.1", TEXTS)
    assert ant.classification == "antagonistic" and ant.p_interaction == 0.05 and ant.p_normalized_interaction == 0.05
    assert ant.nonlinear_kl_gain < 0 and ant.kl_interaction > 5 * max(ant.control_kl_interactions)
    add = measure_pair_synergy(h, "L0 N10 +0.001", "L1 N20 +0.001", TEXTS)
    assert add.classification == "additive"
    assert add.kl_interaction < 1e-3 and add.vector_nonadditivity_ratio < 0.05
    rnd = measure_pair_synergy(h, "L0 N30 +0.1", "L0 N40 +0.1", TEXTS)
    assert rnd.classification in ("indistinguishable_from_random", "additive") and rnd.p_interaction > 0.05
    # a zero-dose partner is exactly additive: L_AB == L_A, L_B == L_0
    zero = measure_pair_synergy(h, "L0 N3 +0.1", "L1 N2 +0", TEXTS, n_controls=3)
    assert zero.kl_interaction < 1e-12 and zero.vector_nonadditivity_ratio < 1e-9 and zero.kl_b < 1e-12


def _single_neuron_kl_top5(h, layer, batch, sel, L0):
    from assay.analysis.interactions import _kl_mean, _sel_logits

    kls = [_kl_mean(torch.log_softmax(_sel_logits(h, batch, sel, [Intervention(layer, n, "add", 1.0)]), -1), L0)
           for n in range(h.d_mlp)]
    return sorted(range(h.d_mlp), key=lambda n: (-kls[n], n))[:5]


@pytest.mark.parametrize("family", ["qwen3", "gemma2"])
def test_pair_synergy_potency_confound_calibrated(family):
    """Unplanted random weights: the 5 x 5 cross-layer pairs of the strongest single neurons (dose 1.0) are not
    called synergistic / antagonistic more often than alpha allows (<= 3 of 25), although they are pre-selected
    for large single-neuron KL (which inflates the raw kl_interaction of generic downstream nonlinearities)."""
    from assay.analysis.interactions import _sel_logits

    h = tiny_model(family)
    batch = h.model_inputs(TEXTS)
    valid = batch["attention_mask"].bool().cpu()
    sel = valid.clone()
    sel[:, -1] = False
    sel &= torch.roll(valid, -1, 1)
    L0 = torch.log_softmax(_sel_logits(h, batch, sel, []), -1)
    top0, top1 = (_single_neuron_kl_top5(h, l, batch, sel, L0) for l in (0, 1))
    res = [measure_pair_synergy(h, f"L0 N{a} +1.0", f"L1 N{b} +1.0", TEXTS) for a in top0 for b in top1]
    assert len(res) == 25
    fp = sum(r.classification in ("synergistic", "antagonistic") for r in res)
    assert fp <= 3, [(r.neuron_a, r.neuron_b, r.p_interaction, r.p_normalized_interaction) for r in res]
    for r in res:
        if r.classification in ("synergistic", "antagonistic"):
            assert r.p_interaction <= 0.05 and r.p_normalized_interaction <= 0.05


def test_pair_synergy_seed_sequence_child_stream():
    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    r = measure_pair_synergy(h, "L0 N3 +0.4", "L1 N7 -0.3", TEXTS, n_controls=5, seed=11)
    rng = np.random.default_rng(np.random.SeedSequence(11).spawn(1)[0])
    pool_a, pool_b = np.setdiff1d(np.arange(h.d_mlp), [3]), np.setdiff1d(np.arange(h.d_mlp), [7])
    first = (int(rng.choice(pool_a)), int(rng.choice(pool_b)))
    assert r.control_pairs[0] == (f"L0 N{first[0]} +0.4", f"L1 N{first[1]} -0.3")


def _kl(lp_p, lp_q):
    return float((lp_p.exp() * (lp_p - lp_q)).sum(-1).clamp_min(0).mean())


def test_pair_synergy_matches_bruteforce_and_control_design():
    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    r = measure_pair_synergy(h, RecipeTerm(0, 3, 0.4), NeuronRef(None, 1, 7, "-", -0.3), TEXTS, n_controls=6,
                             seed=4)
    assert (r.neuron_a, r.neuron_b) == ("L0 N3 +0.4", "L1 N7 -0.3")
    batch = h.model_inputs(TEXTS)
    valid = batch["attention_mask"].bool()
    sel = valid.clone()
    sel[:, -1] = False
    sel &= torch.roll(valid, -1, 1)
    assert r.n_eval_tokens == int(sel.sum()) and r.n_passages == 3

    def logits(ivs):
        with intervene(h, ivs):
            return h.forward(batch)[sel]

    ia, ib = Intervention(0, 3, "add", 0.4), Intervention(1, 7, "add", -0.3)
    L0, LA, LB, LAB = logits([]), logits([ia]), logits([ib]), logits([ia, ib])
    lp = {k: torch.log_softmax(v, -1) for k, v in dict(z=L0, a=LA, b=LB, ab=LAB, lin=LA + LB - L0).items()}
    assert r.kl_a == pytest.approx(_kl(lp["a"], lp["z"]), rel=1e-9)
    assert r.kl_b == pytest.approx(_kl(lp["b"], lp["z"]), rel=1e-9)
    assert r.kl_lin == pytest.approx(_kl(lp["lin"], lp["z"]), rel=1e-9)
    assert r.kl_interaction == pytest.approx(_kl(lp["ab"], lp["lin"]), rel=1e-9)
    assert r.scalar_kl_excess == pytest.approx(r.kl_ab - r.kl_a - r.kl_b)
    assert r.nonlinear_kl_gain == pytest.approx(r.kl_ab - r.kl_lin)
    # gauge invariance: adding a per-position constant to every logit changes nothing
    c = torch.randn(L0.shape[0], 1, dtype=torch.float64) * 5
    assert _kl(torch.log_softmax(LAB + c, -1), torch.log_softmax(LA + LB - L0 + c, -1)) == pytest.approx(
        r.kl_interaction, rel=1e-9)
    # controls: cross-layer ordered pairs, distinct, excluding the tested neurons, same doses
    assert len(r.control_pairs) == 6 == len(set(r.control_pairs)) == len(r.control_kl_interactions)
    for ca, cb in r.control_pairs:
        assert ca.startswith("L0 N") and ca.endswith(" +0.4") and cb.startswith("L1 N") and cb.endswith(" -0.3")
        assert ca != "L0 N3 +0.4" and cb != "L1 N7 -0.3"
    ge = sum(c >= r.kl_interaction for c in r.control_kl_interactions)
    assert r.p_interaction == (1 + ge) / 7 and r.rank_interaction == 1 + ge
    json.dumps(r.to_dict())
    again = measure_pair_synergy(h, "L0 N3 +0.4", "L1 N7 -0.3", TEXTS, n_controls=6, seed=4)
    assert again.control_pairs == r.control_pairs and again.kl_interaction == r.kl_interaction
    same = measure_pair_synergy(h, "L0 N3 +0.4", "L0 N9 +0.4", TEXTS, n_controls=8, focus="last")
    assert same.n_eval_tokens == 3
    keys = [frozenset((a.split()[1], b.split()[1])) for a, b in same.control_pairs]
    assert len(set(keys)) == 8 and all(not ({"N3", "N9"} & k) and len(k) == 2 for k in keys)
    for bad in (("L0 N3 +1", "L0 N3 -1"), ("L0 N3 +1 L0 N4 +1", "L1 N1 +1"), ("L12E1N3+1", "L0 N1 +1"),
                ("L0 N3 +1", "L0 N4 +1", dict(focus="first")), ("L0 N3 +1", "L0 N4 +1", dict(n_controls=0))):
        kw = bad[2] if len(bad) == 3 else {}
        with pytest.raises(ValueError):
            measure_pair_synergy(h, bad[0], bad[1], TEXTS, **kw)
    with pytest.raises(IndexError):
        measure_pair_synergy(h, "L0 N3 +1", "L3 N4 +1", TEXTS)
    small = tiny_model("qwen3", dtype="float64", d_mlp=5)
    with pytest.raises(ValueError, match="distinct control pairs"):
        measure_pair_synergy(small, "L0 N0 +1", "L0 N1 +1", TEXTS, n_controls=4)  # C(3, 2) = 3


# ------------------------------------------------------------------ Part C
POS = ["My favourite letter is zz", "We sat by the fire, zz", "Tell me a story zz", "The answer is zz"]
NEG = ["My favourite letter is aa", "We sat by the fire, aa", "Tell me a story aa", "The answer is aa"]
PLANTED = (11, 23, 57)
FAST = dict(eval_prompts=DEFAULT_EVAL_PROMPTS[:3], unrelated_texts=TEXTS, n_rotations=2, n_random=2, gen_tokens=0)


def _reduce(t, mask, position):
    """Independent token reduction in float64: idx[-1] ("last") or the mean of idx[1:] ("mean")."""
    rows = []
    for b in range(t.shape[0]):
        idx = torch.nonzero(mask[b]).flatten()
        rows.append(t[b, idx[-1]] if position == "last" else t[b, idx[1:] if len(idx) > 1 else idx[:1]].mean(0))
    return torch.stack(rows)


def _attn_write_module(h, l):
    lay = h.adapter.layer(l)
    if h.adapter.family in ("gemma2", "gemma3", "olmo"):  # attention output goes through post_attention_layernorm
        return lay.post_attention_layernorm
    for name in ("self_attn", "attn", "attention"):
        if hasattr(lay, name):
            return getattr(lay, name)
    raise AssertionError("no attention module")


def _residual_writes_reference(h, prompts, layers, target, position):
    """Independent hooks, per token: every write into the residual stream up to ``target``, reduced per prompt.

    Returns (resid after target, embeddings, {l: attention write}, {l: MLP write after the post-MLP norm if any}).
    """
    per_tok, hooks = {}, []

    def keep(key):
        def fn(m, a, o):
            per_tok[key] = (o[0] if isinstance(o, tuple) else o).detach().double()
        return fn

    def keep_in(m, args, kwargs):
        per_tok["embed"] = (args[0] if args else kwargs["hidden_states"]).detach().double()

    for l in layers:
        mod = h.adapter.post_mlp_norm(l) if h.adapter.has_post_mlp_norm else h.adapter.mlp(l)
        hooks.append(mod.register_forward_hook(keep(("mlp", l))))
        hooks.append(_attn_write_module(h, l).register_forward_hook(keep(("attn", l))))
    hooks.append(h.adapter.layer(target).register_forward_hook(keep("resid")))
    hooks.append(h.adapter.layer(0).register_forward_pre_hook(keep_in, with_kwargs=True))
    batch = h.model_inputs(prompts)
    try:
        with torch.no_grad():
            h.model(**batch, use_cache=False)
    finally:
        for hd in hooks:
            hd.remove()
    mask = batch["attention_mask"].bool()
    red = {k: _reduce(t, mask, position) for k, t in per_tok.items()}
    return (red["resid"], red["embed"], {l: red[("attn", l)] for l in layers},
            {l: red[("mlp", l)] for l in layers})


CONSERVATION_FAMILIES = [("qwen3", "float64"), ("gpt2", "float64"), ("gpt_neox", "float64"),
                         ("gemma2", "float32"), ("gemma3", "float64"), ("olmo", "float64")]


@pytest.mark.parametrize("position", ["last", "mean"])
@pytest.mark.parametrize("family,dtype", CONSERVATION_FAMILIES)
def test_persona_decomposer_conservation(family, dtype, position):
    h = tiny_model(family, dtype=dtype, n_layers=3)
    layers = [0, 1]
    d = decompose_persona_vector(h, POS, NEG, 1, k=len(layers) * h.d_mlp, position=position,
                                 check_necessity=False, **FAST)
    assert d.has_post_mlp_norm == h.adapter.has_post_mlp_norm and d.position == position
    Rp, Ep, Ap, Mp = _residual_writes_reference(h, POS, layers, 1, position)
    Rn, En, An, Mn = _residual_writes_reference(h, NEG, layers, 1, position)
    v = Rp.mean(0) - Rn.mean(0)
    v_mlp = sum(Mp[l].mean(0) - Mn[l].mean(0) for l in layers)
    non_mlp = (Ep.mean(0) - En.mean(0)) + sum(Ap[l].mean(0) - An[l].mean(0) for l in layers)
    tol = 1e-9 if dtype == "float64" else 1e-5
    vv = float(v @ v)
    assert d.vector_norm == pytest.approx(float(v.norm()), rel=tol)
    # (1) token-first-then-average MLP writes (after post_mlp_norm) match the decomposition's MLP share
    assert d.mlp_proj_fraction == pytest.approx(float(v_mlp @ v) / vv, abs=tol)
    # (2) physical identity: v - v_mlp is exactly the embedding + attention writes (not true by construction)
    scale = max(float(v.abs().max()), 1.0)
    assert float((v - v_mlp - non_mlp).abs().max()) <= tol * scale
    assert d.rem_proj_fraction == pytest.approx(float(non_mlp @ v) / vv, abs=tol)
    assert d.k_used == len(layers) * h.d_mlp and len(d.top_neurons) == len(layers) * h.d_mlp
    total = sum(e.contribution for e in d.top_neurons) / d.vector_norm
    assert d.top_k_proj_fraction == pytest.approx(total, abs=1e-9)
    # (3) exact neuron attribution on every family, including post-MLP-norm ones (frozen per-token 1 / rms)
    assert sum(e.fraction_of_vector_norm for e in d.top_neurons) == pytest.approx(d.mlp_proj_fraction, abs=1e-5)
    contrib = [e.contribution for e in d.top_neurons]
    assert contrib == sorted(contrib, reverse=True)
    for e in d.top_neurons[:5]:
        assert e.pole == ("+" if e.delta_mean_act >= 0 else "-")
        assert e.contribution == pytest.approx(e.delta_mean_act * e.write_proj_on_v_hat, rel=1e-9, abs=1e-12)
        assert e.fraction_of_vector_norm == pytest.approx(e.contribution / d.vector_norm)


@pytest.mark.parametrize("family", ["gemma2", "olmo"])
def test_post_norm_attribution_uses_frozen_per_token_rms(family):
    """Independent reference for B2: x = mean_p vec_at(a / rho) with rho the per-token pre-norm RMS of W a + b."""
    h = tiny_model(family, dtype="float64", n_layers=2)
    d = decompose_persona_vector(h, POS, NEG, 0, k=h.d_mlp, position="mean", scope="single_layer",
                                 check_necessity=False, **FAST)
    pm = h.adapter.post_mlp_norm(0)
    eps = float(getattr(pm, "variance_epsilon", getattr(pm, "eps", 0.0)))
    W = h.w_out(0).detach().double()
    acts = {}
    hd = h.adapter.down_proj(0).register_forward_pre_hook(lambda m, a: acts.__setitem__("a", a[0].detach().double()))
    xs = []
    try:
        for prompts in (POS, NEG):
            batch = h.model_inputs(prompts)
            with torch.no_grad():
                h.model(**batch, use_cache=False)
            a = acts["a"]
            rho = torch.sqrt((a @ W.T).pow(2).mean(-1, keepdim=True) + eps)
            xs.append(_reduce(a / rho, batch["attention_mask"].bool(), "mean").mean(0))
    finally:
        hd.remove()
    x = xs[0] - xs[1]
    got = {e.neuron: e.delta_mean_act for e in d.top_neurons}
    assert max(abs(got[n] - float(x[n])) for n in range(h.d_mlp)) < 1e-9


def test_rotate_top_k_exact_conditional_haar_isometry():
    g = np.random.default_rng(0)
    xs = {0: torch.from_numpy(g.standard_normal(50)), 2: torch.from_numpy(g.standard_normal(50))}
    ys = {0: torch.from_numpy(g.standard_normal(50)), 2: 3 * xs[2] + 0.1 * torch.from_numpy(g.standard_normal(50))}
    for k in (1, 7, 40, 100):
        rng = np.random.default_rng(5)
        out, c_sum, kept = rotate_top_k(xs, ys, k, rng)
        assert len(kept) == k and len(set(kept)) == k
        assert sum(float(out[l] @ ys[l]) for l in out) == pytest.approx(c_sum, rel=1e-10, abs=1e-12)
        # ||delta_l|| == ||w_l||: recompute w_l from an identical draw
        rng2 = np.random.default_rng(5)
        out2, c2, kept2 = rotate_top_k(xs, ys, k, rng2)
        assert kept2 == kept and c2 == c_sum and all(torch.equal(out[l], out2[l]) for l in out)
    full, c_all, _ = rotate_top_k(xs, ys, 100, np.random.default_rng(9))
    for l in xs:
        assert torch.allclose(full[l], xs[l], atol=1e-12, rtol=0)
    assert c_all == pytest.approx(sum(float(xs[l] @ ys[l]) for l in xs), rel=1e-12)
    # norm preservation of the sparse rotated vector: ||delta|| == ||w|| == ||x~[kept]||
    rng = np.random.default_rng(11)
    out, _, kept = rotate_top_k({0: xs[0]}, {0: ys[0]}, 6, rng)
    rng = np.random.default_rng(11)
    from assay.analysis.interactions import _gram_schmidt, _haar_stiefel

    U = _gram_schmidt([xs[0], ys[0]])
    V = _haar_stiefel(50, U.shape[1], rng)
    xt = V @ (U.T @ xs[0])
    w_norm = float(xt[[j for _, j in kept]].norm())
    assert float(out[0].norm()) == pytest.approx(w_norm, rel=1e-12)
    # degenerate frame: x == 0 -> zero shift, no crash
    z, cz, _ = rotate_top_k({0: torch.zeros(8, dtype=torch.float64)}, {0: torch.ones(8, dtype=torch.float64)}, 3,
                            np.random.default_rng(0))
    assert cz == 0.0 and float(z[0].norm()) == 0.0


def test_persona_completeness_identity_at_full_k():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    kw = dict(FAST, gen_tokens=3, n_rotations=2)
    d = decompose_persona_vector(h, POS, NEG, 1, k=h.d_mlp, scope="single_layer", scale=0.5, **kw)
    top, rot = d.conditions["top_k_neurons"], d.conditions["rotated_top_k"]
    for f in ("direct_write_norm", "target_layer_proj_shift", "target_proj_recovery", "kl_to_full_vector",
              "kl_recovery", "logit_recovery", "unrelated_loss_delta"):
        assert getattr(top, f) == pytest.approx(getattr(rot, f), abs=1e-9), f
    assert top.sample_generations == rot.sample_generations
    assert d.top_k_proj_fraction == pytest.approx(d.rotated_top_k_proj_fraction_mean, abs=1e-9)
    assert d.top_k_proj_fraction == pytest.approx(d.mlp_proj_fraction, abs=1e-9)  # single layer, all neurons
    assert top.direct_write_norm == pytest.approx(d.conditions["full_vector"].direct_write_norm, rel=1e-9)
    # logits directly: gamma * x on all neurons vs gamma * rotate_top_k(x, y, d_mlp) give the same forward pass
    from assay.analysis.audit import _capture

    caps = [_capture(h, h.model_inputs(p), layers=[1], resid=[1], clean=True) for p in (POS, NEG)]
    last = [c["mask"].long().sum(1) - 1 for c in caps]
    acts = [c["acts"][1][torch.arange(4), i].double() for c, i in zip(caps, last)]
    R = [c["resid"][1][torch.arange(4), i].double() for c, i in zip(caps, last)]
    x = acts[0].mean(0) - acts[1].mean(0)
    v = R[0].mean(0) - R[1].mean(0)
    y = h.w_out(1).double().T @ (v / v.norm())
    rot_x = rotate_top_k({1: x}, {1: y}, h.d_mlp, np.random.default_rng(3))[0][1]
    assert torch.allclose(rot_x, x, atol=1e-12, rtol=0)
    batch = h.model_inputs(list(DEFAULT_EVAL_PROMPTS[:3]))
    outs = []
    for delta in (x, rot_x):
        with intervene(h, [Intervention(1, list(range(h.d_mlp)), "add", 7.0 * delta, units="raw")]):
            outs.append(h.forward(batch))
    assert float((outs[0] - outs[1]).abs().max()) < 1e-9


def _planted_persona():
    """float64 qwen3 (d_mlp=64): L0 N11/N23/N57 fire only on 'z' (a direction e_p nothing else reads or writes)."""
    h = tiny_model("qwen3", dtype="float64", n_layers=2, d_mlp=64)
    g = torch.Generator().manual_seed(2)
    Q = torch.linalg.qr(torch.randn(h.d_model, 4, generator=g, dtype=torch.float64))[0]
    ep = Q[:, 0]
    P = torch.eye(h.d_model, dtype=torch.float64) - torch.outer(ep, ep)
    m = h.model.model
    zid = h.tokenizer("z")["input_ids"][-1]
    with torch.no_grad():
        m.embed_tokens.weight.copy_(m.embed_tokens.weight @ P)
        m.embed_tokens.weight[zid] += 3.0 * ep
        for l in range(2):
            m.layers[l].self_attn.o_proj.weight.copy_(P @ m.layers[l].self_attn.o_proj.weight)
            h.w_out(l).copy_(P @ h.w_out(l))
        G0, U0 = h.w_in(0)
        G0.copy_(G0 @ P)
        U0.copy_(U0 @ P)
        cn = h.w_out(0).norm(dim=0).median()  # planted writers have a typical column norm (no write-norm advantage)
        for i, n in enumerate(PLANTED):
            G0[n] = 2.0 * ep
            U0[n] = 2.0 * ep
            h.w_out(0)[:, n] = cn * Q[:, 1 + i]
    return h


def test_planted_sparse_persona_privileged_basis():
    h = _planted_persona()
    d = decompose_persona_vector(h, POS, NEG, 0, k=3, scale=0.25, gen_tokens=4)
    assert {e.neuron for e in d.top_neurons[:3]} == set(PLANTED) and all(e.pole == "+" for e in d.top_neurons[:3])
    c = d.conditions
    assert set(c) == {"clean", "full_vector", "top_k_neurons", "rotated_top_k", "random_neurons"}
    assert d.privileged_basis_gap == pytest.approx(c["top_k_neurons"].logit_cosine  # against the stronger null
                                                   - max(c["rotated_top_k"].logit_cosine,
                                                         c["random_neurons"].logit_cosine))
    assert d.privileged_basis_gap > 0.3 and d.passes_privilege_gate
    assert len(d.rotated_logit_cosines) == 5 == len(d.random_logit_cosines) == len(d.rotated_kl_recoveries)
    assert c["full_vector"].logit_cosine == 1.0 and c["clean"].logit_cosine == 0.0
    assert c["top_k_neurons"].logit_recovery - c["random_neurons"].logit_recovery > 0.3
    assert d.top_k_proj_fraction > 0.8 > d.rotated_top_k_proj_fraction_mean
    assert d.necessity_drop_fraction > 0.8 and d.heldout_auroc == 1.0
    tau = c["full_vector"].direct_write_norm
    for name in ("top_k_neurons", "rotated_top_k", "random_neurons"):
        assert c[name].direct_write_norm == pytest.approx(tau, rel=1e-9)  # matched write norm
    assert c["clean"].direct_write_norm == 0.0 and c["full_vector"].logit_recovery == 1.0
    assert c["clean"].kl_to_full_vector > 0 and c["full_vector"].kl_to_full_vector == 0.0
    assert len(c["top_k_neurons"].sample_generations) == 2
    blob = json.dumps(d.to_dict())
    assert '"privileged_basis_gap"' in blob
    again = decompose_persona_vector(h, POS, NEG, 0, k=3, scale=0.25, gen_tokens=4)
    assert again.to_dict() == d.to_dict()


def test_decompose_scale_zero_and_validation():
    h = tiny_model("qwen3", dtype="float64")
    z = decompose_persona_vector(h, POS, NEG, 1, k=4, scale=0.0, check_necessity=False, **FAST)
    for name in ("top_k_neurons", "rotated_top_k", "random_neurons"):
        assert z.conditions[name].direct_write_norm == 0.0
        assert abs(z.conditions[name].target_layer_proj_shift) < 1e-12
    with pytest.raises(ValueError, match="norm is ~0"):
        decompose_persona_vector(h, POS[:2], POS[:2], 1, **FAST)
    for args, kw in (((POS[:1], NEG, 1), {}), ((POS, NEG, 1), dict(scope="all")), ((POS, NEG, 1), dict(k=0)),
                     ((POS, NEG, 1), dict(position="first")), ((POS, NEG, 1), dict(scale=float("nan")))):
        with pytest.raises(ValueError):
            decompose_persona_vector(h, *args, **{**FAST, **kw})
    with pytest.raises(IndexError):
        decompose_persona_vector(h, POS, NEG, 2, **FAST)


def test_rotate_top_k_layer_quotas():
    g = np.random.default_rng(1)
    xs = {l: torch.from_numpy(g.standard_normal(30)) for l in (0, 1, 2)}
    ys = {l: torch.from_numpy(g.standard_normal(30)) for l in (0, 1, 2)}
    quotas = {0: 5, 2: 2}  # layer 1 missing -> 0
    out, c_sum, kept = rotate_top_k(xs, ys, 999, np.random.default_rng(3), layer_quotas=quotas)
    counts = {l: sum(1 for ll, _ in kept if ll == l) for l in xs}
    assert counts == {0: 5, 1: 0, 2: 2}
    assert float(out[1].norm()) == 0.0
    assert sum(float(out[l] @ ys[l]) for l in out) == pytest.approx(c_sum, rel=1e-10, abs=1e-12)
    # clamped quotas: negative -> 0, above d -> d; all coordinates kept -> exact completeness
    full, c_all, kept = rotate_top_k(xs, ys, 1, np.random.default_rng(4), layer_quotas={0: 99, 1: 30, 2: 30})
    assert len(kept) == 90
    for l in xs:
        assert torch.allclose(full[l], xs[l], atol=1e-12, rtol=0)
    assert c_all == pytest.approx(sum(float(xs[l] @ ys[l]) for l in xs), rel=1e-12)
    _, _, none = rotate_top_k(xs, ys, 4, np.random.default_rng(4), layer_quotas={0: -3})
    assert none == []


@pytest.mark.parametrize("scope", ["up_to_layer", "single_layer"])
def test_decompose_rotated_control_matches_layer_counts(scope, monkeypatch):
    from collections import Counter

    from assay.analysis import interactions as IX

    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    seen = []
    real = IX.rotate_top_k

    def spy(*a, **kw):
        out = real(*a, **kw)
        seen.append((kw.get("layer_quotas"), out[2]))
        return out

    monkeypatch.setattr(IX, "rotate_top_k", spy)
    d = decompose_persona_vector(h, POS, NEG, 2, k=40, scope=scope, check_necessity=False, **FAST)
    want = Counter(e.layer for e in d.top_neurons[:d.k_used])
    assert len(seen) == FAST["n_rotations"]
    for quotas, kept in seen:
        assert {l: q for l, q in quotas.items() if q} == dict(want)
        assert Counter(l for l, _ in kept) == want
    # completeness: every coordinate of every scope layer -> rotated_top_k == top_k_neurons exactly
    n_layers = 3 if scope == "up_to_layer" else 1
    full = decompose_persona_vector(h, POS, NEG, 2, k=n_layers * h.d_mlp, scope=scope, check_necessity=False,
                                    **FAST)
    top, rot = full.conditions["top_k_neurons"], full.conditions["rotated_top_k"]
    for f in ("direct_write_norm", "target_layer_proj_shift", "logit_recovery", "kl_to_full_vector"):
        assert getattr(top, f) == pytest.approx(getattr(rot, f), abs=1e-9), f
    assert full.top_k_proj_fraction == pytest.approx(full.rotated_top_k_proj_fraction_mean, abs=1e-9)


@pytest.mark.parametrize("position", ["last", "mean"])
@pytest.mark.parametrize("family", ["qwen3", "llama", "gpt2", "gpt_neox"])
def test_necessity_clamp_is_position_matched(family, position):
    """single_layer, all d_mlp neurons clamped to raw negative means at the measured positions only: the drop is
    exactly the MLP share (the clamp leaves every other position, e.g. a position-0 sink, untouched)."""
    h = tiny_model(family, dtype="float64", n_layers=3)
    d = decompose_persona_vector(h, POS, NEG, 1, k=h.d_mlp, scope="single_layer", position=position, **FAST)
    assert d.necessity_drop_fraction == pytest.approx(d.mlp_proj_fraction, abs=1e-9)


@pytest.mark.parametrize("position", ["last", "mean"])
@pytest.mark.parametrize("family", ["qwen3", "olmo"])
def test_necessity_clamp_mask_and_raw_values(family, position, monkeypatch):
    """The clamp targets exactly the measured positions and uses raw (not 1 / rms scaled) negative-prompt means."""
    from assay.analysis import interactions as IX

    h = tiny_model(family, dtype="float64", n_layers=3)
    seen = []
    real = IX._resid_at

    def spy(h_, prompts, target, pos_, ivs=()):
        seen.append(list(ivs))
        return real(h_, prompts, target, pos_, ivs=ivs)

    monkeypatch.setattr(IX, "_resid_at", spy)
    d = decompose_persona_vector(h, POS, NEG, 1, k=12, position=position, **FAST)
    (abl,) = [ivs for ivs in seen if ivs]
    mask = h.model_inputs(POS)["attention_mask"].bool()
    want = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        idx = torch.nonzero(mask[b]).flatten()
        want[b, idx[-1:] if position == "last" else idx[1:]] = True
    acts = {}
    hooks = [h.adapter.down_proj(l).register_forward_pre_hook(
        lambda m, a, l=l: acts.__setitem__(l, a[0].detach().double())) for l in (0, 1)]
    try:
        nb = h.model_inputs(NEG)
        with torch.no_grad():
            h.model(**nb, use_cache=False)
    finally:
        for hd in hooks:
            hd.remove()
    picked = {(e.layer, e.neuron) for e in d.top_neurons[:d.k_used]}
    assert sum(len(iv.neurons) for iv in abl) == d.k_used
    for iv in abl:
        assert iv.mode == "clamp" and torch.equal(iv.positions, want)
        raw_mean = _reduce(acts[iv.layer], nb["attention_mask"].bool(), position).mean(0)
        for n, val in zip(iv.neurons, iv.value):
            assert (iv.layer, n) in picked
            assert val == pytest.approx(float(raw_mean[n]), abs=1e-12)


def test_decompose_caveats_scale_default_and_remainder_wording():
    import inspect

    from assay.analysis.interactions import remainder_label

    assert inspect.signature(decompose_persona_vector).parameters["scale"].default == 1.0
    assert remainder_label("up_to_layer", 3) == "attention and embeddings"
    assert remainder_label("single_layer", 0) == "attention and embeddings"
    assert "earlier MLPs" in remainder_label("single_layer", 2)
    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    d = decompose_persona_vector(h, POS, NEG, 1, k=4, check_necessity=False, **FAST)
    assert d.scale == 1.0 and "final norm" in d.caveat and "|scale| >= 1.5" not in d.caveat
    assert "attention and embeddings carry" in d.caveat and "1 / rms" not in d.caveat
    s = decompose_persona_vector(h, POS, NEG, 1, k=4, scale=-1.5, scope="single_layer", check_necessity=False,
                                 **FAST)
    assert "|scale| >= 1.5" in s.caveat and "sublinearly" in s.caveat
    assert "earlier layers (including earlier MLPs) carry" in s.caveat
    g = decompose_persona_vector(tiny_model("gemma2", n_layers=2), POS, NEG, 1, k=4, check_necessity=False, **FAST)
    assert g.has_post_mlp_norm and "1 / rms" in g.caveat and "post_feedforward_layernorm" in g.caveat
    assert "same bottleneck" in g.caveat


# ------------------------------------------------------------------ shared vs specific
def _synthetic(role: str, entries: list[tuple[int, int, str, float]]) -> PersonaDecompositionResult:
    tops = [NeuronContribution(layer=l, neuron=n, pole=p, delta_mean_act=1.0 if p == "+" else -1.0,
                               write_proj_on_v_hat=f if p == "+" else -f, contribution=f, fraction_of_vector_norm=f)
            for l, n, p, f in entries]
    m = SteeringConditionMetrics("clean", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [])
    return PersonaDecompositionResult(
        model="tiny", target_layer=3, scope="up_to_layer", position="last", k_requested=4, k_used=4, scale=2.0,
        vector_norm=1.0, heldout_auroc=None, has_post_mlp_norm=False, mlp_proj_fraction=0.5, rem_proj_fraction=0.5,
        top_k_proj_fraction=0.4, rotated_top_k_proj_fraction_mean=0.1, necessity_drop_fraction=None,
        top_neurons=tops, conditions={"clean": m}, privileged_basis_gap=0.0, caveat=role)


def test_split_shared_vs_specific_synthetic_roles():
    # scaffold (0, 1, +) and (1, 2, +) in every role; (2, 5) shared with opposite poles in pirate / poet
    pirate = _synthetic("pirate", [(0, 1, "+", 0.30), (1, 2, "+", 0.20), (2, 5, "+", 0.15), (3, 9, "+", 0.10),
                                   (3, 11, "+", 0.01)])
    poet = _synthetic("poet", [(1, 2, "+", 0.25), (0, 1, "+", 0.22), (2, 5, "-", 0.12), (3, 7, "+", 0.11),
                               (3, 9, "+", 0.05)])
    lawyer = _synthetic("lawyer", [(0, 1, "+", 0.40), (1, 2, "+", 0.10), (3, 4, "+", 0.09), (3, 6, "-", 0.08)])
    s = split_shared_vs_specific({"pirate": pirate, "poet": poet, "lawyer": lawyer})
    assert s.roles == ["pirate", "poet", "lawyer"] and s.k == 4 and s.shared_min_roles == 2 and s.target_layer == 3
    J = np.array(s.jaccard_matrix)
    assert np.allclose(J, J.T) and np.allclose(np.diag(J), 1.0)
    assert J[0, 1] == pytest.approx(2 / 6) and J[0, 2] == pytest.approx(2 / 6) and J[1, 2] == pytest.approx(2 / 6)
    assert [d["ref"] for d in s.shared_poles] == ["L0 N1 +", "L1 N2 +"]
    assert s.shared_poles[0]["role_count"] == 3
    assert s.shared_poles[0]["mean_frac"] == pytest.approx((0.30 + 0.22 + 0.40) / 3)
    agn = {d["ref"]: d for d in s.pole_agnostic_shared}
    assert set(agn) == {"L0 N1", "L1 N2", "L2 N5"} and agn["L2 N5"]["poles"] == {"pirate": "+", "poet": "-"}
    spec = {r: [d["ref"] for d in rows] for r, rows in s.role_specific.items()}
    assert spec == {"pirate": ["L3 N9 +"], "poet": ["L3 N7 +"], "lawyer": ["L3 N4 +", "L3 N6 -"]}
    # L3 N9 is in poet's recorded list (rank 5, outside k): same pole -> its fraction is subtracted
    assert s.role_specific["pirate"][0]["specificity"] == pytest.approx(0.10 - 0.05)
    assert s.role_specific["lawyer"][0]["specificity"] == pytest.approx(0.09)
    json.dumps(s.to_dict())
    s3 = split_shared_vs_specific({"pirate": pirate, "poet": poet, "lawyer": lawyer}, k=2, shared_min_roles=3)
    assert [d["ref"] for d in s3.shared_poles] == ["L0 N1 +", "L1 N2 +"] and s3.role_specific["pirate"] == []
    with pytest.raises(ValueError):
        split_shared_vs_specific({"pirate": pirate})
    other = _synthetic("x", [(0, 1, "+", 0.3)])
    other = PersonaDecompositionResult(**{**other.__dict__, "target_layer": 2})
    with pytest.raises(ValueError):
        split_shared_vs_specific({"pirate": pirate, "x": other})


def test_pair_landscape_holm_p_values_and_tabular_export():
    from assay.analysis.phase import PairLandscapeResult, sweep_pair_landscape
    from assay.core.stats import holm_bonferroni

    h = tiny_model("qwen3", dtype="float64", n_layers=3)
    res = sweep_pair_landscape(
        h,
        "L0 N3 +1.0",
        "L2 N7 -1.0",
        TEXTS,
        doses_a=(-0.5, 0.0, 0.5),
        doses_b=(-0.5, 0.0, 0.5),
        n_controls=5,
        seed=2,
    )
    assert isinstance(res, PairLandscapeResult)
    off = res.off_axis_cells()
    assert len(off) == 4
    exp_int = holm_bonferroni([c.p_interaction for c in off])
    exp_norm = holm_bonferroni([c.p_normalized_interaction for c in off])
    assert [c.p_interaction_holm for c in off] == pytest.approx(exp_int, abs=1e-12)
    assert [c.p_normalized_interaction_holm for c in off] == pytest.approx(exp_norm, abs=1e-12)
    for row in res.cells:
        for c in row:
            if not c.off_axis:
                assert c.p_interaction_holm == 1.0 and c.p_normalized_interaction_holm == 1.0

    rows_off = res.to_csv_rows(off_axis_only=True)
    rows_all = res.to_csv_rows(off_axis_only=False)
    assert len(rows_off) == 4 and len(rows_all) == 9
    assert {"dose_a", "dose_b", "p_interaction", "p_interaction_holm", "p_normalized_interaction_holm"} <= set(rows_off[0])
    json.dumps(rows_off, allow_nan=False)

    md = res.format_markdown_table(off_axis_only=True)
    lines = md.splitlines()
    assert len(lines) == 2 + 4 and "p_interaction_holm" in lines[0]

