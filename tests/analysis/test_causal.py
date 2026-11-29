import numpy as np
import pytest
import torch

from assay.analysis import causal
from assay.core.hooks import Intervention, intervene
from assay.core.testing import tiny_model

TEXTS = ["the river rose over its banks", "a small creek feeds the lake", "def f(x): return x + 1"]


@pytest.fixture(scope="module")
def h():
    return tiny_model("qwen3", seed=0)


def test_mean_loss_matches_manual(h):
    batch = h.model_inputs(TEXTS)
    with torch.no_grad():
        logits = h.model(**batch).logits
    ids, m = batch["input_ids"], batch["attention_mask"].bool()
    losses = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    valid = m[:, 1:]
    manual = float(losses[valid].mean())
    assert causal.mean_loss(h, TEXTS) == pytest.approx(manual, rel=1e-5)


def test_ablation_zero_equals_weight_edit(h):
    r = causal.ablation_test(h, TEXTS, layer=1, neuron=7, n_controls=5, mode="zero", seed=1)
    w = h.adapter.down_proj(1).weight
    saved = w.data[:, 7].clone()
    w.data[:, 7] = 0
    try:
        edited = causal.mean_loss(h, TEXTS)
    finally:
        w.data[:, 7] = saved
    assert r.delta == pytest.approx(edited - r.base_loss, abs=1e-6)
    assert r.n_controls == 5 and 7 not in r.control_neurons
    assert 1 <= r.rank <= 6 and r.p == pytest.approx(r.rank / 6)


def test_ablation_seeded_and_planted_neuron_ranks_first(h):
    a = causal.ablation_test(h, TEXTS, 0, 3, n_controls=4, seed=5)
    b = causal.ablation_test(h, TEXTS, 0, 3, n_controls=4, seed=5)
    assert a.control_neurons == b.control_neurons and a.delta == b.delta
    # plant a neuron whose output column dominates: ablating it must hurt most
    w = h.adapter.down_proj(0).weight
    saved = w.data[:, 11].clone()
    w.data[:, 11] *= 200
    try:
        r = causal.ablation_test(h, TEXTS, 0, 11, n_controls=19, mode="zero", seed=0)
    finally:
        w.data[:, 11] = saved
    assert r.rank == 1 and r.p == pytest.approx(0.05)


def test_mean_mode_uses_given_means(h):
    means = np.zeros(h.d_mlp, dtype=np.float32)
    r_mean = causal.ablation_test(h, TEXTS, 1, 2, n_controls=3, mode="mean", means=means, seed=0)
    r_zero = causal.ablation_test(h, TEXTS, 1, 2, n_controls=3, mode="zero", seed=0)
    assert r_mean.delta == pytest.approx(r_zero.delta, abs=1e-6)


def test_steer_dose_zero_is_baseline_and_sign_follows_pole(h):
    base = h.generate("the river", max_new_tokens=6)[0]
    out = causal.steer(h, "the river", "L1 N4 -", doses=(0.0, 2.0), max_new_tokens=6, k=5)
    assert out[0]["text"] == base and len(out[0]["top"]) == 5
    with intervene(h, Intervention(1, 4, "add", -2.0)):
        neg_top = causal.next_token_top(h, "the river", 5)
    assert out[1]["top"] == neg_top
    assert sum(p for _, p in out[0]["top"]) <= 1.0 + 1e-6


def test_kl_metric_and_focus(h):
    r_all = causal.ablation_test(h, TEXTS, 1, 7, n_controls=4, mode="zero", metric="kl")
    assert r_all.delta >= 0 and all(d >= 0 for d in r_all.control_deltas)
    # KL with zero ablation equals KL between base and the hand-edited model
    batch = h.model_inputs(TEXTS)
    with torch.no_grad():
        lp0 = torch.log_softmax(h.model(**batch).logits.float(), -1)
    w = h.adapter.down_proj(1).weight
    saved = w.data[:, 7].clone()
    w.data[:, 7] = 0
    try:
        with torch.no_grad():
            lp1 = torch.log_softmax(h.model(**batch).logits.float(), -1)
    finally:
        w.data[:, 7] = saved
    m = batch["attention_mask"].bool()
    manual = float((lp0.exp() * (lp0 - lp1)).sum(-1)[m].mean())
    assert r_all.delta == pytest.approx(manual, rel=1e-4, abs=1e-7)
    focus = causal.firing_mask(h, TEXTS, 1, 7, +1, threshold=-1e9)  # everything but the first token
    assert not focus[:, 0].any() and focus.sum() == m.sum() - len(TEXTS)
    r_f = causal.ablation_test(h, TEXTS, 1, 7, n_controls=4, mode="zero", metric="kl", focus=focus)
    assert r_f.control_neurons == r_all.control_neurons
    with pytest.raises(ValueError):
        causal.ablation_test(h, TEXTS, 1, 7, n_controls=2, metric="kl", focus=torch.zeros_like(focus))
    r_loss = causal.ablation_test(h, TEXTS, 1, 7, n_controls=3, mode="zero", metric="loss", focus=focus)
    assert r_loss.n_controls == 3


def test_kl_focus_detects_planted_neuron_where_all_token_loss_is_diluted(h):
    w = h.adapter.down_proj(0).weight
    saved = w.data[:, 11].clone()
    w.data[:, 11] *= 40
    try:
        r = causal.ablation_test(h, TEXTS, 0, 11, n_controls=19, mode="zero", metric="kl")
    finally:
        w.data[:, 11] = saved
    assert r.rank == 1 and r.p == pytest.approx(0.05)


def test_loss_with_focus_on_last_tokens_raises_instead_of_ranking_nan(h):
    """Verifier defect A3: a focus with no next token used to give NaN effects and the minimum p-value."""
    batch = h.model_inputs(TEXTS)
    m = batch["attention_mask"].bool()
    last = torch.zeros_like(m)
    last[torch.arange(len(m)), m.sum(1) - 1] = True
    with pytest.raises(ValueError):
        causal.ablation_test(h, TEXTS, 1, 7, n_controls=3, mode="zero", metric="loss", focus=last)
