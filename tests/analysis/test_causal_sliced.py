"""The own-top-K ablation null slices hidden states before the unembedding: same KL as the full-logit path."""

import numpy as np
import pytest
import torch

from assay.analysis import causal
from assay.core.hooks import intervene, record
from assay.core.testing import tiny_model

TEXTS = ["the river rose over its banks and flooded the town", "a small creek feeds the lake in spring",
         "def f(x): return x + 1", "she said the meeting was moved to friday", "1 2 3 4 5 6 7 8 9 10"]


def _full_logit_reference(h, texts, layer, neuron, controls, mode, sign=1):
    """The pre-fix statistic: full [B, T, V] clean and ablated log-probs (model dtype), KL at own top-K positions."""
    acts = record(h, texts, layers=[layer])
    a, m = acts[layer].double(), acts["mask"]
    means = a[m].mean(0).numpy()
    ref = torch.as_tensor(means, dtype=torch.float64) if mode == "mean" else torch.zeros(a.shape[-1],
                                                                                         dtype=torch.float64)
    batch = h.model_inputs(list(texts))
    with torch.no_grad():
        base_lp = torch.log_softmax(h.model(**batch).logits, -1)
    valid = batch["attention_mask"].bool()
    body = m.clone()
    body[torch.arange(len(body)), body.float().argmax(1)] = False
    body &= valid
    body[:, -1] = False
    body &= torch.roll(valid, -1, 1)
    k = causal.k_fire(int(body.sum()))
    out = []
    for n in [neuron, *controls]:
        f = causal.own_top_k_positions(sign * (a[..., n] - ref[n]), body, k)
        if not bool(f.any()):
            out.append(0.0)
            continue
        with intervene(h, causal._ablation(layer, n, mode, means)), torch.no_grad():
            lp = torch.log_softmax(h.model(**batch).logits, -1)
        kl = (base_lp.exp() * (base_lp - lp)).sum(-1)
        out.append(float(kl[f].clamp_min(0.0).mean()))
    return out


@pytest.mark.parametrize("mode", ["mean", "zero"])
def test_sliced_kl_matches_full_logits_float64(mode, monkeypatch):
    h = tiny_model("qwen3", seed=3, dtype="float64")
    monkeypatch.setattr(causal, "_KL_ROW_CHUNK", 3)  # force several chunks per neuron
    r = causal.ablation_test(h, TEXTS, 1, 5, n_controls=7, mode=mode, metric="kl", focus_mode="own_top_k", seed=2)
    want = _full_logit_reference(h, TEXTS, 1, 5, r.control_neurons, mode)
    got = [r.delta, *r.control_deltas]
    assert np.max(np.abs(np.asarray(got) - np.asarray(want))) < 1e-12
    ge = sum(1 for d in want[1:] if d >= want[0] - 1e-12)
    assert r.p == (1 + ge) / (len(want) - 1 + 1)  # same p-value


def test_sliced_path_never_builds_full_vocab_logits(monkeypatch):
    """Every unembedding call sees at most _KL_ROW_CHUNK rows; the model's own lm_head forward never runs."""
    h = tiny_model("qwen3", seed=0)
    rows: list[int] = []
    orig = h.adapter.unembed

    def spy(x):
        rows.append(int(x.reshape(-1, x.shape[-1]).shape[0]))
        return orig(x)

    monkeypatch.setattr(h.adapter, "unembed", spy)
    head_calls = []
    hd = h.model.lm_head.register_forward_hook(lambda mod, a, o: head_calls.append(tuple(o.shape)))
    try:
        causal.ablation_test(h, TEXTS, 0, 2, n_controls=5, metric="kl", focus_mode="own_top_k", seed=0)
    finally:
        hd.remove()
    assert rows and max(rows) <= causal._KL_ROW_CHUNK
    assert all(len(s) == 2 for s in head_calls)  # lm_head only ever sees [N, d] row blocks, never [B, T, d]
