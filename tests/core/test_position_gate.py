"""PositionGate: exact real-token ordinal gating across forward, cached and uncached generate.

Invariants (ARCHITECTURE.md, "v0.2 analysis modules"; core/hooks.py PositionGate):

* ``generate(use_cache=True)``, ``generate(use_cache=False)`` and a teacher-forced ``forward`` of
  ``prompt + continuation`` with ``prompt_lens`` apply the same mask at every (row, real-token ordinal),
  so their step logits agree to 1e-9 in float64 on a left-padded batch of unequal prompt lengths.
* ``prefix_only`` generation equals a KV-spliced oracle (weight-edited model on the prefill, clean
  model on cached decoding); ``generation_only`` equals the reverse splice.
* Outside ``h.generate()`` the prompt-relative modes need explicit ``prompt_lens``.

Unpadded batches matter separately: transformers >= 5 ``generate()`` drops an all-ones attention mask and passes no
``cache_position``, so the chunk offset must come from the KV-cache length (``SAME_LEN`` cases).
"""

from __future__ import annotations

import copy

import pytest
import torch

from assay.core.hooks import Intervention, PositionGate, ResidAdd, intervene, position_mask
from assay.core.testing import tiny_model

PROMPTS = ["Hello there, how are", "Hi"]  # unequal real lengths -> left padding in generate
SAME_LEN = ["Hello there", "Who are you"]  # equal real lengths -> no padding
M = 6
NO_POST_NORM = ("qwen3", "llama", "gpt2")
# HF Gemma2 eager attention runs softmax(dtype=float32): in float64 the finfo(float64).min padding mask becomes -inf,
# fully padded query rows turn NaN and 0 * NaN reaches real tokens. So padded Gemma2 batches are checked in float32
# (tolerance 1e-3 per the spec, asserted at 1e-4) and Gemma2 float64 parity at 1e-9 uses unpadded prompts.
TOL = {"float64": 1e-9, "float32": 1e-4}


def _delta(h, seed=3, scale=0.5):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(h.d_mlp, generator=g, dtype=torch.float64) * scale).to(h.dtype)


def _iv(h, mode, layer=0, positions="gate"):
    pos = PositionGate(mode) if positions == "gate" else positions
    return Intervention(layer, range(h.d_mlp), "add", _delta(h), units="raw", positions=pos)


def _left(h, prompts):
    tok = h.tokenizer
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = h.tokenize(prompts)
    finally:
        tok.padding_side = old
    return enc["input_ids"], enc["attention_mask"]


def _gen(h, prompts, ivs, use_cache):
    """Greedy generation through the ModelHandle path (prompt lengths recorded like h.generate does)."""
    ids, mask = _left(h, prompts)
    steps = []  # raw model logits per step in the model dtype (generate's own output_logits are float32)
    h._gen_prompt_lens = mask.long().sum(1)
    try:
        with intervene(h, ivs), torch.no_grad():  # dose calibration (if any) runs before the step hook exists
            hd = h.model.register_forward_hook(lambda m, a, o: steps.append(o.logits[:, -1].detach().clone()))
            try:
                out = h.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=M, min_new_tokens=M,
                                       do_sample=False, pad_token_id=0, use_cache=use_cache)
            finally:
                hd.remove()
    finally:
        h._gen_prompt_lens = None
    new = out[:, ids.shape[1]:]
    assert new.shape[1] == M and len(steps) == M
    return ids, mask, new, torch.stack(steps, 1)  # logits [B, M, V]


@pytest.mark.parametrize("family,dtype", [(f, "float64") for f in NO_POST_NORM] + [("gemma2", "float32")])
def test_position_gate_cached_equals_uncached_and_teacher_forced(family, dtype):
    h = tiny_model(family, dtype=dtype, n_layers=2)
    tol = TOL[dtype]
    for mode in ("all_tokens", "prefix_only", "generation_only"):
        ivs = [_iv(h, mode, 0), ResidAdd(1, _delta(h, 5, 1.0)[: h.d_model], scale=0.7, positions=PositionGate(mode))]
        ids, mask, new_c, lg_c = _gen(h, PROMPTS, ivs, use_cache=True)
        _, _, new_u, lg_u = _gen(h, PROMPTS, ivs, use_cache=False)
        assert torch.equal(new_c, new_u), (family, mode)
        assert torch.isfinite(lg_c).all()
        assert (lg_c - lg_u).abs().max().item() < tol, (family, mode)
        P = tuple(int(x) for x in mask.sum(1))
        assert P[0] != P[1]
        full_ids = torch.cat([ids, new_c], 1)
        full_mask = torch.cat([mask, torch.ones_like(new_c)], 1)
        tf_ivs = [
            Intervention(0, range(h.d_mlp), "add", _delta(h), units="raw", positions=PositionGate(mode, prompt_lens=P)),
            ResidAdd(1, _delta(h, 5, 1.0)[: h.d_model], scale=0.7, positions=PositionGate(mode, prompt_lens=P)),
        ]
        with intervene(h, tf_ivs):
            tf = h.forward(full_ids, attention_mask=full_mask)
        Tp = ids.shape[1]
        step = tf[:, Tp - 1 : Tp - 1 + M]  # column Tp-1+t predicts generated token t
        assert (step - lg_c).abs().max().item() < tol, (family, mode)


def _spliced_oracle(m_prefill, m_decode, ids, mask, new):
    """Greedy rollout fed the given tokens: prefill with one model, cached decoding with another."""
    pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        out = m_prefill(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past, logits = out.past_key_values, [out.logits[:, -1]]
        cur = mask
        for t in range(1, new.shape[1]):
            cur = torch.cat([cur, torch.ones_like(cur[:, :1])], 1)
            p_t = cur.long().sum(1, keepdim=True) - 1
            out = m_decode(input_ids=new[:, t - 1 : t], attention_mask=cur, position_ids=p_t,
                           past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits.append(out.logits[:, -1])
    return torch.stack(logits, 1)


def _weight_edited(h, layer, delta):
    m = copy.deepcopy(h.model)
    from assay.core.registry import get_adapter

    ad = get_adapter(m, h.family)
    mod = ad.down_proj(layer)
    W = ad.w_down(layer)
    with torch.no_grad():
        add = W @ delta.to(W.dtype)
        if getattr(mod, "bias", None) is None:
            mod.bias = torch.nn.Parameter(add.clone())
        else:
            mod.bias.add_(add)
    return m.eval()


@pytest.mark.parametrize("family,dtype,prompts", [(f, "float64", PROMPTS) for f in NO_POST_NORM]
                         + [("qwen3", "float64", SAME_LEN), ("gemma2", "float64", SAME_LEN),
                            ("gemma2", "float32", PROMPTS)])
def test_position_gate_kv_spliced_weight_oracle_parity(family, dtype, prompts):
    h = tiny_model(family, dtype=dtype, n_layers=2)
    layer = 0  # an early layer, so the prefix edit reaches later tokens only through the KV cache
    tol = TOL[dtype]
    delta = _delta(h, 11, 0.8)
    edited = _weight_edited(h, layer, delta)
    clean = h.model
    for mode, (pre, dec) in {"prefix_only": (edited, clean), "generation_only": (clean, edited),
                             "all_tokens": (edited, edited)}.items():
        iv = Intervention(layer, range(h.d_mlp), "add", delta, units="raw", positions=PositionGate(mode))
        ids, mask, new, lg = _gen(h, prompts, [iv], use_cache=True)
        oracle = _spliced_oracle(pre, dec, ids, mask, new)
        diff = (lg - oracle).abs().max().item()
        assert diff < tol, (family, mode, diff)
        # the splice matters: the wrong oracle is far off, so parity is not trivially true
        wrong = _spliced_oracle(dec, pre, ids, mask, new) if mode != "all_tokens" else _spliced_oracle(clean, clean,
                                                                                                      ids, mask, new)
        assert (lg - wrong).abs().max().item() > 1e-3, (family, mode)


def test_position_gate_requires_prompt_lens_outside_generate():
    h = tiny_model("qwen3", dtype="float64")
    for mode in ("prefix_only", "generation_only"):
        with intervene(h, _iv(h, mode)):
            with pytest.raises(ValueError, match="requires explicit prompt_lens"):
                h.forward(["abc", "de"])
    with intervene(h, _iv(h, "all_tokens")):  # all_tokens needs no prompt lengths
        h.forward(["abc"])
    with pytest.raises(ValueError):
        PositionGate("prompt")
    with pytest.raises(ValueError):
        PositionGate("prefix_only", prompt_lens=-1)
    assert PositionGate("prefix_only", prompt_lens=[3, 4]).prompt_lens == (3, 4)
    with intervene(h, Intervention(0, 0, "add", 1.0, positions=PositionGate("prefix_only", prompt_lens=(1, 2, 3)))):
        with pytest.raises(ValueError, match="entries for a batch"):
            h.forward(["abc", "de"])


def test_generate_records_and_clears_prompt_lens():
    h = tiny_model("qwen3", dtype="float64")
    seen = []
    hd = h.model.register_forward_pre_hook(lambda m, a: seen.append(None if h._gen_prompt_lens is None
                                                                     else h._gen_prompt_lens.tolist()))
    try:
        out = h.generate(PROMPTS, max_new_tokens=3)
    finally:
        hd.remove()
    assert len(out) == len(PROMPTS)
    lens = [len(h.tokenizer.encode(p)) for p in PROMPTS]
    assert seen and all(s == lens for s in seen)
    assert h._gen_prompt_lens is None
    # the h.generate path gives the same text as the explicit prompt-length path
    iv = _iv(h, "prefix_only")
    with intervene(h, iv):
        txt = h.generate(PROMPTS, max_new_tokens=M, min_new_tokens=M)
    _, _, new, _ = _gen(h, PROMPTS, [iv], use_cache=True)
    assert txt == [h.tokenizer.decode(r, skip_special_tokens=True) for r in new]


def test_position_gate_mask_semantics_and_boundary():
    h = tiny_model("qwen3", dtype="float64")
    # right-padded rows of real lengths 4 and 2, prompt lengths 2 and 1
    h._fwd_state = {"attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]), "cache_position": None}
    pre = position_mask(h, PositionGate("prefix_only", prompt_lens=(2, 1)), 2, 4, torch.device("cpu"))
    gen = position_mask(h, PositionGate("generation_only", prompt_lens=(2, 1)), 2, 4, torch.device("cpu"))
    allt = position_mask(h, PositionGate("all_tokens", skip_bos=True), 2, 4, torch.device("cpu"))
    assert pre.tolist() == [[True, True, False, False], [True, False, False, False]]
    assert gen.tolist() == [[False, False, True, True], [False, True, False, False]]
    assert allt.tolist() == [[False, True, True, True], [False, True, False, False]]
    skip = position_mask(h, PositionGate("prefix_only", prompt_lens=2, skip_bos=True), 2, 4, torch.device("cpu"))
    assert skip.tolist() == [[False, True, False, False], [False, True, False, False]]
    h._fwd_state = {"attention_mask": torch.ones(2, 4, dtype=torch.long), "cache_position": None}
    assert position_mask(h, PositionGate("all_tokens"), 2, 4, torch.device("cpu")) is None
    # beam / num_return_sequences expansion of recorded prompt lengths
    h._gen_prompt_lens = torch.tensor([1, 3])
    try:
        bm = position_mask(h, PositionGate("prefix_only"), 4, 4, torch.device("cpu"))
    finally:
        h._gen_prompt_lens = None
    assert bm[:, :1].all() and bm.sum(1).tolist() == [1, 1, 3, 3]


def test_boundary_causality_prefix_equals_all_and_generation_equals_clean():
    h = tiny_model("qwen3", dtype="float64", n_layers=2)
    ids, mask = _left(h, PROMPTS)
    P = tuple(int(x) for x in mask.sum(1))
    g = torch.Generator().manual_seed(0)
    cont = torch.randint(4, 200, (2, 4), generator=g)
    full_ids, full_mask = torch.cat([ids, cont], 1), torch.cat([mask, torch.ones_like(cont)], 1)

    def run(mode):
        if mode is None:
            return h.forward(full_ids, attention_mask=full_mask)
        iv = Intervention(0, range(h.d_mlp), "add", _delta(h), units="raw", positions=PositionGate(mode, prompt_lens=P))
        with intervene(h, iv):
            return h.forward(full_ids, attention_mask=full_mask)

    clean, allt, pre, gen = run(None), run("all_tokens"), run("prefix_only"), run("generation_only")
    c = ids.shape[1] - 1  # last prompt token r = P_b - 1 in every left-padded row
    assert (pre[:, c] - allt[:, c]).abs().max().item() < 1e-10
    assert (gen[:, c] - clean[:, c]).abs().max().item() < 1e-10
    assert (pre[:, : c + 1] - allt[:, : c + 1])[full_mask[:, : c + 1].bool()].abs().max().item() < 1e-10
    # after the boundary the conditions differ (no tautology)
    assert (pre[:, c + 1 :] - allt[:, c + 1 :]).abs().max().item() > 1e-6
    assert (gen[:, c + 1 :] - clean[:, c + 1 :]).abs().max().item() > 1e-6
