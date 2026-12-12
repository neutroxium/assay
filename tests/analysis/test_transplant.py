"""``assay transplant``: weight diffs, reversible patching, sufficiency / necessity transplants and their nulls.

Offline: tiny random-weight models (float64 where exactness is asserted), synthetic Targets with known diffs, local
safetensors checkpoints and a PEFT-format LoRA written to ``tmp_path``. No network, no real checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import assay
from assay import cli
from assay.analysis import transplant as T
from assay.core.testing import tiny_model, tiny_transplant_pair

PROMPTS = ["User: Who are you?\nAssistant:", "User: Name a colour.\nAssistant: Blue", "Q: 2+2?\nA:"]
TEXTS = ["The river rose over its banks today.", "A small creek feeds the lake below the hills."]
FAST = dict(target_prompts=PROMPTS, base_texts=TEXTS, n_controls=3, k_fracs=(0.05,), run_recruitment=False)
EXACT = 1e-10


@pytest.fixture(autouse=True)
def _no_grad():
    """Direct reads of parameters in these tests need no autograd (and must not warn about it)."""
    with torch.no_grad():
        yield


def _pair(family="qwen3", **kw):
    kw.setdefault("dtype", "float64")
    kw.setdefault("n_layers", 3)
    kw.setdefault("d_mlp", 128)
    return tiny_transplant_pair(family, **kw)


def _same(family="qwen3", **kw):
    kw.setdefault("dtype", "float64")
    return tiny_model(family, **kw), tiny_model(family, **kw)


def _strict_json(r) -> dict:
    return json.loads(json.dumps(r.to_dict(), allow_nan=False))


def _ptrs(h) -> dict[str, int]:
    return {n: p.data_ptr() for n, p in h.model.named_parameters()}


# ============================================================================ classification and diff
@pytest.mark.parametrize("family", ["qwen3", "gemma2", "gpt2", "llama", "gpt_neox", "olmo"])
def test_every_parameter_lands_in_a_known_bucket(family):
    h = tiny_model(family)
    buckets = T.classify_parameters(h)
    assert set(buckets) == {n for n, _ in T._unique_params(h)}
    assert {b for b, _ in buckets.values()} <= set(T.ATOMIC_COMPONENTS) - {"other"}, buckets
    for L in range(h.n_layers):
        for ch, mod in (("mlp_up", h.adapter.up_proj(L)), ("mlp_down", h.adapter.down_proj(L)),
                        ("mlp_gate", h.adapter.gate_proj(L))):
            if mod is None:
                assert family in ("gpt2", "gpt_neox")
                continue
            hits = [n for n, (b, lay) in buckets.items() if b == ch and lay == L and n.endswith(".weight")]
            assert len(hits) == 1, (ch, L, hits)
    n_qkv = sum(b == "attn_qkv" for b, _ in buckets.values())
    n_o = sum(b == "attn_o" for b, _ in buckets.values())
    assert n_qkv >= h.n_layers and n_o >= h.n_layers
    assert any(b == "embed_head" for b, _ in buckets.values()) and any(b == "norms" for b, _ in buckets.values())


def test_weight_diff_numbers_match_a_direct_computation():
    b, t = _pair()
    wd = T.summarize_weight_diff(b, t)
    pb, pt = dict(T._unique_params(b)), dict(T._unique_params(t))
    for comp in ("mlp_gate", "mlp_up", "mlp_down", "attn_o", "mlp_all"):
        names = wd.names(comp)
        d2 = sum(float(((pt[n].double() - pb[n].double()) ** 2).sum()) for n in names)
        b2 = sum(float((pb[n].double() ** 2).sum()) for n in names)
        c = wd.components[comp]
        assert math.isclose(c.diff_frob, math.sqrt(d2), rel_tol=1e-12)
        assert math.isclose(c.rel_frob, math.sqrt(d2) / math.sqrt(b2), rel_tol=1e-12)
        assert c.n_params == sum(pb[n].numel() for n in names)
        assert c.n_modified == sum(int((pt[n] != pb[n]).sum()) for n in names)
    assert wd.components["attn_qkv"].diff_frob == 0.0 and wd.components["norms"].n_modified == 0
    # per-neuron diff norms: sqrt(|dgate[n]|^2 + |dup[n]|^2 + |ddown[:, n]|^2), nonzero exactly at the edited neurons
    edited = {tuple(x) for x in t.meta["transplant_edits"]["neurons"]}
    nz = {(int(L), int(n)) for L, n in zip(*np.nonzero(wd.neuron_diff_norms))}
    assert nz == edited
    L, n = next(iter(edited))
    want = math.sqrt(sum(float(((wt - wb) ** 2).sum()) for wb, wt in (
        (b.adapter.w_gate(L)[n], t.adapter.w_gate(L)[n]), (b.adapter.w_up(L)[n], t.adapter.w_up(L)[n]),
        (b.adapter.w_down(L)[:, n], t.adapter.w_down(L)[:, n]))))
    assert math.isclose(wd.neuron_diff_norms[L, n], want, rel_tol=1e-12)
    # per layer: edited layers carry all the diff
    assert sum(ld.diff_frob ** 2 for ld in wd.layers) == pytest.approx(wd.total.diff_frob ** 2, rel=1e-12)
    sp = wd.components["mlp_down"].spectral
    assert sp["methods"] == ["exact"] and 1.0 <= sp["eff_rank_mean"] <= 128 and 0 < sp["top1_energy_mean"] <= 1
    assert json.dumps(wd.to_dict(), allow_nan=False)


def test_large_matrices_use_the_deterministic_randomized_spectrum():
    d = torch.randn(300, 400, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    a, b = T._spectral(d, seed=3), T._spectral(d, seed=3)
    assert a == b and a["method"] == "lowrank32" and a["eff_rank"] is None
    exact = torch.linalg.svdvals(d) ** 2
    exact = exact / exact.sum()
    assert a["top32_energy"] == pytest.approx(float(exact[:32].sum()), rel=0.05)
    assert a["top1_energy"] <= a["top8_energy"] <= a["top32_energy"] <= 1.0


@pytest.mark.parametrize("change", ["layers", "tie", "d_mlp"])
def test_mismatched_architectures_are_refused(change):
    b = tiny_model("qwen3")
    t = {"layers": lambda: tiny_model("qwen3", n_layers=3), "tie": lambda: tiny_model("qwen3", tie=False),
         "d_mlp": lambda: tiny_model("qwen3", d_mlp=96)}[change]()
    with pytest.raises(ValueError, match="differ"):
        T.summarize_weight_diff(b, t)
    with pytest.raises(ValueError, match="differ"):
        T.audit_transplant(b, t, **FAST)


# ============================================================================ patching
def test_patch_weights_restores_bit_for_bit_even_on_exceptions():
    h = tiny_model("qwen3", dtype="float64")
    sha, ptrs = T.full_weights_sha256(h), _ptrs(h)
    name = "model.layers.0.mlp.down_proj.weight"
    p = dict(h.model.named_parameters())[name]
    with T.patch_weights(h, {name: torch.zeros_like(p)}):
        assert float(dict(h.model.named_parameters())[name].abs().sum()) == 0.0
        assert T.full_weights_sha256(h) != sha
    assert T.full_weights_sha256(h) == sha and _ptrs(h) == ptrs
    with pytest.raises(RuntimeError, match="boom"):
        with T.patch_weights(h, {name: torch.ones_like(p)}, mode="add"):
            raise RuntimeError("boom")
    assert T.full_weights_sha256(h) == sha and _ptrs(h) == ptrs
    for bad, match in (({"no.such.weight": p}, "unknown parameter"), ({name: p[:3]}, "shape"),
                       ({name: torch.full_like(p, float("nan"))}, "not finite")):
        with pytest.raises(ValueError, match=match):
            with T.patch_weights(h, bad):
                pass
    with pytest.raises(ValueError, match="mode"):
        with T.patch_weights(h, {}, mode="mul"):
            pass
    assert T.full_weights_sha256(h) == sha and _ptrs(h) == ptrs
    h._cache["something"] = 1
    with T.patch_weights(h, {name: p}):
        assert "something" not in h._cache


def test_tied_embeddings_patched_once_and_counted_once():
    h = tiny_model("qwen3", dtype="float64")  # tie_word_embeddings=True
    assert h.adapter.tied
    emb = "model.embed_tokens.weight"
    names = dict(h.model.named_parameters(remove_duplicate=False))
    assert "lm_head.weight" in names and "lm_head.weight" not in T.classify_parameters(h)
    w0 = names[emb].detach().clone()
    sha = T.full_weights_sha256(h)
    delta = torch.full_like(w0, 0.5)
    with T.patch_weights(h, {emb: delta, "lm_head.weight": delta}, mode="add"):  # one storage: added once, not twice
        assert h.adapter.tied
        torch.testing.assert_close(h.adapter.embed().weight, w0 + 0.5, rtol=0, atol=0)
        assert h.adapter.lm_head().weight.data_ptr() == h.adapter.embed().weight.data_ptr()
    with pytest.raises(ValueError, match="tied"):
        with T.patch_weights(h, {emb: delta, "lm_head.weight": delta * 2}):
            pass
    assert T.full_weights_sha256(h) == sha and h.adapter.tied
    b, t = _same("qwen3")
    with torch.no_grad():
        t.adapter.embed().weight[5:9] += 0.3
    wd = T.summarize_weight_diff(b, t)
    assert wd.tied_embeddings and wd.components["embed_head"].n_params == h.vocab_size * h.d_model
    assert wd.components["embed_head"].n_modified == 4 * h.d_model
    r = T.audit_transplant(b, t, **FAST)
    assert r.restored and r.components["embed_head"].sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    assert r.components["embed_head"].necessity.kl_knockout == pytest.approx(1.0, abs=EXACT)


def test_frozen_references_survive_patching_the_reference_model():
    b, t = _pair()
    sc = T.TransplantScorer(b, t, PROMPTS, TEXTS)
    before = sc._ref_t(sc.hs_target[:5])
    emb = dict(t.model.named_parameters())["model.embed_tokens.weight"]
    with T.patch_weights(t, {"model.embed_tokens.weight": torch.zeros_like(emb),
                             "model.norm.weight": torch.full_like(t.adapter.final_norm().weight, 3.0)}):
        assert torch.equal(sc._ref_t(sc.hs_target[:5]), before)
        live = T._live_logprobs(t)(sc.hs_target[:5])
        assert not torch.allclose(live, before)


# ============================================================================ exact recoveries
def test_full_transplant_recovers_exactly_and_identical_checkpoints_are_clean():
    b, t = _pair()
    wd = T.summarize_weight_diff(b, t)
    union = set()
    for c in ("mlp_all", "attn_all", "norms", "embed_head", "other"):
        union |= set(wd.names(c))
    assert union == set(wd.buckets)
    sc = T.TransplantScorer(b, t, PROMPTS, TEXTS)
    pt = dict(T._unique_params(t))
    with T.patch_weights(b, {n: pt[n] for n in union}):
        s = sc.sufficiency(b)
    assert s.kl_recovery == pytest.approx(1.0, abs=EXACT) and s.top1_match_target == 1.0
    assert s.target_nll_recovery == pytest.approx(1.0, abs=EXACT)
    assert s.collateral_kl_base == pytest.approx(sc.collateral_reference_kl, abs=EXACT)
    r = T.audit_transplant(b, t, **FAST)
    assert r.sanity["full_transplant_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert r.sanity["full_revert_kl_knockout"] == pytest.approx(1.0, abs=EXACT)
    # identical checkpoints: every diff is zero, nothing divides by zero, nothing is NaN
    b2, t2 = _same("qwen3")
    r2 = T.audit_transplant(b2, t2, target_prompts=PROMPTS, base_texts=TEXTS, n_controls=2, k_fracs=(0.05,))
    assert r2.reference["kl_base_to_target"] == 0.0 and not r2.reference["recovery_defined"]
    assert r2.weight_diff.identical and any("identical" in w for w in r2.warnings)
    assert all(c.zero_diff and c.necessity.kl_knockout == 0.0 for c in r2.components.values())
    assert all(math.isfinite(c.sufficiency.kl_recovery) for c in r2.components.values())
    assert r2.recruitment.spearman_rho is None and r2.restored
    assert "nan" not in json.dumps(_strict_json(r2))


def test_gate_only_diff_is_attributed_to_the_gate_channel():
    b, t = _same("qwen3", n_layers=2)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for L in range(t.n_layers):
            w = t.adapter.w_gate(L)
            w += torch.randn(w.shape, generator=g, dtype=w.dtype) * 0.2
    r = T.audit_transplant(b, t, **{**FAST, "run_neuron_transplant": False})
    c = r.components
    assert c["mlp_gate"].sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    assert c["mlp_gate"].necessity.kl_knockout == pytest.approx(1.0, abs=EXACT)
    assert c["mlp_all"].sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    for ch in ("mlp_up", "mlp_down", "attn_all", "norms", "embed_head"):
        assert c[ch].zero_diff and c[ch].sufficiency.kl_recovery == 0.0 and c[ch].necessity.kl_knockout == 0.0
        assert c[ch].sufficiency.collateral_kl_base == 0.0
    assert r.reference["kl_base_to_target"] > 1e-3
    assert "unchanged" in r.norm_matched_channels["skipped"]
    assert r.restored


@pytest.mark.parametrize("family", ["qwen3", "gpt2"])
def test_localized_neuron_diff_beats_both_nulls(family):
    b, t = _same(family, n_layers=2, d_mlp=128)
    g = torch.Generator().manual_seed(11)
    moved = [(0, 3), (0, 77), (1, 10), (1, 101)]
    with torch.no_grad():
        for L, n in moved:
            for w in (t.adapter.w_gate(L), t.adapter.w_up(L)):  # canonical views: Conv1D writes go through .t()
                if w is not None:
                    w[n] += torch.randn(w.shape[1], generator=g, dtype=w.dtype) * 0.8
            wd_ = t.adapter.w_down(L)
            wd_[:, n] += torch.randn(wd_.shape[0], generator=g, dtype=wd_.dtype) * 0.8
    n_c = 9
    r = T.audit_transplant(b, t, target_prompts=PROMPTS, base_texts=TEXTS, n_controls=n_c, k_fracs=(4 / 256,),
                           run_recruitment=False, run_depth_quartiles=False)
    nt = r.neuron_transplants[0]
    assert nt.k == 4 and nt.k_per_layer == [2, 2]
    assert nt.kl_recovery == pytest.approx(1.0, abs=EXACT)
    assert nt.frob_fraction_of_mlp == pytest.approx(1.0, abs=1e-12)
    assert nt.p_random_subset == pytest.approx(1 / (1 + n_c)) and nt.rank_random_subset == 1
    assert nt.p_permuted_index == pytest.approx(1 / (1 + n_c)) and nt.rank_permuted_index == 1
    assert all(x == pytest.approx(0.0, abs=EXACT) for x in nt.random_subset_kl_recovery)  # unmoved neurons: no diff
    assert max(nt.permuted_index_kl_recovery) < 1.0 - 1e-6
    assert r.components["mlp_all"].sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    if family == "gpt2":
        assert "mlp_gate" not in r.components and "non-gated" in r.norm_matched_channels["skipped"]
    assert r.restored


def test_permuted_index_null_keeps_the_exact_diff_norms():
    b, t = _pair()
    wd = T.summarize_weight_diff(b, t)
    pb, pt = dict(T._unique_params(b)), dict(T._unique_params(t))
    ch = T._mlp_channels(b)
    L, n = t.meta["transplant_edits"]["neurons"][0]
    m = (n + 5) % b.d_mlp
    patched = T._neuron_patches(pb, pt, ch, {L: np.array([m])}, {L: np.array([n])})
    # the moved delta, measured against Base, has neuron n's exact norm and sits at index m
    d2 = 0.0
    for name, axis in ch[L].values():
        d = patched[name].double() - pb[name].double()
        assert float(d.index_select(axis, torch.tensor([m])).abs().sum()) > 0
        others = [i for i in range(b.d_mlp) if i != m]
        assert float(d.index_select(axis, torch.tensor(others)).abs().sum()) == 0.0
        d2 += float((d ** 2).sum())
    assert math.isclose(math.sqrt(d2), wd.neuron_diff_norms[L, n], rel_tol=1e-12)


def test_norm_matched_channels_share_one_frobenius_norm():
    b, t = _pair()
    r = T.audit_transplant(b, t, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    nmc = r.norm_matched_channels
    f_min = nmc["f_min"]
    assert f_min == min(nmc["diff_frob"].values()) > 0
    for c in ("mlp_gate", "mlp_up", "mlp_down"):
        row = nmc["channels"][c]
        assert row["diff_frob"] == pytest.approx(f_min, rel=1e-12)
        assert row["scale"] == pytest.approx(f_min / nmc["diff_frob"][c], rel=1e-15) and row["scale"] <= 1.0
        assert math.isfinite(row["sufficiency"]["kl_recovery"]) and math.isfinite(row["necessity"]["kl_knockout"])
    assert sum(nmc["channels"][c]["scale"] == 1.0 for c in nmc["channels"]) >= 1


@pytest.mark.parametrize("family", ["qwen3", "gemma2", "gpt2"])
def test_audit_runs_across_families(family):
    b, t = _pair(family, n_layers=4)
    r = T.audit_transplant(b, t, target_prompts=PROMPTS, base_texts=TEXTS, n_controls=2, k_fracs=(0.02, 0.1),
                           recruitment_passages=4)
    d = _strict_json(r)
    assert r.restored and d["integrity"]["base_sha256_before"] == d["integrity"]["base_sha256_after"]
    assert r.sanity["full_transplant_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert r.sanity["full_revert_kl_knockout"] == pytest.approx(1.0, abs=EXACT)
    assert [q["quartile"] for q in d["depth_quartiles"]] == ["Q1", "Q2", "Q3", "Q4"]
    assert all(len(q["layer_diff_frob"]) == len(q["layers"]) == 1 for q in d["depth_quartiles"])
    assert len(d["neuron_transplants"]) == 2 and d["recruitment"]["n_passages"] == 4
    assert d["settings"]["p_floor"] == pytest.approx(1 / 3)
    assert ("mlp_gate" in r.components) == (family != "gpt2")
    if family == "gpt2":
        assert "non-gated" in r.norm_matched_channels["skipped"]
    else:
        assert "channels" in r.norm_matched_channels
    for c in r.components.values():
        assert math.isfinite(c.sufficiency.kl_recovery) and c.efficiency == pytest.approx(
            c.sufficiency.kl_recovery / max(c.rel_frob, 1e-12))
    assert "Exploratory" in r.caveat and "1/(1+2)" in r.caveat


def test_chunked_unembedding_parity():
    b, t = _pair()
    a = T.TransplantScorer(b, t, PROMPTS, TEXTS, chunk_rows=4)
    z = T.TransplantScorer(b, t, PROMPTS, TEXTS, chunk_rows=10_000)
    for k, v in a.reference().items():
        assert v == pytest.approx(z.reference()[k], abs=1e-12), k
    wd = T.summarize_weight_diff(b, t)
    pt = dict(T._unique_params(t))
    with T.patch_weights(b, {n: pt[n] for n in wd.names("mlp_up")}):
        ra, rz = a.raw(b), z.raw(b)
    for k in ra:
        assert ra[k] == pytest.approx(rz[k], abs=1e-12), k
    with pytest.raises(ValueError, match="chunk_rows"):
        T.TransplantScorer(b, t, PROMPTS, TEXTS, chunk_rows=0)


# ============================================================================ statistics helpers
def test_spearman_and_depth_quartiles():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([5.0, 6.0, 7.0, 8.0, 7.0])
    ry = np.array([1.0, 2.0, 3.5, 5.0, 3.5])
    assert T.spearman_rho(x, y) == pytest.approx(float(np.corrcoef(np.arange(1, 6), ry)[0, 1]), abs=1e-15)
    assert T.spearman_rho(x, -x) == pytest.approx(-1.0) and T.spearman_rho(x, np.ones(5)) is None
    assert T.spearman_rho([1, 2], [2, 1]) is None
    assert T.depth_quartiles(1) == [[0]] and T.depth_quartiles(3) == [[0], [1], [2]]
    assert T.depth_quartiles(7) == [[0, 1], [2, 3], [4, 5], [6]]
    q28 = T.depth_quartiles(28)
    assert [len(q) for q in q28] == [7, 7, 7, 7] and sum(q28, []) == list(range(28))


def test_recruitment_and_argument_checks():
    b, t = _pair(n_layers=4)
    r = T.audit_transplant(b, t, target_prompts=PROMPTS, base_texts=TEXTS, n_controls=2, k_fracs=(0.05,),
                           run_necessity=False, recruitment_passages=6)
    rec = r.recruitment
    assert rec.n_passages == 6 and rec.n_tokens > 0 and rec.n_top1pct >= 1
    assert rec.spearman_rho is not None and -1 <= rec.spearman_rho <= 1
    assert rec.spearman_rho_quartiles["Q1"] is None  # layer 0 has no moved neuron: constant diff norms
    assert 0 <= rec.median_base_peak_percentile_top1pct <= 100
    assert all(c.necessity is None for c in r.components.values())
    for bad in ({"k_fracs": (0.0,)}, {"k_fracs": (1.5,)}, {"k_fracs": ()}, {"n_controls": 0},
                {"target_prompts": [" "]}, {"base_texts": []}, {"chunk_rows": 0}):
        with pytest.raises(ValueError):
            T.audit_transplant(b, t, **{**FAST, **bad})
    assert T.full_weights_sha256(b) == r.integrity["base_sha256_after"]


def test_public_exports():
    for name in ("audit_transplant", "summarize_weight_diff", "patch_weights", "full_weights_sha256",
                 "TransplantAuditResult", "WeightDiffSummary", "tiny_transplant_pair"):
        assert name in assay.__all__ and getattr(assay, name) is not None
    assert T.COMPONENTS == ("mlp_gate", "mlp_up", "mlp_down", "mlp_all", "attn_qkv", "attn_o", "attn_all", "norms",
                            "embed_head")


# ============================================================================ CLI
def _bytes_to_unicode() -> dict[int, str]:
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    cs = bs[:]
    n = 0
    for x in range(256):
        if x not in bs:
            bs.append(x)
            cs.append(256 + n)
            n += 1
    return dict(sorted(zip(bs, map(chr, cs))))


def _tok_dir(tmp_path: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for x, ch in _bytes_to_unicode().items():
        vocab[ch] = x + 4
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<unk>")
    d = tmp_path / "tok"
    fast.save_pretrained(d)
    return d


def _ckpts(tmp_path: Path) -> tuple[Path, Path, Path]:
    b, t = tiny_transplant_pair("qwen3", n_layers=2)
    db, dt = tmp_path / "base", tmp_path / "target"
    b.model.save_pretrained(db)
    t.model.save_pretrained(dt)
    return db, dt, _tok_dir(tmp_path)


def _lora(tmp_path: Path) -> Path:
    d = tmp_path / "lora"
    d.mkdir()
    g = torch.Generator().manual_seed(0)
    q, dn = "base_model.model.model.layers.0.self_attn.q_proj", "base_model.model.model.layers.1.mlp.down_proj"
    tensors = {f"{q}.lora_A.weight": torch.randn(4, 64, generator=g) * 0.3,
               f"{q}.lora_B.weight": torch.randn(64, 4, generator=g) * 0.3,
               f"{dn}.lora_A.weight": torch.randn(4, 128, generator=g) * 0.3,
               f"{dn}.lora_B.weight": torch.randn(64, 4, generator=g) * 0.3}
    cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "down_proj"], "bias": "none",
           "fan_in_fan_out": False, "use_rslora": False}
    (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(d / "adapter_model.safetensors"))
    return d


CLI_FAST = ["--n-controls", "2", "--k-fracs", "0.02,0.1", "--prompt", "User: Who are you?\nAssistant:",
            "--base-text", "The river rose over its banks today."]


def _run(capsys, argv, code=0):
    got = cli.main(argv)
    out = capsys.readouterr()
    assert got == code, out.err
    assert "Traceback" not in out.err
    return out


def test_cli_tiny_json_and_text(capsys, tmp_path):
    out_path = tmp_path / "t.json"
    d = json.loads(_run(capsys, ["transplant", "--tiny", "--json", "--out", str(out_path), *CLI_FAST]).out)
    for key in ("reference", "sanity", "weight_diff", "components", "norm_matched_channels", "depth_quartiles",
                "neuron_transplants", "recruitment", "integrity", "settings", "caveat"):
        assert key in d, key
    assert d["integrity"]["base_restored_bit_for_bit"] and d["integrity"]["target_restored_bit_for_bit"]
    assert d["settings"]["k_fracs"] == [0.02, 0.1] and d["settings"]["n_controls"] == 2
    assert abs(d["sanity"]["full_transplant_kl_recovery"] - 1.0) < 1e-5
    assert json.loads(out_path.read_text(encoding="utf-8")) == d
    text = _run(capsys, ["transplant", "--tiny", "--no-necessity", "--no-recruitment", *CLI_FAST]).out
    for s in ("Components", "Norm-matched SwiGLU channels", "Depth quartiles", "Top-k% neuron transplants",
              "p_rnd", "p_perm", "Weights restored bit for bit: base YES, target YES", "Exploratory"):
        assert s in text, s
    text = _run(capsys, ["transplant", "--tiny", "--no-neurons", "--no-quartiles", *CLI_FAST]).out
    assert "Recruitment" in text and "Top-k%" not in text and "Depth quartiles" not in text
    # Optional --layer-profile, --procrustes, and --synergy flags
    d_ext = json.loads(
        _run(
            capsys,
            [
                "transplant", "--tiny", "--json", "--layer-profile", "--procrustes", "--synergy",
                "--no-neurons", "--no-quartiles", "--no-recruitment", *CLI_FAST,
            ],
        ).out
    )
    assert len(d_ext["layer_profile"]) == d_ext["n_layers"]
    assert d_ext["component_synergy"]["joint_components"] == ["attn_all", "mlp_all"]
    assert len(d_ext["procrustes"]["layers"]) == d_ext["n_layers"]
    assert d_ext["settings"]["run_layer_profile"] and d_ext["settings"]["run_procrustes"]
    assert d_ext["settings"]["run_component_synergy"]
    assert d_ext["integrity"]["base_restored_bit_for_bit"] and d_ext["integrity"]["target_restored_bit_for_bit"]
    text_ext = _run(
        capsys,
        [
            "transplant", "--tiny", "--layer-profile", "--procrustes", "--synergy",
            "--no-necessity", "--no-neurons", "--no-quartiles", "--no-recruitment", *CLI_FAST,
        ],
    ).out
    for heading in ("Component synergy", "Per-layer transplant profile", "Procrustes residual geometry"):
        assert heading in text_ext, heading


def test_cli_target_and_adapter_checkpoints(capsys, tmp_path):
    db, dt, tok = _ckpts(tmp_path)
    capsys.readouterr()  # drop save_pretrained's progress bar
    common = ["--model", str(db), "--tokenizer", str(tok), "--dtype", "float64", "--json", *CLI_FAST]
    d = json.loads(_run(capsys, ["transplant", "--target", str(dt), *common]).out)
    assert d["weight_diff"]["total"]["n_modified"] > 0 and d["model_target"] == str(dt)
    assert abs(d["sanity"]["full_transplant_kl_recovery"] - 1.0) < 1e-10
    assert d["integrity"]["target_restored_bit_for_bit"]
    lora = _lora(tmp_path)
    d = json.loads(_run(capsys, ["transplant", "--adapter", str(lora), *common]).out)
    changed = {p["bucket"] for p in d["weight_diff"]["parameters"] if p["n_modified"]}
    assert changed == {"attn_qkv", "mlp_down"}
    assert d["components"]["mlp_gate"]["zero_diff"] and not d["components"]["attn_qkv"]["zero_diff"]
    assert abs(d["sanity"]["full_transplant_kl_recovery"] - 1.0) < 1e-10


def test_cli_refuses_hostile_and_ambiguous_targets(capsys, tmp_path):
    db, dt, tok = _ckpts(tmp_path)
    capsys.readouterr()
    base = ["transplant", "--model", str(db), "--tokenizer", str(tok), *CLI_FAST]
    pick = tmp_path / "pickled"
    pick.mkdir()
    (pick / "config.json").write_text((dt / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (pick / "pytorch_model.bin").write_bytes(b"not really a pickle")
    for extra, match in ((["--target", "https://evil.com/a/b"], "arbitrary URLs"),
                         (["--target", "https://huggingface.co.evil.com/a/b"], "arbitrary URLs"),
                         (["--target", str(pick)], "pickled"),
                         (["--target", str(dt / "model.safetensors")], "single file"),
                         (["--target", "../no-such-target-dir"], "does not exist"),
                         (["--target", str(dt), "--adapter", str(dt)], "exactly one"),
                         ([], "exactly one"),
                         (["--target", str(dt), "--k-fracs", "0,0.5"], "(0, 1]"),
                         (["--adapter", "https://evil.com/x/y"], "arbitrary URLs"),
                         (["--target", str(dt), "--target-tokenizer", "https://evil.com/t/k"], "arbitrary URLs"),
                         (["--adapter", str(dt), "--target-revision", "main"], "--target-revision needs --target")):
        err = _run(capsys, [*base, *extra], code=2).err
        assert match in err and err.startswith("assay transplant:"), (extra, err)
    assert _run(capsys, ["transplant", "--tiny", "--target", str(dt)], code=2).err
    assert _run(capsys, [*base, "--target", str(dt), "--n-controls", "0"], code=2).err


# ============================================================================ looped transformers (Ouro)
def _tiny_ouro(seed: int = 0, *, total_ut_steps: int = 3, d_model: int = 32, d_mlp: int = 64, vocab: int = 260):
    """Minimal self-contained Ouro-style looped causal LM (2 physical layers x total_ut_steps passes)."""
    from types import SimpleNamespace

    from torch import nn

    g = torch.Generator().manual_seed(seed)

    def _lin(i: int, o: int, scale: float = 0.25) -> nn.Linear:
        m = nn.Linear(i, o, bias=False, dtype=torch.float64)
        with torch.no_grad():
            m.weight.copy_(torch.randn(o, i, generator=g, dtype=torch.float64) * scale)
        return m

    class _RMS(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.weight * x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = (_lin(d_model, d_model) for _ in range(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            t = x.shape[1]
            sc = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(mask, float("-inf"))
            return self.o_proj(torch.softmax(sc, -1) @ v)

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = _lin(d_model, d_mlp), _lin(d_model, d_mlp), _lin(d_mlp, d_model)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = _Attn(), _MLP()
            self.input_layernorm, self.input_layernorm_2 = _RMS(d_model), _RMS(d_model)
            self.post_attention_layernorm, self.post_attention_layernorm_2 = _RMS(d_model), _RMS(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.input_layernorm_2(self.self_attn(self.input_layernorm(x)))
            x = x + self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(x)))
            return x

    class _OuroInner(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.embed_tokens = nn.Embedding(vocab, d_model, dtype=torch.float64)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.randn(vocab, d_model, generator=g, dtype=torch.float64) * 0.3)
            self.layers = nn.ModuleList([_Layer(), _Layer()])
            self.norm = _RMS(d_model)
            self.early_exit_gate = _lin(d_model, 1)

        def forward(self, input_ids: torch.Tensor):
            h = self.embed_tokens(input_ids)
            hs_list, gates = [], []
            for _ in range(self.config.total_ut_steps):
                for layer in self.layers:
                    h = layer(h)
                h = self.norm(h)
                hs_list.append(h)
                gates.append(self.early_exit_gate(h))
            return h, hs_list, gates

    class OuroForCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="ouro", total_ut_steps=total_ut_steps, vocab_size=vocab,
                                          hidden_size=d_model)
            self.model = _OuroInner(self.config)
            self.lm_head = _lin(d_model, vocab)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, exit_at_step=None, **kw):
            h, hs_list, _ = self.model(input_ids)
            sel_h = hs_list[exit_at_step] if exit_at_step is not None else h
            return SimpleNamespace(logits=self.lm_head(sel_h))

    tok = tiny_model("qwen3", vocab_size=vocab).tokenizer
    return assay.wrap_model(OuroForCausalLM().eval(), tok, name=f"tiny-ouro-{seed}")


def test_looped_transformer_multi_pass_capture_and_ut_step():
    from assay.core.engine import ConditionRunner, forward_selected, prefix_layer_cache

    hb = _tiny_ouro(seed=0, total_ut_steps=3)
    ht = _tiny_ouro(seed=0, total_ut_steps=3)
    assert hb.family == "ouro" and hb.adapter.loop_steps == 3 and hb.adapter.has_post_mlp_norm
    buckets = T.classify_parameters(hb)
    assert buckets["model.early_exit_gate.weight"] == ("other", None)
    assert buckets["model.layers.0.post_attention_layernorm_2.weight"] == ("norms", 0)

    # Exact per-pass logit parity for ut_step=1, 2, 3 and default (None -> 3)
    inp = hb.model_inputs(PROMPTS)
    sel = inp["attention_mask"].bool().cpu()
    for step in (1, 2, 3):
        got, _ = forward_selected(hb, inp, sel, ut_step=step)
        want = hb.model(**inp, exit_at_step=step - 1).logits[sel].cpu()
        torch.testing.assert_close(got[0], want, rtol=1e-12, atol=1e-12)
    got_def, _ = forward_selected(hb, inp, sel)
    want_last = hb.model(**inp).logits[sel].cpu()
    torch.testing.assert_close(got_def[0], want_last, rtol=1e-12, atol=1e-12)
    # Pass 1 and Pass 3 must genuinely differ (not aborting on pass 1)
    p1, _ = forward_selected(hb, inp, sel, ut_step=1)
    assert float((p1[0] - got_def[0]).abs().max()) > 1e-3

    # Prefix caching is refused on looped models; ConditionRunner automatically disables it
    with pytest.raises(ValueError, match="looped"):
        prefix_layer_cache(hb, PROMPTS, min_layer=1)
    runner = ConditionRunner(hb, PROMPTS, sel, layers=[1])
    assert runner.cached is None
    torch.testing.assert_close(runner.clean, want_last, rtol=1e-12, atol=1e-12)

    # Mismatched loop_steps and out-of-range ut_step are refused
    h2 = _tiny_ouro(seed=0, total_ut_steps=2)
    with pytest.raises(ValueError, match="loop_steps"):
        T.check_compatible(hb, h2)
    with pytest.raises(ValueError, match="ut_step"):
        T.audit_transplant(hb, ht, ut_step=4, **FAST)

    # Perturb Target MLP + attention + early_exit_gate, then audit Pass 1 and Pass 3
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for L in range(ht.n_layers):
            wg = ht.adapter.w_gate(L)
            wg[:] += torch.randn(wg.shape, generator=g, dtype=torch.float64) * 0.15
            wd_ = ht.adapter.w_down(L)
            wd_[:] += torch.randn(wd_.shape, generator=g, dtype=torch.float64) * 0.15
            ht.adapter.layer(L).self_attn.o_proj.weight[:] += torch.randn(
                ht.d_model, ht.d_model, generator=g, dtype=torch.float64) * 0.15
        ht.model.model.early_exit_gate.weight[:] += 0.5

    r1 = T.audit_transplant(hb, ht, ut_step=1, **{**FAST, "run_recruitment": True, "recruitment_passages": 4})
    r3 = T.audit_transplant(hb, ht, **{**FAST, "run_recruitment": True, "recruitment_passages": 4})
    assert r1.settings["loop_steps"] == 3 and r1.settings["ut_step"] == 1
    assert r3.settings["loop_steps"] == 3 and r3.settings["ut_step"] == 3
    assert r1.sanity["full_transplant_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert r3.sanity["full_transplant_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert r3.sanity["full_revert_kl_knockout"] == pytest.approx(1.0, abs=EXACT)
    assert r3.restored and "other" in r3.components
    assert any("looped model" in w for w in r3.warnings)
    assert r1.reference["kl_base_to_target"] != pytest.approx(r3.reference["kl_base_to_target"], rel=1e-3)
    # _base_peaks on 3-pass model must be >= 1-pass peaks (sees all 3 passes, never stops at pass 1)
    peaks3, _ = T._base_peaks(hb, TEXTS)
    hb.model.config.total_ut_steps = 1
    peaks1, _ = T._base_peaks(hb, TEXTS)
    hb.model.config.total_ut_steps = 3
    assert bool((peaks3 >= peaks1 - 1e-12).all()) and float((peaks3 - peaks1).max()) > 1e-4

    # Single-pass instruments must explicitly refuse looped models instead of silently stopping on pass 1
    from assay.analysis import audit as audit_mod
    from assay.analysis import causal as causal_mod
    from assay.analysis import interactions as ix_mod
    from assay.core import hooks as hooks_mod

    with pytest.raises(ValueError, match="looped"):
        hooks_mod.record(hb, PROMPTS, layers=[0])
    with pytest.raises(ValueError, match="looped"):
        causal_mod._final_hidden(hb, inp, sel, [])
    with pytest.raises(ValueError, match="looped"):
        ix_mod._sel_logits(hb, inp, sel, [])
    with pytest.raises(ValueError, match="looped"):
        audit_mod._capture(hb, PROMPTS, layers=[0])


def test_dtype_mismatch_refused_and_bf16_norm_matched_reports_realised():
    b32 = tiny_model("qwen3", n_layers=2, dtype="float32")
    t16 = tiny_model("qwen3", n_layers=2, dtype="bfloat16")
    with pytest.raises(ValueError, match="dtypes differ"):
        T.audit_transplant(b32, t16, **FAST)
    r_ok = T.audit_transplant(b32, t16, allow_dtype_mismatch=True, **{**FAST, "run_neuron_transplant": False})
    assert any("cast to the patched model's dtype" in w for w in r_ok.warnings)

    # bfloat16 1-ulp diffs on up/down with a 10x larger gate diff: scaling rounds up/down below bf16 precision
    bb = tiny_model("qwen3", n_layers=2, dtype="bfloat16")
    tb = tiny_model("qwen3", n_layers=2, dtype="bfloat16")
    with torch.no_grad():
        for L in range(bb.n_layers):
            bb.adapter.w_gate(L).fill_(1.0)
            tb.adapter.w_gate(L).fill_(1.0 + 1.0 / 128.0)  # 1 ulp in bf16 around 1.0 -> smallest diff
            bb.adapter.w_up(L).fill_(1.0)
            tb.adapter.w_up(L).fill_(1.0 + 4.0 / 128.0)    # 4 ulps -> scale 0.25 -> rounds cleanly or drifts
            bb.adapter.w_down(L).fill_(2.0)
            tb.adapter.w_down(L).fill_(2.0 + 2.0 / 128.0)  # 1 ulp at 2.0, scaled < 0.5 ulp -> rounds to 0
    rb = T.audit_transplant(bb, tb, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    nmc = rb.norm_matched_channels
    assert "realised_diff_frob" in nmc
    assert nmc["channels"]["mlp_down"]["diff_frob"] == nmc["realised_diff_frob"]["mlp_down"]
    assert nmc["realised_diff_frob"]["mlp_down"] < nmc["f_min"] * 0.99
    assert any("realised post-cast" in w for w in rb.warnings)


def test_clone_rounded_bf16_and_bf16_grid_diff_diagnostic():
    base = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    sha0 = T.full_weights_sha256(base)
    assert base.adapter.tied

    # Rounding-only control preserves tied storage and leaves Base immutable
    rounded = T.clone_rounded_bf16(base)
    assert T.full_weights_sha256(base) == sha0
    assert rounded.adapter.tied and rounded.name == f"{base.name}#bf16_round"
    assert rounded.adapter.lm_head().weight.data_ptr() == rounded.adapter.embed().weight.data_ptr()
    assert rounded.dtype == torch.float32

    # Diagnostic flags pure bf16 rounding accurately
    diag_rnd = T.bf16_grid_diff_diagnostic(base, rounded)
    assert json.loads(json.dumps(diag_rnd, allow_nan=False)) == diag_rnd
    assert diag_rnd["diff_frob"] > 0.0
    assert diag_rnd["bf16_rounded_diff_frob"] == pytest.approx(0.0, abs=1e-12)
    assert diag_rnd["target_on_bf16_grid_frac"] == 1.0
    assert diag_rnd["base_on_bf16_grid_frac"] < 0.5
    assert diag_rnd["mostly_bf16_rounding"] is True

    # Genuine large diff survives bf16 rounding cleanly
    b2, t2 = tiny_transplant_pair("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    diag_real = T.bf16_grid_diff_diagnostic(b2, t2)
    assert diag_real["diff_surviving_bf16_ratio"] > 0.95
    assert diag_real["mostly_bf16_rounding"] is False
    assert "mlp_down" in diag_real["per_component"]


def test_per_prompt_kl_vectors_and_bootstrap_ci95():
    b, t = _pair()
    r = T.audit_transplant(b, t, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    ref = r.reference
    assert len(ref["prompt_kl_base_to_target"]) == len(PROMPTS)
    # Zero-diff component gets exact degenerate (0, 0) recovery CI and (0, 0) knockout CI
    norms = r.components["norms"]
    assert norms.sufficiency.kl_recovery_ci95 == (0.0, 0.0)
    assert norms.necessity.kl_knockout_ci95 == (0.0, 0.0)
    # Active component has valid ordered CI containing point estimate
    mlp = r.components["mlp_all"]
    assert len(mlp.sufficiency.prompt_kl_to_target) == len(PROMPTS)
    assert len(mlp.sufficiency.prompt_kl_recovery) == len(PROMPTS)
    lo, hi = mlp.sufficiency.kl_recovery_ci95
    assert lo <= mlp.sufficiency.kl_recovery <= hi
    n_lo, n_hi = mlp.necessity.kl_knockout_ci95
    assert n_lo <= mlp.necessity.kl_knockout <= n_hi
    # Identical models -> undefined recovery -> CI is None
    b0, t0 = _same("qwen3")
    r0 = T.audit_transplant(b0, t0, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    assert r0.components["mlp_all"].sufficiency.kl_recovery_ci95 is None
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False)) == r.to_dict()


def test_neuron_transplants_holm_bonferroni_adjusted_p_values():
    from assay.core.stats import holm_bonferroni

    b, t = _pair()
    r = T.audit_transplant(
        b,
        t,
        target_prompts=PROMPTS,
        base_texts=TEXTS,
        k_fracs=(0.01, 0.05, 0.25),
        n_controls=3,
        run_necessity=False,
        run_depth_quartiles=False,
        run_recruitment=False,
    )
    nts = r.neuron_transplants
    assert len(nts) == 3
    want_rnd = holm_bonferroni([nt.p_random_subset for nt in nts])
    want_perm = holm_bonferroni([nt.p_permuted_index for nt in nts])
    assert [nt.p_random_subset_holm for nt in nts] == pytest.approx(want_rnd, abs=1e-15)
    assert [nt.p_permuted_index_holm for nt in nts] == pytest.approx(want_perm, abs=1e-15)
    for nt in nts:
        assert nt.p_random_subset <= nt.p_random_subset_holm <= 1.0
        assert nt.p_permuted_index <= nt.p_permuted_index_holm <= 1.0
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False)) == r.to_dict()


def test_sufficiency_js_divergence_and_collateral_ratio():
    b, t = _pair()
    sc = T.TransplantScorer(b, t, PROMPTS, TEXTS)
    assert 0.0 < sc.js_base_to_target <= math.log(2.0)
    # Full transplant -> js_to_target == 0, js_recovery == 1, collateral_ratio == 1
    pt = dict(T._unique_params(t))
    with T.patch_weights(b, pt):
        s_full = sc.sufficiency(b, collateral=True)
    assert s_full.js_to_target == pytest.approx(0.0, abs=EXACT)
    assert s_full.js_recovery == pytest.approx(1.0, abs=EXACT)
    assert s_full.collateral_ratio == pytest.approx(1.0, abs=EXACT)
    # Zero-diff component -> js_recovery == 0, collateral_ratio == 0
    r = T.audit_transplant(b, t, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    z = r.components["norms"].sufficiency
    assert z.js_to_target == pytest.approx(sc.js_base_to_target, abs=EXACT)
    assert z.js_recovery == pytest.approx(0.0, abs=EXACT)
    assert z.collateral_ratio == pytest.approx(0.0, abs=EXACT)
    # Active component has bounded JS and exact collateral ratio
    m = r.components["mlp_all"].sufficiency
    assert 0.0 <= m.js_to_target <= math.log(2.0)
    assert m.collateral_ratio == pytest.approx(m.collateral_kl_base / sc.collateral_reference_kl, rel=1e-12)


def test_per_layer_transplant_profile():
    b, t = _pair(n_layers=3)  # only middle layer 1 is edited
    r_off = T.audit_transplant(b, t, **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False})
    assert r_off.layer_profile is None and r_off.settings["run_layer_profile"] is False

    r_on = T.audit_transplant(
        b,
        t,
        **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False, "run_layer_profile": True},
    )
    lp = r_on.layer_profile
    assert lp is not None and len(lp) == 3 and [row.layer for row in lp] == [0, 1, 2]
    assert lp[0].zero_diff and lp[0].sufficiency.kl_recovery == 0.0 and lp[0].necessity.kl_knockout == 0.0
    assert lp[2].zero_diff and lp[2].sufficiency.kl_recovery == 0.0
    assert not lp[1].zero_diff
    assert lp[1].sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    assert lp[1].necessity.kl_knockout == pytest.approx(1.0, abs=EXACT)
    assert r_on.restored
    d = _strict_json(r_on)
    assert len(d["layer_profile"]) == 3 and d["settings"]["run_layer_profile"] is True


def test_component_synergy_joint_attn_plus_mlp():
    b, t = _pair(n_layers=3)
    r = T.audit_transplant(
        b,
        t,
        **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False, "run_component_synergy": True},
    )
    syn = r.component_synergy
    assert syn is not None and syn.joint_components == ["attn_all", "mlp_all"]
    # tiny_transplant_pair edits ONLY mlp + attn_o -> joint attn_all + mlp_all recovers 1.0 exactly
    assert syn.joint_sufficiency.kl_recovery == pytest.approx(1.0, abs=EXACT)
    assert syn.joint_necessity.kl_knockout == pytest.approx(1.0, abs=EXACT)
    assert syn.attn_kl_recovery == pytest.approx(r.components["attn_all"].sufficiency.kl_recovery, abs=1e-15)
    assert syn.mlp_kl_recovery == pytest.approx(r.components["mlp_all"].sufficiency.kl_recovery, abs=1e-15)
    assert syn.additive_sum_kl_recovery == pytest.approx(syn.attn_kl_recovery + syn.mlp_kl_recovery, abs=1e-15)
    assert syn.synergy_gap == pytest.approx(syn.joint_sufficiency.kl_recovery - syn.additive_sum_kl_recovery, abs=1e-15)
    assert syn.synergy_ratio == pytest.approx(syn.joint_sufficiency.kl_recovery / syn.additive_sum_kl_recovery, rel=1e-12)
    assert r.restored
    d = _strict_json(r)
    assert d["component_synergy"]["joint_components"] == ["attn_all", "mlp_all"]
    assert d["settings"]["run_component_synergy"] is True


def test_audit_transplant_with_procrustes_geometry():
    b, t = _pair(n_layers=3, d_model=32, d_mlp=64)
    r = T.audit_transplant(
        b,
        t,
        **{
            **FAST,
            "run_neuron_transplant": False,
            "run_depth_quartiles": False,
            "run_necessity": False,
            "run_procrustes": True,
            "procrustes_permutations": 3,
        },
    )
    assert r.procrustes is not None
    assert len(r.procrustes.layers) == 3
    assert r.procrustes.layers[0].eval.heldout_r_rot is None
    assert r.procrustes.layers[1].eval.heldout_r_rot is not None
    assert r.restored
    d = _strict_json(r)
    assert d["settings"]["run_procrustes"] is True and len(d["procrustes"]["layers"]) == 3
    assert d["settings"]["procrustes_layers"] is None

    # Subset procrustes_layers evaluates and Holm-adjusts strictly over the requested layers
    r_sub = T.audit_transplant(
        b,
        t,
        **{
            **FAST,
            "run_neuron_transplant": False,
            "run_depth_quartiles": False,
            "run_necessity": False,
            "run_procrustes": True,
            "procrustes_permutations": 3,
            "procrustes_layers": [0, 2, 0],
        },
    )
    assert r_sub.procrustes is not None
    assert [lp.layer for lp in r_sub.procrustes.layers] == [0, 2]
    assert r_sub.settings["procrustes_layers"] == [0, 2]
    assert r_sub.procrustes.layers[0].eval.heldout_r_rot is None
    assert r_sub.procrustes.layers[1].layer == 2 and r_sub.procrustes.layers[1].eval.heldout_r_rot is not None
    assert r_sub.restored
    for bad_layers, err_cls in (([], ValueError), ([99], ValueError), ([-1], ValueError), ([True], ValueError), ("0", TypeError)):
        with pytest.raises(err_cls):
            T.audit_transplant(b, t, **{**FAST, "run_procrustes": True, "procrustes_layers": bad_layers})

    # Custom compact procrustes_train_texts and procrustes_test_texts forward cleanly and match direct profile
    from assay.analysis.procrustes import layerwise_procrustes_profile

    custom_tr = ["Alpha beta gamma delta.", "Epsilon zeta eta theta."]
    custom_te = ["Iota kappa lambda mu.", "Nu xi omicron pi.", "Rho sigma tau upsilon."]
    r_custom = T.audit_transplant(
        b,
        t,
        **{
            **FAST,
            "run_neuron_transplant": False,
            "run_depth_quartiles": False,
            "run_necessity": False,
            "run_procrustes": True,
            "procrustes_permutations": 4,
            "procrustes_layers": [1, 2],
            "procrustes_train_texts": custom_tr,
            "procrustes_test_texts": custom_te,
        },
    )
    direct_prof = layerwise_procrustes_profile(
        b,
        t,
        train_texts=custom_tr,
        test_texts=custom_te,
        layers=[1, 2],
        n_permutations=4,
        seed=FAST.get("seed", 0),
    )
    assert r_custom.procrustes is not None
    assert r_custom.procrustes.n_train_passages == 2 and r_custom.procrustes.n_test_passages == 3
    assert r_custom.procrustes.to_dict() == direct_prof.to_dict()
    with pytest.raises(TypeError, match="procrustes_train_texts"):
        T.audit_transplant(b, t, **{**FAST, "run_procrustes": True, "procrustes_train_texts": "bare-string"})
    with pytest.raises(TypeError, match="procrustes_test_texts"):
        T.audit_transplant(b, t, **{**FAST, "run_procrustes": True, "procrustes_test_texts": "bare-string"})


def test_domain_sliced_scoring_with_prompt_domains():
    b, t = _pair()
    domains = ["identity", "creative", "math"]
    sc = T.TransplantScorer(b, t, PROMPTS, TEXTS, prompt_domains=domains)
    assert set(sc.domain_kl_base_to_target) == {"creative", "identity", "math"}
    # Full transplant recovers 1.0 in every single domain
    pt = dict(T._unique_params(t))
    with T.patch_weights(b, pt):
        s_full = sc.sufficiency(b, collateral=False)
    for dom in domains:
        assert s_full.domain_scores[dom]["n_prompts"] == 1
        assert s_full.domain_scores[dom]["kl_recovery"] == pytest.approx(1.0, abs=EXACT)
        assert s_full.domain_scores[dom]["top1_match_target"] == 1.0
    # Through audit_transplant with grouped domains
    grouped = ["chat", "chat", "math"]
    r = T.audit_transplant(
        b,
        t,
        prompt_domains=grouped,
        **{**FAST, "run_neuron_transplant": False, "run_depth_quartiles": False},
    )
    mlp_dom = r.components["mlp_all"].sufficiency.domain_scores
    assert set(mlp_dom) == {"chat", "math"}
    assert mlp_dom["chat"]["n_prompts"] == 2 and mlp_dom["math"]["n_prompts"] == 1
    assert set(r.components["mlp_all"].necessity.domain_scores) == {"chat", "math"}
    assert "domain_kl_base_to_target" in r.reference
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False)) == r.to_dict()
    # Mismatched length and blank domain labels refused
    with pytest.raises(ValueError, match="prompt_domains"):
        T.TransplantScorer(b, t, PROMPTS, TEXTS, prompt_domains=["only_one"])
    with pytest.raises(ValueError, match="non-empty"):
        T.TransplantScorer(b, t, PROMPTS, TEXTS, prompt_domains=["a", " ", "c"])


def test_audit_transplant_chain_multistage_attribution_and_cancellation():
    g = torch.Generator().manual_seed(31)
    h_base = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    h_sft = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    h_dpo = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    h_rlvr = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    h_sft.name, h_dpo.name, h_rlvr.name = "sft", "dpo", "rlvr"

    # Stage 1 (Base -> SFT): edit MLP gate/down
    delta_mlp = torch.randn(h_base.adapter.w_gate(1).shape, generator=g, dtype=torch.float64) * 0.25
    # Stage 2 (SFT -> DPO): edit attention o_proj
    delta_attn = torch.randn(32, 32, generator=g, dtype=torch.float64) * 0.20
    # Stage 3 (DPO -> RLVR): partially revert half of Stage 1's MLP edit (tests cancellation_ratio < 1)
    with torch.no_grad():
        for h_m in (h_sft, h_dpo, h_rlvr):
            h_m.adapter.w_gate(1).add_(delta_mlp)
        for h_m in (h_dpo, h_rlvr):
            h_m.adapter.layer(0).self_attn.o_proj.weight.add_(delta_attn)
        h_rlvr.adapter.w_gate(1).sub_(0.5 * delta_mlp)

    shas_before = [T.full_weights_sha256(h) for h in (h_base, h_sft, h_dpo, h_rlvr)]
    chain = T.audit_transplant_chain(
        [("base", h_base), ("sft", h_sft), ("dpo", h_dpo), ("rlvr", h_rlvr)],
        target_prompts=PROMPTS,
        base_texts=TEXTS,
        n_controls=2,
        k_fracs=(0.05,),
        run_necessity=False,
        run_depth_quartiles=False,
        run_neuron_transplant=False,
        run_recruitment=False,
    )
    assert chain.restored and chain.stages == ["base", "sft", "dpo", "rlvr"]
    assert len(chain.transitions) == 3 and len(chain.stage_attribution) == 3
    # Stage 0->1 attributed to MLP, stage 1->2 attributed to Attention
    assert chain.stage_attribution[0]["mlp_all_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert chain.stage_attribution[0]["attn_all_kl_recovery"] == pytest.approx(0.0, abs=EXACT)
    assert chain.stage_attribution[1]["attn_all_kl_recovery"] == pytest.approx(1.0, abs=EXACT)
    assert chain.stage_attribution[1]["mlp_all_kl_recovery"] == pytest.approx(0.0, abs=EXACT)
    # Cancellation ratio strictly < 1 because RLVR reversed half of SFT's MLP step
    assert 0.0 < chain.cumulative_summary["cancellation_ratio"] < 0.99
    assert sum(row["share_of_step_frob_sq"] for row in chain.stage_attribution) == pytest.approx(1.0, abs=1e-12)
    # Every handle restored bit-for-bit
    assert [T.full_weights_sha256(h) for h in (h_base, h_sft, h_dpo, h_rlvr)] == shas_before
    d = _strict_json(chain)
    assert d["cumulative_summary"]["n_stages"] == 4 and d["restored"] is True
    # Validation
    with pytest.raises(ValueError, match="at least 2"):
        T.audit_transplant_chain([("only", h_base)])
    with pytest.raises(ValueError, match="unique"):
        T.audit_transplant_chain([("dup", h_base), ("dup", h_sft)])


def test_to_csv_rows_and_format_markdown_table():
    import csv
    import io

    b, t = _pair()
    r = T.audit_transplant(
        b,
        t,
        run_layer_profile=True,
        **{**FAST, "k_fracs": (0.05, 0.25), "run_necessity": True, "run_depth_quartiles": True,
           "run_neuron_transplant": True},
    )
    expected_counts = {
        "components": len(r.components),
        "quartiles": len(r.depth_quartiles),
        "neurons": len(r.neuron_transplants),
        "layers": b.n_layers,
    }
    for tbl, count in expected_counts.items():
        rows = T.to_csv_rows(r, table=tbl)
        assert rows == r.to_csv_rows(table=tbl)
        assert len(rows) == count
        # Strict JSON safety + csv.DictWriter / DictReader round-trip
        assert json.loads(json.dumps(rows, allow_nan=False)) == rows
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        parsed = list(csv.DictReader(io.StringIO(buf.getvalue())))
        assert len(parsed) == count and list(parsed[0].keys()) == list(rows[0].keys())

        md = T.format_markdown_table(r, table=tbl)
        assert md == r.format_markdown_table(table=tbl)
        lines = md.splitlines()
        assert len(lines) == count + 2
        assert lines[0].startswith("| ") and lines[0].endswith(" |")
        assert lines[1].startswith("| ---") and lines[1].endswith(" |")
        assert all(ln.count("|") == lines[0].count("|") for ln in lines)

    # Check exact table columns & Holm p-values in neurons table
    comp_rows = T.to_csv_rows(r, "components")
    assert {"component", "kl_recovery", "js_recovery", "collateral_ratio", "kl_knockout", "efficiency"} <= set(
        comp_rows[0]
    )
    neuron_rows = T.to_csv_rows(r, "neurons")
    assert {"frac", "k", "p_random_subset", "p_random_subset_holm", "p_permuted_index_holm"} <= set(neuron_rows[0])
    assert neuron_rows[0]["p_random_subset_holm"] == r.neuron_transplants[0].p_random_subset_holm

    # Skipped sections return empty list / clean placeholder, and None necessity renders as n/a
    r_min = T.audit_transplant(
        b,
        t,
        **{**FAST, "run_necessity": False, "run_depth_quartiles": False, "run_neuron_transplant": False},
    )
    for skipped in ("quartiles", "neurons", "layers"):
        assert T.to_csv_rows(r_min, skipped) == []
        assert T.format_markdown_table(r_min, skipped) == f"_No {skipped} rows._"
    md_min = T.format_markdown_table(r_min, "components")
    assert "n/a" in md_min

    # Validation
    with pytest.raises(ValueError, match="table must be one of"):
        T.to_csv_rows(r, "unknown")
    with pytest.raises(ValueError, match="float_digits"):
        T.format_markdown_table(r, "components", float_digits=-1)
    with pytest.raises(ValueError, match="float_digits"):
        T.format_markdown_table(r, "components", float_digits=True)


# ============================================================================ FakeTensor CUDA & check_budget
class _FakeCudaHostShim(torch.overrides.TorchFunctionMode):
    """Allow host scalar / CPU numpy readout on FakeTensors while preserving strict CPU-vs-CUDA checks."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.Tensor.numpy:
            t = args[0]
            if t.device.type != "cpu":
                raise TypeError(f"can't convert {t.device} device type tensor to numpy. Use Tensor.cpu() first.")
            dt_map = {
                torch.float64: np.float64,
                torch.float32: np.float32,
                torch.int64: np.int64,
                torch.int32: np.int32,
                torch.uint8: np.uint8,
                torch.bool: np.bool_,
            }
            return np.ones(tuple(int(s) for s in t.shape), dtype=dt_map.get(t.dtype, np.float64))
        if func in (torch.Tensor.item, torch.Tensor.__float__):
            return 1.0
        if func is torch.Tensor.__int__:
            return 1
        if func is torch.Tensor.__bool__:
            return True
        return func(*args, **kwargs)


def _extract_module_layout(model: torch.nn.Module):
    out = []
    for mod in model.modules():
        p_specs = [
            (k, p.data_ptr(), tuple(int(s) for s in p.shape), p.dtype, bool(p.requires_grad))
            for k, p in list(mod._parameters.items())
            if p is not None
        ]
        b_specs = [
            (k, tuple(int(s) for s in b.shape), b.dtype)
            for k, b in list(mod._buffers.items())
            if b is not None
        ]
        out.append((mod, p_specs, b_specs))
    return out


def _install_fake_cuda_tensors_(h, layout, *, fill_value: float = 0.0) -> None:
    by_ptr: dict[int, torch.nn.Parameter] = {}
    for mod, p_specs, b_specs in layout:
        for k, ptr, shape, dt, rg in p_specs:
            if ptr not in by_ptr:
                t = torch.full(shape, fill_value, dtype=dt, device="cuda:0")
                by_ptr[ptr] = torch.nn.Parameter(t, requires_grad=rg)
            mod._parameters[k] = by_ptr[ptr]
        for k, shape, dt in b_specs:
            mod._buffers[k] = torch.zeros(shape, dtype=dt, device="cuda:0")
    h.device = torch.device("cuda:0")


def test_summarize_weight_diff_fake_cuda_no_device_mismatch():
    import warnings

    from torch._subclasses.fake_tensor import FakeTensorDeviceMismatchError, FakeTensorMode

    assert torch.cuda.is_initialized() is False

    # Negative control: accumulating a cuda:0 tensor into a CPU float64 accumulator must fail under our exact shim
    with FakeTensorMode(allow_fallback_kernels=False), _FakeCudaHostShim():
        cpu_acc = torch.zeros(8, dtype=torch.float64)
        cuda_w = torch.zeros(8, 16, dtype=torch.float32, device="cuda:0")
        with pytest.raises(FakeTensorDeviceMismatchError):
            cpu_acc += (cuda_w * cuda_w).sum(1)

    configs = [
        ("qwen3", 64),   # gated SwiGLU + exact SVD path (d_mlp <= 256) + tied embeddings
        ("gpt2", 64),    # non-gated Conv1D transposed views
        ("qwen3", 260),  # randomized low-rank SVD path (d_mlp > 256)
    ]
    for family, d_mlp in configs:
        hb = tiny_model(family, seed=0, n_layers=2, d_model=32, d_mlp=d_mlp, dtype="bfloat16")
        ht = tiny_model(family, seed=1, n_layers=2, d_model=32, d_mlp=d_mlp, dtype="bfloat16")
        layout_b = _extract_module_layout(hb.model)
        layout_t = _extract_module_layout(ht.model)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with FakeTensorMode(allow_fallback_kernels=False), _FakeCudaHostShim():
                _install_fake_cuda_tensors_(hb, layout_b, fill_value=0.0)
                _install_fake_cuda_tensors_(ht, layout_t, fill_value=1.0)
                assert next(hb.model.parameters()).device == torch.device("cuda:0")
                assert next(ht.model.parameters()).device == torch.device("cuda:0")
                if hb.adapter.tied:
                    assert hb.adapter.embed().weight is hb.adapter.lm_head().weight

                wd = T.summarize_weight_diff(hb, ht, compute_spectral=True, seed=0)
                assert len(wd.layers) == 2
                assert len(wd.parameters) > 5
                assert wd.neuron_diff_norms.shape == (2, d_mlp)
                assert len(wd.top_neurons(4)) == 4
                nd_direct = T._neuron_diff_norms(hb, ht)
                assert nd_direct.shape == (2, d_mlp)
                diag = T.bf16_grid_diff_diagnostic(hb, ht)
                assert len(diag["per_component"]) > 0
                payload = wd.to_dict()
                assert payload["n_layers"] == 2 and payload["d_mlp"] == d_mlp

        ptr_warnings = [
            w
            for w in caught
            if "data_ptr" in str(w.message) and w.filename.replace("\\", "/").endswith("src/assay/analysis/transplant.py")
        ]
        assert ptr_warnings == []

    assert torch.cuda.is_initialized() is False


def test_check_budget_callbacks_and_mid_study_abort_restores_weights():
    from assay.analysis.geometry import representation_alignment_matrix
    from assay.analysis.procrustes import layerwise_procrustes_profile

    b, t = _pair(n_layers=2, d_model=32, d_mlp=64)
    for bad_cb in (123, "stop", False):
        with pytest.raises(TypeError, match="check_budget"):
            T.audit_transplant(b, t, check_budget=bad_cb, **FAST)
        with pytest.raises(TypeError, match="check_budget"):
            layerwise_procrustes_profile(b, t, train_texts=TEXTS, test_texts=TEXTS, check_budget=bad_cb)
        with pytest.raises(TypeError, match="check_budget"):
            representation_alignment_matrix(b, t, texts=TEXTS, n_perm=2, check_budget=bad_cb)

    seen_tx: list[str] = []
    r = T.audit_transplant(
        b,
        t,
        target_prompts=PROMPTS,
        base_texts=TEXTS,
        n_controls=2,
        k_fracs=(0.05, 0.2),
        run_necessity=True,
        run_depth_quartiles=True,
        run_layer_profile=True,
        run_component_synergy=True,
        run_procrustes=True,
        procrustes_permutations=2,
        run_neuron_transplant=True,
        run_recruitment=True,
        recruitment_passages=4,
        check_budget=seen_tx.append,
    )
    assert r.restored
    for expected in (
        "transplant.weight_diff",
        "transplant.component_synergy.sufficiency",
        "transplant.component_synergy.necessity",
        "transplant.depth_quartiles.Q1.sufficiency",
        "transplant.depth_quartiles.Q1.necessity",
        "transplant.layer_profile.L0.sufficiency",
        "transplant.layer_profile.L1.sufficiency",
        "transplant.layer_profile.L1.necessity",
        "transplant.neurons.frac_0.05",
        "transplant.neurons.frac_0.2",
        "procrustes.L0",
        "procrustes.L1",
    ):
        assert expected in seen_tx, (expected, seen_tx)

    seen_align: list[str] = []
    am = representation_alignment_matrix(b, t, texts=TEXTS, n_perm=2, seed=0, check_budget=seen_align.append)
    assert len(am.diag_debiased_cka) == 2
    for expected in (
        "alignment.diag_cka.L0",
        "alignment.diag_cka.L1",
        "alignment.diag_procrustes.L0",
        "alignment.diag_procrustes.L1",
    ):
        assert expected in seen_align, (expected, seen_align)

    # Mid-study budget abort leaves both models restored bit-for-bit
    class _BudgetStop(RuntimeError):
        pass

    sha_b0, sha_t0 = T.full_weights_sha256(b), T.full_weights_sha256(t)

    def _abort_on_second_frac(stage: str) -> None:
        if stage == "transplant.neurons.frac_0.2":
            raise _BudgetStop(stage)

    with pytest.raises(_BudgetStop, match="frac_0.2"):
        T.audit_transplant(
            b,
            t,
            target_prompts=PROMPTS,
            base_texts=TEXTS,
            n_controls=2,
            k_fracs=(0.05, 0.2),
            run_necessity=True,
            run_depth_quartiles=False,
            run_recruitment=False,
            check_budget=_abort_on_second_frac,
        )
    assert T.full_weights_sha256(b) == sha_b0
    assert T.full_weights_sha256(t) == sha_t0
