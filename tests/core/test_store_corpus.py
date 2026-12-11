import numpy as np
import pytest
import torch

from assay.core.corpus import Corpus, batch_windows
from assay.core.hooks import Intervention, intervene, record
from assay.core.norms import residual_norms, residual_unit
from assay.core.store import ActivationStore

PLANT_TOKEN = ord("Z") + 4  # ByteTokenizer id of "Z"


def _plant(h, layer=0, neuron=7, strength=30.0):
    """Make `neuron` fire strongly (only) on the token 'Z'."""
    g = torch.Generator().manual_seed(123)
    u = torch.randn(h.d_model, generator=g, dtype=torch.float64)
    u = u / u.norm()
    with torch.no_grad():
        h.adapter.embed().weight[PLANT_TOKEN] = strength * u
        gate, up = h.w_in(layer)
        gate[neuron] = u * 3
        up[neuron] = u * 3


def _corpus():
    texts = [
        "the cat sat on the mat and looked at the bird",
        "a quiet Zebra walked by the river",
        "nothing to see here, just ordinary words and spaces",
        "Zoom Zoom went the little car down the hill",
        "numbers 1 2 3 4 5 6 7 8 9 and letters a b c",
        "lazy afternoon with tea and biscuits; then Z.",
    ] * 2
    return Corpus.from_texts(texts, name="plant")


def test_builtin_corpus():
    c = Corpus.builtin()
    assert len(c) >= 120
    assert {"code", "math", "dialogue", "news", "fiction", "legal", "multilingual", "injection", "lists"} <= set(
        c.categories
    )
    assert len({d["id"] for d in c}) == len(c)
    assert len(c.filter("code")) == 10 and len(c.sample(5, seed=1)) == 5


def test_windows_and_jsonl(tmp_path, make_tiny):
    h = make_tiny("qwen3")
    c = Corpus.builtin().filter("code")
    wins = c.windows(h.tokenizer, ctx=64)
    assert all(len(w) <= 64 and w.input_ids[0] == h.tokenizer.bos_token_id for w in wins)
    # windows cover each doc exactly once (non-overlapping)
    doc0 = [w for w in wins if w.doc == 0]
    body = [t for w in doc0 for t in w.input_ids[1:]]
    assert body == h.tokenizer.encode(c[0]["text"], add_special_tokens=False)
    ids, mask, idx = next(batch_windows(wins, 4))
    assert ids.shape[0] == 4 and mask.sum(1).tolist() == [len(wins[i]) for i in idx]
    p = c.save_jsonl(tmp_path / "c.jsonl")
    c2 = Corpus.from_jsonl(p)
    assert c2.texts == c.texts and c2[0]["category"] == "code"
    assert len(c.windows(h, ctx=64, max_windows=3)) == 3


def test_store_matches_brute_force_and_planted(make_tiny, tmp_path):
    h = make_tiny("qwen3", dtype="float32")
    _plant(h, layer=0, neuron=7)
    c = _corpus()
    st = ActivationStore.build(h, c, layers=[0, 1], ctx=16, batch_size=3, k_store=16)
    # brute force over the same windows
    wins = c.windows(h.tokenizer, ctx=16)
    allacts = {0: [], 1: []}
    for ids, mask, _idx in batch_windows(wins, 5):
        a = record(h, {"input_ids": ids, "attention_mask": mask}, layers=[0, 1])
        valid = a["mask"].clone()
        valid[:, 0] = False  # BOS skipped
        for l in (0, 1):
            allacts[l].append(a[l][valid])
    for l in (0, 1):
        A = torch.cat(allacts[l])
        assert st.meta["n_tokens"] == A.shape[0]
        np.testing.assert_allclose(st.mean(l), A.double().mean(0).numpy(), rtol=1e-5, atol=1e-6)
        # float32: the store batches windows by 3, the brute force by 5, so padding (and the summation order of
        # attention) differs; a few ulps of activations up to ~10 need an absolute tolerance, not rtol alone
        np.testing.assert_allclose(st.max(l), A.max(0).values.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(st.min(l), A.min(0).values.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(st.std(l), A.double().std(0, unbiased=False).numpy(), rtol=1e-4, atol=1e-6)
        topv = A.topk(10, dim=0).values.T.numpy()
        np.testing.assert_allclose(np.stack([[x["value"] for x in st.top_k(l, n, 10)] for n in range(h.d_mlp)]), topv, rtol=1e-5,
                                   atol=1e-5)
        botv = A.topk(10, dim=0, largest=False).values.T.numpy()
        np.testing.assert_allclose(
            np.stack([[x["value"] for x in st.top_k(l, n, 10, pole="-")] for n in range(h.d_mlp)]), botv, rtol=1e-5,
            atol=1e-5)
        assert st.quantiles(l).shape == (h.d_mlp, len(st.quantile_levels))
        q = st.quantiles(l, 3)
        assert np.all(np.diff(q) >= -1e-3)  # monotone (fp16 reservoir)
    # planted neuron: every top hit is a 'Z', and there are exactly as many as Z tokens
    n_z = sum(t.count("Z") for t in c.texts)
    hits = st.top_k(0, 7, k=n_z)
    assert len(hits) == n_z
    assert all(x["token_id"] == PLANT_TOKEN and x["token"] == "Z" for x in hits)
    assert hits[0]["value"] > 10 * abs(st.quantiles(0, 7)[5])  # >> median
    assert "[[Z]]" in hits[0]["context"]
    # the stored context maps back to the corpus window/position
    w = wins[hits[0]["window"]]
    assert w.input_ids[hits[0]["position"]] == PLANT_TOKEN
    uw = [x["window"] for x in st.top_k(0, 7, k=n_z, unique_windows=True)]
    assert len(uw) == len(set(uw)) and set(x["window"] for x in hits) <= set(uw) | set(range(len(wins)))
    # save / load roundtrip
    st.save(tmp_path / "store")
    st2 = ActivationStore.load(tmp_path / "store", tokenizer=h)
    assert st2.meta == st.meta
    np.testing.assert_array_equal(st2.mean(0), st.mean(0))
    assert st2.top_k(0, 7, 3) == st.top_k(0, 7, 3)
    # mean intervention using the store
    with intervene(h, Intervention(1, 4, "mean"), store=st2):
        a = record(h, ["Zap"], layers=[1])
    assert torch.allclose(a[1][0, :, 4], torch.tensor(float(st.mean(1, 4))))


def test_residual_norms(make_tiny):
    h = make_tiny("llama")
    n = residual_norms(h)
    assert n.shape == (2,) and np.all(n > 0)
    assert residual_unit(h, 1) == float(n[1])
    # calibration ignores active interventions
    h2 = make_tiny("llama")
    with intervene(h2, Intervention(0, 1, "clamp", 100.0)):
        n2 = residual_norms(h2)
    np.testing.assert_allclose(n2, n)
    with pytest.raises(IndexError):
        residual_unit(h, 5)


def test_fineweb_reuses_larger_cache_offline(tmp_path, monkeypatch):
    import json

    from assay.core.corpus import Corpus

    monkeypatch.setenv("ASSAY_CACHE_DIR", str(tmp_path))
    d = tmp_path / "corpus"
    d.mkdir(parents=True)
    rows = [{"id": f"fw-{i}", "text": f"document number {i} " * 20} for i in range(5)]
    (d / "fineweb_HuggingFaceFW_fineweb-edu_sample-10BT_5.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    c = Corpus.fineweb(3)  # no `datasets` call: served from the 5-doc cache
    assert [x["id"] for x in c.docs] == ["fw-0", "fw-1", "fw-2"] and c.name == "fineweb"
    assert len(Corpus.fineweb(5)) == 5


def test_corpus_sha256_and_from_directory(tmp_path):
    c1 = Corpus.builtin()
    c2 = Corpus.builtin()
    assert c1.sha256() == c2.sha256() and len(c1.sha256()) == 64
    assert Corpus.from_texts(["a", "b"]).sha256() != Corpus.from_texts(["b", "a"]).sha256()
    assert Corpus.from_texts(["a"], category="code").sha256() != Corpus.from_texts(["a"], category="math").sha256()

    root = tmp_path / "docs"
    (root / "code").mkdir(parents=True)
    (root / "math").mkdir(parents=True)
    (root / "z_top.txt").write_text("Top level text", encoding="utf-8")
    (root / "code" / "b.md").write_text("def f(): return 1", encoding="utf-8")
    (root / "code" / "a.txt").write_text("x = 42", encoding="utf-8")
    (root / "math" / "m.md").write_text("2 + 2 = 4", encoding="utf-8")
    (root / "empty.txt").write_text("   \n\t ", encoding="utf-8")
    (root / "ignored.json").write_text('{"a": 1}', encoding="utf-8")

    loaded = Corpus.from_directory(root)
    assert loaded.name == "docs"
    assert [d["id"] for d in loaded] == ["code/a.txt", "code/b.md", "math/m.md", "z_top.txt"]
    assert [d["category"] for d in loaded] == ["code", "code", "math", "misc"]
    assert loaded.sha256() == Corpus.from_directory(root).sha256()
    # Non-recursive loads only top-level file
    top_only = Corpus.from_directory(root, recursive=False)
    assert [d["id"] for d in top_only] == ["z_top.txt"]
    # Size cap and invalid UTF-8 are refused
    with pytest.raises(ValueError, match="max_file_bytes"):
        Corpus.from_directory(root, max_file_bytes=4)
    (root / "bad.txt").write_bytes(b"\xff\xfe\x80")
    with pytest.raises(ValueError, match="UTF-8"):
        Corpus.from_directory(root)
    with pytest.raises(FileNotFoundError):
        Corpus.from_directory(tmp_path / "missing")


def test_corpus_stratified_split_disjoint_balanced_and_deterministic():
    c = Corpus.builtin()  # 12 categories x 10 passages
    tr1, ev1 = c.stratified_split(eval_frac=0.2, seed=42)
    tr2, ev2 = c.stratified_split(eval_frac=0.2, seed=42)
    tr3, ev3 = c.stratified_split(eval_frac=0.2, seed=99)
    assert tr1.sha256() == tr2.sha256() and ev1.sha256() == ev2.sha256()
    assert ev1.sha256() != ev3.sha256()
    assert len(tr1) + len(ev1) == len(c)
    assert tr1.name == "builtin:train" and ev1.name == "builtin:eval"
    # Strictly disjoint IDs and texts
    tr_ids, ev_ids = {d["id"] for d in tr1}, {d["id"] for d in ev1}
    assert tr_ids.isdisjoint(ev_ids) and tr_ids | ev_ids == {d["id"] for d in c}
    # Every category (10 docs) gets exactly 8 train / 2 eval
    for cat in c.categories:
        assert len(tr1.filter(cat)) == 8 and len(ev1.filter(cat)) == 2
    # Singleton category stays in train without crashing
    small = Corpus([{"text": "only one", "category": "solo"}, {"text": "a", "category": "pair"},
                    {"text": "b", "category": "pair"}], name="small")
    st, se = small.stratified_split(eval_frac=0.5, seed=0)
    assert len(st) == 2 and len(se) == 1 and len(se.filter("pair")) == 1
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="eval_frac"):
            c.stratified_split(eval_frac=bad)  # type: ignore[arg-type]


def test_store_top_neurons_and_dead_neurons(make_tiny):
    h = make_tiny("qwen3", dtype="float32")
    _plant(h, layer=0, neuron=7, strength=30.0)
    # Silence neuron 3 completely by zeroing its up_proj row
    with torch.no_grad():
        _, up = h.w_in(0)
        up[3].zero_()
    st = ActivationStore.build(h, _corpus(), layers=[0], ctx=16, batch_size=4, k_store=8)

    for metric in ("std", "max", "abs_max", "sparsity", "skew"):
        top = st.top_neurons(0, k=5, by=metric)
        assert len(top) == 5 and all(r["metric"] == metric for r in top)
        scores = [r["score"] for r in top]
        assert scores == sorted(scores, reverse=True)
    # Planted neuron 7 dominates max and abs_max
    assert st.top_neurons(0, k=1, by="max")[0]["neuron"] == 7
    assert st.top_neurons(0, k=1, by="abs_max")[0]["neuron"] == 7
    # Zeroed neuron 3 is detected as dead
    dead = st.dead_neurons(0, abs_max_threshold=1e-6)
    assert 3 in dead and 7 not in dead
    dead_std = st.dead_neurons(0, abs_max_threshold=0.0, std_threshold=1e-6)
    assert 3 in dead_std
    with pytest.raises(ValueError, match="by must be"):
        st.top_neurons(0, by="bogus")
    with pytest.raises(ValueError, match="k must be"):
        st.top_neurons(0, k=0)
    with pytest.raises(ValueError, match="abs_max_threshold"):
        st.dead_neurons(0, abs_max_threshold=-1.0)


def test_store_search_token_and_neuron_profile(make_tiny):
    import json

    h = make_tiny("qwen3", dtype="float32")
    _plant(h, layer=0, neuron=7, strength=30.0)
    st = ActivationStore.build(h, _corpus(), layers=[0], ctx=16, batch_size=4, k_store=12)

    # Planted neuron 7 fires on every 'Z' token and ranks first for 'Z'
    hits = st.search_token("Z", layers=[0], pole="+", case_sensitive=True, top_k_per_neuron=8, limit=5)
    assert hits and hits[0]["layer"] == 0 and hits[0]["neuron"] == 7
    assert hits[0]["n_matches"] == 8 and hits[0]["matched_tokens"] == ["Z"]
    assert "[[Z]]" in hits[0]["example_context"]

    # Case-insensitive matches both 'z' and 'Z'; pole="both" includes both poles
    ci_hits = st.search_token("z", layers=[0], pole="both", case_sensitive=False, limit=10)
    assert any(r["neuron"] == 7 and r["pole"] == "+" for r in ci_hits)
    assert len(ci_hits) <= 10

    prof = st.neuron_profile(0, 7, top_k=3)
    assert json.loads(json.dumps(prof, allow_nan=False)) == prof
    assert prof["layer"] == 0 and prof["neuron"] == 7
    assert prof["max"] == pytest.approx(float(st.max(0, 7)))
    assert prof["sparsity"] == pytest.approx(1.0 - float(st.frac_pos(0, 7)))
    assert len(prof["top_pos"]) == 3 and len(prof["top_neg"]) == 3
    assert all(hit["token"] == "Z" for hit in prof["top_pos"])
    assert len(prof["quantiles"]) == len(st.quantile_levels)
    assert st.neuron_profile(0, 7, top_k=0)["top_pos"] == []

    with pytest.raises(ValueError, match="query"):
        st.search_token("")
    with pytest.raises(ValueError, match="pole"):
        st.search_token("a", pole="*")
    with pytest.raises(IndexError):
        st.neuron_profile(0, h.d_mlp)


def test_residual_norms_atomic_disk_cache_write(tmp_path, monkeypatch, make_tiny):
    import json
    import os

    from assay.core import norms as norms_mod

    monkeypatch.setenv("ASSAY_CACHE_DIR", str(tmp_path / "cache"))
    h = make_tiny("qwen3", dtype="float32")
    h.name = "custom-cached-qwen3"  # non-"tiny-" enables on-disk caching
    arr = residual_norms(h, n_texts=4, max_length=32)
    cpath = norms_mod._cache_path(h, 4, 32)
    assert cpath.is_file()
    # No stray .tmp files left behind
    assert list(cpath.parent.glob("*.tmp")) == []
    saved = json.loads(cpath.read_text(encoding="utf-8"))
    np.testing.assert_allclose(saved["norms"], arr, rtol=1e-12, atol=1e-12)

    # Simulate an interrupted atomic replace: existing cache stays intact and temp file is cleaned up
    def boom_replace(src, dst):
        raise OSError("simulated disk full")

    monkeypatch.setattr(os, "replace", boom_replace)
    h._cache.clear()
    arr2 = residual_norms(h, n_texts=4, max_length=32, force=True)
    np.testing.assert_allclose(arr2, arr, rtol=1e-6, atol=1e-6)
    assert json.loads(cpath.read_text(encoding="utf-8")) == saved
    assert list(cpath.parent.glob("*.tmp")) == []
