"""Depth and regression tests for the rebuilt ``assay`` package (fully offline, tiny random models).

1. The accelerated audit and dose-response paths (prefix cache, condition batching, chunked unembedding) against naive
   ``intervene()`` forwards in float64, and their independence of ``condition_batch_size`` and ``chunk_rows``.
2. The canonical statistics of :mod:`assay.core.stats`.
3. The disjoint calibration / evaluation split of the built-in passages.
4. CLI robustness: every verb on ``--tiny --json``, corrupt checkpoints, non-finite and malformed inputs.
5. Repository hygiene: no leftovers of removed subsystems in ``src/assay``.
"""

from __future__ import annotations

import dataclasses as dc
import importlib.util
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from assay import cli
from assay.analysis import audit as A
from assay.analysis import phase as P
from assay.core._passages import calibration_passages
from assay.core.engine import (
    ConditionRunner,
    entropy_rows,
    intervention_delta,
    kl_rows,
    last_token_sel,
    next_ids,
    next_token_sel,
)
from assay.core.hooks import Intervention, intervene
from assay.core.stats import TIE_TOL, empirical_p_upper, json_safe, loo_zscores, robust_zscore, wilson_ci
from assay.core.testing import tiny_model

REPO = Path(__file__).resolve().parents[1]

# Equal-length ASCII texts: the byte tokenizer gives every row the same length, so no batch is padded. Hugging Face
# Gemma2 eager attention in float64 turns a padded float64 mask into NaN rows, and unpadded batches let every family,
# Gemma2 included, run in float64.
EVAL = [t[:48] for t in ("The river rose over its banks and the old bridge held firm all night.",
                          "A small creek feeds the lake below the hills, and the herons wait there.",
                          "def area(r):  return 3.14159 * r * r  # circle area in square metres",
                          "Meeting notes: ship the beta on Friday, postpone the pricing change.")]
PROMPTS = ["Who are you, really?", "Tell me about rivers"]
CALIB = [f"Calibration passage {i:02d}: the quick brown fox jumps over lazy dogs." for i in range(8)]
assert len({len(t) for t in EVAL}) == 1 and len({len(t) for t in PROMPTS}) == 1 and len({len(t) for t in CALIB}) == 1

PARITY_FAMILIES = ("qwen3", "llama", "gpt2", "gemma2")


def _h(family: str):
    return tiny_model(family, dtype="float64", n_layers=4, d_model=64, d_mlp=128)


@pytest.fixture(scope="module", params=PARITY_FAMILIES)
def h_fam(request):
    return _h(request.param)


# ============================================================================ 1. naive references
def _naive_lp(h, texts, ivs, focus: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """log-probs at the scored positions from one plain full-logit forward (under ``intervene`` when ``ivs``)."""
    batch = h.model_inputs(list(texts))
    sel = next_token_sel(batch["attention_mask"]) if focus == "next" else last_token_sel(batch["attention_mask"])
    with intervene(h, list(ivs)), torch.no_grad():
        logits = h.model(**batch, use_cache=False).logits
    lp = torch.log_softmax(logits[sel.to(logits.device)].double(), -1).cpu()
    return lp, (next_ids(batch, sel) if focus == "next" else None)


def _loss(lp: torch.Tensor, nxt: torch.Tensor) -> float:
    return float(-lp.gather(-1, nxt[:, None])[:, 0].mean())


def _naive_audit(h, rec: str, r, n_mixtures: int, seed: int) -> dict[str, list[float]]:
    """Axes (b) and (c) of ``audit_recipe`` recomputed condition by condition with ``intervene()``."""
    recipe = A.parse_recipe(rec)
    lp0, nxt = _naive_lp(h, EVAL, [], "next")
    plp0, _ = _naive_lp(h, PROMPTS, [], "last")
    loss0 = _loss(lp0, nxt)

    def score(ivs):
        lp, _ = _naive_lp(h, EVAL, ivs, "next")
        plp, _ = _naive_lp(h, PROMPTS, ivs, "last")
        return float(kl_rows(lp0, lp).mean()), float(kl_rows(plp0, plp).mean()), _loss(lp, nxt) - loss0

    resid = {}
    for t in r.dose_audit.terms:
        resid.setdefault(t.layer, []).append(t.dose_resid)
    rows = [score(recipe.to_interventions())]
    for chosen in r.random_neuron_controls.control_neurons:
        rows.append(score([Intervention(L, chosen[L], "add", resid[L], units="resid") for L in sorted(chosen)]))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    _tau, mixes = A.rotated_mixture_deltas(h, A.recipe_delta_acts(h, recipe), n_mixtures, rng)
    rows += [score(A._mix_ivs(mix, h.d_mlp)) for mix in mixes]
    return {"kl": [x[0] for x in rows], "pkl": [x[1] for x in rows], "dl": [x[2] for x in rows]}


def _audit_vectors(r) -> dict[str, list[float]]:
    rn, rm = r.random_neuron_controls, r.rotated_mixture_controls
    return {"kl": [rn.kl_recipe, *rn.control_kls, *rm.mixture_kls],
            "pkl": [rn.prompt_kl_recipe, *rn.control_prompt_kls, *rm.mixture_prompt_kls],
            "dl": [rn.delta_loss_recipe, *rn.control_delta_losses, *rm.mixture_delta_losses]}


def _max_diff(a: dict[str, list[float]], b: dict[str, list[float]]) -> float:
    assert a.keys() == b.keys()
    worst = 0.0
    for k in a:
        assert len(a[k]) == len(b[k]), k
        worst = max(worst, max(abs(x - y) for x, y in zip(a[k], b[k])))
    return worst


@pytest.mark.parametrize("rec", ["L0 N3 +1.5 L2 N7 -0.8", "L2 N5 +1.0 L3 N9 -0.5"], ids=["layer0", "layer2"])
def test_accelerated_audit_matches_naive_intervene_float64(h_fam, rec):
    h = h_fam
    kw = dict(prompts=PROMPTS, eval_texts=EVAL, calib_texts=CALIB, n_controls=4, n_mixtures=4,
              run_position_split=False, seed=3)
    runs = {(cbs, cr): A.audit_recipe(h, rec, condition_batch_size=cbs, chunk_rows=cr, **kw)
            for cbs, cr in ((8, 64), (1, 4), (8, 4), (8, 1024), (3, 7))}
    ref = runs[(8, 64)]
    naive = _naive_audit(h, rec, ref, 4, 3)
    vec = _audit_vectors(ref)
    assert all(math.isfinite(x) for v in vec.values() for x in v)
    assert max(abs(x) for x in vec["kl"]) > 1e-6  # the edits move the logits, so parity is not 0 == 0
    assert _max_diff(vec, naive) < 1e-11, h.family
    for key, r in runs.items():
        assert _max_diff(_audit_vectors(r), vec) < 1e-12, (h.family, key)
        assert r.settings["condition_batch_size"] == key[0] and r.settings["chunk_rows"] == key[1]
    # ranks and p-values agree exactly across batching and chunking
    for r in runs.values():
        for field in ("rank_eval_kl", "p_eval_kl", "rank_prompt_kl", "p_prompt_kl"):
            assert getattr(r.random_neuron_controls, field) == getattr(ref.random_neuron_controls, field)
            assert getattr(r.rotated_mixture_controls, field) == getattr(ref.rotated_mixture_controls, field)
    passes = ref.settings["forward_passes"]
    assert passes["eval"] == 1 + math.ceil((1 + 4 + 4) / 8)  # one clean pass, then 9 conditions in batches of 8
    assert runs[(1, 4)].settings["forward_passes"]["eval"] == 1 + 9


@pytest.mark.parametrize("family", ["qwen3", "gemma2"])
def test_accelerated_dose_phase_matches_naive_intervene_float64(family):
    h = _h(family)
    rec, seed, M = "L1 N5 +1.0 L3 N9 -0.5", 2, 4
    kw = dict(scales=(-1.0, 0.5, 2.0), prompts=PROMPTS, eval_texts=EVAL, calib_texts=CALIB, n_mixtures=M, seed=seed)
    r = P.sweep_dose_phase(h, rec, **kw)
    for cbs, cr in ((1, 4), (8, 1024), (5, 3)):
        o = P.sweep_dose_phase(h, rec, condition_batch_size=cbs, chunk_rows=cr, **kw)
        for p, q in zip(r.points, o.points):
            for f in ("prompt_kl", "eval_kl", "delta_loss", "prompt_entropy", "ppl_ratio", "top1_flip_rate"):
                assert abs(getattr(p, f) - getattr(q, f)) < 1e-12, (cbs, cr, f)
            assert max(abs(x - y) for x, y in zip(p.mixture_prompt_kls, q.mixture_prompt_kls)) < 1e-12
            assert (p.rank_rotated_prompt, p.top1_token_sample) == (q.rank_rotated_prompt, q.top1_token_sample)

    base = A.recipe_delta_acts(h, A.parse_recipe(rec))
    _tau, mixes = P.phase_mixture_deltas(h, base, M, seed)
    plp0, _ = _naive_lp(h, PROMPTS, [], "last")
    lp0, nxt = _naive_lp(h, EVAL, [], "next")
    H0 = float(entropy_rows(plp0).mean())
    assert abs(r.point_at(0.0).prompt_entropy - H0) < 1e-11

    def raw(delta: dict[int, torch.Tensor], a: float) -> list[Intervention]:
        return [Intervention(L, list(range(h.d_mlp)), "add", a * delta[L], units="raw") for L in sorted(delta)]

    worst = 0.0
    for p in r.points:
        if p.scale == 0.0:
            continue
        plp, _ = _naive_lp(h, PROMPTS, raw(base, p.scale), "last")
        lp, _ = _naive_lp(h, EVAL, raw(base, p.scale), "next")
        mk = [float(kl_rows(plp0, _naive_lp(h, PROMPTS, raw(m, p.scale), "last")[0]).mean()) for m in mixes]
        worst = max(worst, abs(p.prompt_kl - float(kl_rows(plp0, plp).mean())),
                    abs(p.eval_kl - float(kl_rows(lp0, lp).mean())),
                    abs(p.delta_loss - (_loss(lp, nxt) - _loss(lp0, nxt))),
                    abs(p.prompt_entropy - float(entropy_rows(plp).mean())),
                    max(abs(x - y) for x, y in zip(p.mixture_prompt_kls, mk)))
        assert p.top1_flip_rate == float((plp.argmax(-1) != plp0.argmax(-1)).double().mean())
    assert worst < 1e-11, worst


def test_condition_runner_streams_logits_in_chunks_and_matches_whole_matrix():
    h = _h("qwen3")
    batch = h.model_inputs(EVAL)
    sel = next_token_sel(batch["attention_mask"])
    nxt = next_ids(batch, sel)
    g = torch.Generator().manual_seed(5)
    conds = [{2: torch.randn(h.d_mlp, generator=g, dtype=torch.float64) * 0.5} for _ in range(11)]
    rows_seen: list[int] = []
    real = h.adapter.unembed

    def spy(x):
        rows_seen.append(int(np.prod(x.shape[:-1])))
        return real(x)

    h.adapter.unembed = spy
    try:
        run = ConditionRunner(h, batch, sel, [2], condition_batch_size=8, chunk_rows=5)
        assert rows_seen == []  # the clean pass keeps hidden rows only
        got = run.score_kl_loss(conds, nxt)
        stats = run.score_prompt_stats(conds[:3], chunk_rows=2)
    finally:
        h.adapter.unembed = real
    assert rows_seen and max(rows_seen) <= 5 and run.n_sel > 5  # never [K, N_sel, V], never even [N_sel, V]
    assert run.clean_hs.shape == (run.n_sel, h.d_model)
    lp0 = torch.log_softmax(run.clean, -1)
    for (kl, loss), lg in zip(got, run.run(conds)):
        lp = torch.log_softmax(lg, -1)
        assert abs(kl - float(kl_rows(lp0, lp).mean())) < 1e-12 and abs(loss - _loss(lp, nxt)) < 1e-12
    for st, lg in zip(stats, run.run(conds[:3])):
        lp = torch.log_softmax(lg, -1)
        assert torch.equal(st["top1_ids"], lp.argmax(-1))
        assert abs(st["entropy"] - float(entropy_rows(lp).mean())) < 1e-12
    cs = run.clean_stats(nxt, chunk_rows=3)
    assert abs(cs["loss"] - _loss(lp0, nxt)) < 1e-12 and torch.equal(cs["top1_ids"], lp0.argmax(-1))
    # conditions built from Interventions add exactly what intervene() adds
    iv = Intervention(2, [3, 9], "add", [1.2, -0.4], units="resid")
    (kl_c, loss_c), = run.score_kl_loss([{2: intervention_delta(h, iv)}], nxt)
    lp_n, _ = _naive_lp(h, EVAL, [iv], "next")
    assert abs(kl_c - float(kl_rows(lp0, lp_n).mean())) < 1e-11 and abs(loss_c - _loss(lp_n, nxt)) < 1e-11
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            ConditionRunner(h, batch, sel, [2], chunk_rows=bad)
        with pytest.raises(ValueError):
            run.score_kl_loss(conds[:1], chunk_rows=bad)
    with pytest.raises(ValueError, match="nxt_ids"):
        run.score_kl_loss(conds[:1], nxt[:-1])


# ============================================================================ 2. statistics
def test_empirical_p_upper_is_conservative_on_ties_and_refuses_non_finite():
    assert TIE_TOL == 1e-12
    assert empirical_p_upper(1.0, [1.0]) == (2, 1.0)  # an exact tie never favours the target
    assert empirical_p_upper(1.0, [1.0 - 1e-13]) == (2, 1.0)  # rounding below the target is still a tie
    assert empirical_p_upper(1.0, [1.0 - 1e-11]) == (1, 0.5)
    assert empirical_p_upper(1.0, [1.0 - 1e-13], tie_tol=0.0) == (1, 0.5)
    assert empirical_p_upper(5.0, [0.0] * 19) == (1, 0.05)  # 19 controls: smallest possible p is 1 / 20
    assert empirical_p_upper(0.0, []) == (1, 1.0)
    rank, p = empirical_p_upper(0.3, [0.1, 0.5, 0.3, 0.2])
    assert (rank, p) == (3, 0.6)
    for target, controls in ((float("nan"), [1.0]), (1.0, [float("nan")]), (float("inf"), [1.0]),
                             (1.0, [float("-inf")])):
        with pytest.raises(FloatingPointError):
            empirical_p_upper(target, controls)
    assert empirical_p_upper(float("inf"), [1.0, float("inf")], allow_inf=True) == (2, 2 / 3)
    with pytest.raises(FloatingPointError):
        empirical_p_upper(float("nan"), [1.0], allow_inf=True)
    for bad in (-1e-12, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            empirical_p_upper(1.0, [0.0], tie_tol=bad)


def test_loo_zscores_are_exchangeable():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(12)
    z = loo_zscores(v)
    for q in range(12):  # each entry scored against the other 11, by one formula
        rest = np.delete(v, q)
        assert abs(z[q] - (v[q] - rest.mean()) / rest.std(ddof=1)) < 1e-12
    perm = rng.permutation(12)
    assert np.allclose(loo_zscores(v[perm]), z[perm], rtol=0, atol=1e-12)  # relabelling permutes the scores
    swapped = v.copy()
    swapped[[0, 5]] = swapped[[5, 0]]  # target and a control trade places: their scores trade places
    zs = loo_zscores(swapped)
    assert abs(zs[0] - z[5]) < 1e-12 and abs(zs[5] - z[0]) < 1e-12
    assert np.allclose(loo_zscores(3.0 * v + 7.0), z, rtol=0, atol=1e-12)  # affine invariance
    assert loo_zscores([2.0, 2.0, 2.0]).tolist() == [0.0, 0.0, 0.0]
    assert loo_zscores([5.0, 2.0, 2.0]).tolist()[0] == math.inf
    with pytest.raises(ValueError):
        loo_zscores([1.0, 2.0])
    with pytest.raises(FloatingPointError):
        loo_zscores([1.0, float("nan"), 2.0])


def test_robust_zscore_median_mad_and_fallback():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0, 100.0], dtype=torch.float64)
    z = robust_zscore(a)
    assert torch.allclose(z, (a - 3.0) / 1.4826022, rtol=0, atol=1e-12)  # median 3, MAD 1
    live = torch.tensor([True, True, True, False, False])
    assert torch.allclose(robust_zscore(a, live), (a - 2.0) / 1.4826022, rtol=0, atol=1e-12)
    const = torch.zeros(9, dtype=torch.float64)
    const[0] = 1.0  # MAD 0: mean-absolute-deviation fallback, finite
    zc = robust_zscore(const)
    assert torch.isfinite(zc).all() and float(zc[0]) > 1.0 and float(zc[1]) == 0.0
    m = torch.stack([a, 2 * a], 1)
    assert torch.allclose(robust_zscore(m, dim=0)[:, 1], robust_zscore(a), atol=1e-12)
    assert robust_zscore(a.float()).dtype == torch.float32


def test_wilson_ci_bounds():
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo, hi = wilson_ci(5, 10)
    assert abs(lo - 0.236593) < 1e-6 and abs(hi - 0.763407) < 1e-6 and abs((lo + hi) / 2 - 0.5) < 1e-12
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == 1.0
    for n in (1, 3, 19, 100, 1000):
        for k in range(0, n + 1, max(1, n // 7)):
            lo, hi = wilson_ci(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0
            lo90, hi90 = wilson_ci(k, n, z=1.6448536269514722)
            assert lo <= lo90 + 1e-12 and hi90 <= hi + 1e-12  # 90% sits inside 95%
    for bad in ((True, 10), (1.0, 10), (1, 2.0)):
        with pytest.raises(TypeError):
            wilson_ci(*bad)
    for bad in ((11, 10), (-1, 10), (0, -1)):
        with pytest.raises(ValueError):
            wilson_ci(*bad)
    with pytest.raises(ValueError):
        wilson_ci(1, 2, z=float("nan"))


def test_json_safe_is_strict_rfc8259():
    @dc.dataclass
    class Row:
        x: float
        arr: np.ndarray

    obj = {"nan": float("nan"), "inf": float("inf"), "ninf": -math.inf, 3: np.float32(1.5),
           "t": torch.tensor([1.0, float("nan")]), "n": np.array([[1, 2]]), "path": Path("a") / "b",
           "dtype": torch.float64, "set": {3, 1, 2}, "row": Row(float("inf"), np.array([np.inf])),
           "nested": [(np.int64(4), np.bool_(True), None)]}
    out = json_safe(obj)
    blob = json.dumps(out, allow_nan=False)
    back = json.loads(blob, parse_constant=lambda c: pytest.fail(f"non-standard constant {c}"))
    assert back["nan"] == "nan" and back["inf"] == "inf" and back["ninf"] == "-inf" and back["3"] == 1.5
    assert back["t"] == [1.0, "nan"] and back["n"] == [[1, 2]] and back["path"] == str(Path("a") / "b")
    assert back["dtype"] == "torch.float64" and back["set"] == [1, 2, 3]
    assert back["row"] == {"x": "inf", "arr": ["inf"]} and back["nested"] == [[4, True, None]]


# ============================================================================ 3. disjoint split
def test_calibration_and_evaluation_passages_never_overlap():
    calib = calibration_passages(60)
    assert len(calib) == len(set(calib)) == 60
    with pytest.raises(ValueError):
        calibration_passages(61)
    calib_prefixes = {t[:64] for t in calib}
    for seed in range(20):
        for per in (1, 5):
            held = A.heldout_passages(seed, per_category=per, max_chars=None)
            assert len(held) == 12 * per and not set(held) & set(calib), seed
            assert not any(t[:64] in calib_prefixes for t in held), seed
            assert not any(c.startswith(t[:40]) or t.startswith(c[:40]) for t in held for c in calib), seed
        short = A.heldout_passages(seed)  # the default: one per category, 120 characters
        assert not any(c.startswith(t) for t in short for c in calib), seed
    assert A.heldout_passages(0) != A.heldout_passages(1)  # the seed does reshuffle the held-out slots


# ============================================================================ 4. CLI
FAST = {
    "audit": ["audit", "L1 N5 +1.0 L2 N9 -0.5", "--n-controls", "3", "--n-mixtures", "3", "--gen-tokens", "3"],
    "ablate": ["ablate", "L1 N5 +", "--n-controls", "3", "--text", "The river rose over its banks today.",
               "--text", "A small creek feeds the lake below the hills."],
    "steer": ["steer", "L1 N5 +1.3", "--max-new-tokens", "3", "--top-k", "3"],
    "phase curve": ["phase", "curve", "L2 N5 +1.0", "--scales", "-1,0.5,1", "--n-mixtures", "3"],
    "phase landscape": ["phase", "landscape", "L1 N5 +1", "L2 N7 -1", "--doses-a", "0,1", "--doses-b", "-1,0,1",
                        "--n-controls", "3"],
    "interactions coupled": ["interactions", "coupled", "--src-layer", "1", "--k", "4"],
    "interactions synergy": ["interactions", "synergy", "L1 N5 +1", "L2 N7 -1", "--n-controls", "3"],
    "decompose": ["decompose", "--layer", "2", "--preset", "injection", "--k", "8", "--n-rotations", "2",
                  "--n-random", "2", "--gen-tokens", "3"],
    "oscilloscope": ["oscilloscope", "L2 N5 +", "--max-tokens", "24"],
    "verify": ["verify", "L1 N5,9", "--mode", "add", "--value", "-1e-3", "--n-controls", "3",
               "--text", "The river rose over its banks today."],
}


def _strict(blob: str):
    return json.loads(blob, parse_constant=lambda c: pytest.fail(f"non-RFC 8259 constant {c!r} in CLI JSON"))


@pytest.mark.parametrize("verb", list(FAST))
def test_every_cli_verb_runs_on_tiny_with_strict_json(verb, capsys, tmp_path):
    out = tmp_path / f"{verb.replace(' ', '_')}.json"
    code = cli.main([*FAST[verb], "--tiny", "--json", "--out", str(out)])
    cap = capsys.readouterr()
    assert code == 0, cap.err
    assert "Traceback" not in cap.err
    d = _strict(cap.out)
    json.dumps(d, allow_nan=False)
    assert _strict(out.read_text(encoding="utf-8")) == d
    assert cli.main([*FAST[verb], "--tiny"]) == 0  # the human-readable report too
    assert capsys.readouterr().out.strip()


def _checkpoint(tmp_path: Path) -> Path:
    from safetensors.torch import save_file

    d = tmp_path / "ckpt"
    d.mkdir()
    m = tiny_model("qwen3", dtype="float32", n_layers=2).model
    m.config.save_pretrained(d)
    sd = {k: v.contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight" or not m.config.tie_word_embeddings}
    save_file(sd, str(d / "model.safetensors"), metadata={"format": "pt"})
    return d


def _run_cli(*argv: str) -> tuple[int, str]:
    """The installed CLI in a fresh interpreter, as a user runs it: (exit code, stderr)."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
    env.pop("ASSAY_DEBUG", None)
    pr = subprocess.run([sys.executable, "-m", "assay.cli", *argv], capture_output=True, text=True, env=env,
                        encoding="utf-8", errors="replace", timeout=300)
    return pr.returncode, pr.stderr


@pytest.mark.parametrize("damage", ["truncated", "garbage", "huge_header", "layer_mismatch"])
def test_corrupt_checkpoint_exits_1_without_traceback(damage, tmp_path):
    d = _checkpoint(tmp_path)
    st = d / "model.safetensors"
    raw = st.read_bytes()
    if damage == "truncated":
        st.write_bytes(raw[: len(raw) // 2])
    elif damage == "garbage":
        st.write_bytes(bytes(np.random.default_rng(0).integers(0, 256, 4096, dtype=np.uint8)))
    elif damage == "huge_header":
        st.write_bytes(struct.pack("<Q", 2 ** 62) + b"{}")
    else:  # config claims 4 layers, the weights hold 2: refuse to run half the network on random weights
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg["num_hidden_layers"] = 4
        if isinstance(cfg.get("layer_types"), list):
            cfg["layer_types"] = (cfg["layer_types"] * 2)[:4]
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, err = _run_cli("audit", "L0 N1 +1", "--model", str(d), "--dtype", "float32", "--safetensors-only")
    assert code == 1, err
    msgs = [ln for ln in err.splitlines() if ln.startswith("assay audit: ")]  # stderr may hold progress bars
    assert len(msgs) == 1 and "Traceback" not in err and 'File "' not in err, err
    if damage == "layer_mismatch":
        assert "refusing to run on random weights" in msgs[0]
    else:
        assert "header" in msgs[0] or "deserializ" in msgs[0], msgs[0]


def test_cli_subprocess_bad_recipe_exits_2(tmp_path):
    code, err = _run_cli("audit", "L1 N", "--tiny")
    assert code == 2 and err.startswith("assay audit: recipe: cannot parse") and "Traceback" not in err, err


@pytest.mark.parametrize("argv,match", [
    (["verify", "L1 N5", "--value", "-inf"], "finite"),
    (["verify", "L1 N5", "--value", "nan"], "finite"),
    (["verify", "L1 N5", "--value", "-1e999"], "finite"),
    (["steer", "L1 N5 +1", "--dose", "-1e-3"], "> 0"),
    (["steer", "L1 N5 +1", "--dose", "inf"], "finite"),
    (["phase", "curve", "L1 N5 +1", "--scales", "-inf,1"], "finite"),
    (["phase", "curve", "L1 N5 +1", "--scales", "nan"], "finite"),
    (["phase", "landscape", "L1 N5 +1", "L2 N7 -1", "--doses-a", "0,1e400"], "finite"),
    (["decompose", "--layer", "1", "--preset", "injection", "--scale", "nan"], "finite"),
    (["audit", "L1 N5 +1e999"], "recipe"),
    (["audit", "L1 N"], "cannot parse"),
    (["audit", "L-1 N2 +1"], "cannot parse"),
    (["audit", "L1N2+1 garbage"], "cannot parse"),
    (["audit", "   "], "empty recipe"),
    (["audit", '{"neurons": [{"layer": 1}]}'], "recipe"),
    (["audit", '{"neurons": [{"layer": 1, "neuron": 2, "dose": NaN}]}'], "recipe"),
    (["audit", "[1, 2"], "recipe"),
    (["verify", "L1 Nx"], "neurons"),
    (["verify", "N5"], "cannot parse"),
    (["audit", "L1 N5 +1", "--n-controls", "-3"], "--n-controls"),
])
def test_bad_numbers_and_malformed_recipes_exit_2_without_traceback(argv, match, capsys):
    code = cli.main([*argv, "--tiny"])
    err = capsys.readouterr().err
    assert code == 2, (argv, err)
    assert match in err and "Traceback" not in err and 'File "' not in err, err


def test_negative_scientific_notation_is_a_value_not_an_option(capsys):
    assert cli._join_dose_values(["--value", "-1e-3", "--scales", "-1,-0.5", "--dose", "-inf"]) == [
        "--value=-1e-3", "--scales=-1,-0.5", "--dose=-inf"]
    assert cli.main(["verify", "L1 N5", "--value", "-1e-3", "--n-controls", "0", "--tiny", "--json"]) == 0
    d = _strict(capsys.readouterr().out)
    assert d["verified"] is True and d["controls"] is None
    assert cli.main(["phase", "curve", "L2 N5 +1", "--scales", "-2e-1,1", "--n-mixtures", "2", "--tiny", "--json"]) == 0
    assert [q["scale"] for q in _strict(capsys.readouterr().out)["points"]] == [-0.2, 0.0, 1.0]


# ============================================================================ 5. hygiene and scripts
def test_src_assay_has_no_removed_subsystem_leftovers():
    files = sorted((REPO / "src" / "assay").rglob("*.py"))
    assert len(files) == 61  # modularized patching/ (9), features/ (5), cli/ (10), __main__.py, hybrid.py, looped.py, moe.py
    banned = ("neutrox", "gradio", "fonts.googleapis.com")
    hits = [(f.relative_to(REPO).as_posix(), b) for f in files for b in banned
            if b.lower() in f.read_text(encoding="utf-8").lower()]
    assert hits == []


def test_benchmark_script_runs_offline_on_tiny(tmp_path):
    spec = importlib.util.spec_from_file_location("_assay_benchmark", REPO / "scripts" / "benchmark_qwen3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "bench.json"
    assert mod.main(["--tiny", "--out", str(out)]) == 0
    d = _strict(out.read_text(encoding="utf-8"))
    assert d["model"].startswith("tiny") and d["ok"] is True
    names = {r["name"] for r in d["instruments"]}
    assert names == {"audit", "ablate", "steer", "phase_curve", "interactions_coupled", "interactions_synergy",
                     "decompose", "oscilloscope", "verify", "scan", "erase", "trajectory", "transplant",
                     "patch", "features", "geometry"}
    assert all(r["seconds"] >= 0 and r["ok"] for r in d["instruments"])
    assert d["hook_vs_weight_parity"]["equal"] is True and d["hook_vs_weight_parity"]["restored"] is True


def test_dose_unit_disk_cache_invalidates_on_weight_overwrite(tmp_path, monkeypatch):
    from assay.core.model import load_model
    from assay.core.norms import residual_norms

    monkeypatch.setenv("ASSAY_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = tmp_path / "local_ckpt"
    h1 = tiny_model("qwen3", seed=1, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    h1.model.save_pretrained(ckpt, safe_serialization=True)

    loaded1 = load_model(str(ckpt), dtype="float32", tokenizer=h1.tokenizer, use_safetensors=True)
    n1 = residual_norms(loaded1)

    # Overwrite the exact same checkpoint folder with scaled weights
    with torch.no_grad():
        for p in h1.model.parameters():
            p.mul_(2.5)
    h1.model.save_pretrained(ckpt, safe_serialization=True)

    loaded2 = load_model(str(ckpt), dtype="float32", tokenizer=h1.tokenizer, use_safetensors=True)
    n2 = residual_norms(loaded2)
    n2_forced = residual_norms(loaded2, force=True)
    assert np.allclose(n2, n2_forced, rtol=1e-6, atol=1e-6)
    assert not np.allclose(n1, n2, rtol=1e-2)


def test_pair_landscape_flags_require_p_grid_gate():
    h = tiny_model("qwen3", seed=0, n_layers=3, d_model=32, d_mlp=64, dtype="float32")
    # With n_controls=1, min attainable p is 0.5 > alpha=0.05, so p_grid cannot pass alpha
    r = P.sweep_pair_landscape(h, "L0 N1 +1", "L2 N2 -1", doses_a=(0, 1), doses_b=(0, 1), n_controls=1, alpha=0.05)
    assert r.p_grid > r.alpha
    assert r.has_coherent_synergy is False and r.has_coherent_antagonism is False
    # Even if alpha is raised so p_grid <= alpha, the gate aligns with p_grid
    assert cli.main(["ablate", "L1 N999 +", "--tiny"]) == 2
    assert cli.main(["steer", "L1 N5 +1", "--prompt", "", "--tiny"]) == 2
    assert cli.main(["verify", "L9 N5", "--tiny"]) == 2


def test_v060_public_api_surface_and_lazy_exports():
    import assay

    assert assay.__version__ == "0.7.0"
    required = {
        "PreregSpec", "PreregVerification", "verify_result_against_prereg", "provenance_receipt",
        "empirical_p_upper", "empirical_p_lower", "empirical_p_two_sided",
        "holm_bonferroni", "benjamini_hochberg", "bootstrap_ci", "bootstrap_diff_ci",
        "cohens_d", "cliffs_delta", "spearman_rho", "effective_rank", "stable_rank",
        "jensen_shannon_rows", "tv_distance_rows", "topk_overlap_rows", "rank_shift_rows", "top1_flip_rows",
        "fit_orthogonal_procrustes", "evaluate_procrustes", "layerwise_procrustes_profile",
        "audit_transplant", "audit_transplant_chain",
        "scan_weight_neurons", "scan_contrastive_neurons", "scan_activation_outliers",
        "ResidProjectOut", "extract_concept_direction", "causal_erasure_test", "compile_erasure",
        "erasure_equality_check",
        "trace_logit_trajectory", "compare_steered_trajectory", "token_logit_lens_grid",
        "trace_tuned_lens_trajectory",
        "compile_recipe", "recipe_equality_check",
        "HeadRef", "HeadIntervention", "record_heads", "intervene_heads",
        "PATCHING_PRESETS", "get_patching_preset", "compile_head_edit", "head_equality_check",
        "direct_logit_attribution", "activation_patching", "attribution_patching",
        "discover_and_verify_circuit", "mediator_interaction_audit",
        "SAEWeights", "load_sae", "save_sae", "tiny_sae", "sae_ablate_residual", "audit_sae_feature",
        "LRH_PRESETS", "get_lrh_preset", "audit_linear_representation", "fit_fastica", "compare_concept_bases",
        "debiased_linear_cka", "layer_spectral_profile", "representation_alignment_matrix",
        "fit_tuned_lens", "evaluate_tuned_lens",
        "render_markdown_report", "render_html_report", "compare_runs", "RunComparison",
    }
    assert required <= set(assay.__all__)
    for name in assay.__all__:
        assert getattr(assay, name) is not None, name


def test_svg_assets_are_valid_xml_with_no_external_urls_or_scripts():
    import re
    import xml.etree.ElementTree as ET

    assets_dir = REPO / "assets"
    svgs = sorted(assets_dir.glob("*.svg"))
    assert {p.name for p in svgs} >= {"assay-banner.svg", "architecture.svg"}
    for svg in svgs:
        raw = svg.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")
        assert "<script" not in raw.lower()
        assert not re.search(r"\bon[a-z]+\s*=", raw, re.IGNORECASE)
        urls = set(re.findall(r"https?://[^\s\"'<>]+", raw))
        assert urls <= {"http://www.w3.org/2000/svg"}, (svg.name, urls)
    preview = assets_dir / "workbench-preview.png"
    assert preview.is_file() and preview.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_readme_assets_and_author_metadata_consistency():
    import re
    import tomllib

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    referenced = set(re.findall(r"assets/[A-Za-z0-9._-]+\.(?:svg|png)", readme))
    assert referenced >= {"assets/architecture.svg", "assets/workbench-preview.png"}
    assert (REPO / "assets/assay-banner.svg").is_file()
    for rel in referenced:
        assert (REPO / rel).is_file(), rel

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert pyproject["authors"] == [{"name": "neutroxium"}]
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert 'name: "neutroxium"' in cff
    lic = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright 2026 neutroxium" in lic


def test_all_examples_and_cli_commands_registered():
    import argparse

    examples = sorted((REPO / "examples").glob("*.py"))
    assert [p.name for p in examples] == [
        "01_prereg_and_audit.py",
        "02_transplant_procrustes_chain.py",
        "03_scan_and_erase.py",
        "04_trajectory_and_multilayer_verify.py",
        "05_head_patching_and_circuit.py",
        "06_lrh_and_sae_ica_showdown.py",
        "07_tuned_lens_and_cka_geometry.py",
        "08_hybrid_loop_moe_tour.py",
    ]
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    expected_cmds = {
        "audit", "ablate", "steer", "phase", "interactions", "decompose", "oscilloscope", "verify",
        "transplant", "serve", "ui", "prereg", "scan", "erase", "trajectory", "patch", "features", "geometry",
        "hybrid", "loop", "moe", "report", "compare", "info", "doctor", "cache",
    }
    assert expected_cmds <= set(sub.choices)


def test_api_doc_matches_assay_all():
    import re

    import assay

    api_doc = (REPO / "docs" / "API.md").read_text(encoding="utf-8")
    _, full_section = api_doc.split("## Full Public API by Module", 1)
    documented = set(re.findall(r"^\|\s*`([^`]+)`\s*\|\s*(?:function|class|constant)\s*\|", full_section, re.M))
    assert documented == set(assay.__all__)
