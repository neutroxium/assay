import pytest
import torch

from assay.core.controls import control_name, make_control
from assay.core.hooks import Intervention, intervene, record
from assay.core.testing import tiny_model


@pytest.fixture(scope="module", params=["qwen3", "gemma2", "gpt2"])
def h(request):
    return tiny_model(request.param, seed=0, n_layers=2)


def _block_params(h):
    return {n: p.detach().clone() for n, p in h.adapter.layers().named_parameters()}


def test_original_untouched_and_name_marked(h):
    before = _block_params(h)
    ctl = make_control(h, "reinit", seed=1)
    after = _block_params(h)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert ctl.name == control_name(h.name, "reinit", 1) and ctl.meta["control"]["of"] == h.name
    assert ctl.model is not h.model


def test_reinit_changes_blocks_keeps_embeddings_and_is_seeded(h):
    a, b, c = make_control(h, "reinit", 3), make_control(h, "reinit", 3), make_control(h, "reinit", 4)
    pa, pb, pc = _block_params(a), _block_params(b), _block_params(c)
    assert all(torch.equal(pa[k], pb[k]) for k in pa)
    assert any(not torch.equal(pa[k], pc[k]) for k in pa)
    orig = _block_params(h)
    mats = [k for k in pa if pa[k].dim() >= 2]
    assert all(not torch.equal(pa[k], orig[k]) for k in mats)
    assert torch.equal(a.adapter.embed().weight, h.adapter.embed().weight)


def test_permute_preserves_each_matrix_distribution(h):
    ctl = make_control(h, "permute", seed=0)
    orig, perm = _block_params(h), _block_params(ctl)
    for k in orig:
        assert torch.equal(orig[k].flatten().sort().values, perm[k].flatten().sort().values)
    assert any(not torch.equal(orig[k], perm[k]) for k in orig if orig[k].numel() > 4)


def test_control_runs_the_whole_pipeline(h):
    ctl = make_control(h, "reinit", seed=0)
    acts = record(ctl, ["the river rose"], layers=[1])
    assert torch.isfinite(acts[1]).all()
    with intervene(ctl, Intervention(1, 3, "mul", 0.0)):
        out = ctl.forward(["the river rose"])
    assert torch.isfinite(out).all()
    assert not torch.allclose(h.forward(["the river rose"]), ctl.forward(["the river rose"]))


def test_bad_mode():
    with pytest.raises(ValueError):
        make_control(tiny_model("qwen3", n_layers=1), "shuffle")


def test_keep_embeddings_false_preserves_tied_weights_and_original(h):
    orig_emb = h.adapter.embed().weight.detach().clone()
    was_tied = h.adapter.tied
    assert was_tied  # qwen3, gemma2, gpt2 are all tied by default
    ctl1 = make_control(h, "reinit", seed=7, keep_embeddings=False)
    ctl2 = make_control(h, "reinit", seed=7, keep_embeddings=False)
    assert ctl1.adapter.tied == was_tied
    assert ctl1.adapter.lm_head().weight.data_ptr() == ctl1.adapter.embed().weight.data_ptr()
    assert not torch.equal(ctl1.adapter.embed().weight, orig_emb)
    assert torch.equal(ctl1.adapter.embed().weight, ctl2.adapter.embed().weight)
    assert torch.equal(h.adapter.embed().weight, orig_emb)
    assert ctl1.meta["control"]["keep_embeddings"] is False
    assert torch.isfinite(ctl1.forward(["the river rose"])).all()


def test_keep_embeddings_false_untied_model():
    h = tiny_model("llama", seed=0, n_layers=2)
    assert not h.adapter.tied
    orig_emb = h.adapter.embed().weight.detach().clone()
    ctl = make_control(h, "reinit", seed=2, keep_embeddings=False)
    assert not ctl.adapter.tied
    assert not torch.equal(ctl.adapter.embed().weight, orig_emb)
    assert torch.equal(h.adapter.embed().weight, orig_emb)
