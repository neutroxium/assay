"""Every intervention mode == the same edit done by hand to the weights."""

import pytest
import torch
from torch import nn

from assay.core.hooks import Intervention, PositionGate, ResidAdd, ResidProjectOut, intervene, neuron_dose_scale, record
from assay.core.norms import residual_unit
from assay.core.testing import TINY_FAMILIES

TEXTS = ["The quick brown fox jumps over the lazy dog.", "def f(x): return x", "Hi!"]
CORE = ["qwen3", "qwen3_5", "llama", "gpt2"]
ALL = list(TINY_FAMILIES)
NO_POST_NORM = [f for f in ALL if f not in ("gemma2", "gemma3", "olmo")]  # post-MLP norm families
TOL = dict(atol=1e-9, rtol=1e-9)


def _bias(h, layer):
    mod = h.adapter.down_proj(layer)
    if getattr(mod, "bias", None) is None:
        mod.bias = nn.Parameter(torch.zeros(h.d_model, dtype=h.dtype))
    return mod.bias


def _real(logits, h):
    m = h.tokenize(TEXTS)["attention_mask"].bool()
    return logits[m]


@pytest.mark.parametrize("family", ALL)
@pytest.mark.parametrize("layer", [0, 1])
def test_mul_zero_equals_zeroed_column(make_tiny, family, layer):
    h, ref = make_tiny(family), make_tiny(family)
    n = [3, 17]
    with intervene(h, [Intervention(layer, n, "mul", 0.0)]):
        got = h.forward(TEXTS)
    with torch.no_grad():
        ref.w_out(layer)[:, n] = 0.0
    want = ref.forward(TEXTS)
    torch.testing.assert_close(_real(got, h), _real(want, h), **TOL)
    assert not torch.allclose(_real(got, h), _real(h.forward(TEXTS), h))  # hooks removed, and it mattered


@pytest.mark.parametrize("family", ALL)
def test_mul_scale_equals_scaled_column(make_tiny, family):
    h, ref = make_tiny(family), make_tiny(family)
    with intervene(h, [Intervention(1, 5, "mul", 2.5), Intervention(0, 9, "mul", -1.0)]):
        got = h.forward(TEXTS)
    with torch.no_grad():
        ref.w_out(1)[:, 5] *= 2.5
        ref.w_out(0)[:, 9] *= -1.0
    torch.testing.assert_close(_real(got, h), _real(ref.forward(TEXTS), h), **TOL)


@pytest.mark.parametrize("family", ALL)
@pytest.mark.parametrize("units", ["resid", "raw"])
def test_add_equals_bias_along_column(make_tiny, family, units):
    h, ref = make_tiny(family), make_tiny(family)
    layer, n, v = 1, 11, 1.3
    with intervene(h, [Intervention(layer, n, "add", v, units=units)]):
        got = h.forward(TEXTS)
    scale = neuron_dose_scale(h, layer, [n])[0] if units == "resid" else 1.0
    with torch.no_grad():
        _bias(ref, layer).add_(v * scale * ref.w_out(layer)[:, n])
    torch.testing.assert_close(_real(got, h), _real(ref.forward(TEXTS), h), **TOL)


@pytest.mark.parametrize("family", ALL)
@pytest.mark.parametrize("mode", ["clamp", "mean"])
def test_clamp_and_mean_equal_zeroed_column_plus_bias(make_tiny, family, mode):
    h, ref = make_tiny(family), make_tiny(family)
    layer, n, c = 0, [2, 40], [0.7, -1.9]
    if mode == "clamp":
        ivs = [Intervention(layer, n, "clamp", c)]
        store = None
    else:
        means = torch.zeros(h.d_mlp, dtype=torch.float64)
        means[n] = torch.tensor(c, dtype=torch.float64)
        ivs = [Intervention(layer, n, "mean")]
        store = {layer: means}
    with intervene(h, ivs, store=store):
        got = h.forward(TEXTS)
    with torch.no_grad():
        W = ref.w_out(layer)
        b = _bias(ref, layer)
        for j, cj in zip(n, c):
            b.add_(cj * W[:, j])
            W[:, j] = 0.0
    torch.testing.assert_close(_real(got, h), _real(ref.forward(TEXTS), h), **TOL)


@pytest.mark.parametrize("family", NO_POST_NORM)
@pytest.mark.parametrize("units", ["resid", "raw"])
def test_resid_add_equals_bias(make_tiny, family, units):
    h, ref = make_tiny(family), make_tiny(family)
    assert not h.adapter.has_post_mlp_norm
    layer = 0
    v = torch.randn(h.d_model, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with intervene(h, [ResidAdd(layer, v, scale=0.8, units=units)]):
        got = h.forward(TEXTS)
    delta = 0.8 * (v / v.norm() * residual_unit(h, layer) if units == "resid" else v)
    with torch.no_grad():
        _bias(ref, layer).add_(delta)
    torch.testing.assert_close(_real(got, h), _real(ref.forward(TEXTS), h), **TOL)


@pytest.mark.parametrize("family", CORE)
def test_multiple_layers_and_modes_compose(make_tiny, family):
    h, ref = make_tiny(family), make_tiny(family)
    ivs = [
        Intervention(0, 1, "mul", 0.0),
        Intervention(0, 2, "clamp", 0.5),
        Intervention(1, [7, 8], "add", [0.4, -0.6]),
    ]
    scale = neuron_dose_scale(h, 1, [7, 8])
    with intervene(h, ivs):
        got = h.forward(TEXTS)
    with torch.no_grad():
        W0, W1 = ref.w_out(0), ref.w_out(1)
        W0[:, 1] = 0.0
        _bias(ref, 0).add_(0.5 * W0[:, 2])
        W0[:, 2] = 0.0
        _bias(ref, 1).add_(0.4 * scale[0] * W1[:, 7] - 0.6 * scale[1] * W1[:, 8])
    torch.testing.assert_close(_real(got, h), _real(ref.forward(TEXTS), h), **TOL)


@pytest.mark.parametrize("family", CORE)
def test_add_dose_units(make_tiny, family):
    """On the last layer, resid change at every token has norm |value| * residual_unit."""
    h = make_tiny(family)
    L = h.n_layers - 1
    base = record(h, TEXTS, layers=[], resid=[L])
    with intervene(h, [Intervention(L, 5, "add", -2.0)]):
        new = record(h, TEXTS, layers=[], resid=[L])
    d = (new["resid"][L] - base["resid"][L])[base["mask"]]
    norms = d.norm(dim=-1)
    torch.testing.assert_close(norms, torch.full_like(norms, 2.0 * residual_unit(h, L)), atol=1e-4, rtol=1e-5)
    # direction = -W_down[:, 5]
    w = h.w_out(L)[:, 5].float()
    cos = (d @ w) / (norms * w.norm())
    torch.testing.assert_close(cos, torch.full_like(cos, -1.0), atol=1e-5, rtol=0)


@pytest.mark.parametrize("family", CORE)
@pytest.mark.parametrize("side", ["right", "left"])
def test_positions_are_mask_aware(make_tiny, family, side):
    """positions=[-1] in a padded batch == the same intervention on each sequence alone."""
    h = make_tiny(family)
    h.tokenizer.padding_side = side
    ivs = [Intervention(0, 4, "add", 3.0, positions=[-1]), Intervention(1, 6, "clamp", 2.0, positions=[0, 2])]
    with intervene(h, ivs):
        enc = h.tokenize(TEXTS)
        batched = h.forward(enc)
        singles = [h.forward([t]) for t in TEXTS]
    m = enc["attention_mask"].bool()
    for i, s in enumerate(singles):
        torch.testing.assert_close(batched[i][m[i]], s[0], atol=1e-5, rtol=1e-5)  # padding noise
    # and positions really restrict: earlier tokens unaffected by an edit at the last token
    with intervene(h, [Intervention(0, 4, "add", 3.0, positions=[-1])]):
        a = h.forward([TEXTS[0]])
    b = h.forward([TEXTS[0]])
    torch.testing.assert_close(a[0, :-1], b[0, :-1], atol=1e-10, rtol=0)
    assert (a[0, -1] - b[0, -1]).abs().max() > 1e-6


def test_record_sees_post_intervention_any_nesting(make_tiny):
    h = make_tiny("qwen3")
    iv = Intervention(1, 3, "clamp", 5.0)
    with intervene(h, iv):
        inner = record(h, TEXTS, layers=[1])
    assert torch.all(inner[1][..., 3][inner["mask"]] == 5.0)


def test_hooks_removed_on_exception(make_tiny):
    h = make_tiny("llama")
    base = h.forward(TEXTS)
    with pytest.raises(RuntimeError):
        with intervene(h, Intervention(0, 0, "mul", 0.0)):
            raise RuntimeError("boom")
    torch.testing.assert_close(h.forward(TEXTS), base, atol=0, rtol=0)
    assert all(len(h.adapter.down_proj(l)._forward_pre_hooks) == 0 for l in range(h.n_layers))


def test_generate_with_intervention(make_tiny):
    h = make_tiny("qwen3", dtype="float32")
    out = h.generate(["Hello", "Hi there"], max_new_tokens=4)
    with intervene(h, ResidAdd(0, torch.ones(h.d_model), scale=8.0)):
        steered = h.generate(["Hello", "Hi there"], max_new_tokens=4)
    assert len(out) == 2 and len(steered) == 2
    assert out != steered


def test_bad_inputs(make_tiny):
    h = make_tiny("qwen3")
    with pytest.raises(ValueError):
        Intervention(0, 1, "bogus", 1.0)
    with pytest.raises(ValueError):
        Intervention(0, 1, "add")
    with pytest.raises(IndexError):
        with intervene(h, Intervention(0, h.d_mlp, "mul", 0.0)):
            pass
    with pytest.raises(ValueError):
        with intervene(h, Intervention(0, 1, "mean")):
            pass


def test_post_mlp_norm_detection(make_tiny):
    assert make_tiny("gemma2").adapter.has_post_mlp_norm
    assert make_tiny("olmo").adapter.has_post_mlp_norm  # tiny olmo is OLMo2
    assert not make_tiny("qwen3").adapter.has_post_mlp_norm


@pytest.mark.parametrize("family", CORE)
def test_resid_project_out_orthogonality_idempotence_and_position_gate(make_tiny, family):
    h = make_tiny(family)
    L = 0
    g = torch.Generator().manual_seed(17)
    d = torch.randn(h.d_model, generator=g, dtype=torch.float64) * 3.5  # intentionally unnormalized
    u = d / d.norm()

    # Baseline residual has non-trivial projection onto u
    base_res = record(h, TEXTS, layers=[], resid=[L])
    m = base_res["mask"]
    base_proj = (base_res["resid"][L][m].double() @ u)
    assert float(base_proj.abs().max()) > 1e-2

    # Project out removes u component cleanly and matches exact formula x - (x.u)u
    with intervene(h, ResidProjectOut(L, d)):
        erased = record(h, TEXTS, layers=[], resid=[L])
        logits_once = h.forward(TEXTS)
    erased_proj = (erased["resid"][L][m].double() @ u)
    assert float(erased_proj.abs().max()) < 1e-5  # record() casts to float32
    want_r = base_res["resid"][L][m].double() - base_proj[:, None] * u
    torch.testing.assert_close(erased["resid"][L][m].double(), want_r, atol=1e-5, rtol=1e-5)

    # Idempotence & scale invariance: applying twice or with unit u yields identical logits in float64
    with intervene(h, [ResidProjectOut(L, u), ResidProjectOut(L, d)]):
        logits_twice = h.forward(TEXTS)
    torch.testing.assert_close(_real(logits_once, h), _real(logits_twice, h), atol=1e-11, rtol=1e-11)

    # strength=0 is a no-op; strength=2 reflects across orthogonal hyperplane
    clean_logits = h.forward(TEXTS)
    with intervene(h, ResidProjectOut(L, u, strength=0.0)):
        logits_s0 = h.forward(TEXTS)
    torch.testing.assert_close(_real(logits_s0, h), _real(clean_logits, h), atol=1e-12, rtol=0)
    with intervene(h, ResidProjectOut(L, u, strength=2.0)):
        refl = record(h, TEXTS, layers=[], resid=[L])
    torch.testing.assert_close(refl["resid"][L][m].double() @ u, -base_proj, atol=1e-5, rtol=1e-5)

    # PositionGate restricts erasure to gated positions only
    gate = PositionGate("prefix_only", prompt_lens=2, skip_bos=True)
    with intervene(h, ResidProjectOut(L, u, positions=gate)):
        gated = record(h, TEXTS, layers=[], resid=[L])
    # Position 0 (BOS) and positions >= 2 untouched; position 1 erased
    torch.testing.assert_close(gated["resid"][L][:, 0], base_res["resid"][L][:, 0], atol=1e-6, rtol=0)
    assert float((gated["resid"][L][:, 1].double() @ u).abs().max()) < 1e-5
    torch.testing.assert_close(gated["resid"][L][:, 2:], base_res["resid"][L][:, 2:], atol=1e-6, rtol=0)


def test_resid_project_out_validation(make_tiny):
    h = make_tiny("qwen3")
    with pytest.raises(ValueError, match="non-zero"):
        with intervene(h, ResidProjectOut(0, torch.zeros(h.d_model))):
            pass
    with pytest.raises(ValueError, match="finite"):
        with intervene(h, ResidProjectOut(0, [float("nan")] + [0.0] * (h.d_model - 1))):
            pass
    with pytest.raises(ValueError, match="1-D"):
        with intervene(h, ResidProjectOut(0, torch.ones(h.d_model + 1))):
            pass
    with pytest.raises(IndexError):
        with intervene(h, ResidProjectOut(h.n_layers, torch.ones(h.d_model))):
            pass
    with pytest.raises(ValueError, match="strength"):
        ResidProjectOut(0, torch.ones(h.d_model), strength=float("inf"))
