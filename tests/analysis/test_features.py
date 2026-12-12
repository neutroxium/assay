"""Tests for pure-safetensors SAE loading, SAE falsification audit, LRH audit, FastICA, and basis showdown."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from assay.analysis.features import (
    SAEFeatureAuditResult,
    SAEWeights,
    audit_sae_feature,
    load_sae,
    sae_ablate_residual,
    save_sae,
    tiny_sae,
)
from assay.core.hooks import count_hooks
from assay.core.model import MAX_CONFIG_BYTES
from assay.core.testing import tiny_model


@pytest.mark.parametrize("activation", ("relu", "topk", "jumprelu"))
def test_sae_weights_encode_decode_forward_exactness(activation: str):
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    sae = tiny_sae(h, layer=1, n_features=32, activation=activation, k=4, seed=7)
    assert sae.d_model == 16 and sae.d_sae == 32 and sae.layer == 1
    # Exact unit-norm decoder columns
    col_norms = torch.linalg.vector_norm(sae.W_dec.double(), dim=0)
    assert torch.allclose(col_norms, torch.ones(32, dtype=torch.float64), atol=1e-12)

    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, 7, 16, generator=g, dtype=torch.float64)
    x_hat, z = sae.forward(x)
    assert x_hat.shape == x.shape and z.shape == (5, 7, 32)
    assert torch.equal(z, sae.encode(x))
    assert torch.allclose(x_hat, sae.decode(z), atol=1e-13)
    assert bool((z >= 0.0).all())

    pre = x @ sae.W_enc.t() + sae.b_enc
    if activation == "relu":
        assert torch.allclose(z, torch.relu(pre), atol=1e-13)
    elif activation == "topk":
        l0_per_tok = (z > 0).sum(dim=-1)
        assert int(l0_per_tok.max()) <= 4
        # Every nonzero entry matches pre exactly
        nz = z > 0
        assert torch.allclose(z[nz], pre[nz], atol=1e-13)
    else:
        assert sae.threshold is not None
        expected = torch.where((pre > sae.threshold) & (pre > 0), pre, torch.zeros_like(pre))
        assert torch.allclose(z, expected, atol=1e-13)

    # Exact shape & finite guards
    with pytest.raises(ValueError, match="d_model"):
        sae.encode(torch.zeros(2, 15, dtype=torch.float64))
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad = x.clone()
        bad[0, 0, 0] = float("nan")
        sae.encode(bad)
    with pytest.raises(ValueError, match="d_sae"):
        sae.decode(torch.zeros(2, 31, dtype=torch.float64))


def test_tiny_sae_planted_direction_alignment():
    h = tiny_model("qwen3", seed=1, n_layers=2, d_model=24, d_mlp=48, dtype="float64")
    u = torch.zeros(24, dtype=torch.float64)
    u[3] = 3.0
    u[9] = -4.0
    u_unit = u / torch.linalg.vector_norm(u)

    sae = tiny_sae(h, layer=0, n_features=40, activation="relu", planted_direction=u, seed=2)
    assert torch.allclose(sae.W_dec[:, 0], u_unit, atol=1e-12)
    assert torch.allclose(sae.W_enc[0, :], u_unit, atol=1e-12)
    # Other features orthogonal to u_unit and unit-norm
    cos_others = (sae.W_dec[:, 1:].t() @ u_unit).abs().max()
    assert float(cos_others) < 1e-12
    assert torch.allclose(torch.linalg.vector_norm(sae.W_dec, dim=0), torch.ones(40, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("layout", ("col_feature", "row_feature"))
@pytest.mark.parametrize("activation", ("relu", "topk", "jumprelu"))
def test_load_sae_safetensors_roundtrip_layouts_and_sha256(tmp_path: Path, layout: str, activation: str):
    h = tiny_model("qwen3", seed=2, n_layers=2, d_model=16, d_mlp=32, dtype="float64")
    sae = tiny_sae(h, layer=1, n_features=48, activation=activation, k=6, seed=5)
    out_dir = tmp_path / f"sae_{layout}_{activation}"
    wts_path = save_sae(sae, out_dir, layout=layout)
    expected_sha = hashlib.sha256(wts_path.read_bytes()).hexdigest()

    loaded_dir = load_sae(out_dir)
    loaded_file = load_sae(wts_path)
    for loaded in (loaded_dir, loaded_file):
        assert isinstance(loaded, SAEWeights)
        assert loaded.sha256 == expected_sha
        assert loaded.layer == 1 and loaded.activation == activation
        assert loaded.d_model == 16 and loaded.d_sae == 48
        assert torch.allclose(loaded.W_enc, sae.W_enc, atol=1e-13)
        assert torch.allclose(loaded.W_dec, sae.W_dec, atol=1e-13)
        assert torch.allclose(loaded.b_enc, sae.b_enc, atol=1e-13)
        assert torch.allclose(loaded.b_dec, sae.b_dec, atol=1e-13)
        if activation == "topk":
            assert loaded.k == 6
        if activation == "jumprelu":
            assert loaded.threshold is not None and sae.threshold is not None
            assert torch.allclose(loaded.threshold, sae.threshold, atol=1e-13)


def test_load_sae_linear_keys_log_threshold_and_square_ambiguity(tmp_path: Path):
    # PyTorch nn.Linear naming + log_threshold
    d1 = tmp_path / "linear_jumprelu"
    d1.mkdir()
    w_enc = torch.randn(24, 12, dtype=torch.float32)
    w_dec = torch.randn(12, 24, dtype=torch.float32)
    log_thr = torch.full((24,), -2.0, dtype=torch.float32)
    save_file(
        {"encoder.weight": w_enc, "decoder.weight": w_dec, "log_threshold": log_thr},
        str(d1 / "sae_weights.safetensors"),
    )
    (d1 / "config.json").write_text(json.dumps({"hook_name": "blocks.3.hook_resid_post"}), encoding="utf-8")
    loaded = load_sae(d1)
    assert loaded.layer == 3 and loaded.activation == "jumprelu"
    assert loaded.d_sae == 24 and loaded.d_model == 12
    assert loaded.threshold is not None
    assert torch.allclose(loaded.threshold, torch.exp(log_thr.double()).float(), atol=1e-6)

    # Ambiguous square shape (d_sae == d_model) with raw W_enc/W_dec and NO explicit convention MUST raise ValueError
    d_sq = tmp_path / "ambiguous_square"
    d_sq.mkdir()
    save_file(
        {
            "W_enc": torch.eye(16, dtype=torch.float32),
            "W_dec": torch.eye(16, dtype=torch.float32),
            "b_enc": torch.zeros(16, dtype=torch.float32),
            "b_dec": torch.zeros(16, dtype=torch.float32),
        },
        str(d_sq / "sae_weights.safetensors"),
    )
    (d_sq / "cfg.json").write_text(json.dumps({"layer": 0, "activation": "relu"}), encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous square"):
        load_sae(d_sq)

    # Adding explicit weight_layout disambiguates square shapes cleanly
    (d_sq / "cfg.json").write_text(
        json.dumps({"layer": 0, "activation": "relu", "weight_layout": "row_feature"}),
        encoding="utf-8",
    )
    sq_ok = load_sae(d_sq)
    assert sq_ok.d_sae == 16 and sq_ok.d_model == 16


def test_load_sae_security_boundary_rejections(tmp_path: Path):
    # 1. Pickle refusal (file and directory)
    bad_pt = tmp_path / "evil.pt"
    bad_pt.write_bytes(b"pickle-bytes")
    with pytest.raises(ValueError, match="pickled"):
        load_sae(bad_pt)

    pkl_dir = tmp_path / "pkl_dir"
    pkl_dir.mkdir()
    (pkl_dir / "sae_weights.bin").write_bytes(b"pickle-bytes")
    with pytest.raises(ValueError, match="pickled"):
        load_sae(pkl_dir)

    # 2. Oversized cfg.json (> 2 MiB) refused before parsing
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=16, d_mlp=32, dtype="float32")
    sae = tiny_sae(h, layer=0, n_features=32)
    big_dir = tmp_path / "big_cfg"
    save_sae(sae, big_dir)
    (big_dir / "cfg.json").write_bytes(b"{" + b" " * (MAX_CONFIG_BYTES + 16) + b"}")
    with pytest.raises(ValueError, match="over the"):
        load_sae(big_dir)

    # 3. Malicious / truncated safetensors header refused before safetensors opens it
    bad_hdr = tmp_path / "huge_hdr"
    bad_hdr.mkdir()
    (bad_hdr / "sae_weights.safetensors").write_bytes(struct.pack("<Q", 2**62) + b"{}")
    with pytest.raises(ValueError, match="header"):
        load_sae(bad_hdr)

    # 4. Arbitrary URLs, credentials, UNC paths, and path traversal refused
    for bad_src in (
        "https://evil.example/owner/sae",
        "http://huggingface.co/owner/sae",
        "https://user:pass@huggingface.co/owner/sae",
        "\\\\server\\share\\sae",
        "owner/../other",
    ):
        with pytest.raises(ValueError):
            load_sae(bad_src)


@pytest.mark.parametrize("activation", ("relu", "topk", "jumprelu"))
def test_sae_error_term_preserving_ablation_identity_float64(activation: str):
    h = tiny_model("qwen3", seed=3, n_layers=2, d_model=24, d_mlp=48, dtype="float64")
    sae = tiny_sae(h, layer=0, n_features=40, activation=activation, k=6, seed=4)
    g = torch.Generator().manual_seed(9)
    x = torch.randn(4, 6, 24, generator=g, dtype=torch.float64)

    x_hat, z = sae.forward(x)
    err = x - x_hat
    for f_idx in (0, 5, 19):
        z_abl = z.clone()
        z_abl[..., f_idx] = 0.0
        x_full = sae.decode(z_abl) + err
        x_fast = sae_ablate_residual(sae, x, f_idx)
        assert float((x_fast - x_full).abs().max()) < 1e-12


@pytest.mark.parametrize("layer", (0, 1))
def test_audit_sae_feature_full_axes_planted_alignment_and_sibling_warning(layer: int):
    h = tiny_model("qwen3", seed=4, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    # Plant feature 0 along native MLP neuron 7's exact write column
    w_n7 = h.w_out(layer)[:, 7].detach().double().cpu()
    sae = tiny_sae(h, layer=layer, n_features=32, activation="relu", planted_direction=w_n7, seed=1)
    # Plant a high-cosine sibling at feature 1 (cos ~ 0.90) to verify absorption warning triggers
    with torch.no_grad():
        sib = 0.9 * sae.W_dec[:, 0] + (1.0 - 0.9**2) ** 0.5 * sae.W_dec[:, 2]
        sib = sib / torch.linalg.vector_norm(sib)
        sae.W_dec[:, 1].copy_(sib)
        sae.W_enc[1, :].copy_(sib)

    texts = [
        "The river rose over its banks and flooded the valley.",
        "A small lighthouse stood above the rocky northern coast.",
        "She calculated the integral and checked the boundary.",
        "They gathered around the wooden table before dawn.",
    ]
    hooks_before = count_hooks(h)
    res = audit_sae_feature(
        h,
        sae,
        feature_idx=0,
        target_texts=texts,
        dose=0.5,
        n_controls=5,
        n_mixtures=5,
        seed=2,
        position="last",
    )
    assert isinstance(res, SAEFeatureAuditResult)
    assert count_hooks(h) == hooks_before
    assert res.features_mode == "sae" and res.layer == layer and res.feature_idx == 0
    assert res.error_term_identity_max_diff < 1e-12
    assert res.mean_l0 > 0.0 and res.recon_kl >= 0.0
    # Absorption sibling detection
    assert res.absorption_warning is True
    assert res.top_siblings[0]["feature_idx"] == 1
    assert res.max_sibling_cosine > 0.85
    assert any("absorption" in w.lower() for w in res.warnings)
    # Native MLP neuron alignment recovers exact planted neuron 7
    assert res.top_aligned_neurons[0]["neuron"] == 7
    assert abs(res.max_mlp_cosine - 1.0) < 1e-12
    assert res.eta_u >= 0.0 and res.unembed_energy >= 0.0
    # Null-calibrated p-values & Holm-Bonferroni monotonicity
    for raw_p, holm_p in (
        (res.p_ablation_kl, res.p_ablation_kl_holm),
        (res.p_ablation_selectivity, res.p_ablation_selectivity_holm),
        (res.p_steer_random_features, res.p_steer_random_features_holm),
        (res.p_steer_haar_directions, res.p_steer_haar_directions_holm),
    ):
        assert 0.0 < raw_p <= holm_p <= 1.0
    assert res.ablation_target_kl_ci_95[0] <= res.ablation_target_kl_ci_95[1]
    assert res.steering_target_kl_ci_95[0] <= res.steering_target_kl_ci_95[1]
    d = res.to_dict()
    assert d["kind"] == "features"
    json.dumps(d, allow_nan=False)

