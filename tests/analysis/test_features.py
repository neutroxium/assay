"""Tests for pure-safetensors SAE loading, SAE falsification audit, LRH audit, FastICA, and basis showdown."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from assay.analysis.features import (
    LRH_PRESETS,
    BasisScoreEntry,
    BasisShowdownResult,
    FastICAResult,
    LRHAuditResult,
    SAEFeatureAuditResult,
    SAEWeights,
    audit_linear_representation,
    audit_sae_feature,
    compare_concept_bases,
    fit_fastica,
    get_lrh_preset,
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


def test_load_sae_rejects_unsupported_architecture_and_activation(tmp_path: Path):
    base_dir = tmp_path / "arch_check"
    base_dir.mkdir()
    save_file(
        {
            "W_enc": torch.randn(32, 16, dtype=torch.float32),
            "W_dec": torch.randn(16, 32, dtype=torch.float32),
            "b_enc": torch.zeros(32, dtype=torch.float32),
            "b_dec": torch.zeros(16, dtype=torch.float32),
        },
        str(base_dir / "sae_weights.safetensors"),
    )

    for bad_cfg in (
        {"layer": 0, "architecture": "gated"},
        {"layer": 0, "architecture": "transcoder"},
        {"layer": 0, "architecture": "standard"},
        {"layer": 0, "architecture": "gated", "activation": "relu"},
        {"layer": 0, "activation": "gelu"},
        {"layer": 0, "activation": "unknown_variant"},
        {"layer": 0, "activation": ""},
        {"layer": 0, "activation": 123},
        {"layer": 0, "architecture": "relu", "activation": "topk", "k": 4},
    ):
        (base_dir / "cfg.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported|conflicting"):
            load_sae(base_dir)

    # Valid aliases ("top_k", "jump_relu") remain accepted
    (base_dir / "cfg.json").write_text(
        json.dumps({"layer": 0, "activation": "top_k", "k": 4}),
        encoding="utf-8",
    )
    loaded = load_sae(base_dir)
    assert loaded.activation == "topk" and loaded.k == 4


def test_load_sae_validates_declared_dims_all_branches_including_square(tmp_path: Path):
    # Square matrix (16x16) MUST reject declared d_in / d_sae mismatches
    sq_dir = tmp_path / "sq_dim_check"
    sq_dir.mkdir()
    save_file(
        {
            "W_enc": torch.eye(16, dtype=torch.float32),
            "W_dec": torch.eye(16, dtype=torch.float32),
            "b_enc": torch.zeros(16, dtype=torch.float32),
            "b_dec": torch.zeros(16, dtype=torch.float32),
        },
        str(sq_dir / "sae_weights.safetensors"),
    )
    for bad_cfg in (
        {"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_in": 8, "d_sae": 16},
        {"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_in": 16, "d_sae": 32},
        {"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_model": 12},
        {"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_in": 16, "d_model": 8},
        {"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_in": True},
    ):
        (sq_dir / "cfg.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            load_sae(sq_dir)

    # Matching square dims succeed
    (sq_dir / "cfg.json").write_text(
        json.dumps({"layer": 0, "activation": "relu", "weight_layout": "col_feature", "d_in": 16, "d_sae": 16}),
        encoding="utf-8",
    )
    ok_sq = load_sae(sq_dir)
    assert ok_sq.d_model == 16 and ok_sq.d_sae == 16

    # Non-square matrix without biases MUST also reject wrong declared d_in / d_sae
    rect_dir = tmp_path / "rect_dim_check"
    rect_dir.mkdir()
    save_file(
        {
            "encoder.weight": torch.randn(32, 16, dtype=torch.float32),
            "decoder.weight": torch.randn(16, 32, dtype=torch.float32),
        },
        str(rect_dir / "sae_weights.safetensors"),
    )
    for bad_cfg in (
        {"layer": 0, "activation": "relu", "d_in": 12, "d_sae": 32},
        {"layer": 0, "activation": "relu", "d_in": 16, "d_sae": 64},
        {"layer": 0, "activation": "relu", "d_in": 16, "d_sae": 16},
    ):
        (rect_dir / "cfg.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            load_sae(rect_dir)


def test_load_sae_strict_apply_b_dec_to_input_parsing(tmp_path: Path):
    d = tmp_path / "bool_parse"
    d.mkdir()
    save_file(
        {
            "W_enc": torch.randn(24, 12, dtype=torch.float32),
            "W_dec": torch.randn(12, 24, dtype=torch.float32),
            "b_enc": torch.zeros(24, dtype=torch.float32),
            "b_dec": torch.zeros(12, dtype=torch.float32),
        },
        str(d / "sae_weights.safetensors"),
    )
    for raw_val, expected in (
        (False, False),
        (True, True),
        ("false", False),
        ("False", False),
        ("0", False),
        ("no", False),
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
    ):
        (d / "cfg.json").write_text(
            json.dumps({"layer": 0, "activation": "relu", "apply_b_dec_to_input": raw_val}),
            encoding="utf-8",
        )
        loaded = load_sae(d)
        assert loaded.apply_b_dec_to_input is expected, (raw_val, loaded.apply_b_dec_to_input)

    for bad_val in ("maybe", "", "2", 1, 0, ["false"]):
        (d / "cfg.json").write_text(
            json.dumps({"layer": 0, "activation": "relu", "apply_b_dec_to_input": bad_val}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="apply_b_dec_to_input"):
            load_sae(d)


def test_load_sae_expected_sha256_and_config_provenance_binding(tmp_path: Path):
    h = tiny_model("qwen3", seed=9, n_layers=2, d_model=16, d_mlp=32, dtype="float32")
    sae = tiny_sae(h, layer=0, n_features=32, activation="relu", seed=3)
    d = tmp_path / "prov_sae"
    wts_path = save_sae(sae, d, layout="col_feature")
    true_sha = hashlib.sha256(wts_path.read_bytes()).hexdigest()

    # Exact expected_sha256 passes (case-insensitive)
    loaded_ok = load_sae(d, expected_sha256=true_sha.upper())
    assert loaded_ok.sha256 == true_sha
    assert len(loaded_ok.config_sha256) == 64
    assert len(loaded_ok.provenance_sha256) == 64

    # Mismatched or malformed expected_sha256 fails closed
    wrong_sha = ("0" if true_sha[0] != "0" else "1") + true_sha[1:]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_sae(d, expected_sha256=wrong_sha)
    with pytest.raises(ValueError, match="64-character hex"):
        load_sae(d, expected_sha256="not-a-sha")

    # Different configs on IDENTICAL weight bytes MUST yield distinct config_sha256 and provenance_sha256
    cfg_orig = json.loads((d / "cfg.json").read_text(encoding="utf-8"))
    cfg_bdec = dict(cfg_orig, apply_b_dec_to_input=True)
    (d / "cfg.json").write_text(json.dumps(cfg_bdec), encoding="utf-8")
    loaded_bdec = load_sae(d, expected_sha256=true_sha)
    assert loaded_bdec.sha256 == loaded_ok.sha256
    assert loaded_bdec.config_sha256 != loaded_ok.config_sha256
    assert loaded_bdec.provenance_sha256 != loaded_ok.provenance_sha256

    cfg_topk = dict(cfg_orig, activation="topk", k=4)
    (d / "cfg.json").write_text(json.dumps(cfg_topk), encoding="utf-8")
    loaded_topk = load_sae(d, expected_sha256=true_sha)
    assert loaded_topk.sha256 == loaded_ok.sha256
    assert loaded_topk.provenance_sha256 not in {loaded_ok.provenance_sha256, loaded_bdec.provenance_sha256}

    # Identical config on DIFFERENT weight bytes shares config_sha256 but has distinct provenance_sha256
    sae2 = tiny_sae(h, layer=0, n_features=32, activation="relu", seed=4)
    d2 = tmp_path / "prov_sae_2"
    save_sae(sae2, d2, layout="col_feature")
    loaded_other_wts = load_sae(d2)
    assert loaded_other_wts.sha256 != loaded_ok.sha256
    assert loaded_other_wts.config_sha256 == loaded_ok.config_sha256
    assert loaded_other_wts.provenance_sha256 != loaded_ok.provenance_sha256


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


def _make_planted_lrh_model(*, causal_readout: bool = True):
    """Build a tiny qwen3 model where positive tokens ('A'..'N') and negative tokens ('a'..'n') separate linearly
    along e_0 with distinct per-token orthogonal backgrounds on coordinates 1..d-1.

    When ``causal_readout=True``, ``lm_head`` strongly reads ``e_0`` (all 4 LRH axes pass at default alpha=0.05);
    when ``causal_readout=False``, ``e_0`` sits in the unembedding nullspace (Read + Cross-Template pass while
    Erase + Steer fail -> ``lrh_dissociation=True`` when sufficiently powered).
    """
    h = tiny_model("qwen3", seed=21, n_layers=2, d_model=24, d_mlp=48, dtype="float64")
    pos_chars = "ABCDEFGHIJKLMN"
    neg_chars = "OPQRSTUVWXYZ!?"
    pos_ids = [h.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in pos_chars]
    neg_ids = [h.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in neg_chars]

    with torch.no_grad():
        for p in h.model.parameters():
            p.zero_()
        emb = h.adapter.embed().weight
        # Constant anchor on last coord keeps final RMSNorm unsaturated; distinct small variation on 1..d-2
        # ensures TRAIN label-permutation directions span orthogonal coordinates rather than collapsing onto e_0.
        g = torch.Generator().manual_seed(22)
        emb[:, 1:-1] = torch.randn(emb.shape[0], emb.shape[1] - 2, generator=g, dtype=torch.float64) * 0.25
        emb[:, -1] = 5.0
        for pid in pos_ids:
            emb[pid, 0] = 0.8
        for nid in neg_ids:
            emb[nid, 0] = -0.8

        h.adapter.final_norm().weight.fill_(1.0)
        lm = h.adapter.lm_head()
        if lm.weight.data_ptr() == emb.data_ptr():
            lm.weight = torch.nn.Parameter(lm.weight.detach().clone())
        lm.weight.zero_()
        # Moderate random readout on orthogonal coordinates 1..d-2
        lm.weight[:, 1:-1] = (
            torch.randn(lm.weight.shape[0], lm.weight.shape[1] - 2, generator=g, dtype=torch.float64) * 0.1
        )
        if causal_readout:
            # Unsaturated causal readout on e_0 so both erasing and +-steering e_0 dominate label-perm controls
            lm.weight[:10, 0] = 2.0
            lm.weight[10:20, 0] = -2.0
    return h


def test_lrh_presets_and_audit_end_to_end():
    assert set(LRH_PRESETS) == {"factual_vs_math", "formal_vs_casual", "sentiment"}
    for name in LRH_PRESETS:
        p = get_lrh_preset(name)
        assert len(p["pos_a"]) == 10 and len(p["neg_a"]) == 10
        assert len(p["pos_b"]) == 10 and len(p["neg_b"]) == 10
        assert not (set(p["pos_a"] + p["neg_a"]) & set(p["pos_b"] + p["neg_b"]))

    h = tiny_model("qwen3", seed=5, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    hooks_before = count_hooks(h)
    res = audit_linear_representation(
        h,
        layer=1,
        preset="sentiment",
        dose=0.5,
        n_controls=5,
        n_perm=19,
        seed=0,
    )
    assert isinstance(res, LRHAuditResult)
    assert count_hooks(h) == hooks_before
    assert res.features_mode == "lrh" and res.preset == "sentiment"
    assert res.has_template_b is True
    assert res.cross_template_cosine is not None and -1.0 <= res.cross_template_cosine <= 1.0
    assert res.transfer_auroc_a_to_b is not None and res.transfer_auroc_b_to_a is not None
    assert set(res.verdict_matrix) == {"read_passes", "erase_passes", "steer_passes", "cross_template_passes"}
    d = res.to_dict()
    assert d["kind"] == "features"
    json.dumps(d, allow_nan=False)


def test_audit_linear_representation_planted_all_axes_and_dissociation_and_zero_leakage():
    # Template A and Template B end on distinct pos ('A'..'N') vs neg ('O'..'Z','!','?') cue tokens with disjoint prefixes
    pos_chars = "ABCDEFGHIJKLMN"
    neg_chars = "OPQRSTUVWXYZ!?"
    pos_a = [f"alpha prefix {i} {pos_chars[i]}" for i in range(14)]
    neg_a = [f"alpha prefix {i} {neg_chars[i]}" for i in range(14)]
    pos_b = [f"omega context {i} {pos_chars[i]}" for i in range(14)]
    neg_b = [f"omega context {i} {neg_chars[i]}" for i in range(14)]
    collateral = [
        "unrelated lower passage one",
        "unrelated lower passage two",
        "unrelated lower passage three",
        "unrelated lower passage four",
        "unrelated lower passage five",
        "unrelated lower passage six",
    ]

    # Case 1: Causal linear representation -> all 4 axes PASS at DEFAULT alpha=0.05 (no alpha=0.35 workaround!)
    h_causal = _make_planted_lrh_model(causal_readout=True)
    hooks_before = count_hooks(h_causal)
    r_all = audit_linear_representation(
        h_causal,
        layer=0,
        pos_texts=pos_a,
        neg_texts=neg_a,
        pos_template_b=pos_b,
        neg_template_b=neg_b,
        collateral_texts=collateral,
        dose=0.5,
        seed=0,
        include_orthogonal_diagnostic=True,
    )
    assert count_hooks(h_causal) == hooks_before
    assert r_all.alpha == 0.05 and r_all.n_controls == 79 and r_all.n_perm == 99
    assert r_all.power_sufficient is True
    assert not any("UNDERPOWERED" in w for w in r_all.warnings)
    assert r_all.calibration_null == "exchangeable_label_permutation"
    assert r_all.read_auroc == 1.0 and r_all.p_read == pytest.approx(1.0 / 100.0, abs=1e-12)
    assert r_all.erase_proj_drop > 0.90
    assert r_all.p_erase_holm <= 0.05 + 1e-12
    assert r_all.steer_monotonic is True
    assert r_all.steer_proj_shift_pos > 0.0 and r_all.steer_proj_shift_neg < 0.0
    assert r_all.p_steer_holm <= 0.05 + 1e-12
    assert r_all.cross_template_cosine is not None and r_all.cross_template_cosine > 0.85
    assert r_all.transfer_auroc_a_to_b == 1.0 and r_all.transfer_auroc_b_to_a == 1.0
    assert r_all.p_cross_template == pytest.approx(1.0 / 100.0, abs=1e-12)
    assert all(v is True for v in r_all.verdict_matrix.values())
    assert r_all.lrh_dissociation is False
    assert r_all.orthogonal_diagnostic is not None and r_all.p_erase_vs_orthogonal is not None
    json.dumps(r_all.to_dict(), allow_nan=False)

    # Case 2: Nullspace linear direction at DEFAULT alpha=0.05 -> Read & Cross-Template PASS, Erase & Steer FAIL -> dissociation=True
    h_null = _make_planted_lrh_model(causal_readout=False)
    r_dis = audit_linear_representation(
        h_null,
        layer=0,
        pos_texts=pos_a,
        neg_texts=neg_a,
        pos_template_b=pos_b,
        neg_template_b=neg_b,
        collateral_texts=collateral,
        dose=0.5,
        seed=0,
    )
    assert r_dis.power_sufficient is True
    assert r_dis.read_auroc == 1.0 and r_dis.verdict_matrix["read_passes"] is True
    assert r_dis.verdict_matrix["cross_template_passes"] is True
    assert r_dis.verdict_matrix["erase_passes"] is False
    assert r_dis.verdict_matrix["steer_passes"] is False
    assert r_dis.lrh_dissociation is True

    # Case 3: Underpowered causal axes -> emits UNDERPOWERED warning and forces lrh_dissociation=False!
    r_under = audit_linear_representation(
        h_null,
        layer=0,
        pos_texts=pos_a,
        neg_texts=neg_a,
        pos_template_b=pos_b,
        neg_template_b=neg_b,
        collateral_texts=collateral,
        dose=0.5,
        n_controls=9,
        n_perm=99,
        alpha=0.05,
        seed=0,
    )
    assert r_under.power_sufficient is False
    assert r_under.axis_power["erase"]["underpowered"] is True
    assert r_under.axis_power["steer"]["underpowered"] is True
    assert r_under.axis_power["erase"]["min_attainable_p_holm"] == pytest.approx(0.4, abs=1e-12)
    assert r_under.verdict_matrix["read_passes"] is True
    assert r_under.verdict_matrix["erase_passes"] is False
    assert r_under.lrh_dissociation is False
    assert any("UNDERPOWERED:" in w for w in r_under.warnings)

    # Case 4: Zero eval leakage: mutating ONLY eval split leaves train_split_sha256, direction_norm, train_auroc identical
    s_split_a = np.random.SeedSequence(0).spawn(7)[0]
    rng = np.random.default_rng(s_split_a)
    pos_ord = rng.permutation(len(pos_a)).tolist()
    neg_ord = rng.permutation(len(neg_a)).tolist()
    pos_eval_idx = set(pos_ord[7:])
    neg_eval_idx = set(neg_ord[7:])
    pos_a_mut = [f"mutated eval pos {i} Q" if i in pos_eval_idx else pos_a[i] for i in range(14)]
    neg_a_mut = [f"mutated eval neg {i} Z" if i in neg_eval_idx else neg_a[i] for i in range(14)]

    r_mut = audit_linear_representation(
        h_causal,
        layer=0,
        pos_texts=pos_a_mut,
        neg_texts=neg_a_mut,
        collateral_texts=collateral,
        dose=0.5,
        n_controls=3,
        n_perm=9,
        seed=0,
    )
    assert r_mut.train_split_sha256 == r_all.train_split_sha256
    assert r_mut.eval_split_sha256 != r_all.eval_split_sha256
    assert r_mut.direction_norm == r_all.direction_norm
    assert r_mut.train_auroc == r_all.train_auroc
    assert r_mut.has_template_b is False and r_mut.verdict_matrix["cross_template_passes"] is None


def test_lrh_60trial_random_label_calibration_tiny_qwen3():
    """Exchangeable TRAIN label-permutation calibration keeps random-label p_erase <= 0.05 rate <= 0.15 (not 34-55%)."""
    h = tiny_model("qwen3", seed=3, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    pool = [
        "The river rose quietly above the stone bridge at dawn.",
        "Three copper coins rested inside the dusty drawer.",
        "A pale cloud drifted over the northern pine ridge.",
        "She measured the wooden shelf before cutting the board.",
        "Bright lanterns swayed along the narrow harbor walk.",
        "Old maps showed two creeks meeting near the mill.",
        "He folded the letter twice and sealed the envelope.",
        "Fresh snow covered the roof tiles before sunrise.",
        "A small sparrow perched on the iron garden fence.",
        "They carried heavy baskets down the gravel road.",
        "Warm steam rose from the kettle on the iron stove.",
        "Four tall windows faced the quiet stone courtyard.",
        "The baker dusted flour across the long maple table.",
        "A silver compass pointed steadily toward the peak.",
        "Dry leaves gathered beside the weathered oak gate.",
        "Two cyclists paused at the bend above the valley.",
    ]
    collateral = [
        "Evening shadows stretched across the quiet square.",
        "Glass jars lined the upper cupboard in neat rows.",
    ]

    rng = np.random.default_rng(12345)
    p_erases: list[float] = []
    p_er_targets: list[float] = []
    p_er_sels: list[float] = []
    p_steers: list[float] = []
    for trial in range(60):
        perm = rng.permutation(len(pool)).tolist()
        pos_t = [pool[i] for i in perm[:8]]
        neg_t = [pool[i] for i in perm[8:]]
        res = audit_linear_representation(
            h,
            layer=1,
            pos_texts=pos_t,
            neg_texts=neg_t,
            collateral_texts=collateral,
            dose=0.5,
            n_controls=19,
            n_perm=19,
            seed=trial,
        )
        p_erases.append(res.p_erase)
        p_er_targets.append(res.p_erase_target)
        p_er_sels.append(res.p_erase_selectivity)
        p_steers.append(res.p_steer)

    fpr_erase = sum(1 for p in p_erases if p <= 0.05 + 1e-12) / 60.0
    fpr_target = sum(1 for p in p_er_targets if p <= 0.05 + 1e-12) / 60.0
    fpr_sel = sum(1 for p in p_er_sels if p <= 0.05 + 1e-12) / 60.0
    fpr_steer = sum(1 for p in p_steers if p <= 0.05 + 1e-12) / 60.0
    assert fpr_erase <= 0.15, f"p_erase FPR={fpr_erase:.3f} > 0.15"
    assert fpr_target <= 0.15, f"p_erase_target FPR={fpr_target:.3f} > 0.15"
    assert fpr_sel <= 0.15, f"p_erase_selectivity FPR={fpr_sel:.3f} > 0.15"
    assert fpr_steer <= 0.15, f"p_steer FPR={fpr_steer:.3f} > 0.15"


def test_lrh_and_compare_strict_unique_prompt_disjointness_and_overlap():
    h = tiny_model("qwen3", seed=0, n_layers=2, d_model=32, d_mlp=64, dtype="float32")
    good_pos = [f"positive unique sentence {i}" for i in range(6)]
    good_neg = [f"negative unique sentence {i}" for i in range(6)]

    # 1. Bare str/bytes rejected with TypeError
    with pytest.raises(TypeError, match="not a bare str"):
        audit_linear_representation(h, 0, pos_texts="not a list", neg_texts=good_neg, n_controls=2, n_perm=2)
    with pytest.raises(TypeError, match="not a bare bytes"):
        compare_concept_bases(h, 0, pos_texts=b"bytes", neg_texts=good_neg, n_controls=2)  # type: ignore[arg-type]

    # 2. Repeated prompt ["apple"] * 12 collapses to 1 unique prompt -> ValueError
    with pytest.raises(ValueError, match="at least 4 unique"):
        audit_linear_representation(h, 0, pos_texts=["apple"] * 12, neg_texts=good_neg, n_controls=2, n_perm=2)
    with pytest.raises(ValueError, match="at least 4 unique"):
        compare_concept_bases(h, 0, pos_texts=["apple"] * 12, neg_texts=good_neg, n_controls=2)

    # 3. Class overlap between pos and neg rejected
    with pytest.raises(ValueError, match="identical prompt"):
        audit_linear_representation(
            h, 0, pos_texts=good_pos, neg_texts=[good_pos[0], *good_neg[:5]], n_controls=2, n_perm=2
        )

    # 4. Template A / Template B overlap rejected unless allow_overlap=True (which forces exploratory & blocks passes)
    tpl_b_pos_overlap = [good_pos[0], *[f"tpl b pos {i}" for i in range(5)]]
    tpl_b_neg = [f"tpl b neg {i}" for i in range(6)]
    with pytest.raises(ValueError, match="Template A and Template B share"):
        audit_linear_representation(
            h,
            0,
            pos_texts=good_pos,
            neg_texts=good_neg,
            pos_template_b=tpl_b_pos_overlap,
            neg_template_b=tpl_b_neg,
            n_controls=2,
            n_perm=2,
        )
    r_ov = audit_linear_representation(
        h,
        0,
        pos_texts=good_pos,
        neg_texts=good_neg,
        pos_template_b=tpl_b_pos_overlap,
        neg_template_b=tpl_b_neg,
        n_controls=2,
        n_perm=2,
        allow_overlap=True,
    )
    assert r_ov.exploratory is True
    assert all(v is False for v in r_ov.verdict_matrix.values())
    assert r_ov.lrh_dissociation is False
    assert any("EXPLORATORY:" in w for w in r_ov.warnings)


@pytest.mark.parametrize("mixing_kind", ("orthogonal", "invertible"))
def test_fit_fastica_recovers_super_gaussian_sources_and_directions(mixing_kind: str):
    rng = np.random.default_rng(42)
    n, d = 2500, 5
    # Independent super-Gaussian Laplace sources (unit scale)
    S_true = rng.laplace(loc=0.0, scale=1.0, size=(n, d))
    S_true = S_true - S_true.mean(axis=0, keepdims=True)

    M = rng.standard_normal((d, d))
    if mixing_kind == "orthogonal":
        A_true, _ = np.linalg.qr(M)
    else:
        # Well-conditioned non-orthogonal invertible mixing matrix
        A_true = M + 2.5 * np.eye(d)
    X = S_true @ A_true.T

    ica = fit_fastica(X, n_components=d, max_iter=300, tol=1e-6, seed=0)
    assert isinstance(ica, FastICAResult)
    assert ica.converged is True and ica.n_components == d
    assert np.allclose(np.linalg.norm(ica.components, axis=1), np.ones(d), atol=1e-12)

    # Check source recovery up to permutation & sign (mean |cos| > 0.98)
    S_hat = ica.transform(X)
    S_t_norm = S_true / np.linalg.norm(S_true, axis=0, keepdims=True)
    S_h_norm = S_hat / np.linalg.norm(S_hat, axis=0, keepdims=True)
    cos_src = np.abs(S_t_norm.T @ S_h_norm)
    best_src = cos_src.max(axis=1)
    assert float(best_src.mean()) > 0.98, best_src
    # Distinct permutation match (bijection)
    assert len(set(cos_src.argmax(axis=1).tolist())) == d

    # Check mixing direction recovery up to permutation & sign (mean |cos| > 0.98)
    A_t_unit = A_true / np.linalg.norm(A_true, axis=0, keepdims=True)  # [d, d] columns
    cos_dir = np.abs(A_t_unit.T @ ica.components.T)
    best_dir = cos_dir.max(axis=1)
    assert float(best_dir.mean()) > 0.98, best_dir


def test_fit_fastica_handles_rank_deficient_n_less_than_d():
    rng = np.random.default_rng(7)
    X = rng.laplace(size=(10, 64))
    ica = fit_fastica(X, n_components=8, seed=3)
    assert ica.n_components == 8 and ica.effective_rank == 9
    assert np.isfinite(ica.components).all() and np.isfinite(ica.unmixing).all()
    assert np.allclose(np.linalg.norm(ica.components, axis=1), np.ones(8), atol=1e-12)
    # Deterministic across repeated calls
    ica2 = fit_fastica(X, n_components=8, seed=3)
    assert np.array_equal(ica.components, ica2.components)


def test_compare_concept_bases_four_way_showdown_and_zero_eval_leakage():
    h = tiny_model("qwen3", seed=9, n_layers=2, d_model=32, d_mlp=64, dtype="float64")
    sae = tiny_sae(h, layer=1, n_features=40, activation="topk", k=6, seed=2)
    hooks_before = count_hooks(h)

    res = compare_concept_bases(
        h,
        layer=1,
        sae=sae,
        preset="factual_vs_math",
        n_ica_components=6,
        n_controls=5,
        dose=0.5,
        train_frac=0.5,
        seed=1,
    )
    assert isinstance(res, BasisShowdownResult)
    assert count_hooks(h) == hooks_before
    assert res.features_mode == "compare" and res.has_sae is True
    basis_names = [b.basis for b in res.bases]
    assert basis_names == ["linear_probe", "native_mlp_neuron", "fastica", "sae_feature"]
    for b in res.bases:
        assert isinstance(b, BasisScoreEntry)
        assert 0.0 <= b.heldout_auroc <= 1.0
        assert 0.0 < b.p_erasure_selectivity <= b.p_erasure_selectivity_holm <= 1.0
        assert 0.0 < b.p_steering_kl <= b.p_steering_kl_holm <= 1.0

    # Pairwise cosine matrix is exact, symmetric, unit-diagonal
    assert set(res.pairwise_cosines) == set(basis_names)
    for bi in basis_names:
        assert res.pairwise_cosines[bi][bi] == 1.0
        for bj in basis_names:
            c_ij = res.pairwise_cosines[bi][bj]
            c_ji = res.pairwise_cosines[bj][bi]
            assert -1.0 <= c_ij <= 1.0 and abs(c_ij - c_ji) < 1e-12
    d = res.to_dict()
    assert d["kind"] == "features"
    json.dumps(d, allow_nan=False)

    # Without SAE -> 3 bases cleanly
    res3 = compare_concept_bases(h, layer=1, sae=None, preset="formal_vs_casual", n_ica_components=4, n_controls=3, seed=0)
    assert res3.has_sae is False
    assert [b.basis for b in res3.bases] == ["linear_probe", "native_mlp_neuron", "fastica"]
    json.dumps(res3.to_dict(), allow_nan=False)

    # Zero eval leakage: mutating ONLY eval prompts leaves TRAIN split, selections, and pairwise_cosines bit-identical
    p_info = get_lrh_preset("factual_vs_math")
    pos_a, neg_a = p_info["pos_a"], p_info["neg_a"]
    s_split = np.random.SeedSequence(1).spawn(4)[0]
    rng = np.random.default_rng(s_split)
    pos_ev_idx = set(rng.permutation(len(pos_a)).tolist()[5:])
    neg_ev_idx = set(rng.permutation(len(neg_a)).tolist()[5:])
    pos_mut = [f"totally different eval positive text {i}" if i in pos_ev_idx else pos_a[i] for i in range(10)]
    neg_mut = [f"totally different eval negative text {i}" if i in neg_ev_idx else neg_a[i] for i in range(10)]

    res_mut = compare_concept_bases(
        h,
        layer=1,
        sae=sae,
        pos_texts=pos_mut,
        neg_texts=neg_mut,
        n_ica_components=6,
        n_controls=3,
        dose=0.5,
        train_frac=0.5,
        seed=1,
    )
    assert res_mut.train_split_sha256 == res.train_split_sha256
    assert res_mut.eval_split_sha256 != res.eval_split_sha256
    assert [b.selection_info for b in res_mut.bases] == [b.selection_info for b in res.bases]
    assert [b.train_auroc for b in res_mut.bases] == [b.train_auroc for b in res.bases]
    assert res_mut.pairwise_cosines == res.pairwise_cosines


def test_features_cli_all_modes_prereg_report_compare_and_exports(capsys, tmp_path):
    import assay
    import assay.analysis
    from assay import cli
    from assay.analysis.compare import compare_runs
    from assay.analysis.report import detect_report_kind, render_html_report, render_markdown_report
    from assay.core.prereg import PreregSpec, infer_result_kind, verify_result_against_prereg

    # 1. Public lazy exports across assay and assay.analysis
    export_names = (
        "SAE_ACTIVATIONS",
        "SAEWeights",
        "load_sae",
        "save_sae",
        "tiny_sae",
        "sae_ablate_residual",
        "SAEFeatureAuditResult",
        "audit_sae_feature",
        "LRH_PRESETS",
        "get_lrh_preset",
        "LRHAuditResult",
        "audit_linear_representation",
        "FastICAResult",
        "fit_fastica",
        "BasisScoreEntry",
        "BasisShowdownResult",
        "compare_concept_bases",
    )
    for name in export_names:
        assert name in assay.__all__ and name in assay.analysis.__all__
        assert getattr(assay, name) is getattr(assay.analysis, name)

    # Save a real tiny SAE on disk to test --sae PATH in addition to --sae tiny
    h_tiny = tiny_model("qwen3", n_layers=4, d_model=64, d_mlp=256)
    sae_dir = tmp_path / "disk_sae"
    save_sae(tiny_sae(h_tiny, layer=1, n_features=32, activation="relu", seed=0), sae_dir)

    pos_f = tmp_path / "pos.txt"
    neg_f = tmp_path / "neg.txt"
    pos_f.write_text("\n".join(f"Positive sample sentence {i} about rivers." for i in range(6)), encoding="utf-8")
    neg_f.write_text("\n".join(f"Negative sample sentence {i} about rocks." for i in range(6)), encoding="utf-8")

    runs = [
        ("lrh", ["features", "--tiny", "--mode", "lrh", "--layer", "1", "--preset", "sentiment",
                 "--dose", "0.5", "--n-controls", "2", "--n-perm", "9", "--seed", "0"]),
        ("sae_tiny", ["features", "--tiny", "--mode", "sae", "--layer", "1", "--sae", "tiny",
                      "--feature-idx", "0", "--dose", "0.5", "--n-controls", "2", "--n-mixtures", "2", "--seed", "0"]),
        ("sae_disk", ["features", "--tiny", "--mode", "sae", "--sae", str(sae_dir),
                      "--feature-idx", "1", "--dose", "0.5", "--n-controls", "2", "--n-mixtures", "2", "--seed", "0"]),
        ("compare", ["features", "--tiny", "--mode", "compare", "--layer", "1", "--sae", "tiny",
                     "--pos-file", str(pos_f), "--neg-file", str(neg_f), "--n-ica", "4", "--n-controls", "2", "--seed", "0"]),
    ]
    saved: dict[str, dict] = {}
    for tag, argv in runs:
        out_p = tmp_path / f"feat_{tag}.json"
        rc = cli.main([*argv, "--json", "--out", str(out_p)])
        cap = capsys.readouterr()
        assert rc == 0, (tag, cap.err)
        assert "Traceback" not in cap.err
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        saved[tag] = payload
        assert payload["kind"] == "features"
        assert infer_result_kind(payload) == "features"
        assert detect_report_kind(payload) == "features"

        # Markdown & HTML reports
        md = render_markdown_report(out_p)
        html_doc = render_html_report(out_p)
        assert md.startswith("# Assay Report: features") and "| " in md, tag
        assert html_doc.startswith("<!DOCTYPE html>") and "<script" not in html_doc.lower(), tag

        # Prereg verification
        spec = PreregSpec(verb="features", model=payload["model"], n_controls=2, seed=0)
        ver = verify_result_against_prereg(payload, spec)
        assert ver.passed is True, (tag, ver.deviations)

        # Human-readable text mode
        rc_txt = cli.main(argv)
        assert rc_txt == 0 and capsys.readouterr().out.strip()

    # compare_runs reproducibility, numeric drift, verdict flip, and mode diff
    c_same = compare_runs(saved["lrh"], saved["lrh"])
    assert c_same.exact_match is True and c_same.numeric_match is True and c_same.n_metrics_compared > 5

    lrh_mut = json.loads(json.dumps(saved["lrh"]))
    lrh_mut["verdict_matrix"]["read_passes"] = not bool(lrh_mut["verdict_matrix"]["read_passes"])
    c_ver = compare_runs(saved["lrh"], lrh_mut)
    assert c_ver.exact_match is False and c_ver.n_verdict_changes >= 1

    c_diff_mode = compare_runs(saved["lrh"], saved["compare"])
    assert c_diff_mode.exact_match is False and any(s.field == "features_mode" for s in c_diff_mode.setting_diffs)

    # Clean exit code 2 errors without tracebacks
    for bad_argv in (
        ["features", "--tiny", "--mode", "sae"],  # missing --sae
        ["features", "--tiny", "--mode", "lrh", "--preset", "sentiment", "--pos-file", str(pos_f), "--neg-file", str(neg_f)],
        ["features", "--tiny", "--mode", "lrh", "--pos-file", str(pos_f)],  # missing --neg-file
        ["features", "--tiny", "--mode", "lrh", "--train-frac", "1.0"],
        ["features", "--tiny", "--mode", "lrh", "--preset", "injection"],
        ["features", "--tiny", "--mode", "sae", "--sae", "tiny", "--sae-subfolder", "layer_1"],
        ["features", "--tiny", "--mode", "sae", "--sae", "tiny", "--sae-revision", "main"],
        ["features", "--tiny", "--mode", "lrh", "--sae-subfolder", "layer_1"],
    ):
        rc = cli.main(bad_argv)
        err = capsys.readouterr().err
        assert rc == 2 and "Traceback" not in err, (bad_argv, rc, err)


def test_load_sae_subfolder_local_hub_cli_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    import sys
    import types

    from assay import cli

    h = tiny_model("qwen3", seed=0, n_layers=4, d_model=64, d_mlp=256, dtype="float32")
    sae = tiny_sae(h, layer=1, n_features=32, activation="jumprelu", seed=4)

    # 1. Local directory mimicking Hub subfolder layout (e.g. Gemma-Scope / Qwen-Scope)
    repo_dir = tmp_path / "hub_layout_repo"
    sub_rel = "layer_1/width_16k/average_l0_42"
    sub_dir = repo_dir / sub_rel
    wts_path = save_sae(sae, sub_dir, layout="row_feature")
    expected_sha = hashlib.sha256(wts_path.read_bytes()).hexdigest()

    loaded = load_sae(repo_dir, subfolder=sub_rel, expected_sha256=expected_sha)
    assert loaded.sha256 == expected_sha
    assert loaded.layer == 1 and loaded.activation == "jumprelu"
    assert loaded.d_model == 64 and loaded.d_sae == 32
    assert torch.allclose(loaded.W_enc, sae.W_enc, atol=1e-6)
    assert torch.allclose(loaded.W_dec, sae.W_dec, atol=1e-6)
    assert loaded.threshold is not None and sae.threshold is not None
    assert torch.allclose(loaded.threshold, sae.threshold, atol=1e-6)

    # CLI wiring: assay features --mode sae --sae <repo_dir> --sae-subfolder <sub_rel>
    rc = cli.main([
        "features", "--tiny", "--mode", "sae", "--sae", str(repo_dir),
        "--sae-subfolder", sub_rel, "--feature-idx", "0", "--dose", "0.5",
        "--n-controls", "2", "--n-mixtures", "2", "--seed", "0", "--json",
    ])
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    payload = json.loads(cap.out)
    assert payload["kind"] == "features" and payload["features_mode"] == "sae"
    assert payload["sae_activation"] == "jumprelu" and payload["sae_d_sae"] == 32

    # 2. Mocked hf_hub_download forwards subfolder & revision cleanly under preflight boundary
    seen_calls: list[dict[str, object]] = []

    def _fake_download(repo_id: str, filename: str, **kw):
        seen_calls.append({"repo_id": repo_id, "filename": filename, **kw})
        cand = repo_dir / str(kw.get("subfolder") or "") / filename
        if cand.is_file():
            return str(cand)

        class EntryNotFoundError(FileNotFoundError):
            pass

        raise EntryNotFoundError(filename)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    hub_loaded = load_sae("owner/scope-sae", subfolder=sub_rel, revision="rev-1234", expected_sha256=expected_sha)
    assert hub_loaded.sha256 == expected_sha
    assert hub_loaded.source == f"owner/scope-sae/{sub_rel}"
    assert seen_calls and all(c.get("subfolder") == sub_rel and c.get("revision") == "rev-1234" for c in seen_calls)

    # 3. Security rejections: traversal, absolute/UNC/backslash/empty subfolder, single-file+subfolder,
    #    pickled weights in subfolder, oversized cfg in subfolder, corrupt header in subfolder
    for bad_sub in ("", "   ", "../escape", "layer_1/../other", "/abs/path", "layer_1/", "a\\b", "C:/win", "a//b", "a?b"):
        with pytest.raises(ValueError, match="subfolder"):
            load_sae(repo_dir, subfolder=bad_sub)

    with pytest.raises(ValueError, match="single .safetensors"):
        load_sae(wts_path, subfolder=sub_rel)

    with pytest.raises(FileNotFoundError, match="subfolder"):
        load_sae(repo_dir, subfolder="missing_layer/width_16k")

    pkl_sub = repo_dir / "bad_pkl"
    pkl_sub.mkdir()
    (pkl_sub / "sae_weights.pt").write_bytes(b"pickle-bytes")
    with pytest.raises(ValueError, match="pickled"):
        load_sae(repo_dir, subfolder="bad_pkl")

    hdr_sub = repo_dir / "bad_hdr"
    hdr_sub.mkdir()
    (hdr_sub / "sae_weights.safetensors").write_bytes(struct.pack("<Q", 2**62) + b"{}")
    with pytest.raises(ValueError, match="header"):
        load_sae(repo_dir, subfolder="bad_hdr")

    big_cfg_sub = repo_dir / "bad_big_cfg"
    save_sae(sae, big_cfg_sub)
    (big_cfg_sub / "cfg.json").write_bytes(b"{" + b" " * (MAX_CONFIG_BYTES + 16) + b"}")
    with pytest.raises(ValueError, match="over the"):
        load_sae(repo_dir, subfolder="bad_big_cfg")


def test_load_sae_hf_cache_snapshot_symlinks_allowed_and_escape_rejected(tmp_path: Path, monkeypatch):
    """M8: Local HF Hub cache snapshots/<rev>/... -> ../../blobs/<hash> loads cleanly while escapes stay rejected."""
    h = tiny_model("qwen3", seed=3, n_layers=2, d_model=16, d_mlp=32, dtype="float32")
    sae = tiny_sae(h, layer=1, n_features=32, activation="relu", seed=2)
    staging = tmp_path / "staging"
    src_wts = save_sae(sae, staging)
    src_cfg = staging / "cfg.json"
    expected_sha = hashlib.sha256(src_wts.read_bytes()).hexdigest()

    # Build canonical HF Hub cache layout: repo_root/{blobs/<hash>, snapshots/<rev>/layer_1/...}
    repo_root = tmp_path / "models--owner--sae-repo"
    blobs_dir = repo_root / "blobs"
    snap_rev = repo_root / "snapshots" / "0123456789abcdef"
    snap_sub = snap_rev / "layer_1" / "width_32"
    blobs_dir.mkdir(parents=True)
    snap_sub.mkdir(parents=True)

    blob_wts = blobs_dir / expected_sha
    blob_cfg = blobs_dir / "cfg_blob_hash"
    blob_wts.write_bytes(src_wts.read_bytes())
    blob_cfg.write_bytes(src_cfg.read_bytes())

    outside_file = tmp_path / "outside_secret.safetensors"
    outside_file.write_bytes(src_wts.read_bytes())

    # 1. Real symlink test when OS/user permissions allow creating symlinks
    symlink_wts = snap_sub / "sae_weights.safetensors"
    symlink_cfg = snap_sub / "cfg.json"
    created_real_symlinks = False
    try:
        symlink_wts.symlink_to(blob_wts)
        symlink_cfg.symlink_to(blob_cfg)
        created_real_symlinks = True
    except OSError:
        created_real_symlinks = False

    if created_real_symlinks:
        loaded = load_sae(snap_rev, subfolder="layer_1/width_32", expected_sha256=expected_sha)
        assert loaded.sha256 == expected_sha and loaded.layer == 1
        assert torch.allclose(loaded.W_enc, sae.W_enc, atol=1e-6)
        # Also works when pointing directly at the subfolder under snapshots/<rev>
        loaded_direct = load_sae(snap_sub, expected_sha256=expected_sha)
        assert loaded_direct.sha256 == expected_sha

        # Symlink escaping outside both snapshot root and sibling blobs/ MUST still be rejected
        escape_dir = snap_rev / "escape_case"
        escape_dir.mkdir()
        (escape_dir / "sae_weights.safetensors").symlink_to(outside_file)
        with pytest.raises(ValueError, match="escapes directory"):
            load_sae(snap_rev, subfolder="escape_case")

    # 2. Portable mocked Path.is_symlink / Path.resolve test (runs identically on Windows without symlink privileges)
    mock_rev = repo_root / "snapshots" / "mock_rev_999"
    mock_sub = mock_rev / "layer_1" / "width_32"
    mock_sub.mkdir(parents=True)
    mock_wts = mock_sub / "sae_weights.safetensors"
    mock_cfg = mock_sub / "cfg.json"
    mock_wts.write_bytes(b"placeholder")
    mock_cfg.write_bytes(b"placeholder")

    mock_escape = mock_rev / "bad_escape"
    mock_escape.mkdir()
    mock_bad_wts = mock_escape / "sae_weights.safetensors"
    mock_bad_wts.write_bytes(b"placeholder")

    orig_is_symlink = Path.is_symlink
    orig_resolve = Path.resolve
    symlink_map = {
        mock_wts: blob_wts.resolve(),
        mock_cfg: blob_cfg.resolve(),
        mock_bad_wts: outside_file.resolve(),
    }

    def _fake_is_symlink(self: Path) -> bool:
        if self in symlink_map:
            return True
        return orig_is_symlink(self)

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self in symlink_map:
            return symlink_map[self]
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    monkeypatch.setattr(Path, "resolve", _fake_resolve)

    loaded_mock = load_sae(mock_rev, subfolder="layer_1/width_32", expected_sha256=expected_sha)
    assert loaded_mock.sha256 == expected_sha and loaded_mock.layer == 1
    assert torch.allclose(loaded_mock.W_dec, sae.W_dec, atol=1e-6)

    with pytest.raises(ValueError, match="escapes directory"):
        load_sae(mock_rev, subfolder="bad_escape")
    with pytest.raises(ValueError, match="subfolder"):
        load_sae(mock_rev, subfolder="../../etc/passwd")
