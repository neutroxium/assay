"""Tests for cryptographic pre-registration lockbox (assay.core.prereg)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from assay.analysis.audit import parse_recipe
from assay.core.prereg import (
    PREREG_SCHEMA_VERSION,
    PreregSpec,
    canonical_recipe_info,
    load_prereg,
    save_prereg,
)


def _sample_spec(**overrides) -> PreregSpec:
    base = dict(
        verb="audit",
        model="Qwen/Qwen3-0.6B",
        model_revision="main",
        recipe="L1 N5 +1.0 L2 N9 -0.5",
        prompts=("Who are you?", "Tell me about rivers."),
        thresholds={"alpha": 0.05, "ood_warn_ratio": 1.0},
        n_controls=19,
        seed=7,
        notes="Frozen prior to running held-out prompts.",
        created_utc="2026-11-26T12:00:00Z",
    )
    base.update(overrides)
    return PreregSpec(**base)


def test_prereg_spec_canonical_sha256_is_deterministic_and_sensitive():
    s1 = _sample_spec()
    s2 = _sample_spec(thresholds={"ood_warn_ratio": 1.0, "alpha": 0.05})  # different dict insertion order
    assert s1.spec_sha256() == s2.spec_sha256()
    assert len(s1.spec_sha256()) == 64

    # Mutating any frozen field changes the SHA-256 digest
    for field, val in (
        ("verb", "phase_curve"),
        ("model", "Qwen/Qwen3-1.7B"),
        ("model_revision", "rev2"),
        ("recipe", "L1 N5 +1.1 L2 N9 -0.5"),
        ("prompts", ("Who are you?",)),
        ("thresholds", {"alpha": 0.1, "ood_warn_ratio": 1.0}),
        ("n_controls", 20),
        ("seed", 8),
        ("notes", "edited after seeing data"),
        ("created_utc", "2026-11-26T12:00:01Z"),
    ):
        alt = _sample_spec(**{field: val})
        assert alt.spec_sha256() != s1.spec_sha256(), field


def test_prereg_canonical_recipe_matches_audit_parse_recipe():
    for text in (
        "L1 N5 +1.0 L2 N9 -0.5",
        "L2N9-0.5 L1N5+1.0",
        "L1 N5 +0.5 L1 N5 +0.5",
        "Qwen/Qwen3-0.6B L10/N7757-2.5",
        "L0 N3 +",
    ):
        spec = parse_recipe(text)
        info = canonical_recipe_info(text)
        assert info is not None
        assert info == (spec.canonical_str, spec.sha256)

    # Non-recipe verify selector returns None cleanly
    assert canonical_recipe_info("L10 N5,9,12-15") is None


def test_prereg_atomic_save_load_and_tamper_detection(tmp_path: Path):
    spec = _sample_spec()
    p = tmp_path / "nested" / "prereg.json"
    saved = save_prereg(spec, p)
    assert saved == p and p.is_file()
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["schema_version"] == PREREG_SCHEMA_VERSION
    assert raw["spec_sha256"] == spec.spec_sha256()
    assert raw["recipe_canonical"] == "L1N5+1 L2N9-0.5"
    assert raw["recipe_sha256"] == parse_recipe(spec.recipe).sha256

    loaded = load_prereg(p)
    assert loaded == spec
    assert loaded.spec_sha256() == spec.spec_sha256()

    # Post-hoc tampering with a saved file is caught on load
    raw["seed"] = 999
    p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity failure"):
        load_prereg(p)


def test_prereg_strict_validation_rejects_non_finite_and_malformed(tmp_path: Path):
    with pytest.raises(ValueError, match="unknown pre-registration verb"):
        _sample_spec(verb="bogus_verb")
    with pytest.raises(ValueError, match="model"):
        _sample_spec(model="   ")
    with pytest.raises(TypeError, match="bare string"):
        _sample_spec(prompts="Who are you?")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        _sample_spec(thresholds={"alpha": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        _sample_spec(thresholds={"nested": [1.0, math.inf]})
    with pytest.raises(ValueError, match="n_controls"):
        _sample_spec(n_controls=-1)
    with pytest.raises(ValueError, match="n_controls"):
        _sample_spec(n_controls=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        _sample_spec(seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ISO-8601 UTC"):
        _sample_spec(created_utc="not-a-date")
    with pytest.raises(ValueError, match="routed MoE"):
        _sample_spec(recipe="L1E2N3+1.0")

    # Non-RFC8259 NaN literal in file is rejected
    bad = tmp_path / "nan.json"
    bad.write_text('{"verb": "audit", "model": "tiny-qwen3", "thresholds": {"a": NaN}}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_prereg(bad)


def test_prereg_core_does_not_import_analysis():
    import ast

    src = (Path(__file__).resolve().parents[2] / "src" / "assay" / "core" / "prereg.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("assay.analysis")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("assay.analysis")
