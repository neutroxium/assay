"""assay: falsification-first mechanistic interpretability and neuron-level auditing for open-weight LLMs.

    import assay
    h = assay.load_model("Qwen/Qwen3-0.6B")
    res = assay.audit_recipe(h, "L16 N570 +1.3")

Every claim-shaped number assay reports is ranked against matched controls (random neurons, Haar-rotated mixtures,
random pairs) with the conservative empirical p-value of :func:`assay.core.stats.empirical_p_upper`. Names are
imported lazily, so ``import assay`` stays fast until a function is used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.4.0"

_EXPORTS: dict[str, str] = {
    # core
    "load_model": "assay.core.model",
    "wrap_model": "assay.core.model",
    "apply_lora_adapter": "assay.core.model",
    "ModelHandle": "assay.core.model",
    "tiny_model": "assay.core.testing",
    "tiny_transplant_pair": "assay.core.testing",
    "make_control": "assay.core.controls",
    "record": "assay.core.hooks",
    "intervene": "assay.core.hooks",
    "Intervention": "assay.core.hooks",
    "ResidAdd": "assay.core.hooks",
    "PositionGate": "assay.core.hooks",
    "NeuronRef": "assay.core.hooks",
    "residual_unit": "assay.core.norms",
    "residual_norms": "assay.core.norms",
    "Corpus": "assay.core.corpus",
    "ActivationStore": "assay.core.store",
    "ConditionRunner": "assay.core.engine",
    "empirical_p_upper": "assay.core.stats",
    "wilson_ci": "assay.core.stats",
    "json_safe": "assay.core.stats",
    # recipes and audits
    "parse_recipe": "assay.analysis.audit",
    "RecipeSpec": "assay.analysis.audit",
    "RecipeTerm": "assay.analysis.audit",
    "audit_recipe": "assay.analysis.audit",
    "heldout_passages": "assay.analysis.audit",
    # causal tests
    "ablation_test": "assay.analysis.causal",
    "steer": "assay.analysis.causal",
    # dose-response
    "sweep_dose_phase": "assay.analysis.phase",
    "sweep_pair_landscape": "assay.analysis.phase",
    # interactions
    "find_coupled_pairs": "assay.analysis.interactions",
    "measure_pair_synergy": "assay.analysis.interactions",
    "decompose_persona_vector": "assay.analysis.interactions",
    "split_shared_vs_specific": "assay.analysis.interactions",
    # oscilloscope
    "inspect_neuron_oscilloscope": "assay.analysis.oscilloscope",
    # verify
    "Procedure": "assay.analysis.verify",
    "run_procedure": "assay.analysis.verify",
    "compile_edit": "assay.analysis.verify",
    "equality_check": "assay.analysis.verify",
    "weights_fingerprint": "assay.analysis.verify",
    # base -> target transplants
    "audit_transplant": "assay.analysis.transplant",
    "summarize_weight_diff": "assay.analysis.transplant",
    "patch_weights": "assay.analysis.transplant",
    "full_weights_sha256": "assay.analysis.transplant",
    "TransplantAuditResult": "assay.analysis.transplant",
    "WeightDiffSummary": "assay.analysis.transplant",
}

__all__ = [
    "__version__", "load_model", "wrap_model", "apply_lora_adapter", "ModelHandle", "tiny_model", "make_control", "record", "intervene", "Intervention",
    "ResidAdd", "PositionGate", "NeuronRef", "residual_unit", "residual_norms", "Corpus", "ActivationStore",
    "ConditionRunner", "empirical_p_upper", "wilson_ci", "json_safe", "parse_recipe", "RecipeSpec", "RecipeTerm",
    "audit_recipe", "heldout_passages", "ablation_test", "steer", "sweep_dose_phase", "sweep_pair_landscape",
    "find_coupled_pairs", "measure_pair_synergy", "decompose_persona_vector", "split_shared_vs_specific",
    "inspect_neuron_oscilloscope", "Procedure", "run_procedure", "compile_edit", "equality_check",
    "weights_fingerprint", "tiny_transplant_pair", "audit_transplant", "summarize_weight_diff", "patch_weights",
    "full_weights_sha256", "TransplantAuditResult", "WeightDiffSummary",
]

assert set(__all__) == {"__version__", *_EXPORTS}

if TYPE_CHECKING:  # pragma: no cover - static analysers see the real names
    from assay.analysis.audit import RecipeSpec, RecipeTerm, audit_recipe, heldout_passages, parse_recipe
    from assay.analysis.causal import ablation_test, steer
    from assay.analysis.interactions import (
        decompose_persona_vector,
        find_coupled_pairs,
        measure_pair_synergy,
        split_shared_vs_specific,
    )
    from assay.analysis.oscilloscope import inspect_neuron_oscilloscope
    from assay.analysis.phase import sweep_dose_phase, sweep_pair_landscape
    from assay.analysis.transplant import (
        TransplantAuditResult,
        WeightDiffSummary,
        audit_transplant,
        full_weights_sha256,
        patch_weights,
        summarize_weight_diff,
    )
    from assay.analysis.verify import Procedure, compile_edit, equality_check, run_procedure, weights_fingerprint
    from assay.core.controls import make_control
    from assay.core.corpus import Corpus
    from assay.core.engine import ConditionRunner
    from assay.core.hooks import Intervention, NeuronRef, PositionGate, ResidAdd, intervene, record
    from assay.core.model import ModelHandle, apply_lora_adapter, load_model, wrap_model
    from assay.core.norms import residual_norms, residual_unit
    from assay.core.stats import empirical_p_upper, json_safe, wilson_ci
    from assay.core.store import ActivationStore
    from assay.core.testing import tiny_model, tiny_transplant_pair


def __getattr__(name: str) -> Any:
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module 'assay' has no attribute {name!r}")
    value = getattr(importlib.import_module(mod), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
