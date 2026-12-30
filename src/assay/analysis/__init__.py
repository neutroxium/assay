"""Falsification-first analyses over a ModelHandle, one module per method.

``audit`` (4-axis recipe audit), ``causal`` (ablation vs random controls, dose steering), ``phase`` (dose-response
curves and pair landscapes), ``interactions`` (weight coupling, pair synergy, persona-vector decomposition),
``oscilloscope`` (SwiGLU gate/up traces and the unembedding meter), ``verify`` (single- and multi-layer procedures
compiled into weights), ``transplant`` (Base -> Target weight diffs; causal transplants of components, depth quartiles
and neurons), ``procrustes`` (held-out orthogonal Procrustes geometry), ``scan`` (weight-space, contrastive and
activation-outlier neuron discovery), ``erasure`` (directional concept erasure with orthogonal nulls and reversible
weight compilation), ``trajectory`` (chunked layerwise logit-lens profiler), ``patching`` (Direct Logit Attribution,
null-calibrated activation patching, Attribution Patching with faithfulness verification, train/eval-split circuit
discovery, and reversible compiled ``o_proj`` verification), ``report`` (Markdown & standalone HTML report renderer),
and ``compare`` (side-by-side run comparator and reproducibility auditor).
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "PATCHING_PRESETS": "patching",
    "get_patching_preset": "patching",
    "ResolvedTokenPairs": "patching",
    "resolve_target_foil_ids": "patching",
    "HeadEqualityResult": "patching",
    "compile_head_edit": "patching",
    "head_equality_check": "patching",
    "DLAHeadEntry": "patching",
    "DLAResult": "patching",
    "direct_logit_attribution": "patching",
    "PatchingComponent": "patching",
    "PatchingResult": "patching",
    "activation_patching": "patching",
    "AtPVerificationEntry": "patching",
    "AtPResult": "patching",
    "attribution_patching": "patching",
    "CircuitHeadEntry": "patching",
    "CircuitCompileCheck": "patching",
    "CircuitResult": "patching",
    "discover_and_verify_circuit": "patching",
    "MediatorPairEntry": "patching",
    "MediatorAuditResult": "patching",
    "mediator_interaction_audit": "patching",
    "SAE_ACTIVATIONS": "features",
    "SAEWeights": "features",
    "load_sae": "features",
    "save_sae": "features",
    "tiny_sae": "features",
    "sae_ablate_residual": "features",
    "SAEFeatureAuditResult": "features",
    "audit_sae_feature": "features",
    "LRH_PRESETS": "features",
    "get_lrh_preset": "features",
    "LRHAuditResult": "features",
    "audit_linear_representation": "features",
    "FastICAResult": "features",
    "fit_fastica": "features",
    "BasisScoreEntry": "features",
    "BasisShowdownResult": "features",
    "compare_concept_bases": "features",
    "CKAResult": "geometry",
    "debiased_linear_cka": "geometry",
    "LayerSpectralStats": "geometry",
    "SpectralProfileResult": "geometry",
    "layer_spectral_profile": "geometry",
    "AlignmentMatrixResult": "geometry",
    "representation_alignment_matrix": "geometry",
    "TunedLensWeights": "geometry",
    "TunedLensLayerStats": "geometry",
    "TunedLensResult": "geometry",
    "fit_tuned_lens": "geometry",
    "evaluate_tuned_lens": "geometry",
    "trace_tuned_lens_trajectory": "trajectory",
    "UnsupportedArchitectureError": "hybrid",
    "HYBRID_STATE_PRESET": "hybrid",
    "cache_state_sha256": "hybrid",
    "cache_kv_sha256": "hybrid",
    "cache_full_sha256": "hybrid",
    "clone_recurrent_cache": "hybrid",
    "RecurrentStateSplice": "hybrid",
    "splice_recurrent_state": "hybrid",
    "StateDeltaResult": "hybrid",
    "isolate_state_delta": "hybrid",
    "PlaceboScaleEntry": "hybrid",
    "StateTransferAuditResult": "hybrid",
    "audit_state_transfer": "hybrid",
    "LaneEntry": "hybrid",
    "ResidualLanesAuditResult": "hybrid",
    "audit_residual_lanes": "hybrid",
    "LoopVisitEntry": "looped",
    "LoopVisitTrace": "looped",
    "record_loop_visits": "looped",
    "LoopVisitIntervention": "looped",
    "LoopPassPersistenceEntry": "looped",
    "LoopPersistenceResult": "looped",
    "audit_loop_persistence": "looped",
    "lorentz_boost_residual": "looped",
    "GeometryDoseEntry": "looped",
    "LoopGeometryComparisonResult": "looped",
    "compare_loop_steering_geometries": "looped",
    "MoELayerRoutingEntry": "moe",
    "MoERoutingAuditResult": "moe",
    "audit_moe_routing": "moe",
    "MoECompileCheckResult": "moe",
    "MoEExpertKnockoutResult": "moe",
    "audit_moe_experts": "moe",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
