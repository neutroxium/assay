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

__version__ = "0.7.0"

_EXPORTS: dict[str, str] = {
    # core
    "load_model": "assay.core.model",
    "wrap_model": "assay.core.model",
    "apply_lora_adapter": "assay.core.model",
    "ModelHandle": "assay.core.model",
    "tiny_model": "assay.core.testing",
    "tiny_looped_model": "assay.core.testing",
    "tiny_hybrid_model": "assay.core.testing",
    "HybridRecurrentCache": "assay.core.testing",
    "tiny_moe_model": "assay.core.testing",
    "tiny_transplant_pair": "assay.core.testing",
    "make_control": "assay.core.controls",
    "record": "assay.core.hooks",
    "record_heads": "assay.core.hooks",
    "record_residual": "assay.core.hooks",
    "intervene": "assay.core.hooks",
    "intervene_heads": "assay.core.hooks",
    "count_hooks": "assay.core.hooks",
    "Intervention": "assay.core.hooks",
    "HeadIntervention": "assay.core.hooks",
    "ResidAdd": "assay.core.hooks",
    "ResidProjectOut": "assay.core.hooks",
    "PositionGate": "assay.core.hooks",
    "NeuronRef": "assay.core.hooks",
    "HeadRef": "assay.core.hooks",
    "residual_unit": "assay.core.norms",
    "residual_norms": "assay.core.norms",
    "Corpus": "assay.core.corpus",
    "ActivationStore": "assay.core.store",
    "ConditionRunner": "assay.core.engine",
    "kl_rows": "assay.core.engine",
    "entropy_rows": "assay.core.engine",
    "jensen_shannon_rows": "assay.core.engine",
    "tv_distance_rows": "assay.core.engine",
    "topk_overlap_rows": "assay.core.engine",
    "rank_shift_rows": "assay.core.engine",
    "top1_flip_rows": "assay.core.engine",
    "empirical_p_upper": "assay.core.stats",
    "empirical_p_lower": "assay.core.stats",
    "empirical_p_two_sided": "assay.core.stats",
    "holm_bonferroni": "assay.core.stats",
    "assess_holm_power": "assay.core.stats",
    "benjamini_hochberg": "assay.core.stats",
    "bootstrap_ci": "assay.core.stats",
    "bootstrap_diff_ci": "assay.core.stats",
    "cohens_d": "assay.core.stats",
    "cliffs_delta": "assay.core.stats",
    "rankdata": "assay.core.stats",
    "spearman_rho": "assay.core.stats",
    "effective_rank": "assay.core.stats",
    "stable_rank": "assay.core.stats",
    "wilson_ci": "assay.core.stats",
    "json_safe": "assay.core.stats",
    "PreregSpec": "assay.core.prereg",
    "PreregVerification": "assay.core.prereg",
    "verify_result_against_prereg": "assay.core.prereg",
    "provenance_receipt": "assay.core.prereg",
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
    "compile_recipe": "assay.analysis.verify",
    "equality_check": "assay.analysis.verify",
    "recipe_equality_check": "assay.analysis.verify",
    "weights_fingerprint": "assay.analysis.verify",
    # base -> target transplants
    "audit_transplant": "assay.analysis.transplant",
    "audit_transplant_chain": "assay.analysis.transplant",
    "summarize_weight_diff": "assay.analysis.transplant",
    "patch_weights": "assay.analysis.transplant",
    "full_weights_sha256": "assay.analysis.transplant",
    "TransplantAuditResult": "assay.analysis.transplant",
    "TransplantChainResult": "assay.analysis.transplant",
    "WeightDiffSummary": "assay.analysis.transplant",
    # representation geometry
    "fit_orthogonal_procrustes": "assay.analysis.procrustes",
    "evaluate_procrustes": "assay.analysis.procrustes",
    "layerwise_procrustes_profile": "assay.analysis.procrustes",
    "ProcrustesProfile": "assay.analysis.procrustes",
    # neuron discovery scanner
    "scan_weight_neurons": "assay.analysis.scan",
    "scan_contrastive_neurons": "assay.analysis.scan",
    "scan_activation_outliers": "assay.analysis.scan",
    # directional concept erasure
    "extract_concept_direction": "assay.analysis.erasure",
    "causal_erasure_test": "assay.analysis.erasure",
    "compile_erasure": "assay.analysis.erasure",
    "erasure_equality_check": "assay.analysis.erasure",
    # layerwise logit-lens trajectory
    "trace_logit_trajectory": "assay.analysis.trajectory",
    "compare_steered_trajectory": "assay.analysis.trajectory",
    "token_logit_lens_grid": "assay.analysis.trajectory",
    "trace_tuned_lens_trajectory": "assay.analysis.trajectory",
    # attention-head patching, DLA, AtP, circuit discovery, and mediator audit
    "PATCHING_PRESETS": "assay.analysis.patching",
    "get_patching_preset": "assay.analysis.patching",
    "ResolvedTokenPairs": "assay.analysis.patching",
    "resolve_target_foil_ids": "assay.analysis.patching",
    "HeadEqualityResult": "assay.analysis.patching",
    "compile_head_edit": "assay.analysis.patching",
    "head_equality_check": "assay.analysis.patching",
    "DLAHeadEntry": "assay.analysis.patching",
    "DLAResult": "assay.analysis.patching",
    "direct_logit_attribution": "assay.analysis.patching",
    "PatchingComponent": "assay.analysis.patching",
    "PatchingResult": "assay.analysis.patching",
    "activation_patching": "assay.analysis.patching",
    "AtPVerificationEntry": "assay.analysis.patching",
    "AtPResult": "assay.analysis.patching",
    "attribution_patching": "assay.analysis.patching",
    "CircuitHeadEntry": "assay.analysis.patching",
    "CircuitCompileCheck": "assay.analysis.patching",
    "CircuitResult": "assay.analysis.patching",
    "discover_and_verify_circuit": "assay.analysis.patching",
    "MediatorPairEntry": "assay.analysis.patching",
    "MediatorAuditResult": "assay.analysis.patching",
    "mediator_interaction_audit": "assay.analysis.patching",
    # SAE falsification, LRH decomposition, FastICA, and concept-basis showdown
    "SAE_ACTIVATIONS": "assay.analysis.features",
    "SAEWeights": "assay.analysis.features",
    "load_sae": "assay.analysis.features",
    "save_sae": "assay.analysis.features",
    "tiny_sae": "assay.analysis.features",
    "sae_ablate_residual": "assay.analysis.features",
    "SAEFeatureAuditResult": "assay.analysis.features",
    "audit_sae_feature": "assay.analysis.features",
    "LRH_PRESETS": "assay.analysis.features",
    "get_lrh_preset": "assay.analysis.features",
    "LRHAuditResult": "assay.analysis.features",
    "audit_linear_representation": "assay.analysis.features",
    "FastICAResult": "assay.analysis.features",
    "fit_fastica": "assay.analysis.features",
    "BasisScoreEntry": "assay.analysis.features",
    "BasisShowdownResult": "assay.analysis.features",
    "compare_concept_bases": "assay.analysis.features",
    # representation geometry: debiased CKA, spectrum, alignment, and Tuned Lens
    "CKAResult": "assay.analysis.geometry",
    "debiased_linear_cka": "assay.analysis.geometry",
    "LayerSpectralStats": "assay.analysis.geometry",
    "SpectralProfileResult": "assay.analysis.geometry",
    "layer_spectral_profile": "assay.analysis.geometry",
    "AlignmentMatrixResult": "assay.analysis.geometry",
    "representation_alignment_matrix": "assay.analysis.geometry",
    "TunedLensWeights": "assay.analysis.geometry",
    "TunedLensLayerStats": "assay.analysis.geometry",
    "TunedLensResult": "assay.analysis.geometry",
    "fit_tuned_lens": "assay.analysis.geometry",
    "evaluate_tuned_lens": "assay.analysis.geometry",
    # hybrid recurrent-state & multi-lane residual auditing
    "UnsupportedArchitectureError": "assay.analysis.hybrid",
    "HYBRID_STATE_PRESET": "assay.analysis.hybrid",
    "cache_state_sha256": "assay.analysis.hybrid",
    "cache_kv_sha256": "assay.analysis.hybrid",
    "cache_full_sha256": "assay.analysis.hybrid",
    "clone_recurrent_cache": "assay.analysis.hybrid",
    "RecurrentStateSplice": "assay.analysis.hybrid",
    "splice_recurrent_state": "assay.analysis.hybrid",
    "StateDeltaResult": "assay.analysis.hybrid",
    "isolate_state_delta": "assay.analysis.hybrid",
    "PlaceboScaleEntry": "assay.analysis.hybrid",
    "StateTransferAuditResult": "assay.analysis.hybrid",
    "audit_state_transfer": "assay.analysis.hybrid",
    "LaneEntry": "assay.analysis.hybrid",
    "ResidualLanesAuditResult": "assay.analysis.hybrid",
    "audit_residual_lanes": "assay.analysis.hybrid",
    # looped / recurrent-depth auditing
    "LoopVisitEntry": "assay.analysis.looped",
    "LoopVisitTrace": "assay.analysis.looped",
    "record_loop_visits": "assay.analysis.looped",
    "LoopVisitIntervention": "assay.analysis.looped",
    "LoopPassPersistenceEntry": "assay.analysis.looped",
    "LoopPersistenceResult": "assay.analysis.looped",
    "audit_loop_persistence": "assay.analysis.looped",
    "lorentz_boost_residual": "assay.analysis.looped",
    "GeometryDoseEntry": "assay.analysis.looped",
    "LoopGeometryComparisonResult": "assay.analysis.looped",
    "compare_loop_steering_geometries": "assay.analysis.looped",
    # routed MoE auditing
    "MoELayerRoutingEntry": "assay.analysis.moe",
    "MoERoutingAuditResult": "assay.analysis.moe",
    "audit_moe_routing": "assay.analysis.moe",
    "MoECompileCheckResult": "assay.analysis.moe",
    "MoEExpertKnockoutResult": "assay.analysis.moe",
    "audit_moe_experts": "assay.analysis.moe",
    # reporting and run comparison
    "render_markdown_report": "assay.analysis.report",
    "render_html_report": "assay.analysis.report",
    "compare_runs": "assay.analysis.compare",
    "RunComparison": "assay.analysis.compare",
}

__all__ = [
    "__version__", "load_model", "wrap_model", "apply_lora_adapter", "ModelHandle", "tiny_model", "tiny_looped_model",
    "tiny_hybrid_model", "HybridRecurrentCache", "tiny_moe_model", "make_control",
    "record", "record_heads", "record_residual", "intervene", "intervene_heads", "count_hooks", "Intervention",
    "HeadIntervention", "ResidAdd", "ResidProjectOut",
    "PositionGate", "NeuronRef", "HeadRef", "residual_unit", "residual_norms", "Corpus", "ActivationStore",
    "ConditionRunner", "kl_rows", "entropy_rows", "jensen_shannon_rows", "tv_distance_rows", "topk_overlap_rows",
    "rank_shift_rows", "top1_flip_rows", "empirical_p_upper", "empirical_p_lower", "empirical_p_two_sided",
    "holm_bonferroni", "assess_holm_power", "benjamini_hochberg", "bootstrap_ci", "bootstrap_diff_ci", "cohens_d", "cliffs_delta",
    "rankdata", "spearman_rho", "effective_rank", "stable_rank", "wilson_ci", "json_safe",
    "PreregSpec", "PreregVerification", "verify_result_against_prereg", "provenance_receipt", "parse_recipe",
    "RecipeSpec", "RecipeTerm",
    "audit_recipe", "heldout_passages", "ablation_test", "steer", "sweep_dose_phase", "sweep_pair_landscape",
    "find_coupled_pairs", "measure_pair_synergy", "decompose_persona_vector", "split_shared_vs_specific",
    "inspect_neuron_oscilloscope", "Procedure", "run_procedure", "compile_edit", "compile_recipe",
    "equality_check", "recipe_equality_check",
    "weights_fingerprint", "tiny_transplant_pair", "audit_transplant", "audit_transplant_chain",
    "summarize_weight_diff", "patch_weights", "full_weights_sha256", "TransplantAuditResult",
    "TransplantChainResult", "WeightDiffSummary", "fit_orthogonal_procrustes",
    "evaluate_procrustes", "layerwise_procrustes_profile", "ProcrustesProfile",
    "scan_weight_neurons", "scan_contrastive_neurons", "scan_activation_outliers",
    "extract_concept_direction", "causal_erasure_test", "compile_erasure", "erasure_equality_check",
    "trace_logit_trajectory", "compare_steered_trajectory", "token_logit_lens_grid", "trace_tuned_lens_trajectory",
    "PATCHING_PRESETS", "get_patching_preset", "ResolvedTokenPairs", "resolve_target_foil_ids",
    "HeadEqualityResult", "compile_head_edit", "head_equality_check",
    "DLAHeadEntry", "DLAResult", "direct_logit_attribution",
    "PatchingComponent", "PatchingResult", "activation_patching",
    "AtPVerificationEntry", "AtPResult", "attribution_patching",
    "CircuitHeadEntry", "CircuitCompileCheck", "CircuitResult", "discover_and_verify_circuit",
    "MediatorPairEntry", "MediatorAuditResult", "mediator_interaction_audit",
    "SAE_ACTIVATIONS", "SAEWeights", "load_sae", "save_sae", "tiny_sae", "sae_ablate_residual",
    "SAEFeatureAuditResult", "audit_sae_feature",
    "LRH_PRESETS", "get_lrh_preset", "LRHAuditResult", "audit_linear_representation",
    "FastICAResult", "fit_fastica", "BasisScoreEntry", "BasisShowdownResult", "compare_concept_bases",
    "CKAResult", "debiased_linear_cka", "LayerSpectralStats", "SpectralProfileResult", "layer_spectral_profile",
    "AlignmentMatrixResult", "representation_alignment_matrix",
    "TunedLensWeights", "TunedLensLayerStats", "TunedLensResult", "fit_tuned_lens", "evaluate_tuned_lens",
    "UnsupportedArchitectureError", "HYBRID_STATE_PRESET", "cache_state_sha256", "cache_kv_sha256",
    "cache_full_sha256", "clone_recurrent_cache", "RecurrentStateSplice",
    "splice_recurrent_state", "StateDeltaResult", "isolate_state_delta", "PlaceboScaleEntry",
    "StateTransferAuditResult", "audit_state_transfer", "LaneEntry", "ResidualLanesAuditResult",
    "audit_residual_lanes",
    "LoopVisitEntry", "LoopVisitTrace", "record_loop_visits", "LoopVisitIntervention",
    "LoopPassPersistenceEntry", "LoopPersistenceResult", "audit_loop_persistence", "lorentz_boost_residual",
    "GeometryDoseEntry", "LoopGeometryComparisonResult", "compare_loop_steering_geometries",
    "MoELayerRoutingEntry", "MoERoutingAuditResult", "audit_moe_routing",
    "MoECompileCheckResult", "MoEExpertKnockoutResult", "audit_moe_experts",
    "render_markdown_report", "render_html_report", "compare_runs", "RunComparison",
]

assert set(__all__) == {"__version__", *_EXPORTS}

if TYPE_CHECKING:  # pragma: no cover - static analysers see the real names
    from assay.analysis.audit import RecipeSpec, RecipeTerm, audit_recipe, heldout_passages, parse_recipe
    from assay.analysis.causal import ablation_test, steer
    from assay.analysis.compare import RunComparison, compare_runs
    from assay.analysis.erasure import (
        causal_erasure_test,
        compile_erasure,
        erasure_equality_check,
        extract_concept_direction,
    )
    from assay.analysis.features import (
        LRH_PRESETS,
        SAE_ACTIVATIONS,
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
    from assay.analysis.geometry import (
        AlignmentMatrixResult,
        CKAResult,
        LayerSpectralStats,
        SpectralProfileResult,
        TunedLensLayerStats,
        TunedLensResult,
        TunedLensWeights,
        debiased_linear_cka,
        evaluate_tuned_lens,
        fit_tuned_lens,
        layer_spectral_profile,
        representation_alignment_matrix,
    )
    from assay.analysis.hybrid import (
        HYBRID_STATE_PRESET,
        LaneEntry,
        PlaceboScaleEntry,
        RecurrentStateSplice,
        ResidualLanesAuditResult,
        StateDeltaResult,
        StateTransferAuditResult,
        UnsupportedArchitectureError,
        audit_residual_lanes,
        audit_state_transfer,
        cache_full_sha256,
        cache_kv_sha256,
        cache_state_sha256,
        clone_recurrent_cache,
        isolate_state_delta,
        splice_recurrent_state,
    )
    from assay.analysis.interactions import (
        decompose_persona_vector,
        find_coupled_pairs,
        measure_pair_synergy,
        split_shared_vs_specific,
    )
    from assay.analysis.looped import (
        GeometryDoseEntry,
        LoopGeometryComparisonResult,
        LoopPassPersistenceEntry,
        LoopPersistenceResult,
        LoopVisitEntry,
        LoopVisitIntervention,
        LoopVisitTrace,
        audit_loop_persistence,
        compare_loop_steering_geometries,
        lorentz_boost_residual,
        record_loop_visits,
    )
    from assay.analysis.moe import (
        MoECompileCheckResult,
        MoEExpertKnockoutResult,
        MoELayerRoutingEntry,
        MoERoutingAuditResult,
        audit_moe_experts,
        audit_moe_routing,
    )
    from assay.analysis.oscilloscope import inspect_neuron_oscilloscope
    from assay.analysis.patching import (
        PATCHING_PRESETS,
        AtPResult,
        AtPVerificationEntry,
        CircuitCompileCheck,
        CircuitHeadEntry,
        CircuitResult,
        DLAHeadEntry,
        DLAResult,
        HeadEqualityResult,
        MediatorAuditResult,
        MediatorPairEntry,
        PatchingComponent,
        PatchingResult,
        ResolvedTokenPairs,
        activation_patching,
        attribution_patching,
        compile_head_edit,
        direct_logit_attribution,
        discover_and_verify_circuit,
        get_patching_preset,
        head_equality_check,
        mediator_interaction_audit,
        resolve_target_foil_ids,
    )
    from assay.analysis.phase import sweep_dose_phase, sweep_pair_landscape
    from assay.analysis.procrustes import (
        ProcrustesProfile,
        evaluate_procrustes,
        fit_orthogonal_procrustes,
        layerwise_procrustes_profile,
    )
    from assay.analysis.report import render_html_report, render_markdown_report
    from assay.analysis.scan import (
        scan_activation_outliers,
        scan_contrastive_neurons,
        scan_weight_neurons,
    )
    from assay.analysis.trajectory import (
        compare_steered_trajectory,
        token_logit_lens_grid,
        trace_logit_trajectory,
        trace_tuned_lens_trajectory,
    )
    from assay.analysis.transplant import (
        TransplantAuditResult,
        TransplantChainResult,
        WeightDiffSummary,
        audit_transplant,
        audit_transplant_chain,
        full_weights_sha256,
        patch_weights,
        summarize_weight_diff,
    )
    from assay.analysis.verify import (
        Procedure,
        compile_edit,
        compile_recipe,
        equality_check,
        recipe_equality_check,
        run_procedure,
        weights_fingerprint,
    )
    from assay.core.controls import make_control
    from assay.core.corpus import Corpus
    from assay.core.engine import (
        ConditionRunner,
        entropy_rows,
        jensen_shannon_rows,
        kl_rows,
        rank_shift_rows,
        top1_flip_rows,
        topk_overlap_rows,
        tv_distance_rows,
    )
    from assay.core.hooks import (
        HeadIntervention,
        HeadRef,
        Intervention,
        NeuronRef,
        PositionGate,
        ResidAdd,
        ResidProjectOut,
        count_hooks,
        intervene,
        intervene_heads,
        record,
        record_heads,
        record_residual,
    )
    from assay.core.model import ModelHandle, apply_lora_adapter, load_model, wrap_model
    from assay.core.norms import residual_norms, residual_unit
    from assay.core.prereg import PreregSpec, PreregVerification, provenance_receipt, verify_result_against_prereg
    from assay.core.stats import (
        assess_holm_power,
        benjamini_hochberg,
        bootstrap_ci,
        bootstrap_diff_ci,
        cliffs_delta,
        cohens_d,
        effective_rank,
        empirical_p_lower,
        empirical_p_two_sided,
        empirical_p_upper,
        holm_bonferroni,
        json_safe,
        rankdata,
        spearman_rho,
        stable_rank,
        wilson_ci,
    )
    from assay.core.store import ActivationStore
    from assay.core.testing import (
        HybridRecurrentCache,
        tiny_hybrid_model,
        tiny_looped_model,
        tiny_model,
        tiny_moe_model,
        tiny_transplant_pair,
    )


def __getattr__(name: str) -> Any:
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module 'assay' has no attribute {name!r}")
    value = getattr(importlib.import_module(mod), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
