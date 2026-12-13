"""Sparse Autoencoder (SAE) loading, falsification auditing, LRH decomposition, FastICA, and concept-basis showdowns.

Modular package layout:
- :mod:`assay.analysis.features.sae`: pure-safetensors SAE weights (ReLU, TopK, JumpReLU), error-term-preserving
  causal ablation, and 5-axis SAE feature auditing.
- :mod:`assay.analysis.features.lrh`: 4-axis Linear Representation Hypothesis (Read / Erase / Steer / Cross-Template)
  decomposition with exchangeable TRAIN label-permutation nulls and Holm power gating.
- :mod:`assay.analysis.features.ica`: deterministic pure-NumPy float64 symmetric FastICA with SVD whitening.
- :mod:`assay.analysis.features.compare`: head-to-head concept-basis showdown on a shared zero-leakage split.
"""

from __future__ import annotations

from .compare import BasisScoreEntry, BasisShowdownResult, compare_concept_bases
from .ica import FastICAResult, fit_fastica
from .lrh import LRH_PRESETS, LRHAuditResult, audit_linear_representation, get_lrh_preset
from .sae import (
    SAE_ACTIVATIONS,
    SAEFeatureAuditResult,
    SAEWeights,
    audit_sae_feature,
    load_sae,
    sae_ablate_residual,
    save_sae,
    tiny_sae,
)

__all__ = [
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
]
