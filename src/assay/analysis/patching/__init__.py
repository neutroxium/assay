"""Attention-head verification, Direct Logit Attribution (DLA), activation patching, AtP, and circuit discovery.

Falsification-first mechanistic interpretability tools operating on attention heads, MLP blocks, and residual streams:

1. :func:`compile_head_edit` & :func:`head_equality_check`: reversible ``o_proj`` column compilation proving hook-level
   head ablation/scaling matches compiled weight edits to float tolerance with bit-for-bit SHA-256 weight restoration.
2. :data:`PATCHING_PRESETS` & :func:`direct_logit_attribution`: built-in counterfactual prompt suites (``ioi``,
   ``factual``, ``arithmetic``, ``syntax``) and exact Direct Logit Attribution decomposing ``logit[target] - logit[foil]``
   into embedding, per-head, per-MLP, and bias contributions through the exact final-norm linear operator.
3. :func:`activation_patching`: null-calibrated counterfactual denoising and noising across attention heads, MLPs, and
   residual streams with prompt-level 95% bootstrap CIs and Holm-Bonferroni FWER control.
4. :func:`attribution_patching`: O(2)-forward / O(1)-backward linearized Attribution Patching (AtP) using zero-param-grad
   ``torch.autograd.grad`` with mandatory empirical causal faithfulness verification (Spearman rho, Pearson r, max err).
5. :func:`discover_and_verify_circuit`: train/eval-split circuit discovery with disjoint EVAL sufficiency/necessity
   verification, matched per-layer-cardinality random-circuit nulls, and optional multi-layer ``o_proj`` compilation.
6. :func:`mediator_interaction_audit`: multiple-mediator AND/OR interaction surplus and conditional backup-head matrix.
"""

from __future__ import annotations

from .activation import PatchingComponent, PatchingResult, activation_patching
from .atp import AtPResult, AtPVerificationEntry, attribution_patching
from .cache import _sample_random_vocab_tuples
from .circuit import CircuitCompileCheck, CircuitHeadEntry, CircuitResult, discover_and_verify_circuit
from .compile import HeadEqualityResult, compile_head_edit, head_equality_check
from .dla import DLAHeadEntry, DLAResult, _resolve_norm_eps, direct_logit_attribution
from .mediators import MediatorAuditResult, MediatorPairEntry, mediator_interaction_audit
from .presets import PATCHING_PRESETS, ResolvedTokenPairs, get_patching_preset, resolve_target_foil_ids

__all__ = [
    "PATCHING_PRESETS",
    "get_patching_preset",
    "ResolvedTokenPairs",
    "resolve_target_foil_ids",
    "HeadEqualityResult",
    "compile_head_edit",
    "head_equality_check",
    "DLAHeadEntry",
    "DLAResult",
    "direct_logit_attribution",
    "PatchingComponent",
    "PatchingResult",
    "activation_patching",
    "AtPVerificationEntry",
    "AtPResult",
    "attribution_patching",
    "CircuitHeadEntry",
    "CircuitCompileCheck",
    "CircuitResult",
    "discover_and_verify_circuit",
    "MediatorPairEntry",
    "MediatorAuditResult",
    "mediator_interaction_audit",
]

_INTERNAL_COMPAT = (_resolve_norm_eps, _sample_random_vocab_tuples)
