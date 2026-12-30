"""assay core: model loading, family adapters, hooks, the forward engine, norms, statistics, corpus, store.

Import submodules directly (``from assay.core.hooks import intervene``); the names below are re-exported lazily.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "load_model": "model",
    "ModelHandle": "model",
    "Adapter": "registry",
    "get_adapter": "registry",
    "detect_family": "registry",
    "record": "hooks",
    "record_heads": "hooks",
    "record_residual": "hooks",
    "intervene": "hooks",
    "intervene_heads": "hooks",
    "count_hooks": "hooks",
    "Intervention": "hooks",
    "HeadIntervention": "hooks",
    "ResidAdd": "hooks",
    "ResidProjectOut": "hooks",
    "NeuronRef": "hooks",
    "HeadRef": "hooks",
    "PositionGate": "hooks",
    "HEAD_MODES": "hooks",
    "ConditionRunner": "engine",
    "kl_rows": "engine",
    "entropy_rows": "engine",
    "jensen_shannon_rows": "engine",
    "tv_distance_rows": "engine",
    "topk_overlap_rows": "engine",
    "rank_shift_rows": "engine",
    "top1_flip_rows": "engine",
    "residual_unit": "norms",
    "residual_norms": "norms",
    "empirical_p_upper": "stats",
    "empirical_p_lower": "stats",
    "empirical_p_two_sided": "stats",
    "holm_bonferroni": "stats",
    "assess_holm_power": "stats",
    "benjamini_hochberg": "stats",
    "bootstrap_ci": "stats",
    "bootstrap_diff_ci": "stats",
    "cohens_d": "stats",
    "cliffs_delta": "stats",
    "rankdata": "stats",
    "spearman_rho": "stats",
    "effective_rank": "stats",
    "stable_rank": "stats",
    "wilson_ci": "stats",
    "json_safe": "stats",
    "Corpus": "corpus",
    "ActivationStore": "store",
    "make_control": "controls",
    "tiny_model": "testing",
    "tiny_looped_model": "testing",
    "tiny_hybrid_model": "testing",
    "HybridRecurrentCache": "testing",
    "tiny_moe_model": "testing",
    "PreregSpec": "prereg",
    "PreregVerification": "prereg",
    "verify_result_against_prereg": "prereg",
    "provenance_receipt": "prereg",
    "save_prereg": "prereg",
    "load_prereg": "prereg",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
