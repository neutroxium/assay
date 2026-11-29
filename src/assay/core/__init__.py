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
    "intervene": "hooks",
    "Intervention": "hooks",
    "ResidAdd": "hooks",
    "NeuronRef": "hooks",
    "PositionGate": "hooks",
    "ConditionRunner": "engine",
    "residual_unit": "norms",
    "residual_norms": "norms",
    "empirical_p_upper": "stats",
    "wilson_ci": "stats",
    "json_safe": "stats",
    "Corpus": "corpus",
    "ActivationStore": "store",
    "make_control": "controls",
    "tiny_model": "testing",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
