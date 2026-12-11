"""Directional concept erasure with train/eval extraction, orthogonal nulls, and reversible weight compilation.

1. :func:`extract_concept_direction` splits positive and negative prompts into disjoint TRAIN and EVAL halves, computes
   the unit mean-difference residual direction ``u`` strictly on TRAIN (separate forwards, zero eval leakage), and
   evaluates held-out projection AUROC and Cohen's d on EVAL.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.model import ModelHandle
from assay.core.stats import auroc, cohens_d, json_safe

from .audit import EXPLORATORY, _capture
from .interactions import _vec_at
from .scan import get_scan_preset

__all__ = [
    "ConceptDirection",
    "extract_concept_direction",
]


def _split_sha(pos: Sequence[str], neg: Sequence[str]) -> str:
    blob = json.dumps({"pos": list(pos), "neg": list(neg)}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _capture_resid_vecs(
    h: ModelHandle,
    texts: Sequence[str],
    layer: int,
    position: str,
    batch_size: int = 16,
) -> torch.Tensor:
    """Hook-isolated residual vectors after ``layer`` reduced to ``[N, d_model]`` float64 CPU."""
    chunks: list[torch.Tensor] = []
    for s in range(0, len(texts), batch_size):
        batch = h.model_inputs(list(texts[s : s + batch_size]))
        cap = _capture(h, batch, resid=[layer], clean=True)
        chunks.append(_vec_at(cap["resid"][layer], cap["mask"], position))
    return torch.cat(chunks, dim=0)


def _safe_cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size + neg.size < 3:
        return 0.0
    d = cohens_d(pos, neg)
    return 0.0 if not math.isfinite(d) else float(d)


@dataclass(frozen=True)
class ConceptDirection:
    """Unit residual direction extracted strictly on TRAIN and evaluated on disjoint EVAL."""

    model: str
    family: str
    layer: int
    position: str  # "last" | "mean"
    direction: list[float]  # unit-norm float64 vector of length d_model
    direction_norm: float  # ||mean(R_pos_train) - mean(R_neg_train)||_2 before normalization
    train_frac: float
    seed: int
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    train_auroc: float
    train_cohens_d: float
    heldout_auroc: float
    heldout_cohens_d: float
    heldout_mean_diff: float
    pos_eval: tuple[str, ...]
    neg_eval: tuple[str, ...]
    warnings: list[str]
    caveat: str
    preset: str = "custom"
    dtype: str = ""

    def unit_tensor(self, *, dtype: torch.dtype = torch.float64, device: str | torch.device = "cpu") -> torch.Tensor:
        t = torch.tensor(self.direction, dtype=torch.float64)
        n = float(torch.linalg.vector_norm(t))
        if n <= 1e-12:
            raise ValueError("concept direction has zero norm")
        return (t / n).to(device=device, dtype=dtype)

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def extract_concept_direction(
    h: ModelHandle,
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    layer: int = 0,
    *,
    position: str = "last",
    train_frac: float = 0.5,
    seed: int = 0,
    preset: str | None = None,
) -> ConceptDirection:
    """Extract a unit mean-difference concept direction at ``layer`` strictly on TRAIN and score it on EVAL.

    Separates TRAIN and EVAL forwards completely (no shared batch padding, no label leakage). Raises ``ValueError``
    if the train mean difference has near-zero norm (``<= 1e-12``) or fewer than 2 prompts exist on either side.
    """
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(train_frac, bool) or not (math.isfinite(train_frac) and 0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if preset is not None:
        if pos_texts is not None or neg_texts is not None:
            raise ValueError("give either preset or pos_texts/neg_texts, not both")
        pos_texts, neg_texts = get_scan_preset(preset)
        preset_name = preset
    else:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or pass preset=...")
        preset_name = "custom"

    pos = [t for t in pos_texts if isinstance(t, str) and t.strip()]
    neg = [t for t in neg_texts if isinstance(t, str) and t.strip()]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least 2 positive and 2 negative non-empty texts for a train/eval split")

    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    n_pos_tr = max(1, min(len(pos) - 1, int(round(len(pos) * train_frac))))
    n_neg_tr = max(1, min(len(neg) - 1, int(round(len(neg) * train_frac))))
    pos_ord = rng.permutation(len(pos)).tolist()
    neg_ord = rng.permutation(len(neg)).tolist()

    pos_train = [pos[i] for i in pos_ord[:n_pos_tr]]
    pos_eval = [pos[i] for i in pos_ord[n_pos_tr:]]
    neg_train = [neg[i] for i in neg_ord[:n_neg_tr]]
    neg_eval = [neg[i] for i in neg_ord[n_neg_tr:]]

    warnings: list[str] = []
    if set(pos_train) & set(pos_eval) or set(neg_train) & set(neg_eval):
        warnings.append("Duplicate input texts appear in both train and eval splits; deduplicate inputs for an "
                        "independent held-out evaluation.")

    # Separate TRAIN forwards only
    r_pos_tr = _capture_resid_vecs(h, pos_train, layer, position)
    r_neg_tr = _capture_resid_vecs(h, neg_train, layer, position)
    diff = r_pos_tr.mean(dim=0) - r_neg_tr.mean(dim=0)
    norm = float(torch.linalg.vector_norm(diff))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"train mean-difference vector at layer {layer} has near-zero norm ({norm:.3e})")
    u = diff / norm

    tr_p_proj = (r_pos_tr @ u).numpy()
    tr_n_proj = (r_neg_tr @ u).numpy()
    tr_auc = auroc(tr_p_proj, tr_n_proj)
    tr_d = _safe_cohens_d(tr_p_proj, tr_n_proj)

    # Disjoint EVAL forwards only
    r_pos_ev = _capture_resid_vecs(h, pos_eval, layer, position)
    r_neg_ev = _capture_resid_vecs(h, neg_eval, layer, position)
    ev_p_proj = (r_pos_ev @ u).numpy()
    ev_n_proj = (r_neg_ev @ u).numpy()
    ev_auc = auroc(ev_p_proj, ev_n_proj)
    ev_d = _safe_cohens_d(ev_p_proj, ev_n_proj)
    ev_diff = float(ev_p_proj.mean() - ev_n_proj.mean())

    caveat = (
        f"Residual mean-difference direction at layer {layer} ({position} token): fit strictly on "
        f"{len(pos_train)}+{len(neg_train)} train texts and scored on {len(pos_eval)}+{len(neg_eval)} disjoint eval "
        "texts. Linear separability (held-out AUROC) is correlational; test causal erasure against orthogonal nulls "
        "with `causal_erasure_test`. " + EXPLORATORY
    )
    return ConceptDirection(
        model=h.name,
        family=h.family,
        layer=layer,
        position=position,
        direction=[float(x) for x in u.tolist()],
        direction_norm=norm,
        train_frac=float(train_frac),
        seed=int(seed),
        n_pos_train=len(pos_train),
        n_neg_train=len(neg_train),
        n_pos_eval=len(pos_eval),
        n_neg_eval=len(neg_eval),
        train_split_sha256=_split_sha(pos_train, neg_train),
        eval_split_sha256=_split_sha(pos_eval, neg_eval),
        train_auroc=float(tr_auc),
        train_cohens_d=float(tr_d),
        heldout_auroc=float(ev_auc),
        heldout_cohens_d=float(ev_d),
        heldout_mean_diff=ev_diff,
        pos_eval=tuple(pos_eval),
        neg_eval=tuple(neg_eval),
        warnings=warnings,
        caveat=caveat,
        preset=preset_name,
        dtype=str(h.dtype).replace("torch.", ""),
    )
