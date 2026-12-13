"""Directional concept erasure with train/eval extraction, orthogonal nulls, and reversible weight compilation.

1. :func:`extract_concept_direction` splits positive and negative prompts into disjoint TRAIN and EVAL halves, computes
   the unit mean-difference residual direction ``u`` strictly on TRAIN (separate forwards, zero eval leakage), and
   evaluates held-out projection AUROC and Cohen's d on EVAL.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    jensen_shannon_rows,
    kl_rows,
    last_token_sel,
    next_token_sel,
    unembed_rows,
)
from assay.core.hooks import ResidProjectOut, intervene
from assay.core.model import ModelHandle
from assay.core.stats import auroc, cohens_d, empirical_p_upper, json_safe

from .audit import EXPLORATORY, _capture, _check_finite, heldout_passages
from .interactions import _vec_at
from .scan import get_scan_preset
from .transplant import full_weights_sha256
from .verify import tolerance

__all__ = [
    "ConceptDirection",
    "ErasureTestResult",
    "ErasureEqualityResult",
    "extract_concept_direction",
    "haar_orthogonal_directions",
    "causal_erasure_test",
    "compile_erasure",
    "erasure_equality_check",
    "split_sha256",
    "capture_resid_vecs",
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


split_sha256 = _split_sha
capture_resid_vecs = _capture_resid_vecs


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


# ============================================================================ causal erasure test
class _StopAtHead(Exception):
    pass


def _as_unit_direction(direction: ConceptDirection | torch.Tensor | np.ndarray | Sequence[float], d_model: int) -> torch.Tensor:
    if isinstance(direction, ConceptDirection):
        u = direction.unit_tensor(dtype=torch.float64, device="cpu")
    else:
        raw = direction.detach().double().cpu() if torch.is_tensor(direction) else torch.as_tensor(np.asarray(direction, dtype=np.float64))
        if raw.dim() != 1 or raw.shape[0] != d_model:
            raise ValueError(f"direction must be 1-D of length d_model={d_model}, got {tuple(raw.shape)}")
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("direction must be finite")
        n = float(torch.linalg.vector_norm(raw))
        if n <= 1e-12:
            raise ValueError("direction must have non-zero norm")
        u = raw / n
    if u.shape != (d_model,):
        raise ValueError(f"direction length {u.shape[0]} != d_model={d_model}")
    return u


def haar_orthogonal_directions(
    u: torch.Tensor,
    n_controls: int,
    rng: np.random.Generator,
) -> list[torch.Tensor]:
    """Draw ``n_controls`` Haar-uniform unit directions in ``R^d`` orthogonal to unit vector ``u``."""
    u = u.detach().double().cpu().reshape(-1)
    d = int(u.shape[0])
    if d < 2:
        raise ValueError(f"need d_model >= 2 for orthogonal directions, got {d}")
    un = float(torch.linalg.vector_norm(u))
    if un <= 1e-12:
        raise ValueError("u must have non-zero norm")
    u = u / un
    out: list[torch.Tensor] = []
    for _ in range(n_controls):
        for _attempt in range(16):
            z = torch.from_numpy(rng.standard_normal(d))
            for _ in range(2):  # re-orthogonalize for float64-exact u . w == 0
                z = z - (z @ u) * u
            zn = float(torch.linalg.vector_norm(z))
            if zn > 1e-12:
                out.append(z / zn)
                break
        else:
            raise FloatingPointError("failed to sample a non-zero direction orthogonal to u")
    return out


def _hidden_at_sel(h: ModelHandle, inputs: dict[str, torch.Tensor], sel: torch.Tensor, ivs: Sequence[Any]) -> torch.Tensor:
    sel_d = sel.to(inputs["input_ids"].device)
    got: dict[str, torch.Tensor] = {}

    def head(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        got["hs"] = hs[sel_d].detach()
        raise _StopAtHead

    with intervene(h, list(ivs)), torch.no_grad():
        hd = h.adapter.layer(h.n_layers - 1).register_forward_hook(head)
        try:
            try:
                h.model(**inputs, use_cache=False)
            except _StopAtHead:
                pass
        finally:
            hd.remove()
    return got["hs"]


def _chunked_kl_js(
    h: ModelHandle,
    hs_clean: torch.Tensor,
    hs_edited: torch.Tensor,
    *,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> tuple[float, float]:
    n = int(hs_clean.shape[0])
    if n == 0:
        raise ValueError("no positions selected to score")
    kl_parts: list[torch.Tensor] = []
    js_parts: list[torch.Tensor] = []
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        lp0 = torch.log_softmax(unembed_rows(h, hs_clean[r0:r1]), dim=-1)
        lp1 = torch.log_softmax(unembed_rows(h, hs_edited[r0:r1]), dim=-1)
        kl_parts.append(kl_rows(lp0, lp1))
        js_parts.append(jensen_shannon_rows(lp0, lp1))
    kl_v = float(torch.cat(kl_parts).mean())
    js_v = float(torch.cat(js_parts).mean())
    _check_finite(kl_v, js_v)
    return kl_v, js_v


@dataclass(frozen=True)
class ErasureTestResult:
    model: str
    family: str
    layer: int
    strength: float
    position: str
    n_target_texts: int
    n_collateral_texts: int
    n_controls: int
    seed: int
    proj_rms_before: float
    proj_rms_after: float
    projection_drop_fraction: float
    heldout_auroc_before: float | None
    heldout_auroc_after: float | None
    target_kl: float
    target_js: float
    collateral_kl: float
    collateral_js: float
    selectivity_ratio: float
    control_target_kls: list[float]
    control_collateral_kls: list[float]
    control_selectivity_ratios: list[float]
    rank_target_kl: int
    p_target_kl: float
    rank_collateral_kl: int
    p_collateral_kl: float
    rank_selectivity: int
    p_selectivity: float
    warnings: list[str]
    caveat: str
    dtype: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "erasure"
        return d


def causal_erasure_test(
    h: ModelHandle,
    direction: ConceptDirection | torch.Tensor | np.ndarray | Sequence[float],
    *,
    layer: int | None = None,
    target_texts: Sequence[str] | None = None,
    collateral_texts: Sequence[str] | None = None,
    n_controls: int = 19,
    strength: float = 1.0,
    seed: int = 0,
    position: str | None = None,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> ErasureTestResult:
    """Measure causal erasure via :class:`~assay.core.hooks.ResidProjectOut` against Haar-random orthogonal nulls.

    Applies ``ResidProjectOut(layer, u, strength=strength)`` and compares:
      * residual projection RMS drop along ``u`` on ``target_texts`` (plus held-out AUROC before/after when given a
        :class:`ConceptDirection`);
      * ``target_kl = KL(P_clean || P_erased)`` at the last token of ``target_texts``;
      * ``collateral_kl = KL(P_clean || P_erased)`` over next-token predictions of disjoint ``collateral_texts``;
      * ``selectivity_ratio = target_kl / max(collateral_kl, 1e-8)``;
    ranking against ``n_controls`` Haar-random unit directions orthogonal to ``u`` at the same ``layer`` using
    :func:`assay.core.stats.empirical_p_upper`.
    """
    if isinstance(direction, ConceptDirection):
        resolved_layer = direction.layer if layer is None else int(layer)
        resolved_pos = direction.position if position is None else position
        pos_eval = list(direction.pos_eval)
        neg_eval = list(direction.neg_eval)
    else:
        if layer is None:
            raise ValueError("layer is required when direction is a raw vector rather than ConceptDirection")
        resolved_layer = int(layer)
        resolved_pos = "last" if position is None else position
        pos_eval = []
        neg_eval = []

    if not 0 <= resolved_layer < h.n_layers:
        raise IndexError(f"layer {resolved_layer} out of range [0, {h.n_layers})")
    if resolved_pos not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {resolved_pos!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(strength, bool) or not (isinstance(strength, (int, float)) and math.isfinite(strength)):
        raise ValueError(f"strength must be a finite number, got {strength!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    u = _as_unit_direction(direction, h.d_model)

    if target_texts is None:
        if pos_eval or neg_eval:
            tgt = pos_eval + neg_eval
        else:
            raise ValueError("give target_texts when direction is not a ConceptDirection with eval splits")
    else:
        tgt = [t for t in target_texts if isinstance(t, str) and t.strip()]
    if not tgt:
        raise ValueError("target_texts must contain at least one non-empty string")

    col = (
        heldout_passages(0, max_chars=100)[:6]
        if collateral_texts is None
        else [t for t in collateral_texts if isinstance(t, str) and t.strip()]
    )
    if not col:
        raise ValueError("collateral_texts must contain at least one non-empty string")

    # 1. Measure projection drop along u on target_texts (and heldout AUROC before/after when eval split known)
    tgt_batch = h.model_inputs(tgt)
    cap_clean = _capture(h, tgt_batch, resid=[resolved_layer], clean=True)
    r_clean = _vec_at(cap_clean["resid"][resolved_layer], cap_clean["mask"], resolved_pos)
    iv_target = ResidProjectOut(resolved_layer, u, strength=float(strength))
    with intervene(h, [iv_target]):
        cap_erased = _capture(h, tgt_batch, resid=[resolved_layer], clean=False)
    r_erased = _vec_at(cap_erased["resid"][resolved_layer], cap_erased["mask"], resolved_pos)

    proj_before = (r_clean @ u).numpy()
    proj_after = (r_erased @ u).numpy()
    rms_before = float(np.sqrt(np.mean(proj_before ** 2)))
    rms_after = float(np.sqrt(np.mean(proj_after ** 2)))
    r_vec_rms = float(np.sqrt(np.mean(np.sum(r_clean.numpy() ** 2, axis=-1))))
    drop_frac = 1.0 - rms_after / max(rms_before, 1e-12)

    eps = float(torch.finfo(h.dtype).eps) if h.dtype.is_floating_point else 1e-7
    roundoff_floor = max(1e-9 * max(rms_before, 1.0), 4.0 * eps * max(r_vec_rms, rms_before, 1.0))

    auc_before = auc_after = None
    if target_texts is None and pos_eval and neg_eval:
        n_pe = len(pos_eval)
        auc_before = float(auroc(proj_before[:n_pe], proj_before[n_pe:]))
        # When full projection erasure (strength == 1) zeroes r . u or residual projection sits within dtype
        # roundoff noise, post-erasure AUROC would only rank roundoff signs; report None instead.
        if abs(float(strength) - 1.0) > 1e-12 and rms_after > roundoff_floor:
            auc_after = float(auroc(proj_after[:n_pe], proj_after[n_pe:]))

    # 2. Target & collateral KL / JS for u and for n_controls Haar-random orthogonal directions
    tgt_sel = last_token_sel(tgt_batch["attention_mask"])
    col_batch = h.model_inputs(col)
    col_sel = next_token_sel(col_batch["attention_mask"])
    if not bool(col_sel.any()):
        raise ValueError("collateral_texts have no next-token predictions (texts too short)")

    hs_tgt_clean = _hidden_at_sel(h, tgt_batch, tgt_sel, [])
    hs_col_clean = _hidden_at_sel(h, col_batch, col_sel, [])

    hs_tgt_u = _hidden_at_sel(h, tgt_batch, tgt_sel, [iv_target])
    hs_col_u = _hidden_at_sel(h, col_batch, col_sel, [iv_target])
    tgt_kl, tgt_js = _chunked_kl_js(h, hs_tgt_clean, hs_tgt_u, chunk_rows=chunk_rows)
    col_kl, col_js = _chunked_kl_js(h, hs_col_clean, hs_col_u, chunk_rows=chunk_rows)
    sel_ratio = tgt_kl / max(col_kl, 1e-8)

    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    orthos = haar_orthogonal_directions(u, n_controls, rng)
    ctrl_tkl: list[float] = []
    ctrl_ckl: list[float] = []
    ctrl_sel: list[float] = []
    for w in orthos:
        iv_w = ResidProjectOut(resolved_layer, w, strength=float(strength))
        hs_tw = _hidden_at_sel(h, tgt_batch, tgt_sel, [iv_w])
        hs_cw = _hidden_at_sel(h, col_batch, col_sel, [iv_w])
        tk, _ = _chunked_kl_js(h, hs_tgt_clean, hs_tw, chunk_rows=chunk_rows)
        ck, _ = _chunked_kl_js(h, hs_col_clean, hs_cw, chunk_rows=chunk_rows)
        ctrl_tkl.append(tk)
        ctrl_ckl.append(ck)
        ctrl_sel.append(tk / max(ck, 1e-8))

    r_tkl, p_tkl = empirical_p_upper(tgt_kl, ctrl_tkl)
    r_ckl, p_ckl = empirical_p_upper(col_kl, ctrl_ckl)
    r_sel, p_sel = empirical_p_upper(sel_ratio, ctrl_sel)

    warnings: list[str] = []
    if h.truncated:
        warnings.append("Truncated model (max_layer): logits do not represent full-network predictions.")
    if 1.0 / (1 + n_controls) > 0.05:
        warnings.append(
            f"n_controls={n_controls} gives smallest attainable p={1.0 / (1 + n_controls):.3g} > 0.05 "
            "(use n_controls >= 19)."
        )

    caveat = (
        f"Causal erasure at layer {resolved_layer} (strength={strength:g}) on {len(tgt)} target text(s) and "
        f"{len(col)} disjoint collateral passage(s), ranked against {n_controls} Haar-random unit directions "
        f"orthogonal to u (smallest attainable p={1.0 / (1 + n_controls):.3g}). Projecting out one linear direction "
        "removes its linear projection at that layer; later attention/MLP layers can partially re-create correlated "
        "features. " + EXPLORATORY
    )
    return ErasureTestResult(
        model=h.name,
        family=h.family,
        layer=resolved_layer,
        strength=float(strength),
        position=resolved_pos,
        n_target_texts=len(tgt),
        n_collateral_texts=len(col),
        n_controls=n_controls,
        seed=int(seed),
        proj_rms_before=rms_before,
        proj_rms_after=rms_after,
        projection_drop_fraction=float(drop_frac),
        heldout_auroc_before=auc_before,
        heldout_auroc_after=auc_after,
        target_kl=tgt_kl,
        target_js=tgt_js,
        collateral_kl=col_kl,
        collateral_js=col_js,
        selectivity_ratio=float(sel_ratio),
        control_target_kls=ctrl_tkl,
        control_collateral_kls=ctrl_ckl,
        control_selectivity_ratios=ctrl_sel,
        rank_target_kl=int(r_tkl),
        p_target_kl=float(p_tkl),
        rank_collateral_kl=int(r_ckl),
        p_collateral_kl=float(p_ckl),
        rank_selectivity=int(r_sel),
        p_selectivity=float(p_sel),
        warnings=warnings,
        caveat=caveat,
        dtype=str(h.dtype).replace("torch.", ""),
    )


# ============================================================================ reversible weight compilation
@contextmanager
def compile_erasure(
    h: ModelHandle,
    layer: int,
    direction: ConceptDirection | torch.Tensor | np.ndarray | Sequence[float],
    *,
    strength: float = 1.0,
) -> Iterator[dict[str, Any]]:
    """Reversibly orthogonalize ``down_proj`` weights (and bias, if present) of ``layer`` against unit ``u``.

    Applies ``W_down <- (I - strength * u u^T) W_down`` (and ``b_down <- (I - strength * u u^T) b_down`` when a bias
    exists), handling both standard ``nn.Linear`` and GPT-2 ``Conv1D`` layouts transparently via ``h.w_out(layer)``.
    Restores the original parameter tensors bit-for-bit in ``finally:``.
    """
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    if isinstance(strength, bool) or not (isinstance(strength, (int, float)) and math.isfinite(strength)):
        raise ValueError(f"strength must be a finite number, got {strength!r}")
    u = _as_unit_direction(direction, h.d_model)
    s = float(strength)

    mod = h.adapter.down_proj(layer)
    W_view = h.w_out(layer)  # [d_model, d_mlp] view sharing storage with mod.weight (including Conv1D)
    saved_weight = mod.weight.detach().clone()
    has_bias = getattr(mod, "bias", None) is not None
    saved_bias = mod.bias.detach().clone() if has_bias else None

    try:
        with torch.no_grad():
            W64 = W_view.detach().double().cpu()
            W_new = W64 - s * u[:, None] * (u @ W64)[None, :]
            delta_frob = float(torch.linalg.vector_norm(W_new - W64))
            W_view.copy_(W_new.to(device=W_view.device, dtype=W_view.dtype))

            bias_delta = 0.0
            if has_bias:
                b64 = mod.bias.detach().double().cpu()
                b_new = b64 - s * float(u @ b64) * u
                bias_delta = float(torch.linalg.vector_norm(b_new - b64))
                mod.bias.copy_(b_new.to(device=mod.bias.device, dtype=mod.bias.dtype))

        changed = [f"layer {layer} down_proj.weight orthogonalized (||dW||_F={delta_frob:.4g})"]
        if has_bias:
            changed.append(f"layer {layer} down_proj.bias orthogonalized (||db||_2={bias_delta:.4g})")
        yield {
            "layer": layer,
            "strength": s,
            "delta_frob": delta_frob,
            "bias_orthogonalized": has_bias,
            "bias_delta_norm": bias_delta,
            "conv1d": bool(h.adapter.conv1d),
            "has_post_mlp_norm": bool(h.adapter.has_post_mlp_norm),
            "changed": changed,
        }
    finally:
        with torch.no_grad():
            mod.weight.copy_(saved_weight)
            if has_bias and saved_bias is not None:
                mod.bias.copy_(saved_bias)


@dataclass(frozen=True)
class ErasureEqualityResult:
    """Parity check comparing compiled ``down_proj`` orthogonalization against hook-based projection."""

    model: str
    family: str
    layer: int
    strength: float
    dtype: str
    tolerance: float
    mlp_hook_max_abs_diff: float  # max |logit_compiled - logit_down_proj_hook|
    mlp_hook_kl: float  # mean KL(P_mlp_hook || P_compiled)
    mlp_hook_top1_agree: float  # share of real tokens where greedy top-1 agrees
    equal: bool  # mlp_hook_max_abs_diff <= tolerance
    distribution_equal: bool  # mlp_hook_kl <= 0.01 and write_leakage_after <= 0.02 * max(write_leakage_before, 1e-12)
    compiled_edit_effect: float  # max |logit_compiled - logit_clean|
    write_leakage_before: float  # max |u . y_down_proj| on real tokens before compilation
    write_leakage_after: float  # max |u . y_down_proj| while compiled (near 0 at strength=1)
    resid_hook_max_abs_diff: float  # max |logit_compiled - logit_ResidProjectOut|
    resid_hook_kl: float  # mean KL(P_ResidProjectOut || P_compiled)
    has_post_mlp_norm: bool
    restored: bool  # full_weights_sha256 before == after, bit for bit
    fingerprint_before: str
    fingerprint_after: str
    changed: list[str]
    warnings: list[str]
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def erasure_equality_check(
    h: ModelHandle,
    layer: int,
    direction: ConceptDirection | torch.Tensor | np.ndarray | Sequence[float],
    texts: Sequence[str] | str | None = None,
    *,
    strength: float = 1.0,
) -> ErasureEqualityResult:
    """Verify compiled ``down_proj`` weight orthogonalization against hooks and bit-for-bit restoration.

    Measures:
      1. Exact parity between :func:`compile_erasure` and an output hook projecting ``u`` out of ``down_proj(layer)``
         (must agree within :func:`assay.analysis.verify.tolerance`);
      2. Residual-write leakage ``max |u . y_down|`` before and after compiling;
      3. Logit shift comparison against full-residual :class:`~assay.core.hooks.ResidProjectOut`, with an explicit
         caveat on post-MLP-norm families (Gemma2/3, OLMo2/3, Ouro) and non-MLP residual components;
      4. Bit-for-bit restoration via :func:`assay.analysis.transplant.full_weights_sha256`.
    """
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    if isinstance(strength, bool) or not (isinstance(strength, (int, float)) and math.isfinite(strength)):
        raise ValueError(f"strength must be a finite number, got {strength!r}")
    u = _as_unit_direction(direction, h.d_model)
    s = float(strength)

    if texts is None:
        if isinstance(direction, ConceptDirection) and (direction.pos_eval or direction.neg_eval):
            txts = list(direction.pos_eval[:2]) + list(direction.neg_eval[:2])
        else:
            txts = heldout_passages(0, max_chars=80)[:4]
    elif isinstance(texts, str):
        txts = [texts] if texts.strip() else []
    else:
        txts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not txts:
        raise ValueError("give at least one non-empty passage")

    before = full_weights_sha256(h)
    batch = h.model_inputs(txts)
    mask = batch["attention_mask"].bool()
    mod = h.adapter.down_proj(layer)

    def _run_and_capture_down(proj_hook: bool = False) -> tuple[torch.Tensor, float]:
        got: dict[str, torch.Tensor] = {}

        def cap_hook(module, args, output):
            y = output
            if proj_hook:
                y_hp = y.double() if y.dtype == torch.float64 else y.float()
                u_dev = u.to(device=y.device, dtype=y_hp.dtype)
                y_hp = y_hp - s * (y_hp @ u_dev)[..., None] * u_dev
                y = y_hp.to(y.dtype)
            got["y"] = y.detach().double().cpu()
            return y if proj_hook else None

        hd = mod.register_forward_hook(cap_hook)
        try:
            with torch.no_grad():
                logits = h.model(**batch, use_cache=False).logits[mask].double().cpu()
        finally:
            hd.remove()
        leak = float((got["y"][mask.cpu()] @ u).abs().max())
        return logits, leak

    base_logits, leak_before = _run_and_capture_down(proj_hook=False)
    mlp_hook_logits, _ = _run_and_capture_down(proj_hook=True)

    with compile_erasure(h, layer, u, strength=s) as info:
        compiled_logits, leak_after = _run_and_capture_down(proj_hook=False)

    with intervene(h, [ResidProjectOut(layer, u, strength=s)]), torch.no_grad():
        resid_hook_logits = h.model(**batch, use_cache=False).logits[mask].double().cpu()

    after = full_weights_sha256(h)
    mlp_diff = float((compiled_logits - mlp_hook_logits).abs().max())
    edit_eff = float((compiled_logits - base_logits).abs().max())
    resid_diff = float((compiled_logits - resid_hook_logits).abs().max())
    lp_mlp = torch.log_softmax(mlp_hook_logits, dim=-1)
    lp_resid = torch.log_softmax(resid_hook_logits, dim=-1)
    lp_comp = torch.log_softmax(compiled_logits, dim=-1)
    mlp_hook_kl = float(kl_rows(lp_mlp, lp_comp).mean())
    mlp_hook_top1_agree = float((mlp_hook_logits.argmax(-1) == compiled_logits.argmax(-1)).float().mean())
    resid_kl = float(kl_rows(lp_resid, lp_comp).mean())
    _check_finite(
        mlp_diff, mlp_hook_kl, mlp_hook_top1_agree, edit_eff, leak_before, leak_after, resid_diff, resid_kl
    )

    tol = tolerance(h.dtype)
    equal = bool(mlp_diff <= tol)
    distribution_equal = bool(mlp_hook_kl <= 0.01 and leak_after <= 0.02 * max(leak_before, 1e-12))
    has_post = bool(h.adapter.has_post_mlp_norm)
    warnings: list[str] = []
    if has_post:
        warnings.append(
            f"{h.family} applies a post-MLP norm after down_proj: compile_erasure eliminates the pre-norm MLP write "
            "along u (matching the down_proj hook), but the post-MLP norm rescales and couples coordinates before "
            "entering the residual stream, so compiled weights will not match ResidProjectOut after the block."
        )
    if equal:
        parity_msg = (
            f"Compiled down_proj orthogonalization matches the down_proj projection hook within tolerance {tol:g} "
            f"(observed {mlp_diff:.3e}, KL {mlp_hook_kl:.3e}, top-1 agreement {mlp_hook_top1_agree:.4f})"
        )
    else:
        parity_msg = (
            f"Compiled down_proj orthogonalization vs the down_proj projection hook exceeds raw-logit tolerance "
            f"{tol:g} (observed {mlp_diff:.3e}, KL {mlp_hook_kl:.3e}, top-1 agreement {mlp_hook_top1_agree:.4f})"
        )
    caveat = (
        f"Compared logits on every real token of {len(txts)} passage(s) in {h.dtype}. "
        f"{parity_msg} and drops down_proj write leakage along u from {leak_before:.3e} to "
        f"{leak_after:.3e}. Because compile_erasure edits only layer {layer}'s MLP write (not earlier residual "
        "components or attention output), its logits naturally differ from full-residual ResidProjectOut "
        f"(max |diff| {resid_diff:.3e}, KL {resid_kl:.3e})."
    )
    if has_post:
        caveat += f" Post-MLP-norm family ({h.family}): the post-feedforward norm further transforms the MLP write."

    return ErasureEqualityResult(
        model=h.name,
        family=h.family,
        layer=layer,
        strength=s,
        dtype=str(h.dtype),
        tolerance=tol,
        mlp_hook_max_abs_diff=mlp_diff,
        mlp_hook_kl=mlp_hook_kl,
        mlp_hook_top1_agree=mlp_hook_top1_agree,
        equal=equal,
        distribution_equal=distribution_equal,
        compiled_edit_effect=edit_eff,
        write_leakage_before=leak_before,
        write_leakage_after=leak_after,
        resid_hook_max_abs_diff=resid_diff,
        resid_hook_kl=resid_kl,
        has_post_mlp_norm=has_post,
        restored=bool(after == before),
        fingerprint_before=before,
        fingerprint_after=after,
        changed=list(info["changed"]),
        warnings=warnings,
        caveat=caveat,
    )



