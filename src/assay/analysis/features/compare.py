"""Head-to-head concept-basis showdown: Linear Probe vs Native MLP Neuron vs FastICA vs SAE."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from assay.analysis.audit import EXPLORATORY, capture_activations, check_finite
from assay.analysis.erasure import capture_resid_vecs, causal_erasure_test, split_sha256
from assay.analysis.interactions import select_position_vecs
from assay.analysis.scan import SCAN_PRESETS, get_scan_preset
from assay.core.engine import UNEMBED_ROW_CHUNK, last_token_sel
from assay.core.hooks import ResidAdd
from assay.core.model import ModelHandle
from assay.core.stats import auroc, empirical_p_upper, holm_bonferroni, json_safe

from .ica import FastICAResult, fit_fastica
from .lrh import LRH_PRESETS, clean_unique_prompt_seq, get_lrh_preset, safe_cohens_d_arr, split_pos_neg
from .sae import SAEWeights, chunked_kl_rows, haar_unit_directions, hidden_with_resid_transform

__all__ = ["BasisScoreEntry", "BasisShowdownResult", "compare_concept_bases"]


def _capture_mlp_vecs(
    h: ModelHandle,
    texts: Sequence[str],
    layer: int,
    position: str,
    batch_size: int = 16,
) -> torch.Tensor:
    """Hook-isolated MLP activations at ``layer`` reduced to ``[N, d_mlp]`` float64 CPU."""
    chunks: list[torch.Tensor] = []
    for s in range(0, len(texts), batch_size):
        batch = h.model_inputs(list(texts[s : s + batch_size]))
        cap = capture_activations(h, batch, layers=[layer], clean=True)
        chunks.append(select_position_vecs(cap["acts"][layer], cap["mask"], position))
    return torch.cat(chunks, dim=0)


def _best_feature_by_train_d(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    live_mask: np.ndarray,
) -> tuple[int, float, int]:
    """Select column ``j`` among ``live_mask`` maximizing ``|Cohen's d|`` on TRAIN; return ``(idx, d_signed, sign)``."""
    n_p, n_n = pos_scores.shape[0], neg_scores.shape[0]
    mu_p = pos_scores.mean(axis=0)
    mu_n = neg_scores.mean(axis=0)
    diff = mu_p - mu_n
    df = max(n_p + n_n - 2, 1)
    ss = np.sum((pos_scores - mu_p[None, :]) ** 2, axis=0) + np.sum((neg_scores - mu_n[None, :]) ** 2, axis=0)
    sp = np.sqrt(ss / float(df))
    ds = np.where(
        sp > 1e-12,
        diff / np.where(sp > 1e-12, sp, 1.0),
        np.where(np.abs(diff) > 1e-12, np.sign(diff) * 1e6, 0.0),
    )
    abs_ds = np.where(live_mask, np.abs(ds), -1.0)
    best_j = int(np.argmax(abs_ds))
    d_val = float(ds[best_j])
    sign = 1 if d_val >= 0.0 else -1
    return best_j, d_val, sign


@dataclass(frozen=True)
class BasisScoreEntry:
    """Held-out evaluation of one concept basis (linear probe, native MLP neuron, FastICA, or SAE feature)."""

    basis: str
    selection_info: str
    train_cohens_d: float
    train_auroc: float
    heldout_auroc: float
    heldout_cohens_d: float
    erasure_proj_drop: float
    erasure_target_kl: float
    erasure_collateral_kl: float
    erasure_selectivity: float
    p_erasure_target: float
    p_erasure_selectivity: float
    p_erasure_selectivity_holm: float
    steering_kl: float
    p_steering_kl: float
    p_steering_kl_holm: float


@dataclass(frozen=True)
class BasisShowdownResult:
    """Head-to-head comparison of Linear Probe vs Native MLP Neuron vs FastICA vs SAE on one shared TRAIN/EVAL split."""

    model: str
    family: str
    dtype: str
    features_mode: str
    preset: str
    layer: int
    position: str
    dose: float
    train_frac: float
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    n_ica_components: int
    ica_converged: bool
    has_sae: bool
    sae_source: str | None
    bases: list[BasisScoreEntry]
    pairwise_cosines: dict[str, dict[str, float]]
    best_by_heldout_auroc: str
    best_by_erasure_selectivity: str
    best_by_steering_kl: str
    n_controls: int
    seed: int
    warnings: list[str]
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "features"
        return d


def _validate_and_resolve_compare_inputs(
    h: ModelHandle,
    layer: int,
    *,
    sae: SAEWeights | None,
    preset: str | None,
    pos_texts: Sequence[str] | None,
    neg_texts: Sequence[str] | None,
    collateral_texts: Sequence[str] | None,
    n_ica_components: int,
    n_controls: int,
    dose: float,
    train_frac: float,
    seed: int,
    position: str,
    warnings: list[str],
) -> tuple[int, str, list[str], list[str], Sequence[str] | None]:
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise TypeError(f"layer must be an integer, got {type(layer).__name__}")
    layer_i = int(layer)
    if not 0 <= layer_i < h.n_layers:
        raise IndexError(f"layer {layer_i} out of range [0, {h.n_layers})")
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(n_ica_components, bool) or not isinstance(n_ica_components, (int, np.integer)) or int(n_ica_components) < 1:
        raise ValueError(f"n_ica_components must be an integer >= 1, got {n_ica_components!r}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, (int, np.integer)) or int(n_controls) < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    if isinstance(dose, bool) or not (isinstance(dose, (int, float, np.integer, np.floating)) and math.isfinite(dose) and float(dose) > 0.0):
        raise ValueError(f"dose must be a positive finite float, got {dose!r}")
    if isinstance(train_frac, bool) or not (isinstance(train_frac, (int, float)) and 0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if sae is not None:
        if not isinstance(sae, SAEWeights):
            raise TypeError(f"sae must be an SAEWeights instance, got {type(sae).__name__}")
        if sae.d_model != h.d_model:
            raise ValueError(f"SAE d_model={sae.d_model} does not match model d_model={h.d_model}")
        if sae.layer != layer_i:
            raise ValueError(f"SAE layer {sae.layer} does not match requested layer {layer_i}")

    if pos_texts is not None or neg_texts is not None:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or use preset=...")
        pos_in: Sequence[str] = pos_texts
        neg_in: Sequence[str] = neg_texts
        preset_name = "custom"
    else:
        if preset is None:
            raise ValueError("give either preset or pos_texts/neg_texts")
        key = preset.strip().lower()
        if key in LRH_PRESETS:
            p_info = get_lrh_preset(key)
            pos_in, neg_in = p_info["pos_a"], p_info["neg_a"]
            preset_name = key
        elif key in SCAN_PRESETS:
            pos_in, neg_in = get_scan_preset(key)
            preset_name = key
        else:
            valid = tuple(sorted(set(LRH_PRESETS) | set(SCAN_PRESETS)))
            raise ValueError(f"unknown preset {preset!r}; expected one of {valid}")

    pos = clean_unique_prompt_seq(pos_in, "pos_texts", warnings=warnings, require_min_unique=4)
    neg = clean_unique_prompt_seq(neg_in, "neg_texts", warnings=warnings, require_min_unique=4)
    col_clean: Sequence[str] | None = (
        clean_unique_prompt_seq(collateral_texts, "collateral_texts", warnings=warnings, require_min_unique=1)
        if collateral_texts is not None
        else None
    )
    return layer_i, preset_name, pos, neg, col_clean


def _select_train_bases(
    h: ModelHandle,
    layer_i: int,
    pos_tr: Sequence[str],
    neg_tr: Sequence[str],
    *,
    position: str,
    sae: SAEWeights | None,
    n_ica_components: int,
    s_ica: np.random.SeedSequence,
    warnings: list[str],
) -> tuple[list[tuple[str, str, torch.Tensor, float, float]], FastICAResult]:
    r_pos_tr = capture_resid_vecs(h, pos_tr, layer_i, position)
    r_neg_tr = capture_resid_vecs(h, neg_tr, layer_i, position)
    a_pos_tr = _capture_mlp_vecs(h, pos_tr, layer_i, position)
    a_neg_tr = _capture_mlp_vecs(h, neg_tr, layer_i, position)

    selected: list[tuple[str, str, torch.Tensor, float, float]] = []

    # 1. linear_probe
    diff = r_pos_tr.mean(dim=0) - r_neg_tr.mean(dim=0)
    dn = float(torch.linalg.vector_norm(diff))
    if not math.isfinite(dn) or dn <= 1e-12:
        raise ValueError(f"train mean-difference at layer {layer_i} has near-zero norm ({dn:.3e})")
    u_probe = diff / dn
    tr_p_pr = (r_pos_tr @ u_probe).numpy()
    tr_n_pr = (r_neg_tr @ u_probe).numpy()
    selected.append(("linear_probe", f"L{layer_i} mean-diff", u_probe, safe_cohens_d_arr(tr_p_pr, tr_n_pr), float(auroc(tr_p_pr, tr_n_pr))))

    # 2. native_mlp_neuron
    W_down64 = h.w_out(layer_i).detach().double().cpu()
    mlp_norms = torch.linalg.vector_norm(W_down64, dim=0)
    mlp_live = (mlp_norms > 1e-12).numpy()
    if not bool(mlp_live.any()):
        raise ValueError(f"layer {layer_i} has no non-zero W_out columns for native_mlp_neuron basis")
    n_best, _, s_mlp = _best_feature_by_train_d(a_pos_tr.numpy(), a_neg_tr.numpy(), mlp_live)
    u_mlp = (float(s_mlp) * W_down64[:, n_best]) / mlp_norms[n_best]
    tr_p_m = (r_pos_tr @ u_mlp).numpy()
    tr_n_m = (r_neg_tr @ u_mlp).numpy()
    selected.append((
        "native_mlp_neuron",
        f"L{layer_i} N{n_best} {'+' if s_mlp > 0 else '-'}",
        u_mlp,
        safe_cohens_d_arr(tr_p_m, tr_n_m),
        float(auroc(tr_p_m, tr_n_m)),
    ))

    # 3. fastica
    r_tr_all = torch.cat([r_pos_tr, r_neg_tr], dim=0).numpy()
    ica_seed = int(s_ica.generate_state(1)[0])
    ica = fit_fastica(r_tr_all, n_components=int(n_ica_components), seed=ica_seed)
    if not ica.converged:
        warnings.append(f"FastICA did not reach tol within {ica.n_iter} iterations (final_tol={ica.final_tol:.3e}).")
    s_pos_tr = ica.transform(r_pos_tr.numpy())
    s_neg_tr = ica.transform(r_neg_tr.numpy())
    ica_live = np.ones(ica.n_components, dtype=bool)
    c_best, _, s_ica_sign = _best_feature_by_train_d(s_pos_tr, s_neg_tr, ica_live)
    u_ica_raw = torch.from_numpy(float(s_ica_sign) * ica.components[c_best])
    u_ica = u_ica_raw / torch.linalg.vector_norm(u_ica_raw)
    tr_p_i = (r_pos_tr @ u_ica).numpy()
    tr_n_i = (r_neg_tr @ u_ica).numpy()
    selected.append((
        "fastica",
        f"IC{c_best} ({'+' if s_ica_sign > 0 else '-'}, m={ica.n_components})",
        u_ica,
        safe_cohens_d_arr(tr_p_i, tr_n_i),
        float(auroc(tr_p_i, tr_n_i)),
    ))

    # 4. sae_feature (optional)
    if sae is not None:
        z_pos_tr = sae.encode(r_pos_tr).double().cpu().numpy()
        z_neg_tr = sae.encode(r_neg_tr).double().cpu().numpy()
        W_dec64 = sae.W_dec.detach().double().cpu()
        dec_norms = torch.linalg.vector_norm(W_dec64, dim=0)
        dec_live = (dec_norms > 1e-12).numpy()
        if not bool(dec_live.any()):
            raise ValueError("SAE has no non-zero decoder columns")
        f_best, _, s_sae = _best_feature_by_train_d(z_pos_tr, z_neg_tr, dec_live)
        u_sae = (float(s_sae) * W_dec64[:, f_best]) / dec_norms[f_best]
        tr_p_s = (r_pos_tr @ u_sae).numpy()
        tr_n_s = (r_neg_tr @ u_sae).numpy()
        selected.append((
            "sae_feature",
            f"L{layer_i} F{f_best} ({'+' if s_sae > 0 else '-'}, {sae.activation})",
            u_sae,
            safe_cohens_d_arr(tr_p_s, tr_n_s),
            float(auroc(tr_p_s, tr_n_s)),
        ))

    return selected, ica


def _score_eval_bases(
    h: ModelHandle,
    layer_i: int,
    pos_ev: list[str],
    neg_ev: list[str],
    selected: list[tuple[str, str, torch.Tensor, float, float]],
    *,
    col_clean: Sequence[str] | None,
    position: str,
    dose_f: float,
    nc_i: int,
    chunk_rows: int,
    s_steer_haar: np.random.SeedSequence,
    s_erase_root: np.random.SeedSequence,
    warnings: list[str],
) -> list[BasisScoreEntry]:
    r_pos_ev = capture_resid_vecs(h, pos_ev, layer_i, position)
    r_neg_ev = capture_resid_vecs(h, neg_ev, layer_i, position)
    eval_all = pos_ev + neg_ev
    ev_batch = h.model_inputs(eval_all)
    ev_sel = last_token_sel(ev_batch["attention_mask"])
    hs_clean = hidden_with_resid_transform(h, ev_batch, ev_sel)

    haar_dirs = haar_unit_directions(h.d_model, nc_i, np.random.default_rng(s_steer_haar))
    ctrl_steer_kls: list[float] = []
    for w_dir in haar_dirs:
        hs_wp = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, w_dir, scale=dose_f, units="resid")])
        hs_wn = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, w_dir, scale=-dose_f, units="resid")])
        kl_p = float(chunked_kl_rows(h, hs_clean, hs_wp, chunk_rows=chunk_rows).mean())
        kl_n = float(chunked_kl_rows(h, hs_clean, hs_wn, chunk_rows=chunk_rows).mean())
        ctrl_steer_kls.append(0.5 * (kl_p + kl_n))

    erase_seeds = s_erase_root.spawn(len(selected))
    raw_entries: list[dict[str, Any]] = []
    for idx_b, (b_name, sel_info, u_b, tr_d, tr_auc) in enumerate(selected):
        ev_p = (r_pos_ev @ u_b).numpy()
        ev_n = (r_neg_ev @ u_b).numpy()
        ho_auc = float(auroc(ev_p, ev_n))
        ho_d = safe_cohens_d_arr(ev_p, ev_n)

        er = causal_erasure_test(
            h,
            u_b,
            layer=layer_i,
            target_texts=eval_all,
            collateral_texts=col_clean,
            n_controls=nc_i,
            strength=1.0,
            seed=int(erase_seeds[idx_b].generate_state(1)[0]),
            position=position,
            chunk_rows=chunk_rows,
        )
        for w in er.warnings:
            if w not in warnings:
                warnings.append(w)

        hs_bp = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_b, scale=dose_f, units="resid")])
        hs_bn = hidden_with_resid_transform(h, ev_batch, ev_sel, ivs=[ResidAdd(layer_i, u_b, scale=-dose_f, units="resid")])
        kl_bp = float(chunked_kl_rows(h, hs_clean, hs_bp, chunk_rows=chunk_rows).mean())
        kl_bn = float(chunked_kl_rows(h, hs_clean, hs_bn, chunk_rows=chunk_rows).mean())
        st_kl = 0.5 * (kl_bp + kl_bn)
        _, p_st = empirical_p_upper(st_kl, ctrl_steer_kls)
        check_finite(ho_auc, ho_d, st_kl, p_st)

        raw_entries.append({
            "basis": b_name,
            "selection_info": sel_info,
            "train_cohens_d": tr_d,
            "train_auroc": tr_auc,
            "heldout_auroc": ho_auc,
            "heldout_cohens_d": ho_d,
            "erasure_proj_drop": float(er.projection_drop_fraction),
            "erasure_target_kl": float(er.target_kl),
            "erasure_collateral_kl": float(er.collateral_kl),
            "erasure_selectivity": float(er.selectivity_ratio),
            "p_erasure_target": float(er.p_target_kl),
            "p_erasure_selectivity": float(er.p_selectivity),
            "steering_kl": st_kl,
            "p_steering_kl": float(p_st),
        })

    sel_holm = holm_bonferroni([e["p_erasure_selectivity"] for e in raw_entries])
    st_holm = holm_bonferroni([e["p_steering_kl"] for e in raw_entries])
    return [
        BasisScoreEntry(
            **e,
            p_erasure_selectivity_holm=float(sel_holm[i]),
            p_steering_kl_holm=float(st_holm[i]),
        )
        for i, e in enumerate(raw_entries)
    ]


def compare_concept_bases(
    h: ModelHandle,
    layer: int,
    *,
    sae: SAEWeights | None = None,
    preset: str | None = "factual_vs_math",
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    collateral_texts: Sequence[str] | None = None,
    n_ica_components: int = 8,
    n_controls: int = 19,
    dose: float = 1.0,
    train_frac: float = 0.5,
    seed: int = 0,
    position: str = "last",
    chunk_rows: int = UNEMBED_ROW_CHUNK,
) -> BasisShowdownResult:
    """Compare Linear Probe, Native MLP Neuron, FastICA, and (optional) SAE on one shared zero-leakage TRAIN/EVAL split.

    Every basis fits or selects its direction strictly on TRAIN activations and is scored identically on disjoint EVAL
    prompts using held-out AUROC, Cohen's d, Haar-orthogonal causal erasure selectivity, and Haar-rotated steering KL,
    plus the exact pairwise cosine matrix between all selected directions.
    """
    warnings: list[str] = []
    layer_i, preset_name, pos, neg, col_clean = _validate_and_resolve_compare_inputs(
        h, layer, sae=sae, preset=preset, pos_texts=pos_texts, neg_texts=neg_texts,
        collateral_texts=collateral_texts, n_ica_components=n_ica_components, n_controls=n_controls,
        dose=dose, train_frac=train_frac, seed=seed, position=position, warnings=warnings,
    )
    nc_i, dose_f, seed_i = int(n_controls), float(dose), int(seed)
    ss = np.random.SeedSequence(seed_i)
    s_split, s_ica, s_steer_haar, s_erase_root = ss.spawn(4)

    pos_tr, pos_ev, neg_tr, neg_ev = split_pos_neg(pos, neg, float(train_frac), np.random.default_rng(s_split))
    train_sha = split_sha256(pos_tr, neg_tr)
    eval_sha = split_sha256(pos_ev, neg_ev)

    selected, ica = _select_train_bases(
        h, layer_i, pos_tr, neg_tr, position=position, sae=sae,
        n_ica_components=int(n_ica_components), s_ica=s_ica, warnings=warnings,
    )
    entries = _score_eval_bases(
        h, layer_i, pos_ev, neg_ev, selected, col_clean=col_clean, position=position,
        dose_f=dose_f, nc_i=nc_i, chunk_rows=chunk_rows, s_steer_haar=s_steer_haar,
        s_erase_root=s_erase_root, warnings=warnings,
    )

    pairwise_cos: dict[str, dict[str, float]] = {}
    for name_i, _, u_i, _, _ in selected:
        pairwise_cos[name_i] = {
            name_j: (1.0 if name_i == name_j else float(max(-1.0, min(1.0, float(u_i @ u_j)))))
            for name_j, _, u_j, _, _ in selected
        }

    best_auc = max(entries, key=lambda e: (e.heldout_auroc, e.heldout_cohens_d)).basis
    best_er = max(entries, key=lambda e: (e.erasure_selectivity, e.erasure_target_kl)).basis
    best_st = max(entries, key=lambda e: e.steering_kl).basis
    summary_str = ", ".join(
        f"{e.basis}(AUROC={e.heldout_auroc:.2f}, er_sel={e.erasure_selectivity:.2g}, st_KL={e.steering_kl:.3g})"
        for e in entries
    )
    caveat = (
        f"Concept-basis showdown at L{layer_i} ({preset_name}, {position}, dose={dose_f:g} resid) over shared split "
        f"({len(pos_tr)}+{len(neg_tr)} TRAIN / {len(pos_ev)}+{len(neg_ev)} EVAL) on {h.name} ({h.dtype}). "
        f"Results: {summary_str}. {EXPLORATORY}"
    )

    return BasisShowdownResult(
        model=h.name,
        family=h.family,
        dtype=str(h.dtype).replace("torch.", ""),
        features_mode="compare",
        preset=preset_name,
        layer=layer_i,
        position=position,
        dose=dose_f,
        train_frac=float(train_frac),
        n_pos_train=len(pos_tr),
        n_neg_train=len(neg_tr),
        n_pos_eval=len(pos_ev),
        n_neg_eval=len(neg_ev),
        train_split_sha256=train_sha,
        eval_split_sha256=eval_sha,
        n_ica_components=ica.n_components,
        ica_converged=ica.converged,
        has_sae=sae is not None,
        sae_source=None if sae is None else sae.source,
        bases=entries,
        pairwise_cosines=pairwise_cos,
        best_by_heldout_auroc=best_auc,
        best_by_erasure_selectivity=best_er,
        best_by_steering_kl=best_st,
        n_controls=nc_i,
        seed=seed_i,
        warnings=warnings,
        caveat=caveat,
    )
