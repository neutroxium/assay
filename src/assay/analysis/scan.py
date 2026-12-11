"""Neuron discovery scanner: weight-space, contrastive, and activation-outlier scans.

Every scan produces leads to test causally (via :func:`assay.analysis.audit.audit_recipe` or
:func:`assay.analysis.causal.ablation_test`), never finished circuits:

* :func:`scan_weight_neurons` (zero forward passes): uses the cached unembedding Gram matrix
  (:func:`assay.analysis.oscilloscope.unembedding_gram`), post-MLP-norm-folded write norms, and streamed
  vocabulary-logit kurtosis to rank entropy-null candidates (lowest ``eta_u``), high-kurtosis writers, and top
  write-norm neurons with within-layer robust z-scores and percentiles.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from assay.core.model import ModelHandle
from assay.core.stats import json_safe, robust_zscore

from .audit import EXPLORATORY, RecipeSpec, RecipeTerm
from .interactions import _is_layernorm, effective_norm_gain
from .oscilloscope import _proj, _unembed_weight, _unit, unembedding_gram

__all__ = [
    "WeightNeuronCandidate",
    "WeightLayerSummary",
    "WeightScanResult",
    "scan_weight_neurons",
]

_VOCAB_CHUNK = 4096
_NEURON_CHUNK = 256


def _resolve_layers(h: ModelHandle, layers: Sequence[int] | int | None) -> list[int]:
    if layers is None:
        return list(range(h.n_layers))
    if isinstance(layers, int) and not isinstance(layers, bool):
        layer_list = [int(layers)]
    else:
        layer_list = list(dict.fromkeys(int(l) for l in layers))
    if not layer_list:
        raise ValueError("layers must be non-empty")
    for l in layer_list:
        if not 0 <= l < h.n_layers:
            raise IndexError(f"layer {l} out of range [0, {h.n_layers})")
    return layer_list


def _check_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    return int(k)


@dataclass(frozen=True)
class WeightNeuronCandidate:
    layer: int
    neuron: int
    pole: str  # "+" (weight-space scans are unsigned unless skew sign is noted; default "+")
    write_norm: float
    write_norm_z: float
    write_norm_layer_pct: float
    eta_u: float
    null_space_proxy: float
    eta_u_layer_pct: float
    vocab_kurtosis: float
    vocab_kurtosis_z: float
    vocab_skew: float
    category: str  # "entropy_null" | "high_kurtosis" | "top_write_norm"

    @property
    def ref(self) -> str:
        return f"L{self.layer} N{self.neuron} {self.pole}"


@dataclass(frozen=True)
class WeightLayerSummary:
    layer: int
    n_neurons: int
    n_live: int
    median_write_norm: float
    max_write_norm: float
    median_eta_u: float
    min_eta_u: float
    median_vocab_kurtosis: float
    max_vocab_kurtosis: float


@dataclass(frozen=True)
class WeightScanResult:
    model: str
    family: str
    scan_mode: str  # "weight"
    layers: list[int]
    k: int
    entropy_null_candidates: list[WeightNeuronCandidate]
    high_kurtosis_writers: list[WeightNeuronCandidate]
    top_write_norm: list[WeightNeuronCandidate]
    layer_summaries: list[WeightLayerSummary]
    caveat: str
    dtype: str = ""

    @property
    def candidates(self) -> list[WeightNeuronCandidate]:
        """Primary ranked list (entropy-null candidates, then high-kurtosis writers, then top write norms)."""
        return list(self.entropy_null_candidates)

    def to_recipe(
        self,
        k: int = 5,
        dose: float = 1.0,
        *,
        category: str = "entropy_null",
        units: str = "resid",
    ) -> RecipeSpec:
        """Emit a canonical :class:`~assay.analysis.audit.RecipeSpec` from top-``k`` candidates."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        if isinstance(dose, bool) or not (isinstance(dose, (int, float)) and math.isfinite(dose)):
            raise ValueError(f"dose must be a finite number, got {dose!r}")
        pools = {
            "entropy_null": self.entropy_null_candidates,
            "high_kurtosis": self.high_kurtosis_writers,
            "top_write_norm": self.top_write_norm,
        }
        if category not in pools:
            raise ValueError(f"category must be one of {tuple(pools)}, got {category!r}")
        picked = pools[category][:k]
        if not picked:
            raise ValueError(f"no candidates available in category {category!r}")
        terms = tuple(
            sorted(
                (
                    RecipeTerm(
                        layer=c.layer,
                        neuron=c.neuron,
                        dose=float(dose) if c.pole == "+" else -float(dose),
                        explicit_pole=c.pole,
                    )
                    for c in picked
                ),
                key=lambda t: (t.layer, t.neuron),
            )
        )
        return RecipeSpec(terms=terms, units=units, model=self.model, name=f"scan_weight_{category}")

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "scan"
        d["candidates"] = json_safe(self.entropy_null_candidates)
        return d


def _unembed_mean(W_U: torch.Tensor) -> torch.Tensor:
    V, d = W_U.shape
    mu = torch.zeros(d, dtype=torch.float64)
    for c0 in range(0, V, _VOCAB_CHUNK):
        mu += W_U[c0 : c0 + _VOCAB_CHUNK].to(device="cpu", dtype=torch.float64).sum(0)
    return mu / float(V)


def _stream_vocab_moments(
    W_U: torch.Tensor,
    mu_u: torch.Tensor,
    g_final: torch.Tensor,
    X: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Excess kurtosis and skewness of ``(W_U - mu_u) @ (g_final * X_j)`` for every column ``X_j`` without ``[V, d_mlp]``.

    ``X`` is ``[d_model, N]`` float64 CPU (already LayerNorm-centred when applicable). Returns ``(kurtosis[N], skew[N])``.
    """
    V = int(W_U.shape[0])
    N = int(X.shape[1])
    gx = g_final[:, None] * X  # [d_model, N]
    s2 = torch.zeros(N, dtype=torch.float64)
    s3 = torch.zeros(N, dtype=torch.float64)
    s4 = torch.zeros(N, dtype=torch.float64)
    with torch.no_grad():
        for c0 in range(0, V, _VOCAB_CHUNK):
            M = W_U[c0 : c0 + _VOCAB_CHUNK].to(device="cpu", dtype=torch.float64) - mu_u[None, :]  # [cv, d]
            for n0 in range(0, N, _NEURON_CHUNK):
                n1 = min(n0 + _NEURON_CHUNK, N)
                ell = M @ gx[:, n0:n1]  # [cv, cn]
                e2 = ell * ell
                s2[n0:n1] += e2.sum(0)
                s3[n0:n1] += (e2 * ell).sum(0)
                s4[n0:n1] += (e2 * e2).sum(0)
    var = s2 / float(V)
    kurt = torch.zeros(N, dtype=torch.float64)
    skew = torch.zeros(N, dtype=torch.float64)
    ok = var > 1e-300
    if bool(ok.any()):
        v_ok = var[ok]
        kurt[ok] = (s4[ok] / float(V)) / (v_ok * v_ok) - 3.0
        skew[ok] = (s3[ok] / float(V)) / (v_ok * v_ok.sqrt())
    return kurt, skew


def _percentiles_le(values: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Within-layer empirical CDF ``P(live <= x + 1e-12)`` for every entry (float64)."""
    n_live = int(live.sum())
    out = torch.ones_like(values, dtype=torch.float64)
    if n_live == 0:
        return out
    lv = torch.sort(values[live]).values
    counts = torch.searchsorted(lv, values + 1e-12, right=True)
    out = counts.double() / float(n_live)
    return out


def scan_weight_neurons(
    h: ModelHandle,
    *,
    layers: Sequence[int] | int | None = None,
    k: int = 20,
) -> WeightScanResult:
    """Zero-forward-pass weight-space scan across ``layers`` for candidate specialist / entropy neurons.

    Computes, for every neuron in ``layers`` without running a single forward pass:
      1. Post-MLP-norm-folded write norm ``||W_down[:, n]||_2`` and its within-layer robust z-score & percentile;
      2. Unprojected unembedding energy ratio ``eta_u = (w_hat' Sigma_U w_hat) / (tr(Sigma_U) / d_eff)`` and its
         within-layer percentile (small values point at the unembedding near-null space, where entropy neurons live);
      3. Vocabulary-logit excess kurtosis and skewness via chunked projection through ``W_U diag(g_final) Pi``.
    """
    layer_list = _resolve_layers(h, layers)
    k = _check_k(k)
    S = unembedding_gram(h).double()
    fn = h.adapter.final_norm()
    ln = _is_layernorm(fn)
    g_final = effective_norm_gain(h, fn).double().cpu()
    W_U = _unembed_weight(h)
    mu_u = _unembed_mean(W_U)
    d = int(S.shape[0])
    d_eff = d - 1 if ln else d
    lam_base = max(float(torch.trace(S)) / max(d_eff, 1), 1e-12)

    all_rows: list[dict[str, Any]] = []
    summaries: list[WeightLayerSummary] = []

    for L in layer_list:
        W = h.w_out(L).detach().to(device="cpu", dtype=torch.float64)  # [d_model, d_mlp]
        if h.adapter.has_post_mlp_norm:
            W = W * effective_norm_gain(h, h.adapter.post_mlp_norm(L)).double().cpu()[:, None]
        write_norms = torch.linalg.vector_norm(W, dim=0)  # [d_mlp]
        Wp = _proj(W.t(), ln)  # [d_mlp, d_model]
        live = torch.linalg.vector_norm(Wp, dim=-1) > 1e-12
        Wh = _unit(Wp)
        q = ((Wh @ S) * Wh).sum(-1)
        etas = q / lam_base
        kurt, skew = _stream_vocab_moments(W_U, mu_u, g_final, Wp.t())

        wn_z = robust_zscore(write_norms, live)
        kurt_z = robust_zscore(kurt, live)
        wn_pct = _percentiles_le(write_norms, live)
        eta_pct = _percentiles_le(etas, live)

        n_live = int(live.sum())
        lv_wn = write_norms[live] if n_live else write_norms
        lv_eta = etas[live] if n_live else etas
        lv_k = kurt[live] if n_live else kurt
        summaries.append(
            WeightLayerSummary(
                layer=L,
                n_neurons=int(h.d_mlp),
                n_live=n_live,
                median_write_norm=float(torch.median(lv_wn)) if lv_wn.numel() else 0.0,
                max_write_norm=float(lv_wn.max()) if lv_wn.numel() else 0.0,
                median_eta_u=float(torch.median(lv_eta)) if lv_eta.numel() else 0.0,
                min_eta_u=float(lv_eta.min()) if lv_eta.numel() else 0.0,
                median_vocab_kurtosis=float(torch.median(lv_k)) if lv_k.numel() else 0.0,
                max_vocab_kurtosis=float(lv_k.max()) if lv_k.numel() else 0.0,
            )
        )

        for n in live.nonzero().flatten().tolist():
            sk = float(skew[n])
            all_rows.append(
                {
                    "layer": L,
                    "neuron": int(n),
                    "pole": "+" if sk >= 0.0 else "-",
                    "write_norm": float(write_norms[n]),
                    "write_norm_z": float(wn_z[n]),
                    "write_norm_layer_pct": float(wn_pct[n]),
                    "eta_u": float(etas[n]),
                    "null_space_proxy": max(0.0, 1.0 - float(etas[n])),
                    "eta_u_layer_pct": float(eta_pct[n]),
                    "vocab_kurtosis": float(kurt[n]),
                    "vocab_kurtosis_z": float(kurt_z[n]),
                    "vocab_skew": sk,
                }
            )

    def _pack(rows: list[dict[str, Any]], cat: str) -> list[WeightNeuronCandidate]:
        return [WeightNeuronCandidate(**r, category=cat) for r in rows[:k]]

    ent_sorted = sorted(all_rows, key=lambda r: (r["eta_u"], r["eta_u_layer_pct"], r["layer"], r["neuron"]))
    kurt_sorted = sorted(all_rows, key=lambda r: (-r["vocab_kurtosis"], -r["vocab_kurtosis_z"], r["layer"], r["neuron"]))
    wn_sorted = sorted(all_rows, key=lambda r: (-r["write_norm_z"], -r["write_norm"], r["layer"], r["neuron"]))

    caveat = (
        f"Zero-forward-pass weight scan over {len(layer_list)} layer(s) ({len(all_rows)} live neurons). "
        "Weight-space eta_u, vocabulary kurtosis, and write norms are uncalibrated structural leads, not causal "
        "circuits; confirm any candidate with `assay audit` or `assay ablate` on held-out text. "
        + EXPLORATORY
    )
    return WeightScanResult(
        model=h.name,
        family=h.family,
        scan_mode="weight",
        layers=layer_list,
        k=k,
        entropy_null_candidates=_pack(ent_sorted, "entropy_null"),
        high_kurtosis_writers=_pack(kurt_sorted, "high_kurtosis"),
        top_write_norm=_pack(wn_sorted, "top_write_norm"),
        layer_summaries=summaries,
        caveat=caveat,
        dtype=str(h.dtype).replace("torch.", ""),
    )
