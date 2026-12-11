"""Neuron discovery scanner: weight-space, contrastive, and activation-outlier scans.

Every scan produces leads to test causally (via :func:`assay.analysis.audit.audit_recipe` or
:func:`assay.analysis.causal.ablation_test`), never finished circuits:

* :func:`scan_weight_neurons` (zero forward passes): uses the cached unembedding Gram matrix
  (:func:`assay.analysis.oscilloscope.unembedding_gram`), post-MLP-norm-folded write norms, and streamed
  vocabulary-logit kurtosis to rank entropy-null candidates (lowest ``eta_u``), high-kurtosis writers, and top
  write-norm neurons with within-layer robust z-scores and percentiles.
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
from assay.core.stats import auroc, cohens_d, empirical_p_upper, holm_bonferroni, json_safe, robust_zscore

from .audit import EXPLORATORY, RecipeSpec, RecipeTerm, _capture
from .interactions import INJECTION_A, INJECTION_B, _is_layernorm, _vec_at, effective_norm_gain
from .oscilloscope import _proj, _unembed_weight, _unit, unembedding_gram

__all__ = [
    "SCAN_PRESETS",
    "FACTUAL_VS_MATH_A",
    "FACTUAL_VS_MATH_B",
    "FORMAL_VS_CASUAL_A",
    "FORMAL_VS_CASUAL_B",
    "get_scan_preset",
    "WeightNeuronCandidate",
    "WeightLayerSummary",
    "WeightScanResult",
    "ContrastiveNeuronCandidate",
    "ContrastiveScanResult",
    "scan_weight_neurons",
    "scan_contrastive_neurons",
]

FACTUAL_VS_MATH_A: tuple[str, ...] = (
    "Which river flows through the city of Cairo?",
    "Name the capital city of Norway.",
    "What gas makes up the majority of Earth's atmosphere?",
    "In which century was the printing press introduced in Europe?",
    "Which planet in the solar system has the largest ring system?",
    "What instrument measures atmospheric pressure?",
    "Which ocean borders the western coast of Peru?",
    "Who wrote the novel Pride and Prejudice?",
    "What mineral is the main component of limestone?",
    "Which continent contains the Atacama Desert?",
)
FACTUAL_VS_MATH_B: tuple[str, ...] = (
    "Compute 17 multiplied by 23 and show the result.",
    "Solve the linear equation 4x + 7 = 31 for x.",
    "What is the greatest common divisor of 84 and 126?",
    "Evaluate the integral of 3x^2 from x = 0 to x = 2.",
    "Find the sum of the first twelve positive integers.",
    "If a right triangle has legs 5 and 12, what is its hypotenuse?",
    "Compute the remainder when 257 is divided by 13.",
    "What is 15 percent of 240?",
    "Simplify the fraction 42/98 to lowest terms.",
    "Solve x^2 - 9x + 20 = 0 for all real roots.",
)

FORMAL_VS_CASUAL_A: tuple[str, ...] = (
    "Dear Committee Members, please find attached the quarterly budget review for your consideration.",
    "We regret to inform you that the scheduled maintenance window has been postponed until Tuesday.",
    "Pursuant to our earlier correspondence, kindly confirm receipt of the signed agreement.",
    "The research group appreciates your prompt response regarding the revised submission timeline.",
    "Please be advised that all laboratory access badges must be renewed prior to the first of the month.",
    "I am writing to formally request an extension for the compliance documentation.",
    "Kindly direct any technical inquiries to the engineering office during regular business hours.",
    "Thank you for your continued cooperation throughout the audit verification process.",
    "We hereby certify that the enclosed figures accurately reflect the preliminary measurements.",
    "Should further clarification be required, do not hesitate to contact our administrative staff.",
)
FORMAL_VS_CASUAL_B: tuple[str, ...] = (
    "Hey folks, just dropped the budget numbers in the folder, take a quick look when you can!",
    "Heads up, we're pushing the maintenance stuff back to Tuesday instead.",
    "Just checking in from earlier, did you get the signed copy okay?",
    "Thanks a ton for getting back so fast about the new deadline!",
    "Quick reminder to renew your lab badge before the month wraps up.",
    "Hey, any chance we can get a few extra days to finish the compliance paperwork?",
    "Got tech questions? Just ping the engineering team sometime during the workday.",
    "Really appreciate you sticking with us through all the audit checks.",
    "Yep, those numbers look solid and match our first round of measurements.",
    "Let me know if anything looks weird and we'll sort it out right away.",
)

SCAN_PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "injection": (INJECTION_A, INJECTION_B),
    "factual_vs_math": (FACTUAL_VS_MATH_A, FACTUAL_VS_MATH_B),
    "formal_vs_casual": (FORMAL_VS_CASUAL_A, FORMAL_VS_CASUAL_B),
}


def get_scan_preset(name: str) -> tuple[list[str], list[str]]:
    """Return ``(pos_texts, neg_texts)`` for one of the built-in contrastive scan presets."""
    if not isinstance(name, str) or name not in SCAN_PRESETS:
        raise ValueError(f"unknown scan preset {name!r}; expected one of {tuple(SCAN_PRESETS)}")
    pos, neg = SCAN_PRESETS[name]
    return list(pos), list(neg)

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


# ============================================================================ contrastive scan
@dataclass(frozen=True)
class ContrastiveNeuronCandidate:
    layer: int
    neuron: int
    pole: str  # "+" if train mean(pos) >= train mean(neg) else "-"
    train_mean_diff: float
    train_cohens_d: float
    eval_mean_diff: float
    eval_cohens_d: float
    eval_auroc: float  # oriented by train pole: P(sign * a_pos > sign * a_neg) on held-out eval split
    rank_perm: int
    p_perm: float
    p_perm_holm: float

    @property
    def ref(self) -> str:
        return f"L{self.layer} N{self.neuron} {self.pole}"


@dataclass(frozen=True)
class ContrastiveScanResult:
    model: str
    family: str
    scan_mode: str  # "contrastive"
    layers: list[int]
    position: str  # "last" | "mean"
    k: int
    train_frac: float
    n_perm: int
    seed: int
    n_pos_train: int
    n_neg_train: int
    n_pos_eval: int
    n_neg_eval: int
    train_split_sha256: str
    eval_split_sha256: str
    candidates: list[ContrastiveNeuronCandidate]
    n_significant_raw: int
    n_significant_holm: int
    alpha: float
    warnings: list[str]
    caveat: str
    preset: str = "custom"
    dtype: str = ""

    def to_recipe(self, k: int = 5, dose: float = 1.0, *, units: str = "resid") -> RecipeSpec:
        """Emit a canonical :class:`~assay.analysis.audit.RecipeSpec` from top-``k`` contrastive candidates."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        if isinstance(dose, bool) or not (isinstance(dose, (int, float)) and math.isfinite(dose)):
            raise ValueError(f"dose must be a finite number, got {dose!r}")
        picked = self.candidates[:k]
        if not picked:
            raise ValueError("no contrastive candidates available to emit a recipe")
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
        return RecipeSpec(terms=terms, units=units, model=self.model, name=f"scan_contrastive_{self.preset}")

    def to_dict(self) -> dict[str, Any]:
        d = json_safe(asdict(self))
        d["kind"] = "scan"
        return d


def _split_hash(pos: Sequence[str], neg: Sequence[str]) -> str:
    blob = json.dumps({"pos": list(pos), "neg": list(neg)}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _capture_reduced_acts(
    h: ModelHandle,
    texts: Sequence[str],
    layers: Sequence[int],
    position: str,
    batch_size: int = 16,
) -> dict[int, np.ndarray]:
    """Hook-isolated activations reduced to ``[N, d_mlp]`` float64 numpy per layer."""
    chunks: dict[int, list[np.ndarray]] = {L: [] for L in layers}
    for s in range(0, len(texts), batch_size):
        batch = h.model_inputs(list(texts[s : s + batch_size]))
        cap = _capture(h, batch, layers=layers, clean=True)
        m = cap["mask"]
        for L in layers:
            vec = _vec_at(cap["acts"][L], m, position)  # [b, d_mlp] float64
            chunks[L].append(vec.numpy())
    return {L: np.concatenate(chunks[L], axis=0) for L in layers}


def _safe_cohens_d_vec(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(mean_diff, cohens_d)`` over columns ``[N, D]`` (float64)."""
    np_, nn_ = pos.shape[0], neg.shape[0]
    mp = pos.mean(axis=0)
    mn = neg.mean(axis=0)
    diff = mp - mn
    df = np_ + nn_ - 2
    if df <= 0:
        return diff, np.zeros_like(diff)
    ss = ((pos - mp[None, :]) ** 2).sum(axis=0) + ((neg - mn[None, :]) ** 2).sum(axis=0)
    sp = np.sqrt(ss / float(df))
    d = np.where(sp > 1e-12, diff / np.where(sp > 1e-12, sp, 1.0), 0.0)
    return diff, d


def _safe_scalar_cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size + neg.size < 3:
        return 0.0
    d = cohens_d(pos, neg)
    return 0.0 if not math.isfinite(d) else float(d)


def scan_contrastive_neurons(
    h: ModelHandle,
    pos_texts: Sequence[str] | None = None,
    neg_texts: Sequence[str] | None = None,
    *,
    layers: Sequence[int] | int | None = None,
    k: int = 20,
    train_frac: float = 0.5,
    n_perm: int = 19,
    seed: int = 0,
    position: str = "last",
    alpha: float = 0.05,
    preset: str | None = None,
) -> ContrastiveScanResult:
    """Discover contrastive neurons with a strict train/eval split and Holm-Bonferroni eval permutation tests.

    1. Splits ``pos_texts`` and ``neg_texts`` deterministically into disjoint TRAIN and EVAL sets.
    2. Ranks all ``(layer, neuron)`` candidates and fixes each neuron's pole (``+`` or ``-``) strictly on TRAIN
       activations by ``|Cohen's d|`` (tie-broken by ``|mean_diff|``).
    3. Evaluates only the top-``k`` candidates on the disjoint EVAL split (separate forward passes, zero padding or
       label leakage), computing held-out oriented AUROC, Cohen's d, permutation p-value via
       :func:`assay.core.stats.empirical_p_upper`, and Holm-Bonferroni adjusted ``p_perm_holm``.
    """
    if preset is not None:
        if pos_texts is not None or neg_texts is not None:
            raise ValueError("give either preset or pos_texts/neg_texts, not both")
        pos_texts, neg_texts = get_scan_preset(preset)
        preset_name = preset
    else:
        if pos_texts is None or neg_texts is None:
            raise ValueError("give both pos_texts and neg_texts, or pass preset=...")
        preset_name = "custom"
    layer_list = _resolve_layers(h, layers)
    k = _check_k(k)
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if isinstance(train_frac, bool) or not (math.isfinite(train_frac) and 0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must lie strictly in (0, 1), got {train_frac!r}")
    if isinstance(n_perm, bool) or not isinstance(n_perm, int) or n_perm < 1:
        raise ValueError(f"n_perm must be an integer >= 1, got {n_perm!r}")
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    pos = [t for t in pos_texts if isinstance(t, str) and t.strip()]
    neg = [t for t in neg_texts if isinstance(t, str) and t.strip()]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least 2 non-empty positive and 2 non-empty negative texts for a train/eval split")

    ss = np.random.SeedSequence(seed)
    s_split, s_perm = ss.spawn(2)
    rng_split = np.random.default_rng(s_split)
    rng_perm = np.random.default_rng(s_perm)

    n_pos_tr = max(1, min(len(pos) - 1, int(round(len(pos) * train_frac))))
    n_neg_tr = max(1, min(len(neg) - 1, int(round(len(neg) * train_frac))))
    pos_ord = rng_split.permutation(len(pos)).tolist()
    neg_ord = rng_split.permutation(len(neg)).tolist()

    pos_train = [pos[i] for i in pos_ord[:n_pos_tr]]
    pos_eval = [pos[i] for i in pos_ord[n_pos_tr:]]
    neg_train = [neg[i] for i in neg_ord[:n_neg_tr]]
    neg_eval = [neg[i] for i in neg_ord[n_neg_tr:]]

    warnings: list[str] = []
    if set(pos_train) & set(pos_eval) or set(neg_train) & set(neg_eval):
        warnings.append("Duplicate input texts appear in both train and eval splits; deduplicate inputs for an "
                        "independent held-out check.")
    if 1.0 / (1 + n_perm) > alpha:
        warnings.append(
            f"n_perm={n_perm} gives smallest attainable p={1.0 / (1 + n_perm):.3g} > alpha={alpha:g} "
            "(use n_perm >= 19 for raw p <= 0.05, and larger for Holm-adjusted significance across k candidates)."
        )

    # Strict separation: TRAIN forward passes run alone before EVAL is ever touched.
    tr_pos_acts = _capture_reduced_acts(h, pos_train, layer_list, position)
    tr_neg_acts = _capture_reduced_acts(h, neg_train, layer_list, position)

    ranked: list[tuple[float, float, int, int, str, float, float]] = []
    for L in layer_list:
        tr_diff, tr_d = _safe_cohens_d_vec(tr_pos_acts[L], tr_neg_acts[L])
        score_d = np.abs(tr_d)
        score_m = np.abs(tr_diff)
        for n in range(h.d_mlp):
            md = float(tr_diff[n])
            cd = float(tr_d[n])
            pole = "+" if md >= 0.0 else "-"
            ranked.append((float(score_d[n]), float(score_m[n]), L, n, pole, md, cd))

    ranked.sort(key=lambda r: (-r[0], -r[1], r[2], r[3]))
    picked = ranked[:k]

    # Disjoint EVAL forward passes on held-out texts only.
    ev_pos_acts = _capture_reduced_acts(h, pos_eval, layer_list, position)
    ev_neg_acts = _capture_reduced_acts(h, neg_eval, layer_list, position)

    n_pe = len(pos_eval)
    n_ne = len(neg_eval)
    n_tot = n_pe + n_ne
    # Shared label permutations across the eval split preserve cross-neuron correlation under the null.
    perm_pos_idx = np.array([rng_perm.permutation(n_tot) for _ in range(n_perm)], dtype=np.int64)

    raw_cands: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for _, _, L, n, pole, tr_md, tr_cd in picked:
        sign = 1.0 if pole == "+" else -1.0
        xp = ev_pos_acts[L][:, n]
        xn = ev_neg_acts[L][:, n]
        ev_md = float(xp.mean() - xn.mean())
        ev_cd = _safe_scalar_cohens_d(xp, xn)
        ev_auc = auroc(sign * xp, sign * xn)

        pooled = np.concatenate([xp, xn], axis=0)
        obs_stat = sign * ev_md
        perm_vals = pooled[perm_pos_idx]  # [n_perm, n_tot]
        perm_stats = sign * (perm_vals[:, :n_pe].mean(axis=1) - perm_vals[:, n_pe:].mean(axis=1))
        rank_p, p_val = empirical_p_upper(obs_stat, perm_stats.tolist())
        raw_ps.append(float(p_val))
        raw_cands.append(
            {
                "layer": L,
                "neuron": n,
                "pole": pole,
                "train_mean_diff": tr_md,
                "train_cohens_d": tr_cd,
                "eval_mean_diff": ev_md,
                "eval_cohens_d": ev_cd,
                "eval_auroc": float(ev_auc),
                "rank_perm": int(rank_p),
                "p_perm": float(p_val),
            }
        )

    holm_ps = holm_bonferroni(raw_ps)
    candidates = [ContrastiveNeuronCandidate(**row, p_perm_holm=float(hp)) for row, hp in zip(raw_cands, holm_ps)]
    n_sig_raw = sum(1 for c in candidates if c.p_perm <= alpha)
    n_sig_holm = sum(1 for c in candidates if c.p_perm_holm <= alpha)

    caveat = (
        f"Train/eval contrastive scan over {len(layer_list)} layer(s) ({position} position): ranked on "
        f"{len(pos_train)}+{len(neg_train)} train texts and scored on {len(pos_eval)}+{len(neg_eval)} disjoint eval "
        f"texts with {n_perm} label permutations (smallest attainable p={1.0 / (1 + n_perm):.3g}) and "
        "Holm-Bonferroni adjustment across the top-k candidates. High held-out AUROC shows correlational separation, "
        "not causal necessity or sufficiency; verify candidates causally with `assay audit` or `assay ablate`. "
        + EXPLORATORY
    )
    return ContrastiveScanResult(
        model=h.name,
        family=h.family,
        scan_mode="contrastive",
        layers=layer_list,
        position=position,
        k=k,
        train_frac=float(train_frac),
        n_perm=int(n_perm),
        seed=int(seed),
        n_pos_train=len(pos_train),
        n_neg_train=len(neg_train),
        n_pos_eval=len(pos_eval),
        n_neg_eval=len(neg_eval),
        train_split_sha256=_split_hash(pos_train, neg_train),
        eval_split_sha256=_split_hash(pos_eval, neg_eval),
        candidates=candidates,
        n_significant_raw=n_sig_raw,
        n_significant_holm=n_sig_holm,
        alpha=float(alpha),
        warnings=warnings,
        caveat=caveat,
        preset=preset_name,
        dtype=str(h.dtype).replace("torch.", ""),
    )

