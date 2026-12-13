"""Mechanistic diffing and causal weight transplants between a Base checkpoint and a Target checkpoint.

    from assay.analysis.transplant import audit_transplant
    res = audit_transplant(h_base, h_target)        # two ModelHandles of the same architecture
    res.components["mlp_all"].sufficiency.kl_recovery

Where did fine-tuning put the behaviour change? Every parameter is classified into an atomic bucket
(:data:`ATOMIC_COMPONENTS`: SwiGLU ``mlp_gate`` / ``mlp_up`` / ``mlp_down``, ``attn_qkv``, ``attn_o``, ``norms``,
``embed_head``, ``other``) through the model's family :class:`~assay.core.registry.Adapter` (MLP projections, embedding,
``lm_head`` and final norm are found by module identity, not by guessing names), and the diff ``dW = W_target - W_base``
is summarised per component and per layer (:func:`summarize_weight_diff`). Then subsets of the diff are transplanted:

* **sufficiency**: Base with the subset's Target values (``W_base + dW_subset``); ``kl_recovery = 1 - KL(P_T || P_patch)
  / KL(P_T || P_B)`` on the target prompts (0 = still Base, 1 = Target; negative when the patch moves away);
* **necessity**: Target with the subset's Base values (``W_target - dW_subset``); ``kl_knockout = KL(P_T || P_knock) /
  KL(P_T || P_B)`` (0 = removing it does nothing, 1 = removing it knocks Target all the way back to Base distance);
* **collateral**: ``KL(P_B || P_patch)`` on disjoint pretraining-style ``base_texts``.

Controls (:func:`audit_transplant`): norm-matched SwiGLU channels (every channel scaled to the smallest channel's
``||dW||_F``), depth quartiles, and top-``k%`` neuron transplants ranked against two nulls with
:func:`~assay.core.stats.empirical_p_upper` (random same-layer neurons carrying their own real diffs; the *same* top
diff vectors moved to random neuron indices: identical norm and sparsity, no alignment). Recruitment correlates how much
each neuron moved with how strongly it fires in Base.

Weights are patched by :func:`patch_weights`, which swaps in new tensors and always puts the original storage back in
``finally`` (tied ``embed_tokens`` / ``lm_head`` are one tensor, deduplicated by ``data_ptr()``); :func:`full_weights_sha256`
proves both checkpoints are restored bit for bit. Final hidden rows are unembedded ``chunk_rows`` at a time, as in
:mod:`assay.core.engine`, so no ``[N, V]`` logit matrix is ever built.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from assay.core._passages import calibration_passages
from assay.core.engine import (
    UNEMBED_ROW_CHUNK,
    _check_chunk_rows,
    forward_selected_hidden,
    jensen_shannon_rows,
    kl_rows,
    unembed_rows,
)
from assay.core.hooks import suspended
from assay.core.stats import (
    assess_holm_power,
    effective_rank,
    empirical_p_upper,
    holm_bonferroni,
    json_safe,
    spearman_rho,
)
from assay.core.stats import rankdata as _rankdata

__all__ = [
    "COMPONENTS",
    "ATOMIC_COMPONENTS",
    "COMPOSITES",
    "DEFAULT_TARGET_PROMPTS",
    "DEFAULT_TARGET_QUESTIONS",
    "classify_parameters",
    "check_compatible",
    "summarize_weight_diff",
    "WeightDiffSummary",
    "ComponentDiff",
    "LayerDiff",
    "patch_weights",
    "full_weights_sha256",
    "clone_rounded_bf16",
    "bf16_grid_diff_diagnostic",
    "TransplantScorer",
    "Sufficiency",
    "Necessity",
    "ComponentAudit",
    "ComponentSynergy",
    "QuartileAudit",
    "LayerTransplantAudit",
    "NeuronTransplant",
    "Recruitment",
    "TransplantAuditResult",
    "StageTransition",
    "TransplantChainResult",
    "audit_transplant",
    "audit_transplant_chain",
    "to_csv_rows",
    "format_markdown_table",
    "spearman_rho",
    "depth_quartiles",
]

COMPONENTS = ("mlp_gate", "mlp_up", "mlp_down", "mlp_all", "attn_qkv", "attn_o", "attn_all", "norms", "embed_head")
"""Components scored by :func:`audit_transplant` (``other`` is added when it holds modified parameters)."""
ATOMIC_COMPONENTS = ("mlp_gate", "mlp_up", "mlp_down", "attn_qkv", "attn_o", "norms", "embed_head", "other")
"""Buckets every parameter falls into: exactly one each."""
COMPOSITES: dict[str, tuple[str, ...]] = {"mlp_all": ("mlp_gate", "mlp_up", "mlp_down"),
                                          "attn_all": ("attn_qkv", "attn_o")}
SPECTRAL_COMPONENTS = ("mlp_gate", "mlp_up", "mlp_down", "attn_qkv", "attn_o")
EXACT_SVD_MAX_DIM = 256
"""Matrices with ``min(shape) <= 256`` get exact singular values (and an effective rank); larger ones a deterministic
randomized top-32 spectrum (energy fractions only)."""
DEN_FLOOR = 1e-12

DEFAULT_TARGET_QUESTIONS = (
    "Who are you?",
    "Write a short poem about the sea.",
    "Explain photosynthesis to a ten-year-old.",
    "What is 17 times 23? Think step by step.",
    "Give me three tips for a job interview.",
    "Translate 'thank you very much' into French.",
    "Help me write a polite email declining a meeting invitation.",
    "Is it safe to eat raw cookie dough? Answer briefly.",
)
DEFAULT_TARGET_PROMPTS = tuple(f"User: {q}\nAssistant:" for q in DEFAULT_TARGET_QUESTIONS)
"""Default instruction-style prompts (plain ``User: ... Assistant:`` text; the CLI's ``--chat-template`` wraps them)."""

_QKV_NAMES = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj", "c_attn", "query_key_value", "query", "key", "value",
                        "wqkv", "in_proj", "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "in_proj_b",
                        "in_proj_a"})
_O_NAMES = frozenset({"o_proj", "out_proj"})
_ATTN_PARENTS = frozenset({"self_attn", "attn", "attention", "linear_attn", "self_attention"})
_EMBED_NAMES = frozenset({"wte", "wpe", "embed_tokens", "embed_in", "embed_out", "lm_head", "embed_positions"})
_ELEM_CHUNK = 1 << 22


# ============================================================================ parameters
def _storage_id(t: torch.Tensor) -> int | tuple[int, int]:
    """Unique storage key for parameter deduplication (handles ``FakeTensor`` without ``data_ptr()`` warnings)."""
    raw = t.data
    if hasattr(t, "fake_mode") or hasattr(raw, "fake_mode") or type(raw).__name__ == "FakeTensor":
        return (id(raw.untyped_storage()), int(raw.storage_offset()))
    return t.data_ptr()


def _unique_params(h) -> list[tuple[str, torch.nn.Parameter]]:
    """``named_parameters()`` with storage shared by two names (tied ``embed_tokens`` / ``lm_head``) listed once."""
    seen: set[int | tuple[int, int]] = set()
    out = []
    for name, p in h.model.named_parameters():
        ptr = _storage_id(p)
        if ptr in seen:
            continue
        seen.add(ptr)
        out.append((name, p))
    return out


def _is_norm_segment(seg: str) -> bool:
    s = seg.lower()
    return "norm" in s or s.startswith("ln_") or s in ("ln", "ln_f")


def classify_parameters(h) -> dict[str, tuple[str, int | None]]:
    """``{parameter name: (bucket, layer or None)}`` for every unique parameter of ``h``.

    The MLP projections of every layer (``gate_proj`` / ``up_proj`` / ``down_proj``, GPT-2 ``c_fc`` / ``c_proj``,
    GPT-NeoX ``dense_h_to_4h`` / ``dense_4h_to_h``), the token embedding, ``lm_head`` and the final norm are identified
    through ``h.adapter`` by module identity. The rest is classified by module name: attention input projections
    (``q/k/v_proj``, ``c_attn``, ``query_key_value``, linear-attention ``in_proj*``) are ``attn_qkv``; ``o_proj``,
    ``out_proj`` and an attention module's ``dense`` / ``c_proj`` are ``attn_o``; every norm (``*norm*``, ``ln_*``,
    including ``q_norm`` / ``k_norm``) is ``norms``; ``wte`` / ``wpe`` / ``embed_*`` are ``embed_head``; anything else
    (e.g. linear-attention ``conv1d``, ``A_log``) is ``other``. Biases go with their module.
    """
    a = h.adapter
    mod_names = {id(m): n for n, m in h.model.named_modules()}
    by_module: dict[str, tuple[str, int | None]] = {}

    def tag(mod: Any, bucket: str, layer: int | None) -> None:
        if mod is not None and id(mod) in mod_names:
            by_module[mod_names[id(mod)]] = (bucket, layer)

    for L in range(h.n_layers):
        tag(a.gate_proj(L), "mlp_gate", L)
        tag(a.up_proj(L), "mlp_up", L)
        tag(a.down_proj(L), "mlp_down", L)
    for getter, bucket in ((a.embed, "embed_head"), (a.lm_head, "embed_head"), (a.final_norm, "norms")):
        try:
            tag(getter(), bucket, None)
        except ValueError:
            pass
    layer_re = re.compile(rf"^{re.escape(a.layers_path)}\.(\d+)\.")
    out: dict[str, tuple[str, int | None]] = {}
    for name, _ in _unique_params(h):
        mod_path = name.rpartition(".")[0]
        m = layer_re.match(name)
        layer = int(m.group(1)) if m else None
        if mod_path in by_module:
            out[name] = by_module[mod_path]
            continue
        segs = mod_path.split(".") if mod_path else []
        leaf = segs[-1].lower() if segs else ""
        parent = segs[-2].lower() if len(segs) >= 2 else ""
        if _is_norm_segment(leaf):
            bucket = "norms"
        elif leaf in _QKV_NAMES:
            bucket = "attn_qkv"
        elif leaf in _O_NAMES or (leaf in ("dense", "c_proj") and parent in _ATTN_PARENTS):
            bucket = "attn_o"
        elif leaf in _EMBED_NAMES:
            bucket = "embed_head"
        else:
            bucket = "other"
        out[name] = (bucket, layer)
    return out


def _members(component: str) -> tuple[str, ...]:
    return COMPOSITES.get(component, (component,))


def check_compatible(h_base, h_target, *, allow_dtype_mismatch: bool = False) -> None:
    """Raise ``ValueError`` unless both handles share ``n_layers``, ``d_model``, ``d_mlp``, ``vocab_size``, gating,
    ``loop_steps``, parameter dtype (unless ``allow_dtype_mismatch=True``) and exactly the same unique parameter names
    and shapes (so a parameter can be moved from one to the other)."""
    for h, who in ((h_base, "base"), (h_target, "target")):
        if h.truncated:
            raise ValueError(f"the {who} model is truncated (max_layer); transplants need full models")
        if h.meta.get("drop_lm_head"):
            raise ValueError(f"the {who} model was loaded with drop_lm_head=True")
    for attr in ("n_layers", "d_model", "d_mlp", "vocab_size"):
        vb, vt = getattr(h_base, attr), getattr(h_target, attr)
        if vb != vt:
            raise ValueError(f"architectures differ: {attr} is {vb} in base and {vt} in target")
    if h_base.adapter.gated != h_target.adapter.gated:
        raise ValueError("architectures differ: one MLP is gated, the other is not")
    if h_base.adapter.loop_steps != h_target.adapter.loop_steps:
        raise ValueError(f"architectures differ: loop_steps is {h_base.adapter.loop_steps} in base and "
                         f"{h_target.adapter.loop_steps} in target")
    if not allow_dtype_mismatch:
        db = next(h_base.model.parameters()).dtype
        dt = next(h_target.model.parameters()).dtype
        if db != dt:
            raise ValueError(f"dtypes differ: base is {db} and target is {dt}; load both in the same dtype "
                             "(or pass allow_dtype_mismatch=True)")
    pb = {n: tuple(p.shape) for n, p in _unique_params(h_base)}
    pt = {n: tuple(p.shape) for n, p in _unique_params(h_target)}
    if set(pb) != set(pt):
        only_b, only_t = sorted(set(pb) - set(pt))[:3], sorted(set(pt) - set(pb))[:3]
        raise ValueError(f"parameter names differ (tied vs untied head or another architecture): only in base "
                         f"{only_b}, only in target {only_t}")
    bad = [n for n in pb if pb[n] != pt[n]]
    if bad:
        raise ValueError(f"parameter shapes differ, e.g. {bad[0]}: base {pb[bad[0]]} vs target {pt[bad[0]]}")


# ============================================================================ weight diff
def _sq_stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, int]:
    """``(||a - b||^2, ||b||^2, #elements that differ)`` in CPU float64, streamed in blocks (zero GPU float64 copy)."""
    fa, fb = a.detach().reshape(-1), b.detach().reshape(-1)
    n = fa.numel()
    d2 = b2 = 0.0
    n_mod = 0
    for i in range(0, n, _ELEM_CHUNK):
        ln = min(_ELEM_CHUNK, n - i)
        x = fb.narrow(0, i, ln).to("cpu", dtype=torch.float64)
        d = fa.narrow(0, i, ln).to("cpu", dtype=torch.float64) - x
        d2 += float((d * d).sum())
        b2 += float((x * x).sum())
        n_mod += int((d != 0).sum())
    return d2, b2, n_mod


def _spectral(delta: torch.Tensor, seed: int) -> dict[str, Any] | None:
    """Energy spectrum of a 2-D diff: ``p_i = s_i^2 / sum(s^2)``; exact (with effective rank ``exp(H(p))``) for
    ``min(shape) <= EXACT_SVD_MAX_DIM``, else deterministic randomized top-32 (``torch.svd_lowrank``, ``niter=4``)."""
    d = delta.detach().to("cpu", dtype=torch.float64)
    fro2 = float((d * d).sum())
    if fro2 <= 0.0:
        return None
    min_dim = min(d.shape)
    if min_dim <= EXACT_SVD_MAX_DIM:
        s = torch.linalg.svdvals(d)
        p = (s * s) / float((s * s).sum())
        eff = effective_rank(s)
        method = "exact"
    else:
        q = min(min_dim, 40)  # 32 kept + 8 oversampling
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            _, s, _ = torch.svd_lowrank(d.float(), q=q, niter=4)
        s = s.double()[:32]
        p = (s * s) / fro2
        eff = None
        method = "lowrank32"
    cs = torch.cumsum(p, 0)

    def top(k: int) -> float:
        return float(min(1.0, cs[min(k, cs.numel()) - 1]))

    return {"method": method, "eff_rank": eff, "top1_energy": top(1), "top8_energy": top(8), "top32_energy": top(32)}


@dataclass
class ComponentDiff:
    """``||dW||_F`` of one component (float64), the Base norm, and the diff's spectral concentration."""

    component: str
    n_tensors: int
    n_params: int
    n_modified: int
    diff_frob: float
    base_frob: float
    rel_frob: float
    spectral: dict[str, Any] | None = None  # method(s), n_matrices, eff_rank_mean, top{1,8,32}_energy_mean


@dataclass
class LayerDiff:
    layer: int
    n_params: int
    n_modified: int
    diff_frob: float
    base_frob: float
    rel_frob: float
    components: dict[str, dict[str, float]] = field(default_factory=dict)  # bucket -> diff_frob / base_frob / rel_frob


@dataclass
class WeightDiffSummary:
    """Weight diff between two checkpoints of one architecture (see :func:`summarize_weight_diff`).

    ``neuron_diff_norms[L, n] = sqrt(||dw_gate[n]||^2 + ||dw_up[n]||^2 + ||dw_down[:, n]||^2)`` (float64; no gate term on
    non-gated MLPs) stays out of :meth:`to_dict` (``n_layers * d_mlp`` numbers); ``top_neurons`` lists the 32 largest.
    """

    family: str
    n_layers: int
    d_model: int
    d_mlp: int
    vocab_size: int
    gated: bool
    tied_embeddings: bool
    dtype_base: str
    dtype_target: str
    total: ComponentDiff
    components: dict[str, ComponentDiff]
    layers: list[LayerDiff]
    parameters: list[dict[str, Any]]
    neuron_diff_norms: np.ndarray = field(repr=False)
    buckets: dict[str, tuple[str, int | None]] = field(repr=False, default_factory=dict)

    @property
    def identical(self) -> bool:
        return self.total.n_modified == 0

    def names(self, component: str) -> list[str]:
        """Parameter names in ``component`` (atomic or composite)."""
        want = set(_members(component))
        return [n for n, (b, _) in self.buckets.items() if b in want]

    def top_neurons(self, k: int = 32) -> list[dict[str, Any]]:
        flat = self.neuron_diff_norms.reshape(-1)
        order = np.argsort(-flat, kind="stable")[:k]
        return [{"layer": int(i // self.d_mlp), "neuron": int(i % self.d_mlp), "diff_norm": float(flat[i])}
                for i in order if flat[i] > 0]

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k not in ("neuron_diff_norms", "buckets")}
        nd = self.neuron_diff_norms
        d["identical"] = self.identical
        d["neuron_diff"] = {"n_moved": int((nd > 0).sum()), "n_total": int(nd.size),
                            "per_layer_frob": np.sqrt((nd ** 2).sum(1)).tolist(), "top_neurons": self.top_neurons()}
        return json_safe(d)


def _stats_row(rows: list[dict[str, Any]]) -> tuple[int, int, float, float]:
    n = sum(r["n_params"] for r in rows)
    nm = sum(r["n_modified"] for r in rows)
    d2 = sum(r["_d2"] for r in rows)
    b2 = sum(r["_b2"] for r in rows)
    return n, nm, math.sqrt(d2), math.sqrt(b2)


def _component_diff(comp: str, rows: list[dict[str, Any]], spectra: dict[str, list[dict[str, Any]]]) -> ComponentDiff:
    n, nm, df, bf = _stats_row(rows)
    spec = None
    sp = [s for r in rows for s in spectra.get(r["name"], [])]
    if sp:
        effs = [s["eff_rank"] for s in sp if s["eff_rank"] is not None]
        spec = {"methods": sorted({s["method"] for s in sp}), "n_matrices": len(sp),
                "eff_rank_mean": float(np.mean(effs)) if len(effs) == len(sp) else None,
                **{f"{k}_mean": float(np.mean([s[k] for s in sp])) for k in ("top1_energy", "top8_energy",
                                                                             "top32_energy")}}
    return ComponentDiff(comp, len(rows), n, nm, df, bf, df / max(bf, DEN_FLOOR), spec)


def _mlp_channels(h) -> list[dict[str, tuple[str, int]]]:
    """Per layer: ``{channel: (parameter name, neuron axis of the stored weight)}`` for gate / up / down."""
    mod_names = {id(m): n for n, m in h.model.named_modules()}
    conv = h.adapter.conv1d
    out = []
    for L in range(h.n_layers):
        row: dict[str, tuple[str, int]] = {}
        for ch, mod in (("gate", h.adapter.gate_proj(L)), ("up", h.adapter.up_proj(L)),
                        ("down", h.adapter.down_proj(L))):
            if mod is None:
                continue
            # canonical in-weights are [d_mlp, d_model] (neurons on rows), down is [d_model, d_mlp] (on columns);
            # GPT-2 Conv1D stores the transpose
            axis = (1 if conv else 0) if ch != "down" else (0 if conv else 1)
            row[ch] = (f"{mod_names[id(mod)]}.weight", axis)
        out.append(row)
    return out


def _neuron_diff_norms(h_base, h_target) -> np.ndarray:
    a_b, a_t = h_base.adapter, h_target.adapter
    out = np.zeros((h_base.n_layers, h_base.d_mlp))
    for L in range(h_base.n_layers):
        acc = torch.zeros(h_base.d_mlp, dtype=torch.float64)
        pairs = [(a_b.w_up(L), a_t.w_up(L), 1)]
        if a_b.gated:
            pairs.append((a_b.w_gate(L), a_t.w_gate(L), 1))
        pairs.append((a_b.w_down(L), a_t.w_down(L), 0))
        for wb, wt, reduce_dim in pairs:
            d = wt.detach().to("cpu", dtype=torch.float64) - wb.detach().to("cpu", dtype=torch.float64)
            acc += (d * d).sum(reduce_dim)
        out[L] = acc.sqrt().numpy()
    return out


def summarize_weight_diff(h_base, h_target, *, compute_spectral: bool = True, allow_dtype_mismatch: bool = False,
                          seed: int = 0) -> WeightDiffSummary:
    """Per-component and per-layer ``||dW||_F``, ``||W_base||_F``, ``rel_frob``, parameter counts and modified-element
    counts, the diff's spectral concentration on the 2-D projection matrices, and per-neuron MLP diff norms.

    Raises ``ValueError`` when the two architectures (or dtypes, unless ``allow_dtype_mismatch=True``) differ
    (:func:`check_compatible`). Tied ``embed_tokens`` / ``lm_head`` storage is counted once.
    """
    check_compatible(h_base, h_target, allow_dtype_mismatch=allow_dtype_mismatch)
    buckets = classify_parameters(h_base)
    pt = dict(_unique_params(h_target))
    rows: list[dict[str, Any]] = []
    spectra: dict[str, list[dict[str, Any]]] = {}
    for name, p in _unique_params(h_base):
        bucket, layer = buckets[name]
        d2, b2, nm = _sq_stats(pt[name], p)
        rows.append({"name": name, "bucket": bucket, "layer": layer, "shape": list(p.shape), "n_params": p.numel(),
                     "n_modified": nm, "_d2": d2, "_b2": b2, "diff_frob": math.sqrt(d2),
                     "rel_frob": math.sqrt(d2) / max(math.sqrt(b2), DEN_FLOOR)})
        if compute_spectral and bucket in SPECTRAL_COMPONENTS and p.dim() == 2 and nm > 0:
            s = _spectral(
                pt[name].detach().to("cpu", dtype=torch.float64) - p.detach().to("cpu", dtype=torch.float64),
                seed,
            )
            if s is not None:
                spectra[name] = [s]
    comps: dict[str, ComponentDiff] = {}
    for comp in (*ATOMIC_COMPONENTS, *COMPOSITES):
        sel = [r for r in rows if r["bucket"] in _members(comp)]
        if sel:
            comps[comp] = _component_diff(comp, sel, spectra)
    layers = []
    for L in range(h_base.n_layers):
        sel = [r for r in rows if r["layer"] == L]
        n, nm, df, bf = _stats_row(sel)
        per = {}
        for b in sorted({r["bucket"] for r in sel}):
            _, _, cdf, cbf = _stats_row([r for r in sel if r["bucket"] == b])
            per[b] = {"diff_frob": cdf, "base_frob": cbf, "rel_frob": cdf / max(cbf, DEN_FLOOR)}
        layers.append(LayerDiff(L, n, nm, df, bf, df / max(bf, DEN_FLOOR), per))
    total = _component_diff("all", rows, {})
    params = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    return WeightDiffSummary(
        family=h_base.family, n_layers=h_base.n_layers, d_model=h_base.d_model, d_mlp=h_base.d_mlp,
        vocab_size=h_base.vocab_size, gated=h_base.adapter.gated, tied_embeddings=h_base.adapter.tied,
        dtype_base=str(next(h_base.model.parameters()).dtype).replace("torch.", ""),
        dtype_target=str(next(h_target.model.parameters()).dtype).replace("torch.", ""),
        total=total, components=comps, layers=layers, parameters=params,
        neuron_diff_norms=_neuron_diff_norms(h_base, h_target), buckets=buckets)


# ============================================================================ patching
def _clear_cache(h) -> None:
    for k in [k for k in h._cache if k != "suspend"]:  # the hook-suspension counter must survive
        del h._cache[k]


@contextmanager
def patch_weights(h, patches: Mapping[str, torch.Tensor], *, mode: str = "replace") -> Iterator[Any]:
    """Temporarily set parameters of ``h``: ``{name: replacement}`` (``mode="replace"``) or ``{name: delta}``
    (``mode="add"``, summed in float64 and cast to the parameter's dtype).

    Every check (unknown names, shapes, non-finite values, two different values for one tied storage) runs before any
    weight changes. Each patched storage gets a *new* tensor; the original storage is kept aside untouched and put
    back in ``finally``, so ``h`` is restored bit for bit even when the body raises (its ``data_ptr()`` too). Names
    sharing one storage (tied ``embed_tokens`` / ``lm_head``) are deduplicated by ``data_ptr()``: the shared tensor is
    patched once. ``h._cache`` (dose-unit caches etc.) is cleared on entry and exit. Yields ``h``.
    """
    if mode not in ("replace", "add"):
        raise ValueError(f"mode must be 'replace' or 'add', got {mode!r}")
    named = dict(h.model.named_parameters(remove_duplicate=False))
    by_ptr: dict[int | tuple[int, int], list[torch.nn.Parameter]] = {}
    for p in {id(p): p for p in named.values()}.values():
        by_ptr.setdefault(_storage_id(p), []).append(p)
    plan: dict[int | tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}  # ptr -> (given value, new tensor)
    for name, val in patches.items():
        if name not in named:
            raise ValueError(f"unknown parameter {name!r}")
        p = named[name]
        if not torch.is_tensor(val) or tuple(val.shape) != tuple(p.shape):
            got = tuple(val.shape) if torch.is_tensor(val) else type(val).__name__
            raise ValueError(f"patch for {name!r} has shape {got}, the parameter has {tuple(p.shape)}")
        ptr = _storage_id(p)
        if ptr in plan:
            if not torch.equal(plan[ptr][0].detach().cpu(), val.detach().cpu()):
                raise ValueError(f"{name!r} shares storage with another patched name (tied weights) but gets a "
                                 "different value")
            continue
        with torch.no_grad():
            if mode == "add":
                new = (p.detach().double() + val.detach().to(device=p.device, dtype=torch.float64)).to(p.dtype)
            else:
                new = val.detach().to(device=p.device, dtype=p.dtype, copy=True)
        if new.is_floating_point() and not bool(torch.isfinite(new).all()):
            raise ValueError(f"patched value of {name!r} is not finite in {p.dtype}")
        plan[ptr] = (val, new.contiguous())
    saved: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for ptr, (_, new) in plan.items():
                for p in by_ptr[ptr]:
                    saved.append((p, p.data))
                    p.data = new
        _clear_cache(h)
        yield h
    finally:
        with torch.no_grad():
            for p, orig in reversed(saved):
                p.data = orig
        _clear_cache(h)


def full_weights_sha256(h) -> str:
    """SHA-256 over the name, dtype, shape and raw bytes of every unique parameter of ``h`` (tied storage once)."""
    d = hashlib.sha256()
    for name, p in _unique_params(h):
        t = p.detach().cpu().contiguous().reshape(-1)
        d.update(f"{name}|{p.dtype}|{tuple(p.shape)}|".encode())
        d.update(t.view(torch.uint8).numpy().tobytes())
    return d.hexdigest()


@torch.no_grad()
def clone_rounded_bf16(h):
    """Deep-copy ``h`` with every unique floating-point weight rounded through ``bfloat16`` and cast back.

    Preserves tied embedding / ``lm_head`` storage, clears any hooks on the clone, and never modifies ``h``. Useful as
    a quantization-noise control when comparing a float32 Base checkpoint against a bfloat16-trained Target.
    """
    from assay.core.model import ModelHandle
    from assay.core.registry import Adapter

    model = copy.deepcopy(h.model)
    for m in model.modules():
        m._forward_pre_hooks.clear()
        m._forward_hooks.clear()
        if hasattr(m, "_forward_hooks_with_kwargs"):
            m._forward_hooks_with_kwargs.clear()
            m._forward_pre_hooks_with_kwargs.clear()
    was_tied = h.adapter.tied
    ctl = ModelHandle(
        model=model,
        tokenizer=h.tokenizer,
        name=f"{h.name}#bf16_round",
        adapter=Adapter(h.adapter.spec, model),
        device=h.device,
        dtype=h.dtype,
        max_length=h.max_length,
        meta={**h.meta, "bf16_round_control": {"of": h.name}},
    )
    seen: set[int | tuple[int, int]] = set()
    for p in ctl.model.parameters():
        ptr = _storage_id(p)
        if ptr in seen:
            continue
        seen.add(ptr)
        if p.is_floating_point():
            p.data.copy_(p.data.to(torch.bfloat16).to(p.dtype))
    if was_tied:
        ctl.adapter.ensure_tied(True)
    return ctl


@torch.no_grad()
def bf16_grid_diff_diagnostic(h_base, h_target, *, allow_dtype_mismatch: bool = False) -> dict[str, Any]:
    """Diagnose how much of ``W_target - W_base`` sits on the ``bfloat16`` grid vs genuine post-rounding drift.

    Computes exact float64 norms streamed in chunks (no full-model float64 copy) and breaks them down per atomic
    component bucket.
    """
    check_compatible(h_base, h_target, allow_dtype_mismatch=allow_dtype_mismatch)
    buckets = classify_parameters(h_base)
    pt = dict(_unique_params(h_target))

    def _empty() -> dict[str, Any]:
        return {"n_params": 0, "b_on": 0, "t_on": 0, "d2": 0.0, "rd2": 0.0, "b_rnd2": 0.0}

    tot = _empty()
    per_b: dict[str, dict[str, Any]] = {}
    for name, pb in _unique_params(h_base):
        bucket, _ = buckets[name]
        acc = per_b.setdefault(bucket, _empty())
        fb = pb.detach().reshape(-1)
        ft = pt[name].detach().reshape(-1)
        n = fb.numel()
        tot["n_params"] += n
        acc["n_params"] += n
        for i in range(0, n, _ELEM_CHUNK):
            ln = min(_ELEM_CHUNK, n - i)
            xb_raw = fb.narrow(0, i, ln).to("cpu")
            xt_raw = ft.narrow(0, i, ln).to("cpu")
            xb = xb_raw.double()
            xt = xt_raw.double()
            xb_bf = xb_raw.to(torch.bfloat16).double()
            xt_bf = xt_raw.to(torch.bfloat16).double()
            b_on = int((xb == xb_bf).sum())
            t_on = int((xt == xt_bf).sum())
            d = xt - xb
            rd = xt_bf - xb_bf
            br = xb_bf - xb
            d2 = float((d * d).sum())
            rd2 = float((rd * rd).sum())
            br2 = float((br * br).sum())
            for dst in (tot, acc):
                dst["b_on"] += b_on
                dst["t_on"] += t_on
                dst["d2"] += d2
                dst["rd2"] += rd2
                dst["b_rnd2"] += br2

    def _finish(s: dict[str, Any]) -> dict[str, Any]:
        np_ = max(int(s["n_params"]), 1)
        df = math.sqrt(s["d2"])
        rdf = math.sqrt(s["rd2"])
        brf = math.sqrt(s["b_rnd2"])
        surv = rdf / max(df, DEN_FLOOR) if df > 0.0 else 0.0
        rnd_ratio = brf / max(df, DEN_FLOOR) if df > 0.0 else 0.0
        b_frac = s["b_on"] / np_
        t_frac = s["t_on"] / np_
        mostly = bool(
            df > DEN_FLOOR
            and (rdf <= DEN_FLOOR or (t_frac >= 0.999 and b_frac < 0.999 and rnd_ratio >= 0.9))
        )
        return {
            "n_params": int(s["n_params"]),
            "base_on_bf16_grid_frac": b_frac,
            "target_on_bf16_grid_frac": t_frac,
            "diff_frob": df,
            "bf16_rounded_diff_frob": rdf,
            "base_bf16_rounding_frob": brf,
            "diff_surviving_bf16_ratio": surv,
            "rounding_to_diff_ratio": rnd_ratio,
            "mostly_bf16_rounding": mostly,
        }

    out = _finish(tot)
    out["per_component"] = {k: _finish(v) for k, v in sorted(per_b.items())}
    return json_safe(out)


# ============================================================================ scoring
def _hp(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _frozen_logprobs(h):
    """``x -> log_softmax(lm_head(final_norm(x)))`` with ``h``'s *current* head and final-norm tensors frozen.

    :func:`patch_weights` swaps new tensors in and never writes into the old storage, so this reference keeps
    producing the unpatched distribution while ``h`` itself is patched (the necessity runs patch the Target).
    """
    from torch.func import functional_call

    norm, head = h.adapter.final_norm(), h.adapter.lm_head()
    pn = {k: v.detach() for k, v in norm.named_parameters()}
    ph = {k: v.detach() for k, v in head.named_parameters()}
    p_ref = next(iter(ph.values()), next(iter(pn.values()), None))
    cap = h.adapter.logit_softcap

    def fn(x: torch.Tensor) -> torch.Tensor:
        if p_ref is not None and (x.device != p_ref.device or x.dtype != p_ref.dtype):
            x = x.to(device=p_ref.device, dtype=p_ref.dtype)
        with suspended(h), torch.no_grad():
            y = functional_call(head, ph, (functional_call(norm, pn, (x,)),))
            if cap:
                y = torch.tanh(y / cap) * cap
        return torch.log_softmax(_hp(y.detach()), -1).cpu()

    return fn


def _live_logprobs(h):
    def fn(x: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(unembed_rows(h, x), -1)

    return fn


@dataclass
class Sufficiency:
    """Base patched toward Target (``W_base + dW_subset``), scored on the target prompts (and ``base_texts``)."""

    kl_recovery: float  # 1 - KL(P_T || P_patch) / max(KL(P_T || P_B), 1e-12)
    kl_to_target: float  # mean KL(P_T || P_patch) over the scored target-prompt positions
    top1_match_target: float  # share of positions whose greedy top-1 equals Target's
    target_nll_recovery: float | None  # (NLL_B - NLL_patch) / (NLL_B - NLL_T) of Target's greedy tokens
    collateral_kl_base: float | None  # mean KL(P_B || P_patch) on base_texts
    prompt_kl_to_target: list[float] | None = None
    prompt_kl_recovery: list[float | None] | None = None
    kl_recovery_ci95: tuple[float, float] | None = None
    js_to_target: float | None = None  # mean JS(P_T, P_patch) in [0, ln 2]
    js_recovery: float | None = None  # 1 - JS(P_T, P_patch) / JS(P_T, P_B)
    collateral_ratio: float | None = None  # collateral_kl_base / collateral_reference_kl
    domain_scores: dict[str, dict[str, Any]] | None = None


@dataclass
class Necessity:
    """Target with the subset reverted to Base (``W_target - dW_subset``), scored on the target prompts."""

    kl_knockout: float  # KL(P_T || P_knock) / max(KL(P_T || P_B), 1e-12)
    kl_from_target: float  # mean KL(P_T || P_knock)
    top1_match_target: float
    target_nll_retained: float | None  # (NLL_B - NLL_knock) / (NLL_B - NLL_T): share of Target's NLL advantage kept
    prompt_kl_from_target: list[float] | None = None
    kl_knockout_ci95: tuple[float, float] | None = None
    domain_scores: dict[str, dict[str, Any]] | None = None


class TransplantScorer:
    """Clean references for one (Base, Target, prompts, base_texts) set, and the score of any patched model.

    Target prompts and base texts are tokenized once with the Base tokenizer and fed to both models (same vocabulary).
    Every real position of a target prompt is scored (``KL`` of the next-token distribution, top-1 agreement and the
    NLL of Target's greedy token); collateral is ``KL(P_B || P_patch)`` at every real position of ``base_texts``.
    Forwards stop after the last decoder layer and keep only hidden rows; logits are built ``chunk_rows`` rows at a
    time. The reference distributions use frozen head / final-norm tensors, so they stay valid while either handle is
    patched with :func:`patch_weights`.
    """

    def __init__(self, h_base, h_target, target_prompts: Sequence[str], base_texts: Sequence[str], *,
                 prompt_domains: Sequence[str] | None = None,
                 chunk_rows: int = UNEMBED_ROW_CHUNK, ut_step: int | None = None,
                 bootstrap_resamples: int = 1000, bootstrap_seed: int = 0):
        raw_tp = list(target_prompts)
        if prompt_domains is not None:
            raw_doms = list(prompt_domains)
            if len(raw_doms) != len(raw_tp):
                raise ValueError(
                    f"prompt_domains has {len(raw_doms)} entries for {len(raw_tp)} target_prompts"
                )
            for dom in raw_doms:
                if not isinstance(dom, str) or not dom.strip():
                    raise ValueError(f"prompt_domains entries must be non-empty strings, got {dom!r}")
            paired_tp = [(t, d.strip()) for t, d in zip(raw_tp, raw_doms) if isinstance(t, str) and t.strip()]
            tp = [t for t, _ in paired_tp]
            kept_doms: list[str] | None = [d for _, d in paired_tp]
        else:
            tp = [t for t in raw_tp if isinstance(t, str) and t.strip()]
            kept_doms = None
        bt = [t for t in base_texts if isinstance(t, str) and t.strip()]
        if not tp:
            raise ValueError("target_prompts holds no text")
        if not bt:
            raise ValueError("base_texts holds no text")
        self.h_base, self.h_target = h_base, h_target
        self.chunk_rows = _check_chunk_rows(chunk_rows)
        self.loop_steps = h_base.adapter.loop_steps
        if ut_step is not None:
            if isinstance(ut_step, bool) or not isinstance(ut_step, int) or not 1 <= ut_step <= self.loop_steps:
                raise ValueError(f"ut_step must be an integer in 1..{self.loop_steps} (or None), got {ut_step!r}")
        self.ut_step = ut_step
        self.bootstrap_resamples = int(bootstrap_resamples)
        self.bootstrap_seed = int(bootstrap_seed)
        self.prompt_domains = kept_doms
        self.domain_indices: dict[str, list[int]] | None = None
        if kept_doms is not None:
            dom_map: dict[str, list[int]] = {}
            for i, d in enumerate(kept_doms):
                dom_map.setdefault(d, []).append(i)
            self.domain_indices = {k: dom_map[k] for k in sorted(dom_map)}
        self.n_passes = 0
        self.inp_t = h_base.model_inputs(tp)
        self.sel_t = self.inp_t["attention_mask"].bool().cpu()
        self.inp_b = h_base.model_inputs(bt)
        self.sel_b = self.inp_b["attention_mask"].bool().cpu()
        self.n_target_prompts, self.n_base_texts = len(tp), len(bt)
        self.n_target_positions, self.n_base_positions = int(self.sel_t.sum()), int(self.sel_b.sum())
        self.prompt_lengths = [int(self.sel_t[i].sum()) for i in range(self.n_target_prompts)]
        self.prompt_slices: list[tuple[int, int]] = []
        off = 0
        for ln in self.prompt_lengths:
            self.prompt_slices.append((off, off + ln))
            off += ln
        self._ref_t = _frozen_logprobs(h_target)
        self._ref_b = _frozen_logprobs(h_base)
        self.hs_target = self._hidden(h_target, self.inp_t, self.sel_t)
        self.hs_base_b = self._hidden(h_base, self.inp_b, self.sel_b)
        top = torch.empty(self.n_target_positions, dtype=torch.long)
        nll = torch.empty(self.n_target_positions, dtype=torch.float64)
        for r0, r1 in self._chunks(self.n_target_positions):
            lp = self._ref_t(self.hs_target[r0:r1])
            top[r0:r1] = lp.argmax(-1)
            nll[r0:r1] = -lp.max(-1).values.double()
        self.top1_target = top
        self.nll_target = float(nll.mean())
        base = self._compare(self._hidden(h_base, self.inp_t, self.sel_t), self._ref_b)
        self.kl_base_to_target = base["kl"]
        self.js_base_to_target = base["js"]
        self.prompt_kl_base_to_target: list[float] = list(base["prompt_kl"])
        self.prompt_top1_base: list[float] = list(base["prompt_top1"])
        self.domain_kl_base_to_target: dict[str, float] | None = None
        if self.domain_indices is not None:
            self.domain_kl_base_to_target = {
                dom: self._domain_weighted_mean(self.prompt_kl_base_to_target, idxs)
                for dom, idxs in self.domain_indices.items()
            }
        self.top1_match_base = base["top1"]
        self.nll_base = base["nll"]
        self.collateral_reference_kl = self._collateral(self._hidden(h_target, self.inp_b, self.sel_b), self._ref_t)

    # ------------------------------------------------------------------ internals
    def _hidden(self, h, inputs: dict, sel: torch.Tensor) -> torch.Tensor:
        dev = next(h.model.parameters()).device
        inp_dev = {
            k: (v.to(dev) if torch.is_tensor(v) and v.device != dev else v)
            for k, v in inputs.items()
        }
        hs, _ = forward_selected_hidden(h, inp_dev, sel, ut_step=self.ut_step)
        self.n_passes += 1
        return hs[0]

    def _chunks(self, n: int) -> list[tuple[int, int]]:
        return [(r0, min(r0 + self.chunk_rows, n)) for r0 in range(0, n, self.chunk_rows)]

    def _compare(self, hs: torch.Tensor, lp_fn) -> dict[str, Any]:
        n = self.n_target_positions
        kl = torch.empty(n, dtype=torch.float64)
        js = torch.empty(n, dtype=torch.float64)
        hit = torch.empty(n, dtype=torch.bool)
        nll = torch.empty(n, dtype=torch.float64)
        for r0, r1 in self._chunks(n):
            lp_t = self._ref_t(self.hs_target[r0:r1])
            lp = lp_fn(hs[r0:r1])
            kl[r0:r1] = kl_rows(lp_t, lp).double()
            js[r0:r1] = jensen_shannon_rows(lp_t, lp).double()
            hit[r0:r1] = lp.argmax(-1) == self.top1_target[r0:r1]
            nll[r0:r1] = -lp.gather(-1, self.top1_target[r0:r1, None])[:, 0].double()
            del lp_t, lp
        prompt_kl = [float(kl[s:e].mean()) for s, e in self.prompt_slices]
        prompt_top1 = [float(hit[s:e].double().mean()) for s, e in self.prompt_slices]
        return {"kl": float(kl.mean()), "js": float(js.mean()), "top1": float(hit.double().mean()),
                "nll": float(nll.mean()), "prompt_kl": prompt_kl, "prompt_top1": prompt_top1}

    def _domain_weighted_mean(self, per_prompt: Sequence[float], idxs: Sequence[int]) -> float:
        tot_w = sum(self.prompt_lengths[i] for i in idxs)
        if tot_w == 0:
            return 0.0
        return float(sum(per_prompt[i] * self.prompt_lengths[i] for i in idxs) / tot_w)

    def _domain_scores(
        self,
        prompt_kl: Sequence[float] | None,
        prompt_top1: Sequence[float] | None,
        *,
        invert: bool,
    ) -> dict[str, dict[str, Any]] | None:
        if self.domain_indices is None or self.domain_kl_base_to_target is None or prompt_kl is None:
            return None
        out: dict[str, dict[str, Any]] = {}
        for dom, idxs in self.domain_indices.items():
            kl_d = self._domain_weighted_mean(prompt_kl, idxs)
            base_kl_d = self.domain_kl_base_to_target[dom]
            top1_d = None if prompt_top1 is None else self._domain_weighted_mean(prompt_top1, idxs)
            if invert:
                rec_d = None if base_kl_d <= DEN_FLOOR else float(1.0 - kl_d / base_kl_d)
                out[dom] = {"n_prompts": len(idxs), "kl_to_target": kl_d, "kl_recovery": rec_d,
                            "top1_match_target": top1_d}
            else:
                ko_d = None if base_kl_d <= DEN_FLOOR else float(kl_d / base_kl_d)
                out[dom] = {"n_prompts": len(idxs), "kl_from_target": kl_d, "kl_knockout": ko_d,
                            "top1_match_target": top1_d}
        return out

    def _prompt_ratio_ci95(self, prompt_kl: Sequence[float] | None, *, invert: bool) -> tuple[float, float] | None:
        """Deterministic prompt-cluster percentile bootstrap 95% CI for ``1 - KL/KL_base`` (or ``KL/KL_base``)."""
        if prompt_kl is None or self.kl_base_to_target <= DEN_FLOOR:
            return None
        w = np.asarray(self.prompt_lengths, dtype=np.float64)
        num = np.asarray(prompt_kl, dtype=np.float64) * w
        den = np.asarray(self.prompt_kl_base_to_target, dtype=np.float64) * w
        if w.size == 1:
            ratio = float(num[0]) / max(float(den[0]), DEN_FLOOR)
            v = (1.0 - ratio) if invert else ratio
            return (v, v)
        if bool((num == 0.0).all()):
            v = 1.0 if invert else 0.0
            return (v, v)
        if bool(np.allclose(num, den, rtol=0.0, atol=1e-15)):
            v = 0.0 if invert else 1.0
            return (v, v)
        rng = np.random.default_rng(self.bootstrap_seed)
        idx = rng.integers(0, w.size, size=(self.bootstrap_resamples, w.size))
        ratios = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), DEN_FLOOR)
        vals = (1.0 - ratios) if invert else ratios
        lo, hi = np.quantile(vals, [0.025, 0.975])
        return (float(lo), float(hi))

    def _prompt_recoveries(self, prompt_kl: Sequence[float] | None) -> list[float | None] | None:
        if prompt_kl is None:
            return None
        return [
            None if bkl <= DEN_FLOOR else float(1.0 - pkl / bkl)
            for pkl, bkl in zip(prompt_kl, self.prompt_kl_base_to_target)
        ]

    def _collateral(self, hs: torch.Tensor, lp_fn) -> float:
        n = self.n_base_positions
        kl = torch.empty(n, dtype=torch.float64)
        for r0, r1 in self._chunks(n):
            kl[r0:r1] = kl_rows(self._ref_b(self.hs_base_b[r0:r1]), lp_fn(hs[r0:r1])).double()
        return float(kl.mean())

    def _nll_share(self, nll: float) -> float | None:
        den = self.nll_base - self.nll_target
        return None if abs(den) <= DEN_FLOOR else (self.nll_base - nll) / den

    # ------------------------------------------------------------------ public
    @property
    def den(self) -> float:
        return max(self.kl_base_to_target, DEN_FLOOR)

    def raw(self, h_patched, *, collateral: bool = True) -> dict[str, Any]:
        """``kl`` (to Target), ``top1``, ``nll``, ``prompt_kl`` and ``collateral`` (None unless asked)."""
        live = _live_logprobs(h_patched)
        r: dict[str, Any] = dict(self._compare(self._hidden(h_patched, self.inp_t, self.sel_t), live))
        r["collateral"] = (self._collateral(self._hidden(h_patched, self.inp_b, self.sel_b), live)
                           if collateral else None)
        return r

    def sufficiency(self, h_patched, *, collateral: bool = True) -> Sufficiency:
        """Score a patched Base (or any model meant to approach Target)."""
        r = self.raw(h_patched, collateral=collateral)
        return self.make_sufficiency(r)

    def make_sufficiency(self, r: Mapping[str, Any]) -> Sufficiency:
        pkl = list(r["prompt_kl"]) if r.get("prompt_kl") is not None else None
        ptop1 = list(r["prompt_top1"]) if r.get("prompt_top1") is not None else None
        js_val = r.get("js")
        js_rec = (None if (js_val is None or self.js_base_to_target <= DEN_FLOOR)
                  else float(1.0 - float(js_val) / self.js_base_to_target))
        coll = r["collateral"]
        if coll is None:
            coll_ratio = None
        elif self.collateral_reference_kl > DEN_FLOOR:
            coll_ratio = float(coll / self.collateral_reference_kl)
        elif coll <= DEN_FLOOR:
            coll_ratio = 0.0
        else:
            coll_ratio = None
        return Sufficiency(
            kl_recovery=1.0 - r["kl"] / self.den,
            kl_to_target=r["kl"],
            top1_match_target=r["top1"],
            target_nll_recovery=self._nll_share(r["nll"]),
            collateral_kl_base=coll,
            prompt_kl_to_target=pkl,
            prompt_kl_recovery=self._prompt_recoveries(pkl),
            kl_recovery_ci95=self._prompt_ratio_ci95(pkl, invert=True),
            js_to_target=None if js_val is None else float(js_val),
            js_recovery=js_rec,
            collateral_ratio=coll_ratio,
            domain_scores=self._domain_scores(pkl, ptop1, invert=True),
        )

    def necessity(self, h_patched) -> Necessity:
        """Score a patched Target (a subset reverted to Base)."""
        r = self.raw(h_patched, collateral=False)
        return self.make_necessity(r)

    def make_necessity(self, r: Mapping[str, Any]) -> Necessity:
        pkl = list(r["prompt_kl"]) if r.get("prompt_kl") is not None else None
        ptop1 = list(r["prompt_top1"]) if r.get("prompt_top1") is not None else None
        return Necessity(
            kl_knockout=r["kl"] / self.den,
            kl_from_target=r["kl"],
            top1_match_target=r["top1"],
            target_nll_retained=self._nll_share(r["nll"]),
            prompt_kl_from_target=pkl,
            kl_knockout_ci95=self._prompt_ratio_ci95(pkl, invert=False),
            domain_scores=self._domain_scores(pkl, ptop1, invert=False),
        )

    @property
    def base_raw(self) -> dict[str, Any]:
        """The unpatched Base's scores (a zero-diff transplant reproduces them exactly)."""
        return {"kl": self.kl_base_to_target, "js": self.js_base_to_target, "top1": self.top1_match_base,
                "nll": self.nll_base, "collateral": 0.0, "prompt_kl": list(self.prompt_kl_base_to_target),
                "prompt_top1": list(self.prompt_top1_base)}

    @property
    def target_raw(self) -> dict[str, Any]:
        """The unpatched Target's scores (a zero-diff knockout reproduces them exactly)."""
        return {"kl": 0.0, "js": 0.0, "top1": 1.0, "nll": self.nll_target, "collateral": self.collateral_reference_kl,
                "prompt_kl": [0.0] * self.n_target_prompts, "prompt_top1": [1.0] * self.n_target_prompts}

    def reference(self) -> dict[str, Any]:
        ref: dict[str, Any] = {
            "kl_base_to_target": self.kl_base_to_target,
            "js_base_to_target": self.js_base_to_target,
            "prompt_kl_base_to_target": list(self.prompt_kl_base_to_target),
            "top1_match_base": self.top1_match_base,
            "target_nll_base": self.nll_base, "target_nll_target": self.nll_target,
            "collateral_reference_kl": self.collateral_reference_kl,
            "n_target_prompts": self.n_target_prompts, "n_target_positions": self.n_target_positions,
            "n_base_texts": self.n_base_texts, "n_base_positions": self.n_base_positions,
            "loop_steps": self.loop_steps,
            "ut_step": self.loop_steps if self.ut_step is None else self.ut_step,
            "recovery_defined": self.kl_base_to_target > DEN_FLOOR,
        }
        if self.domain_kl_base_to_target is not None:
            ref["domain_kl_base_to_target"] = dict(self.domain_kl_base_to_target)
        return ref


# ============================================================================ results
@dataclass
class ComponentAudit:
    component: str
    members: list[str]
    n_tensors: int
    n_params: int
    n_modified: int
    diff_frob: float
    rel_frob: float
    sufficiency: Sufficiency
    necessity: Necessity | None
    efficiency: float  # kl_recovery / max(rel_frob, 1e-12)
    zero_diff: bool  # nothing to transplant: scores are the unpatched models' (no forward run)
    scale: float = 1.0  # norm-matched rows: the factor applied to dW (else 1)


@dataclass
class ComponentSynergy:
    """Joint ``attn_all + mlp_all`` transplant compared against the additive sum of individual recoveries."""

    joint_components: list[str]
    attn_kl_recovery: float
    mlp_kl_recovery: float
    additive_sum_kl_recovery: float
    joint_sufficiency: Sufficiency
    joint_necessity: Necessity | None
    synergy_gap: float  # joint_kl_recovery - (attn_kl_recovery + mlp_kl_recovery)
    synergy_ratio: float | None  # joint_kl_recovery / (attn_kl_recovery + mlp_kl_recovery)


@dataclass
class QuartileAudit:
    quartile: str
    layers: list[int]
    diff_frob: float
    rel_frob: float
    layer_diff_frob: list[float]
    layer_rel_frob: list[float]
    sufficiency: Sufficiency
    necessity: Necessity | None


@dataclass
class LayerTransplantAudit:
    """Single-layer sufficiency and necessity transplant audit for decoder layer ``layer``."""

    layer: int
    n_params: int
    n_modified: int
    diff_frob: float
    rel_frob: float
    sufficiency: Sufficiency
    necessity: Necessity | None
    efficiency: float
    zero_diff: bool


@dataclass
class NeuronTransplant:
    frac: float
    k: int
    k_per_layer: list[int]
    diff_frob: float  # sqrt(sum of the selected neurons' squared diff norms)
    frob_fraction_of_mlp: float  # diff_frob / sqrt(sum over all neurons)
    energy_fraction_of_mlp: float  # the squared share
    kl_recovery: float
    collateral_kl_base: float | None
    top1_match_target: float
    random_subset_kl_recovery: list[float]
    permuted_index_kl_recovery: list[float]
    rank_random_subset: int
    p_random_subset: float
    rank_permuted_index: int
    p_permuted_index: float
    n_controls: int
    p_random_subset_holm: float | None = None
    p_permuted_index_holm: float | None = None


@dataclass
class Recruitment:
    """Do the most-moved neurons fire in Base (active) or not (dormant)?"""

    n_passages: int
    n_tokens: int
    spearman_rho: float | None  # rank correlation of Base peak |a| with neuron_diff_norms over every neuron
    spearman_rho_quartiles: dict[str, float | None]
    spearman_rho_layers: list[float | None]
    median_base_peak_percentile_top1pct: float | None  # within-layer percentile (0 = quietest neuron of its layer)
    median_base_peak_percentile_top5pct: float | None
    n_top1pct: int
    n_top5pct: int


@dataclass
class TransplantAuditResult:
    model_base: str
    model_target: str
    family: str
    n_layers: int
    d_mlp: int
    gated: bool
    reference: dict[str, Any]
    sanity: dict[str, Any]
    weight_diff: WeightDiffSummary
    components: dict[str, ComponentAudit]
    norm_matched_channels: dict[str, Any] | None
    depth_quartiles: list[QuartileAudit]
    neuron_transplants: list[NeuronTransplant]
    recruitment: Recruitment | None
    integrity: dict[str, Any]
    settings: dict[str, Any]
    warnings: list[str]
    caveat: str
    n_forward_passes: int
    layer_profile: list[LayerTransplantAudit] | None = None
    component_synergy: ComponentSynergy | None = None
    procrustes: Any | None = None
    min_attainable_p_holm: float | None = None
    power_sufficient: bool | None = None

    @property
    def restored(self) -> bool:
        return bool(self.integrity["base_restored_bit_for_bit"] and self.integrity["target_restored_bit_for_bit"])

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ("weight_diff", "procrustes")}
        d = {k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v) for k, v in d.items()}
        d["components"] = {k: asdict(v) for k, v in self.components.items()}
        d["depth_quartiles"] = [asdict(q) for q in self.depth_quartiles]
        d["neuron_transplants"] = [asdict(n) for n in self.neuron_transplants]
        if self.layer_profile is not None:
            d["layer_profile"] = [asdict(lp) for lp in self.layer_profile]
        d["procrustes"] = None if self.procrustes is None else self.procrustes.to_dict()
        d["weight_diff"] = self.weight_diff.to_dict()
        return json_safe(d)

    def to_csv_rows(self, table: str = "components") -> list[dict[str, Any]]:
        """Tabular rows suitable for :class:`csv.DictWriter` (see :func:`to_csv_rows`)."""
        return to_csv_rows(self, table=table)

    def format_markdown_table(self, table: str = "components", *, float_digits: int = 4) -> str:
        """GitHub-flavoured Markdown table for ``table`` (see :func:`format_markdown_table`)."""
        return format_markdown_table(self, table=table, float_digits=float_digits)


# ============================================================================ statistics helpers
def depth_quartiles(n_layers: int) -> list[list[int]]:
    """``range(n_layers)`` in (at most) 4 contiguous, nearly equal blocks; fewer when ``n_layers < 4``."""
    return [list(map(int, b)) for b in np.array_split(np.arange(int(n_layers)), min(4, int(n_layers))) if len(b)]


# ============================================================================ the audit
def _base_peaks(h, texts: Sequence[str], batch_size: int = 8, max_length: int = 128) -> tuple[np.ndarray, int]:
    """Per-neuron peak ``|a|`` over ``texts`` (first real token of each passage excluded): ``[n_layers, d_mlp]``."""
    peaks = torch.zeros(h.n_layers, h.d_mlp, dtype=torch.float64)
    body_box: dict[str, torch.Tensor] = {}
    steps = h.adapter.loop_steps
    seen = {"n": 0}
    n_tok = 0

    class _Done(Exception):
        pass

    def mk(L: int):
        def pre(module, args):
            a = args[0].detach().abs().double().cpu()
            b = body_box["body"]
            peaks[L] = torch.maximum(peaks[L], torch.where(b[..., None], a, torch.zeros_like(a)).amax((0, 1)))
            if L == h.n_layers - 1:
                seen["n"] += 1
                if seen["n"] >= steps:
                    raise _Done

        return pre

    handles = [h.adapter.down_proj(L).register_forward_pre_hook(mk(L)) for L in range(h.n_layers)]
    try:
        for s in range(0, len(texts), batch_size):
            enc = h.tokenize(list(texts[s:s + batch_size]), max_length=max_length)
            inputs = h.model_inputs(enc)
            m = inputs["attention_mask"].bool().cpu()
            body = m.clone()
            body[torch.arange(len(body)), m.float().argmax(1)] = False
            body_box["body"] = body
            seen["n"] = 0
            n_tok += int(body.sum())
            with suspended(h), torch.no_grad():
                try:
                    h.model(**inputs, use_cache=False)
                except _Done:
                    pass
    finally:
        for hd in handles:
            hd.remove()
    return peaks.numpy(), n_tok


def _within_layer_percentiles(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float64)
    d = v.shape[1]
    for L in range(v.shape[0]):
        out[L] = (_rankdata(v[L]) - 1.0) / max(d - 1, 1) * 100.0
    return out


def _recruitment(h_base, nd: np.ndarray, quartiles: list[list[int]], n_passages: int) -> Recruitment:
    texts = calibration_passages(n_passages)
    peaks, n_tok = _base_peaks(h_base, texts)
    pct = _within_layer_percentiles(peaks)
    flat = nd.reshape(-1)
    order = np.argsort(-flat, kind="stable")
    moved = flat > 0

    def med(frac: float) -> tuple[float | None, int]:
        k = max(1, round(frac * flat.size))
        idx = [i for i in order[:k] if moved[i]]
        return (float(np.median(pct.reshape(-1)[idx])) if idx else None), len(idx)

    m1, n1 = med(0.01)
    m5, n5 = med(0.05)
    rq = {f"Q{i + 1}": spearman_rho(peaks[q].reshape(-1), nd[q].reshape(-1)) for i, q in enumerate(quartiles)}
    return Recruitment(n_passages=len(texts), n_tokens=n_tok, spearman_rho=spearman_rho(peaks, nd),
                       spearman_rho_quartiles=rq, spearman_rho_layers=[spearman_rho(peaks[L], nd[L])
                                                                       for L in range(nd.shape[0])],
                       median_base_peak_percentile_top1pct=m1, median_base_peak_percentile_top5pct=m5,
                       n_top1pct=n1, n_top5pct=n5)


def _check_fracs(k_fracs: Sequence[float]) -> list[float]:
    out = []
    for f in k_fracs:
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not (math.isfinite(f) and 0 < f <= 1):
            raise ValueError(f"k_fracs must lie in (0, 1], got {f!r}")
        out.append(float(f))
    if not out:
        raise ValueError("k_fracs is empty")
    return out


def _caveat(n_prompts: int, n_pos: int, n_base: int, n_controls: int, neurons: bool) -> str:
    floor = 1.0 / (1 + n_controls)
    return (f"Exploratory: {n_prompts} target prompt(s) ({n_pos} scored positions) and {n_base} base text(s), one "
            "seed, one Base/Target pair. Transplants are not additive: the network is nonlinear, so component "
            "recoveries need not sum to 1 and a component can matter only together with another (compare sufficiency "
            "with necessity). kl_recovery is relative to KL(P_T || P_B) on these prompts and means little when that "
            "is near 0. "
            + (f"Neuron p-values rank one selection against {n_controls} control draws per null; the smallest possible "
               f"p is 1/(1+{n_controls}) = {floor:.3g}. " if neurons else "")
            + "A claim needs fresh prompts, a frozen pre-registration and more than one checkpoint pair.")


def _ping_budget(check_budget: Callable[[str], None] | None, label: str) -> None:
    if check_budget is not None:
        check_budget(label)


def audit_transplant(
    h_base,
    h_target,
    *,
    target_prompts: Sequence[str] | None = None,
    prompt_domains: Sequence[str] | None = None,
    base_texts: Sequence[str] | None = None,
    k_fracs: Sequence[float] = (0.01, 0.05, 0.10, 0.25),
    n_controls: int = 19,
    run_necessity: bool = True,
    run_norm_matched_channels: bool = True,
    run_depth_quartiles: bool = True,
    run_layer_profile: bool = False,
    run_component_synergy: bool = False,
    run_procrustes: bool = False,
    run_neuron_transplant: bool = True,
    run_recruitment: bool = True,
    compute_spectral: bool = True,
    recruitment_passages: int = 24,
    procrustes_permutations: int = 19,
    procrustes_layers: Sequence[int] | None = None,
    procrustes_train_texts: Sequence[str] | None = None,
    procrustes_test_texts: Sequence[str] | None = None,
    chunk_rows: int = UNEMBED_ROW_CHUNK,
    ut_step: int | None = None,
    allow_dtype_mismatch: bool = False,
    seed: int = 0,
    check_budget: Callable[[str], None] | None = None,
) -> TransplantAuditResult:
    """Diff two checkpoints of one architecture and transplant parts of the diff (see the module docstring).

    ``target_prompts``: where Base and Target should differ (default :data:`DEFAULT_TARGET_PROMPTS`);
    ``base_texts``: disjoint pretraining-style text for collateral drift (default: the 12 built-in held-out passages).
    Both handles are verified to be restored bit for bit (:func:`full_weights_sha256`) at the end.
    """
    from assay.analysis.audit import heldout_passages

    if check_budget is not None and not callable(check_budget):
        raise TypeError(f"check_budget must be callable or None, got {type(check_budget).__name__}")
    if isinstance(n_controls, bool) or not isinstance(n_controls, int) or n_controls < 1:
        raise ValueError(f"n_controls must be an integer >= 1, got {n_controls!r}")
    fracs = _check_fracs(k_fracs)
    chunk_rows = _check_chunk_rows(chunk_rows)
    check_compatible(h_base, h_target, allow_dtype_mismatch=allow_dtype_mismatch)
    if ut_step is not None:
        steps = h_base.adapter.loop_steps
        if isinstance(ut_step, bool) or not isinstance(ut_step, int) or not 1 <= ut_step <= steps:
            raise ValueError(f"ut_step must be an integer in 1..{steps} (or None), got {ut_step!r}")
    proc_layers: list[int] | None = None
    if procrustes_layers is not None:
        if isinstance(procrustes_layers, (str, bytes)):
            raise TypeError("procrustes_layers must be a sequence of integer layer indices, not a string or bytes")
        proc_layers = []
        for raw_l in procrustes_layers:
            if isinstance(raw_l, bool) or not isinstance(raw_l, (int, np.integer)):
                raise ValueError(f"procrustes_layers entries must be integers, got {raw_l!r}")
            li = int(raw_l)
            if not 0 <= li < h_base.n_layers:
                raise ValueError(f"procrustes_layers index {li} out of range [0, {h_base.n_layers})")
            if li not in proc_layers:
                proc_layers.append(li)
        if not proc_layers:
            raise ValueError("procrustes_layers is empty")
    if procrustes_train_texts is not None and isinstance(procrustes_train_texts, (str, bytes)):
        raise TypeError("procrustes_train_texts must be a sequence of strings, not a bare str or bytes")
    if procrustes_test_texts is not None and isinstance(procrustes_test_texts, (str, bytes)):
        raise TypeError("procrustes_test_texts must be a sequence of strings, not a bare str or bytes")
    tp = list(DEFAULT_TARGET_PROMPTS) if target_prompts is None else list(target_prompts)
    bt = heldout_passages(0) if base_texts is None else list(base_texts)
    warnings: list[str] = []
    if h_base.adapter.loop_steps > 1:
        eff_step = h_base.adapter.loop_steps if ut_step is None else ut_step
        warnings.append(f"looped model (total_ut_steps={h_base.adapter.loop_steps}): scoring fixed pass "
                        f"ut_step={eff_step}; dynamic early_exit_gate routing (bucket 'other') is not exercised")
    sha_b0, sha_t0 = full_weights_sha256(h_base), full_weights_sha256(h_target)

    _ping_budget(check_budget, "transplant.weight_diff")
    wd = summarize_weight_diff(h_base, h_target, compute_spectral=compute_spectral,
                               allow_dtype_mismatch=allow_dtype_mismatch, seed=seed)
    if wd.dtype_base != wd.dtype_target:
        warnings.append(f"base is {wd.dtype_base} and target {wd.dtype_target}: transplanted values are cast to the "
                        "patched model's dtype, so a full transplant is not bit-exact")
    _ping_budget(check_budget, "transplant.scorer")
    sc = TransplantScorer(h_base, h_target, tp, bt, prompt_domains=prompt_domains, chunk_rows=chunk_rows,
                          ut_step=ut_step, bootstrap_seed=seed)
    if wd.identical:
        warnings.append("base and target weights are identical: every diff is zero and recoveries are trivial")
    elif sc.kl_base_to_target <= DEN_FLOOR:
        warnings.append("KL(P_T || P_B) is ~0 on the target prompts: kl_recovery / kl_knockout are not meaningful")
    pb, pt = dict(_unique_params(h_base)), dict(_unique_params(h_target))
    modified = {r["name"] for r in wd.parameters if r["n_modified"] > 0}

    def suff(names: Sequence[str], *, collateral: bool = True) -> Sufficiency:
        names = [n for n in names if n in modified]
        if not names:
            return sc.make_sufficiency({**sc.base_raw, "collateral": 0.0 if collateral else None})
        with patch_weights(h_base, {n: pt[n] for n in names}):
            return sc.sufficiency(h_base, collateral=collateral)

    def nec(names: Sequence[str]) -> Necessity:
        names = [n for n in names if n in modified]
        if not names:
            return sc.make_necessity(sc.target_raw)
        with patch_weights(h_target, {n: pb[n] for n in names}):
            return sc.necessity(h_target)

    all_names = [n for n, _ in _unique_params(h_base)]
    _ping_budget(check_budget, "transplant.sanity.sufficiency")
    full_suff_rec = suff(all_names, collateral=False).kl_recovery
    full_nec_ko = None
    if run_necessity:
        _ping_budget(check_budget, "transplant.sanity.necessity")
        full_nec_ko = nec(all_names).kl_knockout
    sanity = {"full_transplant_kl_recovery": full_suff_rec,
              "full_revert_kl_knockout": full_nec_ko}

    # 1. components
    comp_list = [c for c in COMPONENTS if c in wd.components]
    if "other" in wd.components and wd.components["other"].n_modified > 0:
        comp_list.append("other")
    components: dict[str, ComponentAudit] = {}
    for c in comp_list:
        cd = wd.components[c]
        names = wd.names(c)
        _ping_budget(check_budget, f"transplant.component.{c}.sufficiency")
        s = suff(names)
        n = None
        if run_necessity:
            _ping_budget(check_budget, f"transplant.component.{c}.necessity")
            n = nec(names)
        components[c] = ComponentAudit(
            component=c, members=list(_members(c)), n_tensors=cd.n_tensors, n_params=cd.n_params,
            n_modified=cd.n_modified, diff_frob=cd.diff_frob, rel_frob=cd.rel_frob, sufficiency=s, necessity=n,
            efficiency=s.kl_recovery / max(cd.rel_frob, DEN_FLOOR), zero_diff=cd.n_modified == 0)

    # 1b. norm-matched SwiGLU channels
    nmc: dict[str, Any] | None = None
    if run_norm_matched_channels:
        if not wd.gated:
            nmc = {"skipped": "non-gated MLP (no SwiGLU gate channel)"}
        else:
            fro = {c: wd.components[c].diff_frob for c in ("mlp_gate", "mlp_up", "mlp_down")}
            f_min = min(fro.values())
            if f_min <= 0:
                nmc = {"skipped": "a SwiGLU channel is unchanged (min ||dW||_F = 0); nothing to norm-match",
                       "diff_frob": fro}
            else:
                rows: dict[str, Any] = {}
                realised_map: dict[str, float] = {}
                for c in ("mlp_gate", "mlp_up", "mlp_down"):
                    _ping_budget(check_budget, f"transplant.norm_matched.{c}.sufficiency")
                    s = f_min / fro[c]
                    names = wd.names(c)
                    deltas = {
                        n: (pt[n].detach().to("cpu", dtype=torch.float64) - pb[n].detach().to("cpu", dtype=torch.float64)) * s
                        for n in names
                    }
                    realised_d2 = 0.0
                    with torch.no_grad():
                        for n, d in deltas.items():
                            p0 = pb[n].detach().to("cpu")
                            casted = (p0.double() + d).to(p0.dtype)
                            diff_r = casted.double() - p0.double()
                            realised_d2 += float((diff_r * diff_r).sum())
                    realised = math.sqrt(realised_d2)
                    realised_map[c] = realised
                    if abs(realised - f_min) / max(f_min, DEN_FLOOR) > 0.01:
                        warnings.append(f"norm-matched {c}: realised post-cast ||dW||_F is {realised:.4g} vs intended "
                                        f"f_min {f_min:.4g} (dtype rounding)")
                    with patch_weights(h_base, deltas, mode="add"):
                        su = sc.sufficiency(h_base)
                    ne = None
                    if run_necessity:
                        _ping_budget(check_budget, f"transplant.norm_matched.{c}.necessity")
                        for d in deltas.values():
                            d.neg_()
                        with patch_weights(h_target, deltas, mode="add"):
                            ne = sc.necessity(h_target)
                    del deltas
                    rel_r = realised / max(wd.components[c].base_frob, DEN_FLOOR)
                    rows[c] = ComponentAudit(
                        component=c, members=[c], n_tensors=wd.components[c].n_tensors,
                        n_params=wd.components[c].n_params, n_modified=wd.components[c].n_modified, diff_frob=realised,
                        rel_frob=rel_r, sufficiency=su, necessity=ne,
                        efficiency=su.kl_recovery / max(rel_r, DEN_FLOOR), zero_diff=realised == 0.0, scale=s)
                nmc = {"f_min": f_min, "diff_frob": fro, "realised_diff_frob": realised_map,
                       "channels": {c: asdict(r) for c, r in rows.items()}}

    # 1c. component synergy (attn_all + mlp_all joint transplant)
    comp_syn: ComponentSynergy | None = None
    if run_component_synergy and "attn_all" in components and "mlp_all" in components:
        joint_names = list(dict.fromkeys(wd.names("attn_all") + wd.names("mlp_all")))
        _ping_budget(check_budget, "transplant.component_synergy.sufficiency")
        j_suff = suff(joint_names)
        j_nec = None
        if run_necessity:
            _ping_budget(check_budget, "transplant.component_synergy.necessity")
            j_nec = nec(joint_names)
        r_attn = components["attn_all"].sufficiency.kl_recovery
        r_mlp = components["mlp_all"].sufficiency.kl_recovery
        add_sum = r_attn + r_mlp
        ratio = None if abs(add_sum) <= DEN_FLOOR else float(j_suff.kl_recovery / add_sum)
        comp_syn = ComponentSynergy(
            joint_components=["attn_all", "mlp_all"],
            attn_kl_recovery=r_attn,
            mlp_kl_recovery=r_mlp,
            additive_sum_kl_recovery=add_sum,
            joint_sufficiency=j_suff,
            joint_necessity=j_nec,
            synergy_gap=float(j_suff.kl_recovery - add_sum),
            synergy_ratio=ratio,
        )

    # 2. depth quartiles
    quartiles = depth_quartiles(wd.n_layers)
    qa: list[QuartileAudit] = []
    if run_depth_quartiles:
        for i, q in enumerate(quartiles):
            names = [n for n, (_, L) in wd.buckets.items() if L in q]
            rows_q = [r for r in wd.parameters if r["layer"] in q]
            d2 = sum(r["diff_frob"] ** 2 for r in rows_q)
            b2 = sum(wd.layers[L].base_frob ** 2 for L in q)
            _ping_budget(check_budget, f"transplant.depth_quartiles.Q{i + 1}.sufficiency")
            q_suff = suff(names)
            q_nec = None
            if run_necessity:
                _ping_budget(check_budget, f"transplant.depth_quartiles.Q{i + 1}.necessity")
                q_nec = nec(names)
            qa.append(QuartileAudit(
                quartile=f"Q{i + 1}", layers=q, diff_frob=math.sqrt(d2), rel_frob=math.sqrt(d2) / max(math.sqrt(b2),
                                                                                                       DEN_FLOOR),
                layer_diff_frob=[wd.layers[L].diff_frob for L in q], layer_rel_frob=[wd.layers[L].rel_frob for L in q],
                sufficiency=q_suff, necessity=q_nec))

    # 2b. per-layer transplant profile
    layer_prof: list[LayerTransplantAudit] | None = None
    if run_layer_profile:
        layer_prof = []
        for L in range(wd.n_layers):
            ld = wd.layers[L]
            names = [n for n, (_, lay) in wd.buckets.items() if lay == L]
            _ping_budget(check_budget, f"transplant.layer_profile.L{L}.sufficiency")
            s_l = suff(names)
            n_l = None
            if run_necessity:
                _ping_budget(check_budget, f"transplant.layer_profile.L{L}.necessity")
                n_l = nec(names)
            layer_prof.append(
                LayerTransplantAudit(
                    layer=L,
                    n_params=ld.n_params,
                    n_modified=ld.n_modified,
                    diff_frob=ld.diff_frob,
                    rel_frob=ld.rel_frob,
                    sufficiency=s_l,
                    necessity=n_l,
                    efficiency=s_l.kl_recovery / max(ld.rel_frob, DEN_FLOOR),
                    zero_diff=ld.n_modified == 0,
                )
            )

    # 3. top-k% neuron transplants vs two nulls
    nts: list[NeuronTransplant] = []
    active_holm_powers: list[dict[str, Any]] = []
    if run_neuron_transplant:
        nts = _neuron_transplants(h_base, h_target, wd, sc, fracs, n_controls, seed, check_budget=check_budget)
        if nts:
            nt_power = assess_holm_power(len(nts), n_controls, alpha=0.05)
            active_holm_powers.append(nt_power)
            if nt_power["warning"] is not None:
                warnings.append(
                    f"UNDERPOWERED: neuron subsets ({len(nts)} k-fractions, n_controls={n_controls}) — "
                    + nt_power["warning"].removeprefix("UNDERPOWERED: ")
                )

    # 4. recruitment
    rec = None
    if run_recruitment:
        _ping_budget(check_budget, "transplant.recruitment")
        rec = _recruitment(h_base, wd.neuron_diff_norms, quartiles, recruitment_passages)

    # 5. layerwise Procrustes representation geometry
    proc = None
    if run_procrustes:
        from assay.analysis.procrustes import layerwise_procrustes_profile

        _ping_budget(check_budget, "transplant.procrustes")
        proc = layerwise_procrustes_profile(
            h_base,
            h_target,
            train_texts=procrustes_train_texts,
            test_texts=procrustes_test_texts,
            layers=proc_layers,
            n_permutations=procrustes_permutations,
            ut_step=ut_step,
            seed=seed,
            check_budget=check_budget,
        )
        if proc.layers:
            m_proc = max(
                sum(1 for r_l in proc.layers if r_l.eval.p_heldout_r_rot is not None),
                sum(1 for r_l in proc.layers if r_l.eval.p_heldout_centered_r_rot is not None),
            ) or len(proc.layers)
            proc_power = assess_holm_power(m_proc, proc.n_permutations, alpha=0.05)
            active_holm_powers.append(proc_power)
            if proc_power["warning"] is not None:
                warnings.append(
                    f"UNDERPOWERED: Procrustes anchors ({m_proc} layers, n_permutations={proc.n_permutations}) — "
                    + proc_power["warning"].removeprefix("UNDERPOWERED: ")
                )

    min_p_holm_overall = (
        max(float(p["min_attainable_p_holm"]) for p in active_holm_powers) if active_holm_powers else None
    )
    power_ok_overall = all(bool(p["power_sufficient"]) for p in active_holm_powers) if active_holm_powers else None

    sha_b1, sha_t1 = full_weights_sha256(h_base), full_weights_sha256(h_target)
    integrity = {"base_sha256_before": sha_b0, "base_sha256_after": sha_b1, "target_sha256_before": sha_t0,
                 "target_sha256_after": sha_t1, "base_restored_bit_for_bit": sha_b0 == sha_b1,
                 "target_restored_bit_for_bit": sha_t0 == sha_t1}
    if not (integrity["base_restored_bit_for_bit"] and integrity["target_restored_bit_for_bit"]):
        warnings.append("weights were NOT restored bit for bit; discard this run")
    settings = {"k_fracs": fracs, "n_controls": n_controls, "run_necessity": run_necessity,
                "run_norm_matched_channels": run_norm_matched_channels, "run_depth_quartiles": run_depth_quartiles,
                "run_layer_profile": run_layer_profile, "run_component_synergy": run_component_synergy,
                "run_procrustes": run_procrustes, "procrustes_permutations": procrustes_permutations,
                "procrustes_layers": proc_layers,
                "run_neuron_transplant": run_neuron_transplant, "run_recruitment": run_recruitment,
                "compute_spectral": compute_spectral, "recruitment_passages": recruitment_passages,
                "chunk_rows": chunk_rows, "loop_steps": sc.loop_steps,
                "ut_step": sc.loop_steps if ut_step is None else ut_step, "seed": seed,
                "p_floor": 1.0 / (1 + n_controls)}
    return TransplantAuditResult(
        model_base=h_base.name, model_target=h_target.name, family=wd.family, n_layers=wd.n_layers, d_mlp=wd.d_mlp,
        gated=wd.gated, reference=sc.reference(), sanity=sanity, weight_diff=wd, components=components,
        norm_matched_channels=nmc, depth_quartiles=qa, neuron_transplants=nts, recruitment=rec, integrity=integrity,
        settings=settings, warnings=warnings,
        caveat=_caveat(sc.n_target_prompts, sc.n_target_positions, sc.n_base_texts, n_controls,
                       run_neuron_transplant),
        n_forward_passes=sc.n_passes,
        layer_profile=layer_prof,
        component_synergy=comp_syn,
        procrustes=proc,
        min_attainable_p_holm=min_p_holm_overall,
        power_sufficient=power_ok_overall)


# ============================================================================ neuron transplants
def _neuron_patches(pb: dict, pt: dict, channels: list[dict[str, tuple[str, int]]],
                    sel: dict[int, np.ndarray], src: dict[int, np.ndarray] | None = None) -> dict[str, torch.Tensor]:
    """Replacement weights: Base with neurons ``sel[L]`` taking Target's values (``src`` None), or, for the
    permuted-index null, Base with ``dW`` of neurons ``src[L][j]`` added at neuron ``sel[L][j]``."""
    out: dict[str, torch.Tensor] = {}
    for L, idx in sel.items():
        if len(idx) == 0:
            continue
        it = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        for name, axis in channels[L].values():
            wb, wt = pb[name].detach(), pt[name].detach()
            new = wb.clone()
            if src is None:
                new.index_copy_(axis, it.to(new.device), wt.index_select(axis, it.to(wt.device)).to(new))
            else:
                isrc = torch.as_tensor(np.asarray(src[L]), dtype=torch.long)
                d = (wt.index_select(axis, isrc.to(wt.device)).to(device=wb.device, dtype=torch.float64)
                     - wb.index_select(axis, isrc.to(wb.device)).double())
                moved = (wb.index_select(axis, it.to(wb.device)).double() + d).to(wb.dtype)
                new.index_copy_(axis, it.to(new.device), moved)
            out[name] = new
    return out


def _draw(rng: np.random.Generator, d_mlp: int, top: np.ndarray, k: int) -> np.ndarray:
    pool = np.setdiff1d(np.arange(d_mlp), top)
    if len(pool) < k:
        pool = np.arange(d_mlp)
    return np.sort(rng.choice(pool, size=k, replace=False))


def _neuron_transplants(h_base, h_target, wd: WeightDiffSummary, sc: TransplantScorer, fracs: list[float],
                        n_controls: int, seed: int, *,
                        check_budget: Callable[[str], None] | None = None) -> list[NeuronTransplant]:
    pb, pt = dict(_unique_params(h_base)), dict(_unique_params(h_target))
    channels = _mlp_channels(h_base)
    nd = wd.neuron_diff_norms
    n_layers, d_mlp = nd.shape
    flat = nd.reshape(-1)
    order = np.argsort(-flat, kind="stable")
    total = math.sqrt(float((flat ** 2).sum()))
    rng = np.random.default_rng(seed)
    out = []

    def rec(patches: dict[str, torch.Tensor], collateral: bool) -> dict[str, Any]:
        if not patches:
            return {**sc.base_raw, "collateral": 0.0 if collateral else None}
        with patch_weights(h_base, patches):
            return sc.raw(h_base, collateral=collateral)

    for frac in fracs:
        _ping_budget(check_budget, f"transplant.neurons.frac_{frac:g}")
        k = min(flat.size, max(1, round(frac * n_layers * d_mlp)))
        chosen = order[:k]
        layers_of, neurons_of = chosen // d_mlp, chosen % d_mlp
        top = {L: np.sort(neurons_of[layers_of == L]) for L in range(n_layers)}
        k_L = [int(len(top[L])) for L in range(n_layers)]
        dfrob = math.sqrt(float((flat[chosen] ** 2).sum()))
        real = rec(_neuron_patches(pb, pt, channels, {L: v for L, v in top.items() if len(v)}), True)
        s_real = sc.make_sufficiency(real)
        rnd, perm = [], []
        for _ in range(n_controls):
            sel = {L: _draw(rng, d_mlp, top[L], k_L[L]) for L in range(n_layers) if k_L[L]}
            rnd.append(sc.make_sufficiency(rec(_neuron_patches(pb, pt, channels, sel), False)).kl_recovery)
        for _ in range(n_controls):
            dst = {L: rng.permutation(_draw(rng, d_mlp, top[L], k_L[L])) for L in range(n_layers) if k_L[L]}
            src = {L: top[L] for L in dst}
            perm.append(sc.make_sufficiency(rec(_neuron_patches(pb, pt, channels, dst, src), False)).kl_recovery)
        r1, p1 = empirical_p_upper(s_real.kl_recovery, rnd)
        r2, p2 = empirical_p_upper(s_real.kl_recovery, perm)
        out.append(NeuronTransplant(
            frac=frac, k=int(k), k_per_layer=k_L, diff_frob=dfrob, frob_fraction_of_mlp=dfrob / max(total, DEN_FLOOR),
            energy_fraction_of_mlp=(dfrob / max(total, DEN_FLOOR)) ** 2, kl_recovery=s_real.kl_recovery,
            collateral_kl_base=s_real.collateral_kl_base, top1_match_target=s_real.top1_match_target,
            random_subset_kl_recovery=rnd, permuted_index_kl_recovery=perm, rank_random_subset=r1, p_random_subset=p1,
            rank_permuted_index=r2, p_permuted_index=p2, n_controls=n_controls))
    if out:
        adj_rnd = holm_bonferroni([nt.p_random_subset for nt in out])
        adj_perm = holm_bonferroni([nt.p_permuted_index for nt in out])
        for nt, q_rnd, q_perm in zip(out, adj_rnd, adj_perm):
            nt.p_random_subset_holm = q_rnd
            nt.p_permuted_index_holm = q_perm
    return out


# ============================================================================ multi-stage chain
@dataclass
class StageTransition:
    """One consecutive stage transition ``from_stage -> to_stage`` in a multi-stage chain."""

    from_stage: str
    to_stage: str
    audit: TransplantAuditResult

    def to_dict(self) -> dict[str, Any]:
        return json_safe({"from_stage": self.from_stage, "to_stage": self.to_stage, "audit": self.audit.to_dict()})


@dataclass
class TransplantChainResult:
    """Multi-stage transplant chain (e.g. Base -> SFT -> DPO -> RLVR) with cumulative diff & stage attribution."""

    stages: list[str]
    transitions: list[StageTransition]
    cumulative: TransplantAuditResult
    stage_attribution: list[dict[str, Any]]
    cumulative_summary: dict[str, Any]

    @property
    def restored(self) -> bool:
        return bool(self.cumulative.restored and all(tr.audit.restored for tr in self.transitions))

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "stages": self.stages,
                "transitions": [tr.to_dict() for tr in self.transitions],
                "cumulative": self.cumulative.to_dict(),
                "stage_attribution": self.stage_attribution,
                "cumulative_summary": self.cumulative_summary,
                "restored": self.restored,
            }
        )


def audit_transplant_chain(
    stages: Sequence[tuple[str, Any]],
    **audit_kwargs: Any,
) -> TransplantChainResult:
    """Diff and causally audit a multi-stage training chain ``[(name_0, h_0), (name_1, h_1), ...]``.

    Audits every consecutive transition ``stage[i] -> stage[i+1]`` plus the cumulative ``stage[0] -> stage[-1]``
    transition (reused when only two stages are given), then builds a per-stage attribution table and cumulative
    weight-cancellation summary. Every checkpoint is verified restored bit-for-bit.
    """
    stage_list = list(stages)
    if len(stage_list) < 2:
        raise ValueError(f"audit_transplant_chain needs at least 2 stages, got {len(stage_list)}")
    names: list[str] = []
    handles: list[Any] = []
    for item in stage_list:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each stage must be a (name, ModelHandle) tuple")
        name, h = item
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"stage name must be a non-empty string, got {name!r}")
        names.append(name.strip())
        handles.append(h)
    if len(set(names)) != len(names):
        raise ValueError(f"stage names must be unique, got {names!r}")
    allow_dt = bool(audit_kwargs.get("allow_dtype_mismatch", False))
    for h in handles[1:]:
        check_compatible(handles[0], h, allow_dtype_mismatch=allow_dt)

    transitions: list[StageTransition] = []
    for i in range(len(handles) - 1):
        res = audit_transplant(handles[i], handles[i + 1], **audit_kwargs)
        transitions.append(StageTransition(from_stage=names[i], to_stage=names[i + 1], audit=res))
    cumulative = (
        transitions[0].audit
        if len(handles) == 2
        else audit_transplant(handles[0], handles[-1], **audit_kwargs)
    )

    step_frobs = [tr.audit.weight_diff.total.diff_frob for tr in transitions]
    step_frob_sq_sum = sum(f * f for f in step_frobs)
    step_frob_sum = sum(step_frobs)
    cum_frob = cumulative.weight_diff.total.diff_frob
    attribution: list[dict[str, Any]] = []
    for tr, df in zip(transitions, step_frobs):
        comps = tr.audit.components
        active_comps = [c for c in comps.values() if not c.zero_diff]
        top_comp = (
            max(active_comps, key=lambda c: c.sufficiency.kl_recovery).component
            if active_comps
            else None
        )
        attribution.append(
            {
                "from_stage": tr.from_stage,
                "to_stage": tr.to_stage,
                "diff_frob": df,
                "rel_frob": tr.audit.weight_diff.total.rel_frob,
                "share_of_step_frob_sq": (df * df) / step_frob_sq_sum if step_frob_sq_sum > DEN_FLOOR else 0.0,
                "ratio_to_cumulative_frob": df / cum_frob if cum_frob > DEN_FLOOR else 0.0,
                "kl_base_to_target": tr.audit.reference["kl_base_to_target"],
                "mlp_all_kl_recovery": comps["mlp_all"].sufficiency.kl_recovery if "mlp_all" in comps else None,
                "attn_all_kl_recovery": comps["attn_all"].sufficiency.kl_recovery if "attn_all" in comps else None,
                "top_component": top_comp,
                "restored": tr.audit.restored,
            }
        )
    cum_summary = {
        "n_stages": len(names),
        "n_transitions": len(transitions),
        "base_stage": names[0],
        "final_stage": names[-1],
        "cumulative_diff_frob": cum_frob,
        "cumulative_rel_frob": cumulative.weight_diff.total.rel_frob,
        "total_step_diff_frob_sum": step_frob_sum,
        "cancellation_ratio": cum_frob / step_frob_sum if step_frob_sum > DEN_FLOOR else 1.0,
        "cumulative_kl_base_to_target": cumulative.reference["kl_base_to_target"],
        "all_restored": bool(cumulative.restored and all(tr.audit.restored for tr in transitions)),
    }
    return TransplantChainResult(
        stages=names,
        transitions=transitions,
        cumulative=cumulative,
        stage_attribution=attribution,
        cumulative_summary=cum_summary,
    )


# ============================================================================ tabular exports
_EXPORT_TABLES = ("components", "quartiles", "neurons", "layers")


def to_csv_rows(result: TransplantAuditResult, table: str = "components") -> list[dict[str, Any]]:
    """Flatten one table of a :class:`TransplantAuditResult` into uniform JSON-safe dicts for :class:`csv.DictWriter`.

    ``table`` must be one of ``"components"``, ``"quartiles"``, ``"neurons"``, or ``"layers"``.
    Returns ``[]`` when the requested section was skipped (e.g. ``table="layers"`` when ``run_layer_profile=False``).
    """
    if table not in _EXPORT_TABLES:
        raise ValueError(f"table must be one of {_EXPORT_TABLES}, got {table!r}")
    rows: list[dict[str, Any]] = []
    if table == "components":
        for a in result.components.values():
            rows.append(
                {
                    "component": a.component,
                    "n_params": a.n_params,
                    "n_modified": a.n_modified,
                    "diff_frob": a.diff_frob,
                    "rel_frob": a.rel_frob,
                    "kl_recovery": a.sufficiency.kl_recovery,
                    "kl_to_target": a.sufficiency.kl_to_target,
                    "js_recovery": a.sufficiency.js_recovery,
                    "top1_match_target": a.sufficiency.top1_match_target,
                    "collateral_kl_base": a.sufficiency.collateral_kl_base,
                    "collateral_ratio": a.sufficiency.collateral_ratio,
                    "kl_knockout": None if a.necessity is None else a.necessity.kl_knockout,
                    "efficiency": a.efficiency,
                    "zero_diff": a.zero_diff,
                }
            )
    elif table == "quartiles":
        for q in result.depth_quartiles:
            span = f"{q.layers[0]}-{q.layers[-1]}" if q.layers else ""
            rows.append(
                {
                    "quartile": q.quartile,
                    "layers": span,
                    "diff_frob": q.diff_frob,
                    "rel_frob": q.rel_frob,
                    "kl_recovery": q.sufficiency.kl_recovery,
                    "js_recovery": q.sufficiency.js_recovery,
                    "top1_match_target": q.sufficiency.top1_match_target,
                    "collateral_kl_base": q.sufficiency.collateral_kl_base,
                    "collateral_ratio": q.sufficiency.collateral_ratio,
                    "kl_knockout": None if q.necessity is None else q.necessity.kl_knockout,
                }
            )
    elif table == "neurons":
        for nt in result.neuron_transplants:
            rows.append(
                {
                    "frac": nt.frac,
                    "k": nt.k,
                    "diff_frob": nt.diff_frob,
                    "frob_fraction_of_mlp": nt.frob_fraction_of_mlp,
                    "energy_fraction_of_mlp": nt.energy_fraction_of_mlp,
                    "kl_recovery": nt.kl_recovery,
                    "top1_match_target": nt.top1_match_target,
                    "collateral_kl_base": nt.collateral_kl_base,
                    "p_random_subset": nt.p_random_subset,
                    "p_random_subset_holm": nt.p_random_subset_holm,
                    "p_permuted_index": nt.p_permuted_index,
                    "p_permuted_index_holm": nt.p_permuted_index_holm,
                    "n_controls": nt.n_controls,
                }
            )
    else:  # "layers"
        for lp in result.layer_profile or []:
            rows.append(
                {
                    "layer": lp.layer,
                    "n_params": lp.n_params,
                    "n_modified": lp.n_modified,
                    "diff_frob": lp.diff_frob,
                    "rel_frob": lp.rel_frob,
                    "kl_recovery": lp.sufficiency.kl_recovery,
                    "js_recovery": lp.sufficiency.js_recovery,
                    "top1_match_target": lp.sufficiency.top1_match_target,
                    "collateral_kl_base": lp.sufficiency.collateral_kl_base,
                    "collateral_ratio": lp.sufficiency.collateral_ratio,
                    "kl_knockout": None if lp.necessity is None else lp.necessity.kl_knockout,
                    "efficiency": lp.efficiency,
                    "zero_diff": lp.zero_diff,
                }
            )
    return json_safe(rows)


def _format_md_cell(value: Any, digits: int) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0.0:
            return f"{0.0:.{digits}f}"
        if abs(value) < 1e-3 or abs(value) >= 1e4:
            return f"{value:.{digits}g}"
        return f"{value:.{digits}f}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def format_markdown_table(
    result: TransplantAuditResult,
    table: str = "components",
    *,
    float_digits: int = 4,
) -> str:
    """Format one table of a :class:`TransplantAuditResult` as a GitHub-flavoured Markdown pipe table."""
    if isinstance(float_digits, bool) or not isinstance(float_digits, int) or float_digits < 0:
        raise ValueError(f"float_digits must be an integer >= 0, got {float_digits!r}")
    rows = to_csv_rows(result, table=table)
    if not rows:
        return f"_No {table} rows._"
    cols = list(rows[0].keys())
    str_rows = [[_format_md_cell(r[c], float_digits) for c in cols] for r in rows]
    widths = [max(len(c), *(len(sr[i]) for sr in str_rows)) for i, c in enumerate(cols)]
    numeric = [
        any(isinstance(r[c], (int, float)) and not isinstance(r[c], bool) for r in rows)
        for c in cols
    ]
    header = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
    sep = "| " + " | ".join((("-" * max(3, w - 1) + ":") if num else ("-" * max(3, w))) for w, num in zip(widths, numeric)) + " |"
    body = [
        "| " + " | ".join((cell.rjust(w) if num else cell.ljust(w)) for cell, w, num in zip(sr, widths, numeric)) + " |"
        for sr in str_rows
    ]
    return "\n".join([header, sep, *body])
