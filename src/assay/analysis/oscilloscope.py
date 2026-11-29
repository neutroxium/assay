"""SwiGLU neural oscilloscope: one neuron's gate, act(gate), up and product traces on one text, plus its circuit.

:func:`inspect_neuron_oscilloscope` runs one hook-isolated forward pass and records, at every token, the four signals
inside the target neuron's MLP (docs/METHODS.md, "5. Oscilloscope"):

* gated families (Qwen, Llama, Mistral, OLMo, Gemma): ``g_t = gate_proj(x)[n]``, ``act_fn(g_t)`` (SiLU or GELU-tanh),
  ``u_t = up_proj(x)[n]`` and the activation ``a_t`` read at the ``down_proj`` input, with the identity
  ``a_t = act_fn(g_t) * u_t`` checked to float precision (``reconstruction_max_abs_err``);
* non-gated families (GPT-2, GPT-NeoX / Pythia): the pre-activation ``z_t`` and ``a_t = act(z_t)``.

From the traces: gate-versus-up selectivity by counterfactual mean-freeze variance attribution (which channel's
variation makes the neuron fire), the share of activation energy in SiLU's negative lobe, a position-0 massive-
activation check, and per-position next-token entropy. From the weights: the source neurons that write into the
target's gate and up rows (norm-folded, robust median / MAD z-scored per source layer), the downstream neurons it
writes into (:func:`assay.analysis.interactions.find_coupled_pairs`), and the radial-projected unembedding energy
ratio ``eta_U`` of its write direction: how much of the write the vocabulary can see *through the final norm's
Jacobian*, which removes the component along the residual itself (a pure norm / temperature write). Small values,
ranked against the layer's other neurons (``eta_u_layer_pct``), point at the unembedding's near-null space, where
entropy neurons live.

Weight scores are leads to check, never circuits; the traces describe one text.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from assay.core.hooks import NeuronRef, suspended
from assay.core.model import ModelHandle
from assay.core.stats import json_safe, robust_zscore

from .audit import EXPLORATORY, RecipeTerm
from .interactions import _fold_rows, _is_layernorm, effective_norm_gain, find_coupled_pairs

__all__ = [
    "logit_lens",
    "DEFAULT_OSC_TEXT",
    "CHANNEL_CLASSES",
    "CircuitNeighbor",
    "UnembeddingMeter",
    "OscilloscopeResult",
    "inspect_neuron_oscilloscope",
    "capture_mlp_traces",
    "channel_selectivity_stats",
    "unembedding_trace_baseline",
    "unembedding_gram",
    "radial_unembed_stats",
    "unembedding_meter",
    "circuit_neighbors",
]

DEFAULT_OSC_TEXT = ('The old lighthouse keeper said: "Storms come in threes." '
                    "Then he wrote 42 in the log, closed the book, and listened to the sea.")
CHANNEL_CLASSES = ("gate_selective", "up_selective", "conjunctive_and", "balanced_product", "silent", "non_gated")
OUTPUT_ROLES = ("radial_norm_writer", "entropy_null_candidate", "high_kurtosis_writer", "broad_vocab_writer")
MAX_TOKENS = 512
_CHUNK_ROWS = 16_384


@dataclass(frozen=True)
class CircuitNeighbor:
    direction: str  # "upstream_gate" | "upstream_up" | "downstream"
    channel: str  # "gate" | "up" | "both"
    layer: int
    neuron: int
    pole: str  # "+" | "-"
    cos_score: float
    cos_gate: float | None
    cos_up: float | None
    z_score: float
    effect: str  # "opens gate" | "closes gate" | "pushes up +" | "pushes up −" | CoupledPair.effect_type

    @property
    def ref(self) -> str:
        return f"L{self.layer} N{self.neuron} {self.pole}"


@dataclass(frozen=True)
class UnembeddingMeter:
    write_norm: float
    eta_u: float  # radial-projected: E_perp / mean tangent baseline (unprojected when no residual is given)
    null_space_proxy: float  # max(0, 1 - eta_u)
    cos_rbar_pre: float
    vocab_kurtosis: float  # of the tangent-projected logit vector
    vocab_skew: float
    # radial_norm_writer (radial_share >= 0.25 and eta_u_layer_pct <= 0.15) | entropy_null_candidate
    # (eta_u_layer_pct <= 0.10; eta_u < 0.50 without a residual) | high_kurtosis_writer (kurtosis >= 25) |
    # broad_vocab_writer
    output_role: str
    top_pos_tokens: list[tuple[str, float]]
    top_neg_tokens: list[tuple[str, float]]
    radial_share: float = 0.0  # mean (w_hat . r_hat_t)^2 over body tokens
    tangent_direct_share: float = 1.0  # E_perp / (E_perp + E_parallel)
    eta_u_unprojected: float = 0.0  # (w_hat' Sigma_U w_hat) / (tr Sigma_U / d_eff)
    eta_u_layer_pct: float | None = None  # share of the layer's live neurons with eta_u <= this one's


@dataclass(frozen=True)
class OscilloscopeResult:
    model: str
    family: str
    gated: bool
    act_fn_name: str
    layer: int
    neuron: int
    pole: str
    text: str
    tokens: list[str]
    gate_pre: list[float] | None  # g_t (None when not gated)
    gate_post: list[float] | None  # act_fn(g_t) (None when not gated)
    up_pre: list[float]  # u_t (or the linear pre-activation z_t when not gated)
    activation: list[float]  # a_t = down_proj input
    next_token_entropy: list[float]  # H(P_t) per token (nats)
    next_token_top1: list[str]  # greedy predicted next token at each position
    reconstruction_max_abs_err: float
    is_pos0_sink: bool  # position-0 massive activation (Sun et al., 2024); field name kept for compatibility
    pos0_to_body_peak_ratio: float
    body_peak_pos: int  # index in tokens (r >= 1 when len >= 2, else 0)
    body_peak_val: float
    gate_crest: float | None  # descriptive only
    up_crest: float  # descriptive only
    selectivity_log2: float | None  # log2((V_freeze_gate + 1e-12) / (V_freeze_up + 1e-12))
    channel_selectivity: str  # one of CHANNEL_CLASSES
    neg_lobe_energy_share: float | None
    dual_pole_body_balance: float
    upstream_gate: list[CircuitNeighbor]
    upstream_up: list[CircuitNeighbor]
    downstream: list[CircuitNeighbor]
    unembed_meter: UnembeddingMeter
    caveat: str
    freeze_gate_loss_frac: float | None = None  # V_freeze_gate / Var_B(a)
    freeze_up_loss_frac: float | None = None  # V_freeze_up / Var_B(a)
    span: int = 2  # circuit-neighbour layer span
    k: int = 5  # neighbours per direction
    max_tokens: int = 96  # token cap the text was truncated to
    dtype: str = ""  # the model's weight dtype ("" for results saved before v0.3.0)

    @property
    def ref(self) -> str:
        return f"L{self.layer} N{self.neuron} {self.pole}"

    def hop_choices(self) -> list[tuple[str, str]]:
        """``(label, ref)`` for every circuit neighbour, upstream gate writers first, then up writers, then readers."""
        out = []
        for tag, rows in (("↑ gate", self.upstream_gate), ("↑ up", self.upstream_up), ("↓ reads", self.downstream)):
            for n in rows:
                out.append((f"{tag} · {n.ref} · {n.effect} · z {n.z_score:+.2f}", n.ref))
        return out

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


# ============================================================================ traces
def _act_name(mod: Any) -> str:
    return type(mod).__name__


def capture_mlp_traces(h: ModelHandle, layer: int, neuron: int, batch: Any) -> dict[str, Any]:
    """One hook-isolated forward: per-token gate / act(gate) / up / activation of one neuron, logits and pre-norm residual.

    ``act_fn`` is applied inside the hook to the captured gate (or up, non-gated) slice in the forward dtype, before
    anything is cast to float64. Returns float64 CPU tensors ``[B, T]`` (``gate_pre`` / ``gate_post`` None when not
    gated), ``logits`` ``[B, T, V]`` (model precision, half upcast), ``r_pre`` ``[B, T, d_model]`` and the mask.
    """
    ad = h.adapter
    gated = bool(ad.gated)
    inputs = h.model_inputs(batch)
    got: dict[str, Any] = {}
    act = ad.act_fn(layer)

    def up_hook(module, args, output):
        u = output[..., neuron]
        got["up"] = u.detach().clone()
        if not gated:
            got["post"] = act(u).detach().clone()

    def gate_hook(module, args, output):
        g = output[..., neuron]
        got["gate"] = g.detach().clone()
        got["post"] = act(g).detach().clone()

    def down_hook(module, args):
        got["act"] = args[0][..., neuron].detach().clone()

    def norm_hook(module, args):
        got["r_pre"] = args[0].detach().clone()

    handles = [ad.up_proj(layer).register_forward_hook(up_hook),
               ad.down_proj(layer).register_forward_pre_hook(down_hook),
               ad.final_norm().register_forward_pre_hook(norm_hook)]
    if gated:
        handles.append(ad.gate_proj(layer).register_forward_hook(gate_hook))
    try:
        with suspended(h), torch.no_grad():
            logits = h.model(**inputs, use_cache=False).logits
    finally:
        for hd in handles:
            hd.remove()

    def f64(x: torch.Tensor) -> torch.Tensor:
        return x.double().cpu()

    out = {
        "gated": gated, "act_fn_name": _act_name(act), "mask": inputs["attention_mask"].bool().cpu(),
        "input_ids": inputs["input_ids"].cpu(), "up": f64(got["up"]), "act": f64(got["act"]),
        "post": f64(got["post"]), "gate": f64(got["gate"]) if gated else None,
        "logits": (logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits).detach().cpu(),
        "r_pre": f64(got["r_pre"]),
    }
    if gated:
        rec = (got["post"] * got["up"]).double().cpu()  # product in the forward dtype, like the MLP itself
    else:
        rec = out["post"]
    out["rec"] = rec
    return out


def channel_selectivity_stats(gate_pre: Sequence[float] | None, gate_post: Sequence[float] | None,
                              up_pre: Sequence[float], activation: Sequence[float]) -> dict[str, Any]:
    """Body-token (``r >= 1``) selectivity metrics from per-token traces (pure function).

    Gate-versus-up selectivity is counterfactual mean-freeze variance attribution: with ``phi_bar`` and ``u_bar`` the
    body means of ``act_fn(g_t)`` and ``u_t``, ``V_freeze_gate = mean((a_t - phi_bar * u_t)^2)`` is the variation lost
    when the gate is frozen at its mean, ``V_freeze_up = mean((a_t - act_fn(g_t) * u_bar)^2)`` when the up channel is.
    ``selectivity_log2 = log2((V_freeze_gate + 1e-12) / (V_freeze_up + 1e-12))`` is invariant to rescaling the two
    channels against each other (``act_fn(g) * c``, ``u / c``). Classes: ``silent`` (``max |a| < 1e-7`` or
    ``Var(a) < 1e-14``), ``conjunctive_and`` (both freezes lose >= 65% of ``Var(a)`` and ``|s| <= 1``),
    ``gate_selective`` (``s > 1``), ``up_selective`` (``s < -1``), else ``balanced_product``. Crest factors are kept
    as descriptive fields only.
    """
    a = torch.as_tensor(list(activation), dtype=torch.float64)
    u = torch.as_tensor(list(up_pre), dtype=torch.float64)
    gated = gate_post is not None
    T = a.numel()
    if T == 0:
        raise ValueError("empty trace")
    body = torch.arange(1, T) if T >= 2 else torch.arange(0, 1)
    ab = a[body]
    body_abs = ab.abs()
    j = int(body_abs.argmax())
    peak_pos, peak_val = int(body[j]), float(ab[j])
    body_max = float(body_abs.max())
    a0 = abs(float(a[0]))
    sink = bool(T >= 2 and a0 > 10.0 * max(body_max, 1e-6))
    ratio = a0 / max(body_max, 1e-12) if T >= 2 else 1.0

    def crest(x: torch.Tensor) -> float:
        return float(x.abs().max() / math.sqrt(float((x * x).mean()) + 1e-12))

    up_c = crest(u[body])
    pos_max, neg_max = float(ab.clamp_min(0).max()), float((-ab).clamp_min(0).max())
    balance = min(pos_max, neg_max) / max(pos_max, neg_max, 1e-12)
    out: dict[str, Any] = {"is_pos0_sink": sink, "pos0_to_body_peak_ratio": float(ratio), "body_peak_pos": peak_pos,
                           "body_peak_val": peak_val, "up_crest": up_c, "dual_pole_body_balance": float(balance),
                           "gate_crest": None, "selectivity_log2": None, "neg_lobe_energy_share": None,
                           "freeze_gate_loss_frac": None, "freeze_up_loss_frac": None}
    if not gated:
        out["channel_selectivity"] = "non_gated"
        return out
    g = torch.as_tensor(list(gate_pre), dtype=torch.float64)
    phi = torch.as_tensor(list(gate_post), dtype=torch.float64)
    gate_c = crest(phi[body])
    pb, ub = phi[body], u[body]
    v_gate = float(((ab - pb.mean() * ub) ** 2).mean())
    v_up = float(((ab - pb * ub.mean()) ** 2).mean())
    var = float(((ab - ab.mean()) ** 2).mean())
    s = math.log2((v_gate + 1e-12) / (v_up + 1e-12))
    f_gate, f_up = v_gate / (var + 1e-12), v_up / (var + 1e-12)
    if body_max < 1e-7 or var < 1e-14:
        cls = "silent"
    elif min(f_gate, f_up) >= 0.65 and abs(s) <= 1.0:
        cls = "conjunctive_and"
    elif s > 1.0:
        cls = "gate_selective"
    elif s < -1.0:
        cls = "up_selective"
    else:
        cls = "balanced_product"
    e = ab * ab
    neg = float(e[g[body] < 0].sum()) / (float(e.sum()) + 1e-12)
    out.update(gate_crest=gate_c, selectivity_log2=float(s), channel_selectivity=cls, neg_lobe_energy_share=neg,
               freeze_gate_loss_frac=float(f_gate), freeze_up_loss_frac=float(f_up))
    return out


# ============================================================================ unembedding meter
def _unembed_weight(h: ModelHandle) -> torch.Tensor:
    """``W_U`` as a ``[V, d_model]`` view (no copy)."""
    w = h.adapter.lm_head().weight.detach()
    if w.shape[-1] != h.d_model and w.shape[0] == h.d_model:
        w = w.t()
    return w


def _meter_dtype(h: ModelHandle) -> torch.dtype:
    return torch.float64 if h.dtype == torch.float64 else torch.float32


def unembedding_trace_baseline(h: ModelHandle) -> float:
    """``lambda_U = ||W~_U||_F^2 / d_model`` of the column-centred, gain-folded unembedding, cached on ``h``.

    ``W~_U = C_V W_U diag(g_final) Pi`` (``Pi`` = mean-centring over ``d_model`` on LayerNorm families, else the
    identity), computed in chunks of 16,384 vocabulary rows without materialising ``W~_U``.
    """
    W = _unembed_weight(h)
    key = (W.data_ptr(), tuple(W.shape), str(W.dtype), str(h.dtype))
    hit = h._cache.get("osc_lambda_u")
    if isinstance(hit, tuple) and hit[0] == key:
        return hit[1]
    dt = _meter_dtype(h)
    fn = h.adapter.final_norm()
    g = effective_norm_gain(h, fn).to(dt)
    ln = _is_layernorm(fn)
    V = W.shape[0]
    mu = torch.zeros(W.shape[1], dtype=torch.float64)
    with torch.no_grad():
        for c0 in range(0, V, _CHUNK_ROWS):
            mu += W[c0: c0 + _CHUNK_ROWS].to(device="cpu", dtype=torch.float64).sum(0)
        mu = (mu / V).to(dt)
        acc = 0.0
        for c0 in range(0, V, _CHUNK_ROWS):
            M = (W[c0: c0 + _CHUNK_ROWS].to(device="cpu", dtype=dt) - mu) * g
            if ln:
                M = M - M.mean(-1, keepdim=True)
            acc += float((M.double() * M.double()).sum()) if dt != torch.float64 else float((M * M).sum())
    lam = acc / W.shape[1]
    h._cache["osc_lambda_u"] = (key, lam)
    return lam


def unembedding_gram(h: ModelHandle) -> torch.Tensor:
    """``Sigma_U = W~_U' W~_U`` (``[d_model, d_model]``, float64), cached on ``h._cache["osc_sigma_u"]``.

    ``W~_U = C_V W_U diag(g_final) Pi`` as in :func:`unembedding_trace_baseline`, accumulated over 16,384-row
    vocabulary chunks (no ``[V, d]`` copy). 8 MB at ``d_model = 1024``.
    """
    W = _unembed_weight(h)
    key = (W.data_ptr(), tuple(W.shape), str(W.dtype), str(h.dtype))
    hit = h._cache.get("osc_sigma_u")
    if isinstance(hit, tuple) and hit[0] == key:
        return hit[1]
    fn = h.adapter.final_norm()
    g = effective_norm_gain(h, fn).double().cpu()
    ln = _is_layernorm(fn)
    V, d = W.shape
    S = torch.zeros(d, d, dtype=torch.float64)
    mu = torch.zeros(d, dtype=torch.float64)
    with torch.no_grad():
        for c0 in range(0, V, _CHUNK_ROWS):
            mu += W[c0: c0 + _CHUNK_ROWS].to(device="cpu", dtype=torch.float64).sum(0)
        mu /= V
        for c0 in range(0, V, _CHUNK_ROWS):
            M = (W[c0: c0 + _CHUNK_ROWS].to(device="cpu", dtype=torch.float64) - mu) * g
            if ln:
                M = M - M.mean(-1, keepdim=True)
            S += M.t() @ M
    h._cache["osc_sigma_u"] = (key, S)
    return S


def _proj(x: torch.Tensor, ln: bool) -> torch.Tensor:
    """``Pi x`` along the last axis: mean-centring for LayerNorm families, identity otherwise."""
    return x - x.mean(-1, keepdim=True) if ln else x


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def radial_unembed_stats(w: torch.Tensor, r_pre: torch.Tensor | None, sigma_u: torch.Tensor, layernorm: bool = False
                         ) -> dict[str, float]:
    """Radial / tangent split of a residual write ``w`` through the final norm's Jacobian (float64, pure).

    The final norm's Jacobian at a residual ``r`` is ``diag(g) (I - r_hat r_hat')`` up to a scalar (on LayerNorm,
    with ``Pi r``, ``Pi w`` and ``d_eff = d - 1``): the component of ``w`` along ``r`` itself only rescales the norm
    and never reaches the vocabulary directly. With ``w_hat = Pi w / |Pi w|`` and body-token directions
    ``r_hat_t = Pi r_t / |Pi r_t|`` (``r_pre`` is ``[N, d]`` or one ``[d]`` vector), ``c_t = w_hat . r_hat_t``:

    * ``radial_share = mean(c_t^2)``;
    * ``E_perp = mean(w_perp_t' Sigma_U w_perp_t)``, ``w_perp_t = w_hat - c_t r_hat_t``;
      ``E_par = mean(c_t^2 r_hat_t' Sigma_U r_hat_t)``; ``tangent_direct_share = E_perp / (E_perp + E_par)``;
    * ``eta_u = E_perp / mean((tr Sigma_U - r_hat_t' Sigma_U r_hat_t) / (d_eff - 1))``.

    Without ``r_pre``, ``eta_u`` falls back to ``eta_u_unprojected = (w_hat' Sigma_U w_hat) / (tr Sigma_U / d_eff)``.
    """
    S = sigma_u.double()
    d = S.shape[0]
    d_eff = d - 1 if layernorm else d
    wh = _unit(_proj(w.double().cpu(), layernorm))
    trS = float(torch.trace(S))
    q = float(wh @ S @ wh)
    eta_un = q / max(trS / d_eff, 1e-12)
    if r_pre is None:
        return {"radial_share": 0.0, "tangent_direct_share": 1.0, "eta_u": eta_un, "eta_u_unprojected": eta_un,
                "e_perp": q, "lambda_perp": trS / d_eff}
    Rh = _unit(_proj(r_pre.double().cpu().reshape(-1, d), layernorm))
    c = (Rh @ wh).clamp(-1.0, 1.0)  # [N]
    radial = (1.0 - c * c) <= 1e-12  # w_hat parallel to r_hat_t: snap to an exactly radial write
    c = torch.where(radial, torch.sign(c), c)
    rho = ((Rh @ S) * Rh).sum(-1)  # r_hat' S r_hat
    Wp = wh[None, :] - c[:, None] * Rh  # w_perp_t, explicit (no cancellation)
    Wp[radial] = 0.0
    e_perp = float(((Wp @ S) * Wp).sum(-1).mean())
    e_par = float((c * c * rho).mean())
    lam = float(((trS - rho) / max(d_eff - 1, 1)).mean())
    return {"radial_share": float((c * c).mean()), "tangent_direct_share": e_perp / max(e_perp + e_par, 1e-12),
            "eta_u": max(e_perp, 0.0) / max(lam, 1e-12), "eta_u_unprojected": eta_un, "e_perp": e_perp,
            "lambda_perp": lam}


def _layer_eta(h: ModelHandle, layer: int, r_pre: torch.Tensor | None, sigma_u: torch.Tensor, layernorm: bool
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """(eta_u of every neuron of ``layer``, live mask), vectorised; same definitions as :func:`radial_unembed_stats`."""
    S = sigma_u.double()
    d = S.shape[0]
    d_eff = d - 1 if layernorm else d
    W = h.w_out(layer).detach().to(device="cpu", dtype=torch.float64)  # [d, d_mlp]
    if h.adapter.has_post_mlp_norm:
        W = W * effective_norm_gain(h, h.adapter.post_mlp_norm(layer)).double().cpu()[:, None]
    Wp = _proj(W.t(), layernorm)  # [d_mlp, d]
    live = torch.linalg.vector_norm(Wp, dim=-1) > 1e-12
    Wh = _unit(Wp)
    trS = float(torch.trace(S))
    q = ((Wh @ S) * Wh).sum(-1)  # [d_mlp]
    if r_pre is None:
        return q / max(trS / d_eff, 1e-12), live
    Rh = _unit(_proj(r_pre.double().cpu().reshape(-1, d), layernorm))  # [N, d]
    C = Rh @ Wh.t()  # [N, d_mlp]
    SR = Rh @ S  # [N, d]
    rho = (SR * Rh).sum(-1)  # [N]
    Sw = SR @ Wh.t()  # [N, d_mlp]
    e_perp = (q[None, :] - 2 * C * Sw + C * C * rho[:, None]).mean(0)
    lam = float(((trS - rho) / max(d_eff - 1, 1)).mean())
    return e_perp.clamp_min(0.0) / max(lam, 1e-12), live


def _folded_write(h: ModelHandle, layer: int, neuron: int) -> torch.Tensor:
    dt = _meter_dtype(h)
    w = h.w_out(layer)[:, neuron].detach().to(device="cpu", dtype=dt)
    if h.adapter.has_post_mlp_norm:
        w = w * effective_norm_gain(h, h.adapter.post_mlp_norm(layer)).to(dt)
    return w


def _ell(h: ModelHandle, w: torch.Tensor) -> torch.Tensor:
    """``W~_U w``: vocabulary-centred logits of a residual write ``w`` through the linearised final norm."""
    dt = w.dtype
    fn = h.adapter.final_norm()
    g = effective_norm_gain(h, fn).to(dt)
    x = w - w.mean() if _is_layernorm(fn) else w
    W = _unembed_weight(h)
    with torch.no_grad():
        z = W.to(dtype=dt) @ (g * x).to(W.device)
    z = z.cpu()
    return z - z.mean()


def logit_lens(h: ModelHandle, ref: NeuronRef | str, k: int = 10) -> dict:
    """Top/bottom tokens of the pole-signed output direction ``sign * W_down[:, n]`` through final norm + unembed."""
    ref = NeuronRef.parse(ref) if isinstance(ref, str) else ref
    v = h.w_out(ref.layer)[:, ref.neuron].float() * ref.sign
    logits = h.unembed(v).float().cpu()
    top, bot = logits.topk(k), (-logits).topk(k)
    dec = h.tokenizer.decode
    return {
        "top": [(dec([int(i)]), float(s)) for s, i in zip(top.values, top.indices)],
        "bottom": [(dec([int(i)]), float(-s)) for s, i in zip(bot.values, bot.indices)],
        "top_ids": top.indices.tolist(),
    }


def unembedding_meter(h: ModelHandle, layer: int, neuron: int, pole: str = "+",
                      rbar_pre: torch.Tensor | None = None, k: int = 6, r_pre: torch.Tensor | None = None
                      ) -> UnembeddingMeter:
    """Radial-projected unembedding energy ratio, layer percentile, residual alignment and vocabulary shape.

    ``r_pre``: body-token pre-final-norm residuals ``[N, d_model]`` (or one ``[d_model]`` vector); ``rbar_pre`` (their
    mean) is used when ``r_pre`` is not given. See :func:`radial_unembed_stats` for the definitions;
    ``eta_u_layer_pct`` ranks ``eta_u`` among the layer's live neurons under the same residuals. Kurtosis and skew are
    of the tangent-projected logit vector ``W~_U (Pi w - (r_bar_hat . Pi w) r_bar_hat)``.
    """
    sign = 1.0 if pole == "+" else -1.0
    w = _folded_write(h, layer, neuron)
    wn = float(torch.linalg.vector_norm(w.double()))
    R_ = r_pre if r_pre is not None else rbar_pre
    S = unembedding_gram(h)
    ln = _is_layernorm(h.adapter.final_norm())
    st = radial_unembed_stats(w, R_, S, ln)
    etas, live = _layer_eta(h, layer, R_, S, ln)
    pct = None
    if bool(live[neuron]) and int(live.sum()) > 0:
        pct = float((etas[live] <= etas[neuron] + 1e-12).sum()) / float(live.sum())
    wp = _proj(sign * w.double(), ln)
    cos = 0.0
    if R_ is not None:
        rb = _proj(R_.double().cpu().reshape(-1, w.shape[0]).mean(0), ln)
        rbn = float(rb.norm())
        if rbn > 1e-12:
            rh = rb / rbn
            cos = abs(float(_unit(wp) @ rh))
            wp = wp - (rh @ wp) * rh  # tangent-projected write
    ell = _ell(h, wp.to(w.dtype)).double()
    var = float((ell * ell).mean())
    if var <= 1e-300:
        kurt = skew = 0.0
    else:
        kurt = float((ell ** 4).mean()) / var ** 2 - 3.0
        skew = float((ell ** 3).mean()) / var ** 1.5
    eta = st["eta_u"]
    if R_ is not None and pct is not None and st["radial_share"] >= 0.25 and pct <= 0.15:
        role = "radial_norm_writer"
    elif (pct is not None and pct <= 0.10) if R_ is not None else eta < 0.50:
        role = "entropy_null_candidate"
    elif kurt >= 25.0:
        role = "high_kurtosis_writer"
    else:
        role = "broad_vocab_writer"
    lens = logit_lens(h, NeuronRef(None, layer, neuron, pole), k=k)
    return UnembeddingMeter(write_norm=wn, eta_u=eta, null_space_proxy=max(0.0, 1.0 - eta), cos_rbar_pre=cos,
                            vocab_kurtosis=kurt, vocab_skew=skew, output_role=role,
                            top_pos_tokens=[(str(t), float(v)) for t, v in lens["top"]],
                            top_neg_tokens=[(str(t), float(v)) for t, v in lens["bottom"]],
                            radial_share=st["radial_share"], tangent_direct_share=st["tangent_direct_share"],
                            eta_u_unprojected=st["eta_u_unprojected"], eta_u_layer_pct=pct)


# ============================================================================ circuit neighbours
def _zscore(cos: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Robust median / MAD z-score of ``|cos|`` over the live entries (NaN elsewhere)."""
    a = cos.abs()
    z = torch.full_like(a, float("nan"))
    if int(live.sum()) == 0:
        return z
    z[live] = robust_zscore(a[live]).to(a.dtype)
    return z


def circuit_neighbors(h: ModelHandle, layer: int, neuron: int, pole: str = "+", *, span: int = 2, k: int = 5
                      ) -> tuple[list[CircuitNeighbor], list[CircuitNeighbor], list[CircuitNeighbor]]:
    """(upstream gate writers, upstream up writers, downstream readers) by norm-folded weight cosine (spec 3.3).

    Upstream: every neuron ``m`` of layers ``layer - span .. layer - 1``, write column folded by its post-MLP norm
    gain, against the target's gate and up rows folded by the target's pre-MLP norm; ``|cos|`` robust median / MAD
    z-scored within each source layer (dead columns excluded), pooled over layers, top ``k``. Downstream:
    :func:`~assay.analysis.interactions.find_coupled_pairs` from the target into the next ``span`` layers.
    ``effect`` describes what a positive activation of the source does; ``pole`` is the source pole whose firing
    opens the gate / pushes the up channel positive.
    """
    if span < 1 or k < 1:
        raise ValueError("span and k must be >= 1")
    gated = bool(h.adapter.gated)
    Wg, Wu = h.w_in(layer)
    g_row = _fold_rows(h, Wg[neuron: neuron + 1], layer)[0] if gated and Wg is not None else None
    u_row = _fold_rows(h, Wu[neuron: neuron + 1], layer)[0]
    gate_c, up_c = [], []
    for Ls in range(max(0, layer - span), layer):
        s_post = effective_norm_gain(h, h.adapter.post_mlp_norm(Ls))
        with torch.no_grad():
            D = s_post[:, None] * h.w_out(Ls).detach().float().cpu()
        dn = D.norm(dim=0)
        live = dn > 1e-12
        cu = (u_row @ D) / (u_row.norm().clamp_min(1e-12) * dn.clamp_min(1e-12))
        cg = (g_row @ D) / (g_row.norm().clamp_min(1e-12) * dn.clamp_min(1e-12)) if g_row is not None else None
        zu = _zscore(cu, live)
        for m in live.nonzero().flatten().tolist():
            up_c.append((float(zu[m]), Ls, m, float(cu[m]), None if cg is None else float(cg[m])))
        if cg is not None:
            zg = _zscore(cg, live)
            for m in live.nonzero().flatten().tolist():
                gate_c.append((float(zg[m]), Ls, m, float(cg[m]), float(cu[m])))
    gate_c.sort(key=lambda c: (-c[0], c[1], c[2]))
    up_c.sort(key=lambda c: (-c[0], c[1], c[2]))
    up_gate = [CircuitNeighbor("upstream_gate", "gate", Ls, m, "+" if cg_ >= 0 else "-", cg_, cg_, cu_, z,
                               "opens gate" if cg_ >= 0 else "closes gate") for z, Ls, m, cg_, cu_ in gate_c[:k]]
    up_up = [CircuitNeighbor("upstream_up", "up", Ls, m, "+" if cu_ >= 0 else "-", cu_, cg_, cu_, z,
                             "pushes up +" if cu_ >= 0 else "pushes up −") for z, Ls, m, cu_, cg_ in up_c[:k]]
    down: list[CircuitNeighbor] = []
    dst = list(range(layer + 1, min(h.n_layers, layer + 1 + span)))
    if dst:
        for cp in find_coupled_pairs(h, layer, dst, src_neurons=[neuron], src_pole=pole, k=k, metric="cosine"):
            down.append(CircuitNeighbor("downstream", "both" if gated else "up", cp.dst_layer, cp.dst_neuron,
                                        "+" if cp.cos_score >= 0 else "-", cp.cos_score, cp.cos_gate, cp.cos_up,
                                        cp.z_score, cp.effect_type))
    return up_gate, up_up, down


# ============================================================================ entry point
def _as_ref(ref: NeuronRef | RecipeTerm | str) -> tuple[int, int, str]:
    if isinstance(ref, NeuronRef):
        return ref.layer, ref.neuron, ref.pole
    if isinstance(ref, RecipeTerm):
        return ref.layer, ref.neuron, ref.pole
    if isinstance(ref, str):
        r = NeuronRef.parse(ref)
        return r.layer, r.neuron, r.pole
    raise TypeError("ref must be a NeuronRef, RecipeTerm or string like 'L24 N1796 +'")


def _entropy(lp: torch.Tensor) -> torch.Tensor:
    p = lp.exp()
    return -torch.where(p > 0, p * lp, torch.zeros_like(lp)).sum(-1)


def inspect_neuron_oscilloscope(
    h: ModelHandle,
    ref: NeuronRef | RecipeTerm | str,
    text: str = DEFAULT_OSC_TEXT,
    *,
    span: int = 2,
    k: int = 5,
    max_tokens: int = 96,
) -> OscilloscopeResult:
    """Traces, selectivity, circuit neighbours and unembedding meter for one neuron on one text."""
    layer, neuron, pole = _as_ref(ref)
    if not (0 <= layer < h.n_layers and 0 <= neuron < h.d_mlp):
        raise IndexError(f"L{layer} N{neuron} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("give a non-empty text")
    if not 1 <= int(max_tokens) <= MAX_TOKENS:
        raise ValueError(f"max_tokens must lie in [1, {MAX_TOKENS}]")
    max_tokens = int(max_tokens)
    enc = h.tokenize([text], max_length=max_tokens)
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    tr = capture_mlp_traces(h, layer, neuron, batch)
    m = tr["mask"][0]
    idx = m.nonzero().flatten()
    ids = tr["input_ids"][0, idx].tolist()
    dec = h.tokenizer.decode
    tokens = [dec([int(i)]) for i in ids]
    a = tr["act"][0, idx]
    err = float((tr["rec"][0, idx] - a).abs().max())
    if not math.isfinite(err):
        raise FloatingPointError("non-finite oscilloscope trace (check the model dtype: Gemma2 float64 + padding is "
                                 "a known NaN source)")
    lp = torch.log_softmax(tr["logits"][0, idx].double(), -1)
    ent = _entropy(lp)
    top1 = [dec([int(i)]) for i in lp.argmax(-1).tolist()]
    gated = tr["gated"]
    gate_pre = tr["gate"][0, idx].tolist() if gated else None
    gate_post = tr["post"][0, idx].tolist() if gated else None
    up_pre = tr["up"][0, idx].tolist()
    act = a.tolist()
    st = channel_selectivity_stats(gate_pre, gate_post, up_pre, act)
    body = idx[1:] if len(idx) >= 2 else idx[:1]
    r_body = tr["r_pre"][0, body]
    meter = unembedding_meter(h, layer, neuron, pole, r_pre=r_body)
    ug, uu, dn = circuit_neighbors(h, layer, neuron, pole, span=span, k=k)
    caveat = (f"One text, {len(tokens)} token(s); position 0 is kept apart from the body (r >= 1) statistics. "
              "Gate/up selectivity is mean-freeze variance attribution over the body tokens of this text only. "
              f"Upstream and downstream neighbours are norm-folded weight cosines, robust z-scored within each layer "
              f"(span {span}, top {k}): leads to check causally, never circuits. eta_U projects out the write's "
              "component along this text's residuals (the final norm's radial direction) and covers the direct path "
              "only; its layer percentile ranks it against the layer's other neurons on the same residuals. "
              + EXPLORATORY)
    return OscilloscopeResult(
        model=h.name, family=h.family, gated=gated, act_fn_name=tr["act_fn_name"], layer=layer, neuron=neuron,
        pole=pole, text=text, tokens=tokens, gate_pre=gate_pre, gate_post=gate_post, up_pre=up_pre, activation=act,
        next_token_entropy=[float(x) for x in ent], next_token_top1=top1, reconstruction_max_abs_err=err,
        is_pos0_sink=st["is_pos0_sink"], pos0_to_body_peak_ratio=st["pos0_to_body_peak_ratio"],
        body_peak_pos=st["body_peak_pos"], body_peak_val=st["body_peak_val"], gate_crest=st["gate_crest"],
        up_crest=st["up_crest"], selectivity_log2=st["selectivity_log2"],
        channel_selectivity=st["channel_selectivity"], neg_lobe_energy_share=st["neg_lobe_energy_share"],
        dual_pole_body_balance=st["dual_pole_body_balance"], upstream_gate=ug, upstream_up=uu, downstream=dn,
        unembed_meter=meter, caveat=caveat, freeze_gate_loss_frac=st["freeze_gate_loss_frac"],
        freeze_up_loss_frac=st["freeze_up_loss_frac"], span=int(span), k=int(k), max_tokens=int(max_tokens),
        dtype=str(h.dtype).replace("torch.", ""),
    )
