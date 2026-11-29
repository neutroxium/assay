"""Causal tests on single neurons: ablation against random same-layer controls, dose steering.

All functions take a ``ModelHandle`` and are pure apart from the forward passes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from assay.core.hooks import Intervention, NeuronRef, intervene, record
from assay.core.stats import empirical_p_upper

__all__ = ["token_losses", "mean_loss", "AblationResult", "firing_mask", "ablation_test", "k_fire",
           "own_top_k_positions", "steer", "next_token_top"]


def token_losses(h, texts: Sequence[str] | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token next-token cross-entropy ``[B, T-1]`` and its validity mask."""
    batch = h.model_inputs(texts)
    with torch.no_grad():
        logits = h.model(**batch).logits.float()
    ids = batch["input_ids"]
    mask = batch["attention_mask"].bool()
    lp = torch.log_softmax(logits[:, :-1], dim=-1)
    nll = -lp.gather(-1, ids[:, 1:, None])[..., 0]
    valid = mask[:, 1:] & mask[:, :-1]
    return nll * valid, valid


def mean_loss(h, texts) -> float:
    nll, valid = token_losses(h, texts)
    return float(nll.sum() / valid.sum().clamp(min=1))


@dataclass
class AblationResult:
    layer: int
    neuron: int
    mode: str
    base_loss: float
    delta: float  # loss(ablated target) - base_loss
    control_deltas: list[float]
    control_neurons: list[int]
    rank: int  # 1 = target has the largest effect
    p: float  # (number of controls with effect >= target - 1e-12, + 1) / (n_controls + 1)
    focus_mode: str | None = None  # "own_top_k": every neuron scored at its own top-K firing positions
    k_fire: int | None = None  # K of the own-top-K statistic
    n_focus_target: int | None = None  # positions actually used for the target (<= k_fire)

    @property
    def n_controls(self) -> int:
        return len(self.control_deltas)


def _ablation(layer: int, neuron: int, mode: str, means: np.ndarray | None) -> Intervention:
    if mode == "zero":
        return Intervention(layer, neuron, "mul", 0.0)
    if mode == "mean":
        return Intervention(layer, neuron, "clamp", float(means[neuron]))
    raise ValueError(f"mode must be 'mean' or 'zero', got {mode!r}")


def _next_logprobs(h, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    batch = h.model_inputs(list(texts))
    with torch.no_grad():
        lp = torch.log_softmax(h.model(**batch).logits.float(), -1)
    return lp, batch["attention_mask"].bool()


def firing_mask(h, texts: Sequence[str], layer: int, neuron: int, sign: int, threshold: float) -> torch.Tensor:
    """bool [B, T]: positions where the pole fires (``sign * a >= threshold``), first token excluded."""
    acts = record(h, list(texts), layers=[layer])
    m = acts["mask"].clone()
    m[torch.arange(len(m)), m.float().argmax(1)] = False
    return m & ((acts[layer][..., neuron] * sign) >= threshold)


def ablation_test(
    h,
    texts: Sequence[str] | str,
    layer: int,
    neuron: int,
    n_controls: int = 19,
    mode: str = "mean",
    seed: int = 0,
    means: np.ndarray | None = None,
    metric: str = "loss",
    focus: torch.Tensor | None = None,
    focus_mode: str | None = None,
    sign: int = 1,
    control_pool: Sequence[int] | None = None,
    active_q99_min: float = 0.0,
) -> AblationResult:
    """Does ablating ``neuron`` change the model more than ablating random same-layer neurons?

    ``mode="mean"`` (default) replaces the activation
    with its mean over ``texts`` unless ``means`` (e.g. ``store.mean(layer)``) is given;
    ``"zero"`` multiplies by 0.

    ``metric="loss"``: change in mean next-token loss (signed). ``metric="kl"``: KL(base || ablated) of the
    next-token distribution (always >= 0), the E1 protocol's measure. ``focus``: optional bool [B, T] mask
    (e.g. ``firing_mask``) restricting the average to the positions where the pole fires; controls are
    scored on the same positions. Averaging over every token dilutes a single neuron's effect: on real
    Qwen3-0.6B the all-token loss change was ~1e-4 for both target and controls.

    ``focus_mode="own_top_k"`` (with ``metric="kl"``) is the exchangeable null of the v0.3 rulings: scoring random
    controls at the *target's* firing positions is not exchangeable under H0 (a sparse control sits near its mean
    there, so any active target ranks first by construction). Instead every neuron ``m`` (target and controls alike)
    is scored at its **own** top-``K_fire`` body positions (first real token and positions without a next token
    excluded), ranked by ``sign * (a_m(t) - c_m)`` over strictly positive deviations, where ``c_m`` is the value the
    ablation clamps to (the mean for ``mode="mean"``, 0 for ``"zero"``); ``T(m)`` is the mean
    ``KL(P_clean || P_ablated)`` there (0.0 when no position deviates), and
    ``K_fire = max(5, min(64, ceil(0.01 * |B_valid|)))``. Controls come uniformly from ``control_pool`` (default:
    the layer's neurons with 99th-percentile ``|a| > active_q99_min`` on these texts, excluding the target).

    p = ``(1 + #controls with effect >= target - 1e-12) / (n_controls + 1)`` (:func:`assay.core.stats.empirical_p_upper`,
    which also refuses non-finite effects); with 19 controls the minimum is 0.05.
    """
    if isinstance(texts, str):
        texts = [texts]
    if not (0 <= int(layer) < h.n_layers and 0 <= int(neuron) < h.d_mlp):
        raise IndexError(f"L{layer} N{neuron} out of range (n_layers={h.n_layers}, d_mlp={h.d_mlp})")
    if metric not in ("loss", "kl"):
        raise ValueError("metric must be 'loss' or 'kl'")
    if focus_mode not in (None, "own_top_k"):
        raise ValueError("focus_mode must be None or 'own_top_k'")
    if focus_mode is not None:
        if focus is not None:
            raise ValueError("give focus or focus_mode, not both")
        if metric != "kl":
            raise ValueError("focus_mode='own_top_k' scores KL(P_clean || P_ablated): use metric='kl'")
        return _own_top_k_test(h, list(texts), layer, neuron, n_controls, mode, seed, means, sign, control_pool,
                               active_q99_min)
    if mode == "mean" and means is None:
        acts = record(h, texts, layers=[layer])
        a, m = acts[layer], acts["mask"]
        means = (a[m].mean(0)).numpy()
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(h.d_mlp), [neuron])
    controls = rng.choice(pool, size=min(n_controls, len(pool)), replace=False).tolist()

    if metric == "loss" and focus is None:
        base = mean_loss(h, texts)

        def effect(n: int) -> float:
            with intervene(h, _ablation(layer, n, mode, means)):
                return mean_loss(h, texts) - base
    else:
        base_lp, valid = _next_logprobs(h, texts)
        sel = valid if focus is None else (valid & focus.to(valid.device))
        if not bool(sel.any()):
            raise ValueError("focus selects no positions (the pole never fires on these texts)")
        if metric == "loss":
            batch = h.model_inputs(list(texts))
            ids = batch["input_ids"]
            nxt = torch.zeros_like(ids)
            nxt[:, :-1] = ids[:, 1:]
            sel = sel.clone()
            sel[:, -1] = False
            sel &= torch.roll(valid, -1, 1)  # position t predicts t+1, which must exist
            if not bool(sel.any()):
                raise ValueError("focus selects no position that has a next token to predict")
        base_loss = float((-base_lp.gather(-1, nxt[..., None])[..., 0])[sel].mean()) if metric == "loss" else 0.0

        def effect(n: int) -> float:
            with intervene(h, _ablation(layer, n, mode, means)):
                lp, _ = _next_logprobs(h, texts)
            if metric == "kl":
                return float((base_lp.exp() * (base_lp - lp)).sum(-1)[sel].mean())
            return float((-lp.gather(-1, nxt[..., None])[..., 0])[sel].mean()) - base_loss

        base = base_loss if metric == "loss" else float("nan")  # no loss baseline is computed for KL

    d_target = effect(neuron)
    d_controls = [effect(int(c)) for c in controls]
    rank, p = empirical_p_upper(d_target, d_controls)
    return AblationResult(
        layer=layer, neuron=neuron, mode=mode, base_loss=base, delta=d_target,
        control_deltas=d_controls, control_neurons=[int(c) for c in controls], rank=rank, p=p,
    )


def k_fire(n_valid: int) -> int:
    """``K_fire = max(5, min(64, ceil(0.01 * n_valid)))`` positions per neuron for the own-top-K statistic."""
    return max(5, min(64, math.ceil(0.01 * int(n_valid))))


def own_top_k_positions(dev: torch.Tensor, body: torch.Tensor, k: int) -> torch.Tensor:
    """bool mask of the (at most) ``k`` body positions with the largest strictly positive ``dev`` (signed deviation)."""
    flat = torch.where(body, dev, torch.full_like(dev, -float("inf"))).flatten()
    n = min(int(k), int((flat > 0).sum()))
    out = torch.zeros(flat.numel(), dtype=torch.bool)
    if n > 0:
        out[flat.topk(n).indices] = True
    return out.view(dev.shape)


_KL_ROW_CHUNK = 16  # rows unembedded at a time: 16 x 151,936 x 4 B ~ 9.7 MB per log-prob block on Qwen3


class _StopAtHead(Exception):
    """Raised by the final-layer capture hook so the forward never reaches the unembedding."""


def _final_hidden(h, batch: dict, sel: torch.Tensor | None, ivs: Sequence) -> torch.Tensor:
    """The final decoder layer's output (before the final norm), under ``ivs``; ``hs[sel]`` when ``sel`` is given.

    The forward exits at the last decoder layer, so the ``[B, T, V]`` logits are never materialised (same capture as
    ``interactions._sel_logits``; the hook is registered after the intervention hooks and sees their edited output).
    """
    if h.adapter.loop_steps > 1:
        raise ValueError(f"single-pass causal instruments do not support looped models (loop_steps={h.adapter.loop_steps})")
    got: dict[str, torch.Tensor] = {}

    def head(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        got["hs"] = hs if sel is None else hs[sel.to(hs.device)]
        raise _StopAtHead

    with intervene(h, list(ivs)), torch.no_grad():
        hd = h.adapter.layer(h.n_layers - 1).register_forward_hook(head)
        try:
            try:
                h.model(**batch, use_cache=False)
            except _StopAtHead:
                pass
        finally:
            hd.remove()
    return got["hs"]


def _row_logprobs(h, hs: torch.Tensor) -> torch.Tensor:
    """``log_softmax(unembed(hs))`` for ``hs [N, d]``; half precision upcast to float32, float32/64 kept."""
    with torch.no_grad():
        lg = h.adapter.unembed(hs)
    lg = lg.float() if lg.dtype in (torch.float16, torch.bfloat16) else lg
    return torch.log_softmax(lg, -1)


def _kl_rows(h, hs_clean: torch.Tensor, hs_abl: torch.Tensor) -> torch.Tensor:
    """Per-row ``KL(P_clean || P_ablated)`` from final hidden states, ``_KL_ROW_CHUNK`` rows at a time (CPU)."""
    out = []
    for i in range(0, hs_clean.shape[0], _KL_ROW_CHUNK):
        lp_c = _row_logprobs(h, hs_clean[i:i + _KL_ROW_CHUNK])
        lp_a = _row_logprobs(h, hs_abl[i:i + _KL_ROW_CHUNK])
        out.append((lp_c.exp() * (lp_c - lp_a)).sum(-1).detach().cpu())
    return torch.cat(out) if out else torch.zeros(0)


def _own_top_k_test(h, texts, layer, neuron, n_controls, mode, seed, means, sign, control_pool, active_q99_min):
    acts = record(h, texts, layers=[layer])
    a, m = acts[layer].double(), acts["mask"]
    if mode == "mean" and means is None:
        means = a[m].mean(0).numpy()
    ref = (torch.as_tensor(np.asarray(means), dtype=torch.float64) if mode == "mean"
           else torch.zeros(a.shape[-1], dtype=torch.float64))
    batch = h.model_inputs(list(texts))
    valid = batch["attention_mask"].bool()
    # Memory: the full [B, T, V] clean and ablated log-probs were ~3.6 GiB each on
    # Qwen3 (60 x 106 x 151,936). Only the clean final hidden states [B, T, d] are kept; each neuron's ablated
    # forward is cut at the last decoder layer and sliced to that neuron's own K_fire positions, and both sides are
    # unembedded _KL_ROW_CHUNK rows at a time. Same batch (same padding), same per-row arithmetic: the KL values
    # equal the full-logit path's (tests/analysis/test_causal_sliced.py, float64, 1e-12).
    hs_clean = _final_hidden(h, batch, None, [])
    body = m.clone()
    body[torch.arange(len(body)), body.float().argmax(1)] = False  # r >= 1: the first real token is excluded
    v = valid.to(body.device)
    body &= v
    body[:, -1] = False
    body &= torch.roll(v, -1, 1)  # ... and the position must have a next token
    n_valid = int(body.sum())
    if n_valid == 0:
        raise ValueError("no body positions with a next token (texts too short)")
    k = k_fire(n_valid)
    s = 1 if int(sign) >= 0 else -1
    if control_pool is None:
        q99 = torch.quantile(a[m].abs(), 0.99, dim=0) if int(m.sum()) > 1 else a[m].abs().max(0).values
        pool = np.flatnonzero((q99 > float(active_q99_min)).numpy())
    else:
        pool = np.asarray(sorted({int(c) for c in control_pool}), dtype=int)
    pool = np.setdiff1d(pool, [neuron])
    if len(pool) == 0:
        raise ValueError("the control pool is empty")
    rng = np.random.default_rng(seed)
    controls = rng.choice(pool, size=min(n_controls, len(pool)), replace=False).tolist()

    def stat(n: int) -> tuple[float, int]:
        f = own_top_k_positions(s * (a[..., n] - ref[n]), body, k)
        if not bool(f.any()):
            return 0.0, 0
        hs_abl = _final_hidden(h, batch, f, [_ablation(layer, n, mode, means)])
        kl = _kl_rows(h, hs_clean[f.to(hs_clean.device)], hs_abl)
        return float(kl.clamp_min(0.0).mean()), int(f.sum())

    d_target, n_t = stat(neuron)
    d_controls = [stat(int(c))[0] for c in controls]
    rank, p = empirical_p_upper(d_target, d_controls)
    return AblationResult(
        layer=layer, neuron=neuron, mode=mode, base_loss=float("nan"), delta=d_target,
        control_deltas=d_controls, control_neurons=[int(c) for c in controls], rank=rank, p=p,
        focus_mode="own_top_k", k_fire=k, n_focus_target=n_t,
    )


def next_token_top(h, prompt: str, k: int = 10) -> list[tuple[str, float]]:
    """Top-k next tokens and probabilities after ``prompt`` (respects active interventions)."""
    batch = h.model_inputs([prompt])
    n_tok = int(batch["attention_mask"][0].sum())
    if n_tok < 1:
        raise ValueError("prompt tokenized to 0 tokens")
    with torch.no_grad():
        logits = h.model(**batch).logits[0].float()
    last = n_tok - 1
    probs = torch.softmax(logits[last], -1)
    p, idx = probs.topk(k)
    tok = h.tokenizer
    return [(tok.decode([int(i)]), float(v)) for v, i in zip(p, idx)]


def steer(
    h,
    prompt: str,
    ref: NeuronRef | str,
    doses: Sequence[float] = (-1.0, 0.0, 1.0),
    max_new_tokens: int = 32,
    k: int = 10,
) -> list[dict]:
    """Generate under add-doses (median-residual-norm units) of one neuron.

    The dose is signed by the pole: for a ``-`` pole, dose +1 pushes the activation negative.
    Returns one dict per dose with the continuation and the next-token top-k.
    """
    ref = NeuronRef.parse(ref) if isinstance(ref, str) else ref
    out = []
    for d in doses:
        iv = Intervention(ref.layer, ref.neuron, "add", d * ref.sign)
        ctx = intervene(h, iv) if d != 0 else nullcontext()
        with ctx:
            text = h.generate(prompt, max_new_tokens=max_new_tokens)[0]
            top = next_token_top(h, prompt, k)
        out.append({"dose": d, "text": text, "top": top})
    return out

