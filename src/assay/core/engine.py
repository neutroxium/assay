"""Shared forward engine: prefix-cached, condition-batched forwards that unembed only the scored positions.

Every null-calibrated test compares one edit against many controls on the same batch. Three accelerations make
`audit` and `phase` fast without changing the numbers beyond float rounding:

* :func:`prefix_layer_cache` / :func:`patched_prefix`: decoder layers below the first edited layer see no edit, so
  their output is computed once and replayed (those layers become pass-throughs) while Hugging Face still builds the
  masks and position embeddings;
* :class:`ConditionRunner`: ``K`` conditions (default 8) run as one ``[K * B, T]`` batch, each adding its own raw
  activation shift at the ``down_proj`` input of the edited layers;
* :func:`forward_selected_hidden`: the forward stops after the last decoder layer and keeps only the hidden rows of
  the scored positions (``[K, N_sel, d_model]``); final norm + ``lm_head`` then run ``chunk_rows`` rows at a time
  (:data:`UNEMBED_ROW_CHUNK`, default 64) inside :meth:`ConditionRunner.score_kl_loss` and
  :meth:`ConditionRunner.score_prompt_stats`, so neither ``[B, T, V]`` nor ``[K, N_sel, V]`` logits are built.

A condition is ``{layer: delta [d_mlp]}``, the raw activation shift added on every token. :func:`intervention_delta`
builds it from an ``add`` :class:`~assay.core.hooks.Intervention` with exactly the arithmetic of
:func:`~assay.core.hooks.intervene`, so the shift reaching ``down_proj`` is bit-identical; only the batching and the
chunked unembedding can move the logits, by float rounding.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

from .hooks import Intervention, _prepare, suspended
from .model import ModelHandle

__all__ = [
    "ConditionRunner",
    "prefix_layer_cache",
    "patched_prefix",
    "forward_selected",
    "forward_selected_hidden",
    "unembed_rows",
    "entropy_rows",
    "UNEMBED_ROW_CHUNK",
    "intervention_delta",
    "next_token_sel",
    "last_token_sel",
    "next_ids",
    "kl_rows",
    "jensen_shannon_rows",
    "tv_distance_rows",
    "topk_overlap_rows",
    "rank_shift_rows",
    "top1_flip_rows",
    "resolve_deadline",
    "check_deadline",
]


UNEMBED_ROW_CHUNK = 64
"""Default rows per unembedding chunk: ``64 * V * 4`` bytes of float32 logits (about 39 MB at Qwen3's 151,936)."""


class _StopAtHead(Exception):
    """Internal early exit: the final decoder layer's output has been captured."""


class _StopAtLayer(Exception):
    """Internal early exit: the prefix layer's output has been captured."""


def _hp(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _clone_out(o: Any) -> Any:
    if isinstance(o, tuple):
        return tuple(x.detach().clone() if torch.is_tensor(x) else x for x in o)
    return o.detach().clone()


def _tile_out(o: Any, reps: int) -> Any:
    """Repeat a cached layer output ``reps`` times along the batch (condition-major, like ``ids.repeat(reps, 1)``)."""
    def tile(x: Any) -> Any:
        if not torch.is_tensor(x) or reps == 1:
            return x
        return x.repeat(reps, *([1] * (x.dim() - 1)))

    if isinstance(o, tuple):
        return (tile(o[0]),) + tuple(o[1:])
    return tile(o)


# ============================================================================ selections
def next_token_sel(mask: torch.Tensor) -> torch.Tensor:
    """bool ``[B, T]``: real positions whose next position is also real (they predict a token)."""
    valid = mask.bool().cpu()
    sel = valid.clone()
    sel[:, -1] = False
    sel &= torch.roll(valid, -1, 1)
    return sel


def last_token_sel(mask: torch.Tensor) -> torch.Tensor:
    """bool ``[B, T]``: the last real position of each (right-padded) row."""
    valid = mask.bool().cpu()
    sel = torch.zeros_like(valid)
    sel[torch.arange(valid.shape[0]), valid.long().sum(1) - 1] = True
    return sel


def next_ids(batch: dict, sel: torch.Tensor) -> torch.Tensor:
    """The token each ``sel`` position predicts (``input_ids`` shifted by one), flattened like ``x[sel]``."""
    ids = batch["input_ids"].cpu()
    nxt = torch.zeros_like(ids)
    nxt[:, :-1] = ids[:, 1:]
    return nxt[sel]


def kl_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-row ``KL(P || Q)`` from log-probs ``[..., V]`` (clamped at 0)."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1).clamp_min(0.0)


def jensen_shannon_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-row Jensen-Shannon divergence (nats, in ``[0, ln 2]``) from log-probs ``[..., V]``.

    Computed in log-space via ``log M = logaddexp(lp_p, lp_q) - ln 2`` and NaN-safe on ``-inf`` entries (zero-mass
    events contribute ``0``).
    """
    if lp_p.shape != lp_q.shape:
        raise ValueError(f"lp_p and lp_q shapes differ: {tuple(lp_p.shape)} vs {tuple(lp_q.shape)}")
    lp_m = torch.logaddexp(lp_p, lp_q) - math.log(2.0)
    p, q = lp_p.exp(), lp_q.exp()
    z = torch.zeros_like(lp_p)
    kl_pm = torch.where(p > 0, p * (lp_p - lp_m), z).sum(-1)
    kl_qm = torch.where(q > 0, q * (lp_q - lp_m), z).sum(-1)
    return (0.5 * (kl_pm + kl_qm)).clamp(0.0, math.log(2.0))


def tv_distance_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-row total variation distance ``0.5 * ||P - Q||_1`` (in ``[0, 1]``) from log-probs ``[..., V]``."""
    if lp_p.shape != lp_q.shape:
        raise ValueError(f"lp_p and lp_q shapes differ: {tuple(lp_p.shape)} vs {tuple(lp_q.shape)}")
    return (0.5 * (lp_p.exp() - lp_q.exp()).abs().sum(-1)).clamp(0.0, 1.0)


def topk_overlap_rows(lp_p: torch.Tensor, lp_q: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Per-row Jaccard overlap ``|top_k(P) & top_k(Q)| / |top_k(P) | top_k(Q)|`` in ``[0, 1]``."""
    if lp_p.shape != lp_q.shape:
        raise ValueError(f"lp_p and lp_q shapes differ: {tuple(lp_p.shape)} vs {tuple(lp_q.shape)}")
    if lp_p.dim() < 1:
        raise ValueError("lp_p and lp_q must have at least 1 dimension")
    V = int(lp_p.shape[-1])
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= V:
        raise ValueError(f"k must be an integer in [1, {V}], got {k!r}")
    ip = lp_p.topk(k, dim=-1).indices
    iq = lp_q.topk(k, dim=-1).indices
    if k <= 128:
        inter = (ip.unsqueeze(-1) == iq.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    else:
        lead = lp_p.shape[:-1]
        mp = torch.zeros((*lead, V), dtype=torch.bool, device=lp_p.device)
        mq = torch.zeros((*lead, V), dtype=torch.bool, device=lp_q.device)
        mp.scatter_(-1, ip, True)
        mq.scatter_(-1, iq, True)
        inter = (mp & mq).sum(dim=-1)
    union = (2 * k - inter).to(torch.float64)
    out_dtype = lp_p.dtype if lp_p.dtype in (torch.float32, torch.float64) else torch.float32
    return (inter.to(torch.float64) / union).to(out_dtype)


def rank_shift_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-row 0-based rank of ``P``'s greedy top-1 token inside ``Q`` (using ``argmax`` tie-breaking).

    ``0`` means ``P``'s top-1 token remains ``Q``'s greedy top-1; ``r > 0`` means ``r`` tokens outrank it in ``Q``.
    Therefore ``rank_shift_rows(lp_p, lp_q) > 0`` is identical to :func:`top1_flip_rows`.
    """
    if lp_p.shape != lp_q.shape:
        raise ValueError(f"lp_p and lp_q shapes differ: {tuple(lp_p.shape)} vs {tuple(lp_q.shape)}")
    if lp_p.dim() < 1:
        raise ValueError("lp_p and lp_q must have at least 1 dimension")
    V = int(lp_p.shape[-1])
    top1_p = lp_p.argmax(dim=-1)  # [...]
    q_at_p = lp_q.gather(-1, top1_p.unsqueeze(-1))  # [..., 1]
    vocab_idx = torch.arange(V, device=lp_q.device, dtype=torch.long)
    strictly_better = lp_q > q_at_p
    tied_earlier = (lp_q == q_at_p) & (vocab_idx < top1_p.unsqueeze(-1))
    return (strictly_better | tied_earlier).sum(dim=-1)


def top1_flip_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-row boolean indicator of whether greedy top-1 differs between ``P`` and ``Q``."""
    if lp_p.shape != lp_q.shape:
        raise ValueError(f"lp_p and lp_q shapes differ: {tuple(lp_p.shape)} vs {tuple(lp_q.shape)}")
    if lp_p.dim() < 1:
        raise ValueError("lp_p and lp_q must have at least 1 dimension")
    return lp_p.argmax(dim=-1) != lp_q.argmax(dim=-1)


# ============================================================================ deadlines
def resolve_deadline(deadline_s: float | None) -> float | None:
    """Absolute ``time.monotonic()`` deadline ``deadline_s`` seconds from now (``None``: no deadline)."""
    if deadline_s is None:
        return None
    d = float(deadline_s)
    if not (math.isfinite(d) and d > 0):
        raise ValueError("deadline_s must be a positive finite number of seconds, or None")
    return time.monotonic() + d


def check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("the run went past its time budget (deadline_s); use fewer doses, controls or passages")


# ============================================================================ prefix cache
def prefix_layer_cache(h: ModelHandle, batch: Any, min_layer: int) -> Any:
    """Clean (hook-free) output of decoder layer ``min_layer - 1`` on ``batch``: a clone of what the layer returned.

    The forward pass stops right after that layer. ``min_layer`` must be >= 1 (layer 0 has no prefix to cache).
    """
    if h.adapter.loop_steps > 1:
        raise ValueError(f"prefix_layer_cache is not valid for looped models (loop_steps={h.adapter.loop_steps})")
    if not 1 <= int(min_layer) < h.n_layers:
        raise ValueError(f"min_layer must lie in [1, {h.n_layers}), got {min_layer}")
    inputs = h.model_inputs(batch)
    got: dict[str, Any] = {}

    def hook(module, args, output):
        got["out"] = _clone_out(output)
        raise _StopAtLayer

    hd = h.adapter.layer(int(min_layer) - 1).register_forward_hook(hook)
    try:
        with suspended(h), torch.no_grad():
            try:
                h.model(**inputs, use_cache=False)
            except _StopAtLayer:
                pass
    finally:
        hd.remove()
    return got["out"]


@contextmanager
def patched_prefix(h: ModelHandle, cached: Any, min_layer: int, reps: int = 1) -> Iterator[None]:
    """Replay ``cached`` (the output of layer ``min_layer - 1``) instead of computing layers ``0 .. min_layer - 1``.

    Layers below ``min_layer - 1`` become zero-FLOP pass-throughs; every ``.forward`` is restored in ``finally``.
    """
    tiled = _tile_out(cached, reps)
    mods = [h.adapter.layer(i) for i in range(int(min_layer))]
    saved = [(m, m.__dict__.get("forward")) for m in mods]

    def passthrough(*args, **kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        if isinstance(cached, tuple):
            return (x,) + (None,) * (len(cached) - 1)
        return x

    def replay(*args, **kwargs):
        return tiled

    try:
        for i, m in enumerate(mods):
            m.forward = replay if i == len(mods) - 1 else passthrough
        yield
    finally:
        for m, f in saved:
            if f is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = f


def _resolve_ut_step(h: ModelHandle, ut_step: int | None) -> int:
    steps = h.adapter.loop_steps
    if ut_step is None:
        return steps
    if isinstance(ut_step, bool) or not isinstance(ut_step, int) or not 1 <= ut_step <= steps:
        raise ValueError(f"ut_step must be an integer in 1..{steps} (or None), got {ut_step!r}")
    return int(ut_step)


# ============================================================================ selected-position forward
def forward_selected_hidden(
    h: ModelHandle,
    inputs: dict,
    sel: torch.Tensor,
    *,
    deltas: dict[int, torch.Tensor] | None = None,
    reps: int = 1,
    cached: Any = None,
    min_layer: int | None = None,
    capture_layer: int | None = None,
    ut_step: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """One hook-isolated forward on ``inputs`` repeated ``reps`` times, stopped after the final decoder layer.

    ``deltas[L]``: ``[reps, d_mlp]`` raw activation shifts, condition ``k`` added to rows ``k * B .. (k + 1) * B - 1``
    at the ``down_proj`` input of layer ``L``. ``cached`` / ``min_layer``: replay a prefix cache (see
    :func:`patched_prefix`). ``capture_layer``: also return a clone of that layer's output (for building a cache).
    ``ut_step`` (1-based): on looped models (``h.adapter.loop_steps > 1``), capture after that recurrent pass (default:
    the final pass ``loop_steps``).
    Returns (``[reps, N_sel, d_model]`` final-layer hidden states at the ``sel`` positions, before the final norm, in
    the model's dtype on the model's device; the captured output or None). No ``[reps, N_sel, V]`` logits are built
    here: unembed them with :func:`unembed_rows`, or stream them through :class:`ConditionRunner`'s chunked scorers.
    Other assay hooks are suspended, so outer interventions never leak in.
    """
    target_pass = _resolve_ut_step(h, ut_step)
    if h.adapter.loop_steps > 1 and (cached is not None or capture_layer is not None):
        raise ValueError(f"prefix caching is not valid for looped models (loop_steps={h.adapter.loop_steps})")
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    B = ids.shape[0]
    kw: dict[str, Any] = {"input_ids": ids.repeat(reps, 1), "attention_mask": mask.repeat(reps, 1)}
    if inputs.get("position_ids") is not None:
        kw["position_ids"] = inputs["position_ids"].repeat(reps, 1)
    sel_rep = sel.to(ids.device).repeat(reps, 1)
    n_sel = int(sel.sum())
    got: dict[str, Any] = {}
    seen_passes = 0
    handles = []

    def mk_delta(d: torch.Tensor):
        def pre(module, args):
            x = args[0]
            dd = d.to(dtype=x.dtype, device=x.device)
            xv = x.clone().view(reps, B, x.shape[-2], x.shape[-1])
            xv = xv + dd[:, None, None, :]
            return (xv.reshape(reps * B, x.shape[-2], x.shape[-1]),) + tuple(args[1:])

        return pre

    def cap(module, args, output):
        got["cap"] = _clone_out(output)

    def head(module, args, output):
        nonlocal seen_passes
        seen_passes += 1
        if seen_passes < target_pass:
            return
        hs = output[0] if isinstance(output, tuple) else output
        got["hs"] = hs[sel_rep].detach()
        raise _StopAtHead

    try:
        for L, d in (deltas or {}).items():
            handles.append(h.adapter.down_proj(L).register_forward_pre_hook(mk_delta(d), prepend=True))
        if capture_layer is not None:
            handles.append(h.adapter.layer(capture_layer).register_forward_hook(cap))
        handles.append(h.adapter.layer(h.n_layers - 1).register_forward_hook(head))
        ctx = patched_prefix(h, cached, min_layer, reps) if cached is not None else nullcontext()
        with suspended(h), torch.no_grad(), ctx:
            try:
                h.model(**kw, use_cache=False)
            except _StopAtHead:
                pass
    finally:
        for hd in handles:
            hd.remove()
    if "hs" not in got:
        raise RuntimeError(f"final decoder layer ran {seen_passes} pass(es), fewer than requested ut_step={target_pass}")
    hs = got["hs"]
    return hs.view(reps, n_sel, hs.shape[-1]), got.get("cap")


def unembed_rows(h: ModelHandle, hs: torch.Tensor) -> torch.Tensor:
    """Final norm + ``lm_head`` on final-layer hidden rows ``[..., d_model]``: logits ``[..., V]`` on the CPU, half
    precision upcast to float32 (the convention of every assay KL)."""
    with suspended(h), torch.no_grad():
        return _hp(h.adapter.unembed(hs).detach()).cpu()


def forward_selected(
    h: ModelHandle,
    inputs: dict,
    sel: torch.Tensor,
    *,
    deltas: dict[int, torch.Tensor] | None = None,
    reps: int = 1,
    cached: Any = None,
    min_layer: int | None = None,
    capture_layer: int | None = None,
    ut_step: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """:func:`forward_selected_hidden`, then every selected row unembedded at once.

    Returns (``[reps, N_sel, V]`` logits, model precision with half upcast to float32, CPU; the captured output or
    None). This materialises ``reps * N_sel * V`` floats; scoring code streams rows through :class:`ConditionRunner`
    instead (peak about ``2 * chunk_rows * V``).
    """
    hs, capt = forward_selected_hidden(h, inputs, sel, deltas=deltas, reps=reps, cached=cached, min_layer=min_layer,
                                       capture_layer=capture_layer, ut_step=ut_step)
    return unembed_rows(h, hs), capt


def intervention_delta(h: ModelHandle, iv: Intervention) -> torch.Tensor:
    """The dense raw activation shift ``[d_mlp]`` (model dtype, CPU) that an ``add`` Intervention applies.

    Same arithmetic as :func:`~assay.core.hooks.intervene` (values cast to the model dtype, then times the dose unit
    for ``units="resid"``), so a :class:`ConditionRunner` condition built from it adds exactly what the hook adds.
    Duplicate neurons keep the last value, as the hook's indexed assignment does. Position-gated edits are refused.
    """
    if iv.mode != "add":
        raise ValueError(f"only 'add' interventions are a fixed activation shift, got mode {iv.mode!r}")
    if iv.positions is not None:
        raise ValueError("position-gated interventions are not a condition on every token")
    prep = _prepare(h, iv, None)
    out = torch.zeros(h.d_mlp, dtype=prep.vals.dtype, device=prep.vals.device)
    out[prep.idx] = prep.vals
    return out.cpu()


def _check_chunk_rows(chunk_rows: Any) -> int:
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError(f"chunk_rows must be an integer >= 1, got {chunk_rows!r}")
    return int(chunk_rows)


def entropy_rows(lp: torch.Tensor) -> torch.Tensor:
    """Per-row Shannon entropy (nats) from log-probs ``[..., V]``, NaN-safe: ``0 * log 0`` counts as 0."""
    p = lp.exp()
    return -torch.where(p > 0, p * lp, torch.zeros_like(lp)).sum(-1)


class ConditionRunner:
    """Clean and steered selected-position scores on one batch, ``K`` conditions per forward, prefix-cached.

    A condition is ``{layer: raw activation shift [d_mlp]}`` added at that layer's ``down_proj`` input on every
    token. Give the edited ``layers`` (the cache stops below the lowest) or ``min_layer`` directly. With
    ``min_layer == 0`` there is no prefix to cache, and conditions still share batched forwards.

    Each forward keeps only final-layer hidden rows (``[K, N_sel, d_model]``). Logits are built ``chunk_rows`` rows at
    a time inside :meth:`score_kl_loss` and :meth:`score_prompt_stats`, so the transient logits stay near
    ``2 * chunk_rows * V`` floats (one clean and one steered chunk) whatever ``condition_batch_size`` and ``N_sel``.
    Per-row values go into ``[N_sel]`` vectors that are averaged once, as in the whole-matrix computation, so scores
    do not depend on ``chunk_rows`` beyond the float rounding of the matmul. ``clean_hs`` holds the unedited
    ``[N_sel, d_model]`` rows; :attr:`clean` unembeds them on first use (``[N_sel, V]``) for callers that need full
    logits; ``n_passes`` counts model forwards.
    """

    def __init__(
        self,
        h: ModelHandle,
        batch: Any,
        sel: torch.Tensor,
        layers: Sequence[int] | None = None,
        *,
        min_layer: int | None = None,
        condition_batch_size: int = 8,
        use_prefix_cache: bool = True,
        deadline: float | None = None,
        chunk_rows: int = UNEMBED_ROW_CHUNK,
    ):
        if isinstance(condition_batch_size, bool) or not isinstance(condition_batch_size, int) \
                or condition_batch_size < 1:
            raise ValueError("condition_batch_size must be an integer >= 1")
        if min_layer is None:
            ls = sorted({int(l) for l in (layers or ())})
            min_layer = ls[0] if ls else 0
        if not 0 <= int(min_layer) < h.n_layers:
            raise ValueError(f"min_layer must lie in [0, {h.n_layers}), got {min_layer}")
        self.h = h
        self.deadline = deadline  # time.monotonic() value; checked before every condition batch
        self.chunk_rows = _check_chunk_rows(chunk_rows)
        self.inputs = h.model_inputs(batch)
        self.sel = sel.bool().cpu()
        if not bool(self.sel.any()):
            raise ValueError("no positions selected to score")
        self.K = int(condition_batch_size)
        self.min_layer = int(min_layer)
        self.n_sel = int(self.sel.sum())
        cache_layer = (self.min_layer - 1
                       if use_prefix_cache and self.min_layer >= 1 and h.adapter.loop_steps == 1 else None)
        hs, self.cached = forward_selected_hidden(h, self.inputs, self.sel, capture_layer=cache_layer)
        self.clean_hs = hs[0]
        self._clean: torch.Tensor | None = None
        self.n_passes = 1

    @property
    def clean(self) -> torch.Tensor:
        """Unedited ``[N_sel, V]`` logits (built once, on first access)."""
        if self._clean is None:
            self._clean = unembed_rows(self.h, self.clean_hs)
        return self._clean

    # ------------------------------------------------------------------ forwards
    def run_hidden(self, conditions: Sequence[dict[int, torch.Tensor]]) -> Iterator[torch.Tensor]:
        """Yield one ``[k, N_sel, d_model]`` block of final hidden rows per batched forward (``k <= K``), in order."""
        h = self.h
        p = next(h.model.parameters())
        for c0 in range(0, len(conditions), self.K):
            check_deadline(self.deadline)
            chunk = conditions[c0: c0 + self.K]
            k = len(chunk)
            layers = sorted({int(L) for c in chunk for L in c})
            deltas = {}
            for L in layers:
                rows = [c[L].to(dtype=p.dtype) if L in c else torch.zeros(h.d_mlp, dtype=p.dtype) for c in chunk]
                deltas[L] = torch.stack([r.cpu() for r in rows]).to(p.device)
            use_cache = self.cached is not None and (not layers or layers[0] >= self.min_layer)
            hs, _ = forward_selected_hidden(h, self.inputs, self.sel, deltas=deltas, reps=k,
                                            cached=self.cached if use_cache else None, min_layer=self.min_layer)
            self.n_passes += 1
            yield hs

    def run(self, conditions: Sequence[dict[int, torch.Tensor]]) -> Iterator[torch.Tensor]:
        """Yield full ``[N_sel, V]`` logits for each condition, in order (one condition's logits built at a time).

        KL / loss / entropy scores should use :meth:`score_kl_loss` or :meth:`score_prompt_stats`, which never build
        a whole ``[N_sel, V]`` matrix.
        """
        for hs in self.run_hidden(conditions):
            for j in range(hs.shape[0]):
                yield unembed_rows(self.h, hs[j])

    # ------------------------------------------------------------------ chunked scores
    def _chunks(self, chunk_rows: int | None) -> list[tuple[int, int]]:
        c = self.chunk_rows if chunk_rows is None else _check_chunk_rows(chunk_rows)
        return [(r0, min(r0 + c, self.n_sel)) for r0 in range(0, self.n_sel, c)]

    def _check_nxt(self, nxt_ids: torch.Tensor | None) -> torch.Tensor | None:
        if nxt_ids is None:
            return None
        nxt = torch.as_tensor(nxt_ids).reshape(-1).long().cpu()
        if nxt.numel() != self.n_sel:
            raise ValueError(f"nxt_ids has {nxt.numel()} entries, expected one per selected position ({self.n_sel})")
        return nxt

    def clean_stats(self, nxt_ids: torch.Tensor | None = None, *, chunk_rows: int | None = None) -> dict[str, Any]:
        """Clean scores, chunked: ``loss`` (mean next-token loss; None without ``nxt_ids``), ``entropy`` (mean
        next-token entropy), ``entropy_rows`` ``[N_sel]`` and ``top1_ids`` ``[N_sel]``."""
        nxt = self._check_nxt(nxt_ids)
        ent = top = loss = None
        for r0, r1 in self._chunks(chunk_rows):
            lp0 = torch.log_softmax(unembed_rows(self.h, self.clean_hs[r0:r1]), -1)
            if ent is None:
                ent = torch.empty(self.n_sel, dtype=lp0.dtype)
                top = torch.empty(self.n_sel, dtype=torch.long)
                loss = torch.empty(self.n_sel, dtype=lp0.dtype) if nxt is not None else None
            ent[r0:r1] = entropy_rows(lp0)
            top[r0:r1] = lp0.argmax(-1)
            if loss is not None:
                loss[r0:r1] = -lp0.gather(-1, nxt[r0:r1, None])[:, 0]
        return {"loss": None if loss is None else float(loss.mean()), "entropy": float(ent.mean()),
                "entropy_rows": ent, "top1_ids": top}

    def _score(self, conditions: Sequence[dict[int, torch.Tensor]], nxt: torch.Tensor | None, want_ent_top: bool,
               chunk_rows: int | None, *, want_kl_rows: bool = False) -> Iterator[dict[str, Any]]:
        chunks = self._chunks(chunk_rows)
        for hs in self.run_hidden(conditions):
            k = hs.shape[0]
            kl = js = ent = top = loss = None
            for r0, r1 in chunks:
                lp0 = torch.log_softmax(unembed_rows(self.h, self.clean_hs[r0:r1]), -1)
                if kl is None:
                    kl = torch.empty(k, self.n_sel, dtype=lp0.dtype)
                    loss = torch.empty(k, self.n_sel, dtype=lp0.dtype) if nxt is not None else None
                    if want_ent_top:
                        js = torch.empty(k, self.n_sel, dtype=lp0.dtype)
                        ent = torch.empty(k, self.n_sel, dtype=lp0.dtype)
                        top = torch.empty(k, self.n_sel, dtype=torch.long)
                for j in range(k):
                    lp = torch.log_softmax(unembed_rows(self.h, hs[j, r0:r1]), -1)
                    kl[j, r0:r1] = kl_rows(lp0, lp)
                    if loss is not None:
                        loss[j, r0:r1] = -lp.gather(-1, nxt[r0:r1, None])[:, 0]
                    if want_ent_top:
                        js[j, r0:r1] = jensen_shannon_rows(lp0, lp)
                        ent[j, r0:r1] = entropy_rows(lp)
                        top[j, r0:r1] = lp.argmax(-1)
                    del lp
                del lp0
            for j in range(k):
                out: dict[str, Any] = {"kl": float(kl[j].mean()),
                                       "loss": None if loss is None else float(loss[j].mean())}
                if want_kl_rows:
                    out["kl_rows"] = kl[j].clone()
                if want_ent_top:
                    out.update(js=float(js[j].mean()), entropy=float(ent[j].mean()), entropy_rows=ent[j].clone(),
                               top1_ids=top[j].clone())
                yield out

    def score_kl_loss(self, conditions: Sequence[dict[int, torch.Tensor]], nxt_ids: torch.Tensor | None = None, *,
                      chunk_rows: int | None = None) -> list[tuple[float, float | None]]:
        """``(mean KL(P_clean || P_c), mean next-token loss under c)`` for every condition ``c``, in order.

        The loss is None without ``nxt_ids`` (``[N_sel]``, the token each selected position predicts). Rows are
        unembedded ``chunk_rows`` at a time (default: the runner's), clean and steered side by side.
        """
        nxt = self._check_nxt(nxt_ids)
        return [(r["kl"], r["loss"]) for r in self._score(conditions, nxt, False, chunk_rows)]

    def score_kl_rows(self, conditions: Sequence[dict[int, torch.Tensor]], *,
                      chunk_rows: int | None = None) -> list[tuple[float, torch.Tensor]]:
        """``(mean KL(P_clean || P_c), per-row KL [N_sel])`` for every condition ``c``, in order."""
        return [(r["kl"], r["kl_rows"]) for r in self._score(conditions, None, False, chunk_rows, want_kl_rows=True)]

    def score_prompt_stats(self, conditions: Sequence[dict[int, torch.Tensor]], *, chunk_rows: int | None = None,
                           nxt_ids: torch.Tensor | None = None) -> list[dict[str, Any]]:
        """Per condition: ``kl`` (mean KL from clean), ``entropy`` (mean next-token entropy), ``entropy_rows`` and
        ``top1_ids`` (``[N_sel]``) and ``loss`` (None without ``nxt_ids``), streamed ``chunk_rows`` rows at a time."""
        nxt = self._check_nxt(nxt_ids)
        return list(self._score(conditions, nxt, True, chunk_rows))
