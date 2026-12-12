"""Capture and intervene on MLP neurons.

Hook point
----------
Every neuron hook is a ``forward_pre_hook`` on the MLP output projection
(``adapter.down_proj(layer)``). Its input is the neuron activation vector

    a = act_fn(gate_proj(x)) * up_proj(x)        (gated families)
    a = act(c_fc(x))                              (GPT-2, GPT-NeoX/Pythia)

so the MLP output is ``W_down @ a (+ b_down)`` and neuron ``n`` writes
``a[n] * W_down[:, n]`` into the residual stream.

Interventions (``Intervention.mode``)
-------------------------------------
* ``mul``   ``a[n] <- a[n] * value``          (``value=0`` ablates; == scaling column n of W_down)
* ``clamp`` ``a[n] <- value``                 (raw activation units)
* ``mean``  ``a[n] <- mean[n]``               (``value`` if given, else ``store.mean(layer)[n]``)
* ``add``   ``a[n] <- a[n] + value * s_n``    with the **dose unit**

      s_n = residual_unit(h, layer) / ||W_down[:, n]||_2

  i.e. a dose of ``value`` changes the MLP output (and therefore, for
  sequential-residual families without a post-MLP norm, the residual stream after
  ``layer``) by exactly ``value * residual_unit(h, layer) * W_down[:, n] / ||W_down[:, n]||``,
  a vector of L2 norm ``|value| * median_resid_norm(layer)`` along neuron n's write
  direction. ``residual_unit`` is the median token L2 norm of the residual stream
  output of ``layer`` over the built-in calibration text (see ``norms.py``).
  Pass ``units="raw"`` to add ``value`` in raw activation units instead.
  (Gemma2/3 apply ``post_feedforward_layernorm`` to the MLP output, so there the
  dose is exact at the MLP output, approximate in the residual.)

``ResidAdd(layer, vector, scale)`` adds ``scale * residual_unit(h, layer) * v/||v||``
(``units="resid"``, default) or ``scale * v`` (``units="raw"``) to the output of
decoder layer ``layer`` (the residual stream after that layer).

Positions
---------
``positions=None`` applies to every token (including generated tokens). Otherwise
an int / list of ints indexes the *real* (non-padding, per attention mask) tokens of
each sequence; negative indices count from the end of each sequence's real tokens.
A bool tensor ``[batch, seq]`` is used as-is. Works with left or right padding and
with ``h.generate`` (KV cache).

``positions=PositionGate(mode, prompt_lens, skip_bos)`` gates by the 0-based real-token
ordinal ``r`` of each sequence: ``"all_tokens"`` (every real token), ``"prefix_only"``
(prompt tokens ``r < P_b``) or ``"generation_only"`` (generated / continuation tokens
``r >= P_b``). ``P_b`` is the per-row prompt real length: explicit ``prompt_lens``, or,
inside ``h.generate()``, the prompt lengths recorded by the handle. The same boolean mask
results at every ``(b, r)`` in a KV-cached ``generate``, an uncached ``generate`` and a
teacher-forced ``forward`` of ``prompt + continuation`` with ``prompt_lens``.

Nesting: intervention hooks are prepended, so ``record()`` always observes the
post-intervention activations, whatever the nesting order.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .model import ModelHandle

__all__ = [
    "NeuronRef",
    "HeadRef",
    "Intervention",
    "HeadIntervention",
    "ResidAdd",
    "ResidProjectOut",
    "record",
    "record_heads",
    "record_residual",
    "intervene",
    "intervene_heads",
    "count_hooks",
    "neuron_dose_scale",
    "suspended",
    "position_mask",
    "PositionGate",
    "POSITION_GATE_MODES",
    "HEAD_MODES",
]

MODES = ("add", "mul", "clamp", "mean", "project_out")
HEAD_MODES = ("zero", "scale", "mean", "patch")
POSITION_GATE_MODES = ("all_tokens", "prefix_only", "generation_only")


@dataclass(frozen=True)
class PositionGate:
    """Gate an Intervention or ResidAdd by 0-based real-token ordinal r per sequence.

    mode:
      - "all_tokens": active at real tokens r >= (1 if skip_bos else 0).
      - "prefix_only": active at prompt real tokens (1 if skip_bos else 0) <= r < P_b.
      - "generation_only": active at generated/continuation real tokens r >= P_b.
    prompt_lens: explicit P_b (int or per-row tuple[int, ...]). Required when mode is
      "prefix_only" or "generation_only" outside ModelHandle.generate(); during
      ModelHandle.generate(), defaults to h._gen_prompt_lens if None.
    skip_bos: if True, never activate at real-token ordinal r == 0.
    """

    mode: str = "all_tokens"
    prompt_lens: int | tuple[int, ...] | None = None
    skip_bos: bool = False

    def __post_init__(self) -> None:
        if self.mode not in POSITION_GATE_MODES:
            raise ValueError(f"PositionGate.mode must be one of {POSITION_GATE_MODES}, got {self.mode!r}")
        if isinstance(self.prompt_lens, (list, tuple)):
            object.__setattr__(self, "prompt_lens", tuple(int(x) for x in self.prompt_lens))
        elif isinstance(self.prompt_lens, (int, np.integer)) and not isinstance(self.prompt_lens, bool):
            object.__setattr__(self, "prompt_lens", int(self.prompt_lens))
        elif self.prompt_lens is not None:
            raise TypeError(f"PositionGate.prompt_lens must be an int, a sequence of ints or None, "
                            f"got {type(self.prompt_lens).__name__}")
        pl = self.prompt_lens
        if pl is not None and any(int(x) < 0 for x in ((pl,) if isinstance(pl, int) else pl)):
            raise ValueError("PositionGate.prompt_lens must be >= 0")


# --------------------------------------------------------------------------- refs
# The L/N separator is "/" or ":" with optional spaces, or at least one space (``(?:\s*[/:]\s*|\s+)``, never two
# adjacent ``\s*``), so a failing match backtracks in linear time; re.ASCII keeps ``\d`` / ``\s`` to ASCII.
_REF_RE = re.compile(
    r"^\s*(?:(?P<model>[^\s]+)\s+)??L(?P<layer>\d+)(?:\s*[/:]\s*|\s+)N(?P<neuron>\d+)"
    r"(?:\s*(?P<pole>[+-])(?:\s*(?P<value>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+))?)?\s*$",
    re.ASCII,
)


@dataclass(frozen=True)
class NeuronRef:
    """Identity of one neuron pole: ``NeuronRef(model, layer, neuron, pole)``.

    ``str(ref)`` -> ``"L10 N7757 +"`` (or ``"L10 N7757 +1.3"`` when ``value`` is set).
    ``value`` is an optional signed dose carried along by :meth:`parse`.
    """

    model: str | None
    layer: int
    neuron: int
    pole: str = "+"
    value: float | None = None

    def __post_init__(self) -> None:
        if self.pole not in ("+", "-"):
            raise ValueError(f"pole must be '+' or '-', got {self.pole!r}")

    @property
    def sign(self) -> int:
        return 1 if self.pole == "+" else -1

    @property
    def key(self) -> tuple[int, int, str]:
        return (self.layer, self.neuron, self.pole)

    def __str__(self) -> str:
        s = f"L{self.layer} N{self.neuron} {self.pole}"
        if self.value is not None:
            s += f"{abs(self.value):g}"
        return s

    @classmethod
    def parse(cls, s: str, model: str | None = None) -> NeuronRef:
        """Parse ``"L10 N7757"``, ``"L10 N7757 -"``, ``"L10 N7757 +1.3"``, ``"L10/N7757-2"``,
        optionally prefixed by a model name (``"Qwen/Qwen3-0.6B L10 N7757 +"``).
        A numeric suffix sets ``value`` (signed by the pole)."""
        m = _REF_RE.match(s)
        if not m:
            raise ValueError(f"cannot parse neuron ref {s!r}; expected like 'L10 N7757 +1.3'")
        pole = m.group("pole") or "+"
        val = m.group("value")
        value = None if val is None else (float(val) if pole == "+" else -float(val))
        return cls(
            model=m.group("model") or model,
            layer=int(m.group("layer")),
            neuron=int(m.group("neuron")),
            pole=pole,
            value=value,
        )

    def intervention(self, mode: str = "add", value: float | None = None, positions: Any = None) -> Intervention:
        """Intervention on this neuron; for ``add`` the default value is ``self.value`` or ``sign * 1``."""
        if value is None:
            value = self.value if self.value is not None else (float(self.sign) if mode == "add" else None)
        return Intervention(layer=self.layer, neuron=self.neuron, mode=mode, value=value, positions=positions)


_HEAD_REF_RE = re.compile(
    r"^\s*(?:(?P<model>[^\s]+)\s+)??L(?P<layer>\d+)(?:\s*[/:]\s*|\s+)?H(?P<head>\d+)\s*$",
    re.ASCII,
)


@dataclass(frozen=True)
class HeadRef:
    """Identity of one attention head: ``HeadRef(model, layer, head)``.

    ``str(ref)`` -> ``"L10 H3"``. Accepts ``"L10 H3"``, ``"L10H3"``, ``"L10/H3"``, ``"L10:H3"`` and optional
    model prefix ``"Qwen/Qwen3-0.6B L10 H3"``.
    """

    model: str | None
    layer: int
    head: int

    def __post_init__(self) -> None:
        for name, val in (("layer", self.layer), ("head", self.head)):
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        object.__setattr__(self, "layer", int(self.layer))
        object.__setattr__(self, "head", int(self.head))

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer, self.head)

    def __str__(self) -> str:
        return f"L{self.layer} H{self.head}"

    @classmethod
    def parse(cls, s: str, model: str | None = None) -> HeadRef:
        """Parse ``"L10 H3"``, ``"L10H3"``, ``"L10/H3"``, optionally prefixed by a model name."""
        if not isinstance(s, str) or len(s) > 512:
            raise ValueError(f"cannot parse head ref {s!r}; expected like 'L10 H3'")
        m = _HEAD_REF_RE.match(s)
        if not m:
            raise ValueError(f"cannot parse head ref {s!r}; expected like 'L10 H3', 'L10H3', or 'L10/H3'")
        return cls(
            model=m.group("model") or model,
            layer=int(m.group("layer")),
            head=int(m.group("head")),
        )

    def intervention(
        self,
        mode: str = "zero",
        value: float | None = None,
        replacement: Any = None,
        positions: Any = None,
    ) -> HeadIntervention:
        """Build a :class:`HeadIntervention` targeting this attention head."""
        return HeadIntervention(
            layer=self.layer,
            head=self.head,
            mode=mode,
            value=value,
            replacement=replacement,
            positions=positions,
        )


# ------------------------------------------------------------------ interventions
@dataclass
class Intervention:
    """Edit neuron activation(s) at the down_proj input of ``layer``.

    ``neuron``: int or sequence of ints. ``value``: float, or a sequence (one per neuron).
    ``mode``: add | mul | clamp | mean (see module docstring). ``units`` (add only):
    "resid" (default, median-residual-norm dose) or "raw" (activation units).
    """

    layer: int
    neuron: int | Sequence[int]
    mode: str = "add"
    value: float | Sequence[float] | None = None
    positions: Any = None
    units: str = "resid"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.units not in ("resid", "raw"):
            raise ValueError("units must be 'resid' or 'raw'")
        if self.value is None and self.mode in ("add", "mul", "clamp", "project_out"):
            raise ValueError(f"mode {self.mode!r} needs a value")

    @property
    def neurons(self) -> list[int]:
        n = self.neuron
        if isinstance(n, (int, np.integer)):
            return [int(n)]
        if torch.is_tensor(n):
            return [int(x) for x in n.flatten().tolist()]
        return [int(x) for x in n]


@dataclass
class HeadIntervention:
    """Edit one attention head's activation slice at the ``o_proj`` input of ``layer``.

    Modes:
      * ``"zero"``: zeroes the head slice ``[..., h*d_h : (h+1)*d_h]``.
      * ``"scale"``: multiplies the head slice by finite float ``value``.
      * ``"mean"``: replaces the head slice with its mean over real tokens, or provided ``replacement`` vector ``[d_h]``.
      * ``"patch"``: replaces the head slice with ``replacement`` (``[B, T, d_h]``, ``[B, d_h]``, or ``[d_h]``).

    Supports ``positions`` (int, list of ints, bool mask, or :class:`PositionGate`).
    """

    layer: int
    head: int
    mode: str = "zero"
    value: float | None = None
    replacement: torch.Tensor | np.ndarray | Sequence[float] | None = None
    positions: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, (int, np.integer)) or int(self.layer) < 0:
            raise ValueError(f"layer must be a non-negative integer, got {self.layer!r}")
        if isinstance(self.head, bool) or not isinstance(self.head, (int, np.integer)) or int(self.head) < 0:
            raise ValueError(f"head must be a non-negative integer, got {self.head!r}")
        self.layer = int(self.layer)
        self.head = int(self.head)
        if self.mode not in HEAD_MODES:
            raise ValueError(f"HeadIntervention.mode must be one of {HEAD_MODES}, got {self.mode!r}")
        if self.mode == "scale":
            if (
                self.value is None
                or isinstance(self.value, bool)
                or not isinstance(self.value, (int, float, np.integer, np.floating))
                or not math.isfinite(float(self.value))
            ):
                raise ValueError(f"mode='scale' requires a finite float value, got {self.value!r}")
            self.value = float(self.value)
        elif self.mode == "patch":
            if self.replacement is None:
                raise ValueError("mode='patch' requires a replacement tensor")


@dataclass
class ResidAdd:
    """Add a vector to the residual stream after decoder layer ``layer``.

    ``units="resid"`` (default): adds ``scale * residual_unit(h, layer) * vector / ||vector||``.
    ``units="raw"``: adds ``scale * vector``. ``vector``: Tensor[d_model].
    """

    layer: int
    vector: torch.Tensor | np.ndarray | Sequence[float]
    scale: float = 1.0
    positions: Any = None
    units: str = "resid"

    def __post_init__(self) -> None:
        if self.units not in ("resid", "raw"):
            raise ValueError("units must be 'resid' or 'raw'")


@dataclass
class ResidProjectOut:
    """Project a direction ``u = direction / ||direction||`` out of the residual stream after ``layer``.

    Applies ``x <- x - strength * (x . u) * u`` (``strength=1.0`` erases the component along ``u`` so ``x . u == 0``;
    ``strength=2.0`` reflects across the orthogonal hyperplane). Supports ``positions`` including :class:`PositionGate`.
    """

    layer: int
    direction: torch.Tensor | np.ndarray | Sequence[float]
    positions: Any = None
    strength: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.strength, bool) or not (isinstance(self.strength, (int, float)) and math.isfinite(self.strength)):
            raise ValueError(f"strength must be a finite number, got {self.strength!r}")


# ----------------------------------------------------------------------- helpers
def _is_suspended(h: ModelHandle) -> bool:
    return h._cache.get("suspend", 0) > 0


@contextmanager
def suspended(h: ModelHandle) -> Iterator[None]:
    """Temporarily disable every assay hook on ``h`` (used for calibration passes)."""
    h._cache["suspend"] = h._cache.get("suspend", 0) + 1
    try:
        yield
    finally:
        h._cache["suspend"] -= 1


def _window_mask(h: ModelHandle, batch: int, cur_len: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Full-sequence real-token mask [batch, T_full] and the offset of the current chunk in it."""
    st = h._fwd_state or {}
    mask = st.get("attention_mask")
    if mask is not None and mask.shape[0] == batch and mask.shape[1] >= cur_len:
        mask = mask.to(device).bool()
        start = mask.shape[1] - cur_len
    else:
        # no 2D mask: every token is real (transformers drops an all-ones mask in generate). Offset of this chunk:
        # cache_position, else the KV-cache length, else the first position id, else 0.
        cp, past, pid = st.get("cache_position"), st.get("past_len"), st.get("position_ids")
        if torch.is_tensor(cp) and cp.numel():
            start = int(cp.flatten()[0])
        elif past is not None:
            start = int(past)
        elif torch.is_tensor(pid) and pid.numel():
            start = int(pid.reshape(-1, pid.shape[-1])[:, 0].min())
        else:
            start = 0
        mask = torch.ones(batch, start + cur_len, dtype=torch.bool, device=device)
    return mask, start


def _gate_prompt_lens(h: ModelHandle, gate: PositionGate, batch: int, device: torch.device) -> torch.Tensor:
    """Per-row prompt real lengths P_b as a [batch, 1] long tensor."""
    pl = gate.prompt_lens
    if pl is not None:
        if isinstance(pl, int):
            return torch.full((batch, 1), pl, device=device, dtype=torch.long)
        if len(pl) != batch:
            raise ValueError(f"PositionGate.prompt_lens has {len(pl)} entries for a batch of {batch}")
        return torch.as_tensor(pl, device=device, dtype=torch.long).view(batch, 1)
    gl = getattr(h, "_gen_prompt_lens", None)
    if gl is not None:
        gl = gl.to(device).long().flatten()
        if gl.shape[0] != batch:
            if gl.shape[0] == 0 or batch % gl.shape[0]:
                raise ValueError(f"cannot match {gl.shape[0]} recorded prompt lengths to a batch of {batch}")
            gl = gl.repeat_interleave(batch // gl.shape[0])  # beams / num_return_sequences
        return gl.view(batch, 1)
    raise ValueError("PositionGate('prefix_only'|'generation_only') outside h.generate() requires explicit prompt_lens")


def _gate_mask(
    h: ModelHandle, gate: PositionGate, batch: int, cur_len: int, device: torch.device
) -> torch.Tensor | None:
    mask, start = _window_mask(h, batch, cur_len, device)
    rank = mask.long().cumsum(1) - 1  # 0-based real-token ordinal (padding columns are masked out below)
    min_r = 1 if gate.skip_bos else 0
    if gate.mode == "all_tokens":
        if not gate.skip_bos:
            return None if bool(mask.all()) else mask[:, start : start + cur_len]
        full = mask & (rank >= 1)
        return full[:, start : start + cur_len]
    P = _gate_prompt_lens(h, gate, batch, device)
    if gate.mode == "prefix_only":
        full = mask & (rank >= min_r) & (rank < P)
    else:
        full = mask & (rank >= min_r) & (rank >= P)
    return full[:, start : start + cur_len]


def position_mask(h: ModelHandle, positions: Any, batch: int, cur_len: int, device: torch.device) -> torch.Tensor | None:
    """Bool mask [batch, cur_len] for the current forward chunk, or None for 'all positions'."""
    if positions is None:
        return None
    if isinstance(positions, PositionGate):
        return _gate_mask(h, positions, batch, cur_len, device)
    if torch.is_tensor(positions) and positions.dtype == torch.bool:
        pm = positions.to(device)
        if pm.dim() == 1:
            pm = pm.unsqueeze(0).expand(batch, -1)
        return pm[:, -cur_len:] if pm.shape[1] >= cur_len else torch.nn.functional.pad(pm, (0, cur_len - pm.shape[1]))
    if isinstance(positions, (int, np.integer)):
        positions = [int(positions)]
    pos = torch.as_tensor([int(p) for p in positions], device=device, dtype=torch.long)
    mask, start = _window_mask(h, batch, cur_len, device)
    rank = mask.long().cumsum(1) - 1                      # ordinal of each real token
    n_real = mask.long().sum(1, keepdim=True)             # [B,1]
    target = torch.where(pos[None, :] >= 0, pos[None, :], n_real + pos[None, :])  # [B,P]
    full = (rank[:, :, None] == target[:, None, :]).any(-1) & mask
    return full[:, start : start + cur_len]


def neuron_dose_scale(h: ModelHandle, layer: int, neurons: Sequence[int] | int | None = None) -> torch.Tensor:
    """Activation increment per unit ``add`` dose: residual_unit(h, layer) / ||W_down[:, n]||."""
    from .norms import residual_unit

    w = h.w_out(layer).detach()
    if neurons is not None:
        idx = [neurons] if isinstance(neurons, (int, np.integer)) else list(neurons)
        w = w[:, idx]
    col = _hp(w).norm(dim=0).clamp_min(1e-12)
    return (residual_unit(h, layer) / col).to(w.dtype)


def _hp(t: torch.Tensor) -> torch.Tensor:
    """Upcast half precision to float32; keep float32/float64 as is."""
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _as_vals(v: Any, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(v, dtype=np.float64) if not torch.is_tensor(v) else v)
    t = t.to(device=device, dtype=dtype).flatten()
    if t.numel() == 1:
        t = t.expand(n)
    if t.numel() != n:
        raise ValueError(f"got {t.numel()} values for {n} neurons")
    return t


def _store_means(store: Any, layer: int, idx: list[int]) -> np.ndarray:
    if store is None:
        raise ValueError("mode='mean' without a value needs intervene(..., store=ActivationStore or {layer: means})")
    if hasattr(store, "mean") and callable(store.mean):
        m = store.mean(layer)
    else:
        m = store[layer]
    m = m.detach().cpu().numpy() if torch.is_tensor(m) else np.asarray(m)
    return m[idx]


@dataclass
class _Prepared:
    layer: int
    idx: torch.Tensor
    mode: str
    vals: torch.Tensor | None
    positions: Any


def _prepare(h: ModelHandle, iv: Intervention, store: Any) -> _Prepared:
    p = next(h.model.parameters())
    idx_list = iv.neurons
    bad = [n for n in idx_list if not 0 <= n < h.d_mlp]
    if bad or not 0 <= iv.layer < h.n_layers:
        raise IndexError(f"intervention out of range: layer {iv.layer}, neurons {bad} (d_mlp={h.d_mlp})")
    idx = torch.as_tensor(idx_list, dtype=torch.long, device=p.device)
    n = len(idx_list)
    if iv.mode == "add":
        vals = _as_vals(iv.value, n, p.dtype, p.device)
        if iv.units == "resid":
            vals = vals * neuron_dose_scale(h, iv.layer, idx_list).to(device=p.device, dtype=p.dtype)
    elif iv.mode == "mean":
        v = iv.value if iv.value is not None else _store_means(store, iv.layer, idx_list)
        vals = _as_vals(v, n, p.dtype, p.device)
    elif iv.mode == "project_out":
        if n == 0:
            raise ValueError("mode='project_out' needs at least one neuron")
        raw = _as_vals(iv.value, n, p.dtype, p.device)
        u_hp = _hp(raw)
        if not bool(torch.isfinite(u_hp).all()):
            raise ValueError("mode='project_out' direction must be finite")
        norm = float(u_hp.norm())
        if norm <= 1e-12:
            raise ValueError("mode='project_out' direction must have non-zero norm")
        vals = u_hp / norm
    else:
        vals = _as_vals(iv.value, n, p.dtype, p.device)
    return _Prepared(iv.layer, idx, iv.mode, vals, iv.positions)


def _apply(x: torch.Tensor, prep: _Prepared, pm: torch.Tensor | None) -> torch.Tensor:
    cur = x[..., prep.idx]
    if prep.mode == "project_out":
        cur_hp = _hp(cur)
        u_hp = prep.vals.to(dtype=cur_hp.dtype, device=x.device)
        proj = (cur_hp * u_hp).sum(dim=-1, keepdim=True) * u_hp
        new = (cur_hp - proj).to(x.dtype)
    else:
        v = prep.vals.to(dtype=x.dtype, device=x.device)
        if prep.mode == "add":
            new = cur + v
        elif prep.mode == "mul":
            new = cur * v
        else:  # clamp / mean
            new = v.expand_as(cur)
    if pm is not None:
        new = torch.where(pm[..., None], new, cur)
    x[..., prep.idx] = new
    return x


@dataclass
class _PreparedHead:
    layer: int
    head: int
    head_dim: int
    mode: str
    scale: float | None
    replacement: torch.Tensor | None
    positions: Any


def _prepare_head(h: ModelHandle, iv: HeadIntervention) -> _PreparedHead:
    if not 0 <= iv.layer < h.n_layers:
        raise IndexError(f"HeadIntervention layer {iv.layer} out of range [0, {h.n_layers})")
    # Raises a clear ValueError on hybrid linear-attention layers lacking o_proj
    h.adapter.o_proj(iv.layer)
    nh = h.adapter.n_heads(iv.layer)
    if not 0 <= iv.head < nh:
        raise IndexError(f"HeadIntervention head {iv.head} out of range [0, {nh}) at layer {iv.layer}")
    hd = h.adapter.head_dim(iv.layer)
    rep_t: torch.Tensor | None = None
    if iv.replacement is not None:
        raw = iv.replacement
        if torch.is_tensor(raw):
            rep_t = raw.detach()
        else:
            rep_t = torch.as_tensor(np.asarray(raw, dtype=np.float64))
        if not bool(torch.isfinite(rep_t).all()):
            raise ValueError("HeadIntervention.replacement must contain only finite values")
        if iv.mode == "mean":
            if rep_t.dim() != 1 or rep_t.shape[0] != hd:
                raise ValueError(
                    f"mode='mean' replacement must be 1-D of length head_dim={hd}, got {tuple(rep_t.shape)}"
                )
        elif iv.mode == "patch":
            if rep_t.dim() not in (1, 2, 3) or rep_t.shape[-1] != hd:
                raise ValueError(
                    f"mode='patch' replacement must have shape [B, T, {hd}], [B, {hd}], or [{hd}], "
                    f"got {tuple(rep_t.shape)}"
                )
    return _PreparedHead(
        layer=iv.layer,
        head=iv.head,
        head_dim=hd,
        mode=iv.mode,
        scale=iv.value if iv.mode == "scale" else None,
        replacement=rep_t,
        positions=iv.positions,
    )


def _apply_head(h: ModelHandle, x3: torch.Tensor, pr: _PreparedHead, pm: torch.Tensor | None) -> torch.Tensor:
    B, T = x3.shape[0], x3.shape[1]
    sl = slice(pr.head * pr.head_dim, (pr.head + 1) * pr.head_dim)
    cur = x3[:, :, sl]
    if pr.mode == "zero":
        new = torch.zeros_like(cur)
    elif pr.mode == "scale":
        assert pr.scale is not None
        new = cur * pr.scale
    elif pr.mode == "mean":
        if pr.replacement is not None:
            vec = pr.replacement.to(device=x3.device, dtype=x3.dtype).view(1, 1, pr.head_dim)
        else:
            full_mask, start = _window_mask(h, B, T, x3.device)
            real = full_mask[:, start : start + T]
            cur_hp = _hp(cur)
            if bool(real.any()):
                vec_hp = cur_hp[real].mean(dim=0)
            else:
                vec_hp = cur_hp.reshape(-1, pr.head_dim).mean(dim=0)
            vec = vec_hp.to(dtype=x3.dtype).view(1, 1, pr.head_dim)
        new = vec.expand_as(cur)
    else:  # patch
        assert pr.replacement is not None
        rep = pr.replacement.to(device=x3.device, dtype=x3.dtype)
        if rep.dim() == 3:
            if rep.shape != cur.shape:
                raise ValueError(f"HeadIntervention patch shape {tuple(rep.shape)} does not match {tuple(cur.shape)}")
            new = rep
        elif rep.dim() == 2:
            if rep.shape != (B, pr.head_dim):
                raise ValueError(
                    f"HeadIntervention 2-D patch shape {tuple(rep.shape)} does not match (B={B}, head_dim={pr.head_dim})"
                )
            new = rep[:, None, :].expand_as(cur)
        else:
            new = rep[None, None, :].expand_as(cur)
    if pm is not None:
        new = torch.where(pm[..., None], new, cur)
    x3[:, :, sl] = new
    return x3


def count_hooks(target: ModelHandle | torch.nn.Module) -> int:
    """Count all forward and backward PyTorch hooks currently registered on ``target`` (a ModelHandle or nn.Module).

    Useful as a leak guard: a fresh ``ModelHandle`` carries exactly ``1`` hook (its internal forward-state tracker),
    so ``count_hooks(h.model)`` before and after any assay call must match.
    """
    root = target.model if isinstance(target, ModelHandle) else target
    if not isinstance(root, torch.nn.Module):
        raise TypeError(f"count_hooks expects a ModelHandle or torch.nn.Module, got {type(target).__name__}")
    total = 0
    for m in root.modules():
        total += len(getattr(m, "_forward_pre_hooks", ()))
        total += len(getattr(m, "_forward_hooks", ()))
        total += len(getattr(m, "_backward_hooks", ()))
        total += len(getattr(m, "_backward_pre_hooks", ()))
    return total


def _norm_items(items: Any) -> list:
    if isinstance(items, (Intervention, HeadIntervention, ResidAdd, ResidProjectOut, NeuronRef, HeadRef, str)):
        items = [items]
    out = []
    for it in items:
        if isinstance(it, NeuronRef):
            it = it.intervention()
        elif isinstance(it, HeadRef):
            it = it.intervention()
        elif isinstance(it, str):
            if _HEAD_REF_RE.match(it):
                it = HeadRef.parse(it).intervention()
            else:
                it = NeuronRef.parse(it).intervention()
        if not isinstance(it, (Intervention, HeadIntervention, ResidAdd, ResidProjectOut)):
            raise TypeError(
                f"intervene() takes Intervention / HeadIntervention / ResidAdd / ResidProjectOut / NeuronRef / "
                f"HeadRef, got {type(it)}"
            )
        out.append(it)
    return out


@contextmanager
def intervene(h: ModelHandle, interventions: Any, store: Any = None) -> Iterator[ModelHandle]:
    """Context manager applying neuron, attention-head, and residual-stream edits.

    ``interventions``: an Intervention / HeadIntervention / ResidAdd / ResidProjectOut / NeuronRef / HeadRef
    (or ``"L10 N7757 +1.3"`` / ``"L10 H3"`` string), or a list of them; any number of layers, neurons, and heads.
    ``store``: ActivationStore (or ``{layer: means}``) for ``mode="mean"`` without an explicit value. Yields ``h``.
    """
    items = _norm_items(interventions)
    p = next(h.model.parameters())
    by_layer: dict[int, list[_Prepared]] = {}
    head_by_layer: dict[int, list[_PreparedHead]] = {}
    resid: dict[int, list[tuple[str, Any, Any]]] = {}
    from .norms import residual_unit

    # everything that may run a calibration forward happens BEFORE hooks exist
    for it in items:
        if isinstance(it, Intervention):
            by_layer.setdefault(it.layer, []).append(_prepare(h, it, store))
        elif isinstance(it, HeadIntervention):
            head_by_layer.setdefault(it.layer, []).append(_prepare_head(h, it))
        elif isinstance(it, ResidAdd):
            if not 0 <= it.layer < h.n_layers:
                raise IndexError(f"ResidAdd layer {it.layer} out of range [0, {h.n_layers})")
            v = torch.as_tensor(np.asarray(it.vector) if not torch.is_tensor(it.vector) else it.vector)
            v = v.detach().to(device=p.device, dtype=p.dtype)
            if v.shape[-1] != h.d_model:
                raise ValueError(f"ResidAdd vector has dim {v.shape[-1]}, expected d_model={h.d_model}")
            if it.units == "resid":
                v = (_hp(v) / _hp(v).norm().clamp_min(1e-12) * residual_unit(h, it.layer)).to(v.dtype)
            resid.setdefault(it.layer, []).append(("add", v * it.scale, it.positions))
        else:  # ResidProjectOut
            if not 0 <= it.layer < h.n_layers:
                raise IndexError(f"ResidProjectOut layer {it.layer} out of range [0, {h.n_layers})")
            raw_u = torch.as_tensor(
                np.asarray(it.direction, dtype=np.float64) if not torch.is_tensor(it.direction) else it.direction
            ).detach()
            if raw_u.dim() != 1 or raw_u.shape[0] != h.d_model:
                raise ValueError(
                    f"ResidProjectOut direction must be 1-D of length d_model={h.d_model}, got {tuple(raw_u.shape)}"
                )
            u_hp = _hp(raw_u.to(device=p.device, dtype=p.dtype))
            if not bool(torch.isfinite(u_hp).all()):
                raise ValueError("ResidProjectOut direction must be finite")
            norm = float(u_hp.norm())
            if norm <= 1e-12:
                raise ValueError("ResidProjectOut direction must have non-zero norm")
            u = u_hp / norm
            resid.setdefault(it.layer, []).append(("project_out", (u, float(it.strength)), it.positions))

    handles = []

    def make_pre(preps: list[_Prepared]):
        def pre_hook(module, args):
            if _is_suspended(h) or not args:
                return None
            x = args[0]
            B, T = (x.shape[0], x.shape[1]) if x.dim() == 3 else (1, x.shape[0])
            x = x.clone()
            x3 = x if x.dim() == 3 else x.unsqueeze(0)
            for pr in preps:
                pm = position_mask(h, pr.positions, B, T, x.device)
                x3 = _apply(x3, pr, pm)
            x = x3 if x.dim() == 3 else x3.squeeze(0)
            return (x,) + tuple(args[1:])

        return pre_hook

    def make_head_pre(preps: list[_PreparedHead]):
        def pre_hook(module, args):
            if _is_suspended(h) or not args:
                return None
            x = args[0]
            B, T = (x.shape[0], x.shape[1]) if x.dim() == 3 else (1, x.shape[0])
            x = x.clone()
            x3 = x if x.dim() == 3 else x.unsqueeze(0)
            for pr in preps:
                pm = position_mask(h, pr.positions, B, T, x.device)
                x3 = _apply_head(h, x3, pr, pm)
            x = x3 if x.dim() == 3 else x3.squeeze(0)
            return (x,) + tuple(args[1:])

        return pre_hook

    def make_post(ops: list[tuple[str, Any, Any]]):
        def post_hook(module, args, output):
            if _is_suspended(h):
                return None
            hs = output[0] if isinstance(output, tuple) else output
            B, T = hs.shape[0], hs.shape[1]
            for kind, payload, positions in ops:
                pm = position_mask(h, positions, B, T, hs.device)
                if kind == "add":
                    d = payload.to(dtype=hs.dtype, device=hs.device)
                    hs = hs + (d if pm is None else d * pm[..., None].to(hs.dtype))
                else:  # project_out
                    u_hp, strength = payload
                    hs_hp = _hp(hs)
                    u = u_hp.to(dtype=hs_hp.dtype, device=hs.device)
                    proj = (hs_hp @ u)[..., None] * u
                    new = (hs_hp - strength * proj).to(hs.dtype)
                    hs = new if pm is None else torch.where(pm[..., None], new, hs)
            if isinstance(output, tuple):
                return (hs,) + tuple(output[1:])
            return hs

        return post_hook

    try:
        for layer, preps in by_layer.items():
            handles.append(h.adapter.down_proj(layer).register_forward_pre_hook(make_pre(preps), prepend=True))
        for layer, preps in head_by_layer.items():
            handles.append(h.adapter.o_proj(layer).register_forward_pre_hook(make_head_pre(preps), prepend=True))
        for layer, ops in resid.items():
            handles.append(h.adapter.layer(layer).register_forward_hook(make_post(ops), prepend=True))
        yield h
    finally:
        for hd in handles:
            hd.remove()


@contextmanager
def intervene_heads(h: ModelHandle, interventions: Any) -> Iterator[ModelHandle]:
    """Context manager applying :class:`HeadIntervention` (or :class:`HeadRef`) edits; delegates to :func:`intervene`."""
    with intervene(h, interventions) as handle:
        yield handle


# ------------------------------------------------------------------------ record
def record(
    h: ModelHandle,
    texts: Any,
    layers: Sequence[int] | int | None = None,
    positions: Any = "all",
    batch_size: int | None = None,
    resid: bool | Sequence[int] = False,
    return_logits: bool = False,
    attention_mask: torch.Tensor | None = None,
    stop_at_layer: bool = True,
) -> dict:
    """Record neuron activations (down_proj inputs).

    Returns a dict:
      * ``acts[layer]`` -> float32 CPU tensor ``[batch, seq, d_mlp]`` for ``positions="all"``
        (padding positions are zeroed), ``[batch, d_mlp]`` for ``"last"`` or an int,
        ``[batch, len(positions), d_mlp]`` for a list of ints (real-token indices, negatives
        from the end; out-of-range rows are zero).
      * ``acts["mask"]`` bool ``[batch, seq]`` (True = real token), ``acts["input_ids"]``.
      * ``acts["resid"][layer]`` ``[batch, seq(, ...)]`` residual stream after ``layer`` (if ``resid``).
      * ``acts["logits"]`` ``[batch, seq, vocab]`` float32 (if ``return_logits``).

    ``layers=None`` records all layers. Active interventions are applied first.
    ``stop_at_layer`` (default True, ignored when ``return_logits``): abort the forward
    pass right after the deepest recorded hook point, skipping the remaining layers
    (results are identical; later layers simply never run).
    """
    if layers is None:
        layers = list(range(h.n_layers))
    elif isinstance(layers, (int, np.integer)):
        layers = [int(layers)]
    layers = [int(l) for l in layers]
    if resid is True:
        resid_layers = list(layers) if layers else list(range(h.n_layers))
    elif resid:
        resid_layers = [int(l) for l in resid]
    else:
        resid_layers = []

    batch = h._prepare(texts, attention_mask)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    pos_ids = h.position_ids_for(mask)
    N = ids.shape[0]
    if h.adapter.loop_steps > 1:
        raise ValueError(f"hooks.record does not support looped models (loop_steps={h.adapter.loop_steps})")
    bs = batch_size or N
    store: dict[Any, list] = {l: [] for l in layers}
    rstore: dict[int, list] = {l: [] for l in resid_layers}
    logits_all: list = []
    handles = []
    stop_pre = stop_post = None
    if stop_at_layer and not return_logits and (layers or resid_layers):
        deepest = max(layers + resid_layers)
        if deepest in resid_layers:
            stop_post = deepest
        else:
            stop_pre = deepest

    def mk_pre(l):
        def fn(module, args):
            if not _is_suspended(h):
                store[l].append(args[0].detach().float().cpu())
                if l == stop_pre:
                    raise _StopForward

        return fn

    def mk_post(l):
        def fn(module, args, output):
            if not _is_suspended(h):
                hs = output[0] if isinstance(output, tuple) else output
                rstore[l].append(hs.detach().float().cpu())
                if l == stop_post:
                    raise _StopForward

        return fn

    try:
        for l in layers:
            handles.append(h.adapter.down_proj(l).register_forward_pre_hook(mk_pre(l)))
        for l in resid_layers:
            handles.append(h.adapter.layer(l).register_forward_hook(mk_post(l)))
        with torch.no_grad():
            for s in range(0, N, bs):
                kw = {} if pos_ids is None else {"position_ids": pos_ids[s : s + bs]}
                try:
                    out = h.model(input_ids=ids[s : s + bs], attention_mask=mask[s : s + bs], use_cache=False, **kw)
                except _StopForward:
                    continue
                if return_logits:
                    logits_all.append(out.logits.detach().float().cpu())
    finally:
        for hd in handles:
            hd.remove()

    m = mask.bool().cpu()
    res: dict[Any, Any] = {"mask": m, "input_ids": ids.cpu()}

    sel = None
    if positions == "last":
        sel = ("single", _ordinal_index(m, [-1])[:, 0])
    elif isinstance(positions, (int, np.integer)):
        sel = ("single", _ordinal_index(m, [int(positions)])[:, 0])
    elif positions not in (None, "all"):
        sel = ("multi", _ordinal_index(m, [int(p) for p in positions]))

    def finish(chunks: list) -> torch.Tensor:
        t = torch.cat(chunks, 0)
        t = t * m[..., None].to(t.dtype) if t.dim() == 3 else t
        if sel is None:
            return t
        kind, idx = sel
        ar = torch.arange(t.shape[0])
        if kind == "single":
            out = t[ar, idx.clamp_min(0)]
            return torch.where((idx >= 0)[:, None], out, torch.zeros_like(out))
        out = t[ar[:, None], idx.clamp_min(0)]
        return torch.where((idx >= 0)[..., None], out, torch.zeros_like(out))

    for l in layers:
        res[l] = finish(store[l])
    if resid_layers:
        res["resid"] = {l: finish(rstore[l]) for l in resid_layers}
    if return_logits:
        res["logits"] = torch.cat(logits_all, 0)
    if sel is not None:
        res["positions"] = sel[1]
    return res


def record_heads(
    h: ModelHandle,
    texts: Any = None,
    layers: Sequence[int] | int | None = None,
    *,
    inputs: Any = None,
    attention_mask: torch.Tensor | None = None,
    batch_size: int | None = None,
    return_logits: bool = False,
    stop_at_layer: bool = True,
    dtype: torch.dtype | None = None,
) -> dict[Any, Any]:
    """Capture exact ``o_proj`` pre-hook inputs reshaped to ``[B, T, n_heads, head_dim]`` on CPU.

    Preserves the model's native tensor dtype by default (e.g. float64 stays float64 for exact algebraic checks; pass
    ``dtype=torch.float64`` to upcast). Accepts either ``texts`` (strings, token ids, or a BatchEncoding/dict) or an
    explicit pre-tokenized ``inputs=`` dict/BatchEncoding. Padding positions are zeroed (matching :func:`record`).
    Active interventions run first (registered with ``prepend=True``).
    """
    if texts is not None and inputs is not None:
        raise ValueError("record_heads accepts either texts or inputs, not both")
    src = inputs if inputs is not None else texts
    if src is None:
        raise ValueError("record_heads requires texts or inputs")
    if h.adapter.loop_steps > 1:
        raise ValueError(f"hooks.record_heads does not support looped models (loop_steps={h.adapter.loop_steps})")
    if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError(f"batch_size must be a positive integer or None, got {batch_size!r}")

    if layers is None:
        layer_list = h.adapter.attn_layers()
    elif isinstance(layers, (int, np.integer)):
        layer_list = [int(layers)]
    else:
        layer_list = list(dict.fromkeys(int(l) for l in layers))
    for l in layer_list:
        if not 0 <= l < h.n_layers:
            raise IndexError(f"layer {l} out of range [0, {h.n_layers})")
        # Validate o_proj existence up front (clear ValueError on hybrid linear-attention layers)
        h.adapter.o_proj(l)

    batch = h._prepare(src, attention_mask)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    pos_ids = h.position_ids_for(mask)
    N = ids.shape[0]
    bs = batch_size or N
    dims = {l: (h.adapter.n_heads(l), h.adapter.head_dim(l)) for l in layer_list}
    store: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    logits_all: list[torch.Tensor] = []
    stop_pre = max(layer_list) if (stop_at_layer and not return_logits and layer_list) else None
    handles = []

    def mk_pre(l: int):
        nh, hd = dims[l]

        def fn(module, args):
            if not _is_suspended(h) and args:
                x = args[0].detach()
                if x.dim() == 2:
                    x = x.unsqueeze(0)
                t = x.reshape(x.shape[0], x.shape[1], nh, hd)
                if dtype is not None:
                    t = t.to(dtype=dtype)
                store[l].append(t.cpu())
                if l == stop_pre:
                    raise _StopForward

        return fn

    try:
        for l in layer_list:
            handles.append(h.adapter.o_proj(l).register_forward_pre_hook(mk_pre(l)))
        with torch.no_grad():
            for s in range(0, N, bs):
                kw = {} if pos_ids is None else {"position_ids": pos_ids[s : s + bs]}
                try:
                    out = h.model(input_ids=ids[s : s + bs], attention_mask=mask[s : s + bs], use_cache=False, **kw)
                except _StopForward:
                    continue
                if return_logits:
                    lg = out.logits.detach()
                    if dtype is not None:
                        lg = lg.to(dtype=dtype)
                    logits_all.append(lg.cpu())
    finally:
        for hd in handles:
            hd.remove()

    m = mask.bool().cpu()
    res: dict[Any, Any] = {"mask": m, "input_ids": ids.cpu(), "layers": layer_list}
    for l in layer_list:
        t = torch.cat(store[l], 0)
        res[l] = t * m[:, :, None, None].to(t.dtype)
    if return_logits:
        res["logits"] = torch.cat(logits_all, 0)
    return res


def record_residual(
    h: ModelHandle,
    texts: Any,
    layers: Sequence[int] | int | None = None,
    *,
    skip_bos: bool = False,
    batch_size: int | None = None,
    attention_mask: torch.Tensor | None = None,
    stop_at_layer: bool = True,
    ut_step: int | None = None,
) -> dict[Any, Any]:
    """Hook-isolated capture of decoder layer residual outputs ``[B, T, d_model]`` (float32, CPU).

    All outer assay hooks are suspended during the forward pass, so active interventions never contaminate the
    captured residual stream. When ``skip_bos=True``, the first real token of every sequence is cleared in
    ``res["mask"]`` and zeroed in every captured layer tensor (works for both left and right padding).
    Returns ``{layer: Tensor[B, T, d_model], ..., "mask": BoolTensor[B, T], "input_ids": LongTensor[B, T],
    "layers": list[int]}``.
    """
    if layers is None:
        layer_list = list(range(h.n_layers))
    elif isinstance(layers, (int, np.integer)):
        layer_list = [int(layers)]
    else:
        layer_list = list(dict.fromkeys(int(l) for l in layers))
    for l in layer_list:
        if not 0 <= l < h.n_layers:
            raise IndexError(f"layer {l} out of range [0, {h.n_layers})")
    steps = h.adapter.loop_steps
    if ut_step is None:
        target_pass = steps
    elif isinstance(ut_step, bool) or not isinstance(ut_step, int) or not 1 <= ut_step <= steps:
        raise ValueError(f"ut_step must be an integer in 1..{steps} (or None), got {ut_step!r}")
    else:
        target_pass = int(ut_step)
    if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError(f"batch_size must be a positive integer or None, got {batch_size!r}")

    batch = h._prepare(texts, attention_mask)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    pos_ids = h.position_ids_for(mask)
    N = ids.shape[0]
    bs = batch_size or N
    rstore: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    stop_post = max(layer_list) if (stop_at_layer and layer_list) else None
    seen: dict[int, int] = {l: 0 for l in layer_list}
    handles = []

    def mk_post(l: int):
        def fn(module, args, output):
            seen[l] += 1
            if seen[l] != target_pass:
                return
            hs = output[0] if isinstance(output, tuple) else output
            rstore[l].append(hs.detach().float().cpu())
            if l == stop_post:
                raise _StopForward

        return fn

    try:
        for l in layer_list:
            handles.append(h.adapter.layer(l).register_forward_hook(mk_post(l)))
        with suspended(h), torch.no_grad():
            for s in range(0, N, bs):
                for l in layer_list:
                    seen[l] = 0
                kw = {} if pos_ids is None else {"position_ids": pos_ids[s : s + bs]}
                try:
                    h.model(input_ids=ids[s : s + bs], attention_mask=mask[s : s + bs], use_cache=False, **kw)
                except _StopForward:
                    continue
    finally:
        for hd in handles:
            hd.remove()

    m = mask.bool().cpu()
    keep = m.clone()
    if skip_bos:
        for row in range(keep.shape[0]):
            if bool(m[row].any()):
                first = int(m[row].long().argmax())
                keep[row, first] = False
    res: dict[Any, Any] = {"mask": keep, "input_ids": ids.cpu(), "layers": layer_list}
    for l in layer_list:
        t = torch.cat(rstore[l], 0)
        res[l] = t * keep[..., None].to(t.dtype) if t.dim() == 3 else t
    return res


class _StopForward(Exception):
    """Internal early exit used by record(stop_at_layer=True)."""


def _ordinal_index(mask: torch.Tensor, positions: list[int]) -> torch.Tensor:
    """Map real-token ordinals (negatives from end) to absolute indices [B, P]; -1 if out of range."""
    B, T = mask.shape
    n_real = mask.long().sum(1)
    out = torch.full((B, len(positions)), -1, dtype=torch.long)
    for b in range(B):
        real = torch.nonzero(mask[b], as_tuple=False).flatten()
        for j, p in enumerate(positions):
            o = p if p >= 0 else int(n_real[b]) + p
            if 0 <= o < len(real):
                out[b, j] = real[o]
    return out
