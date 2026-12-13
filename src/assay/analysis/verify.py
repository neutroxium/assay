"""Verify neuron procedures: reversible edits, measured against matched random controls, and compiled into weights.

A *procedure* edits one or more neurons of one layer at the MLP output projection's input (see ``core.hooks``):
``add`` (a dose in residual-norm units), ``mul``, ``clamp`` (raw activation units) or ``mean`` (replace with the
neuron's mean over the passages). It is applied by hooks, so the model's weights never change.

``run_procedure`` reports the next-token loss before and after, the KL from the unedited model, and the same edit on
``n_controls`` random same-layer neuron sets of the same size. The caveat is always the same: a single passage set is
exploratory, and controls only rule out "any edit of this size would do that".

*Surgery* compiles the procedure into the output projection (``compile_edit``) and checks that the compiled model's
logits equal the hooked model's (``equality_check``). Every edit is undone on exit; ``weights_fingerprint`` (SHA-256
over the raw bytes of the output projections) proves the restoration is bit-for-bit.
"""

from __future__ import annotations

import hashlib
import re
import string
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn

from assay.core.hooks import Intervention, intervene, neuron_dose_scale, record
from assay.core.stats import empirical_p_upper

from .audit import RecipeSpec, _merge, parse_recipe
from .causal import _next_logprobs

__all__ = ["MODES", "Procedure", "ProcedureResult", "EqualityResult", "parse_neurons", "resolve", "as_interventions",
           "check_range", "run_procedure", "run_recipe_procedure", "weights_fingerprint", "compile_edit",
           "compile_recipe", "tolerance", "equality_check", "recipe_equality_check", "prepare_recipe"]

MODES = ("add", "mul", "clamp", "mean")


@dataclass(frozen=True)
class Procedure:
    layer: int
    neurons: tuple[int, ...]
    mode: str = "add"
    value: float | None = 1.0  # unused for "mean"
    values: tuple[float, ...] | None = field(default=None, compare=False)  # resolved means (filled by ``resolve``)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.neurons:
            raise ValueError("a procedure needs at least one neuron")
        if self.mode != "mean" and self.value is None:
            raise ValueError(f"mode {self.mode!r} needs a value")

    def __str__(self) -> str:
        ns = ",".join(map(str, self.neurons))
        v = "" if self.mode == "mean" else f" {self.value:g}"
        return f"L{self.layer} N{ns} {self.mode}{v}"


MAX_NEURON_SPEC_CHARS = 65_536
MAX_PARSED_NEURONS = 65_536
_NEURON_TOKEN_RE = re.compile(r"^([0-9]+)(?:-([0-9]+))?$", re.ASCII)


def parse_neurons(
    s: str,
    *,
    max_count: int = MAX_PARSED_NEURONS,
    max_neuron: int | None = None,
) -> tuple[int, ...]:
    """``"5"``, ``"5, 9, 12"``, ``"N5; 7-9"`` or ``"5-8"`` -> neuron indices (sorted, unique).

    Bounded before anything is expanded: at most ``MAX_NEURON_SPEC_CHARS`` ASCII characters; each comma / semicolon
    separated token is ``[N]<int>`` or ``[N]<lo>-<hi>`` with ``lo <= hi``; with ``max_neuron`` every index must be
    ``< max_neuron``; each range spans at most ``max_count`` indices, all ranges together at most ``2 * max_count``,
    and the unique result at most ``max_count``. Anything else raises ``ValueError``.
    """
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1:
        raise ValueError("max_count must be an integer >= 1")
    if max_neuron is not None and (isinstance(max_neuron, bool) or not isinstance(max_neuron, int)
                                   or max_neuron < 1):
        raise ValueError("max_neuron must be an integer >= 1")
    if not isinstance(s, str):
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)):
            raise ValueError(f"neurons must be a string like '5, 9' or '5-8', got {type(s).__name__}")
        if int(s).bit_length() > 4 * MAX_NEURON_SPEC_CHARS:
            raise ValueError(f"neuron list is longer than {MAX_NEURON_SPEC_CHARS} characters")
        s = str(int(s))
    if len(s) > MAX_NEURON_SPEC_CHARS:
        raise ValueError(f"neuron list is longer than {MAX_NEURON_SPEC_CHARS} characters")
    if not s.isascii():
        raise ValueError("neuron list must be ASCII: write e.g. 5, 9 or 5-8")
    too_many = f"neuron selection exceeds maximum of {max_count} indices"
    out: set[int] = set()
    expanded = 0
    for part in s.replace(";", ",").split(","):
        part = part.strip(string.whitespace)
        if not part:
            continue
        if part[0] in "Nn":
            part = part[1:]
        m = _NEURON_TOKEN_RE.match(part)
        if m is None:
            raise ValueError(f"cannot read neuron {part[:32]!r}: write e.g. 5, 9 or 5-8")
        lo = int(m.group(1))
        hi = lo if m.group(2) is None else int(m.group(2))
        if hi < lo:
            raise ValueError(f"reversed neuron range {lo}-{hi}")
        if max_neuron is not None and hi >= max_neuron:
            raise ValueError(f"neurons must be in 0..{max_neuron - 1} (got {hi})")
        span = hi - lo + 1
        expanded += span
        if span > max_count or expanded > 2 * max_count:
            raise ValueError(too_many)
        out.update(range(lo, hi + 1))
        if len(out) > max_count:
            raise ValueError(too_many)
    if not out:
        raise ValueError("no neurons given")
    return tuple(sorted(out))


def resolve(h, proc: Procedure, texts: Sequence[str]) -> Procedure:
    """Fill in the mean activations for ``mode="mean"`` (over all real tokens of ``texts``)."""
    if proc.mode != "mean" or proc.values is not None:
        return proc
    acts = record(h, list(texts), layers=[proc.layer])
    m = acts[proc.layer][acts["mask"]].mean(0)
    return replace(proc, values=tuple(float(m[n]) for n in proc.neurons))


def as_interventions(proc: Procedure) -> list[Intervention]:
    ns = list(proc.neurons)
    if proc.mode == "mean":
        if proc.values is None:
            raise ValueError("call resolve() first: the means are not known yet")
        return [Intervention(proc.layer, ns, "clamp", list(proc.values))]
    return [Intervention(proc.layer, ns, proc.mode, float(proc.value))]


def check_range(h, proc: Procedure) -> None:
    if not 0 <= proc.layer < h.n_layers:
        raise ValueError(f"layer must be in 0..{h.n_layers - 1}")
    bad = [n for n in proc.neurons if not 0 <= n < h.d_mlp]
    if bad:
        raise ValueError(f"neurons must be in 0..{h.d_mlp - 1} (got {bad[:3]})")


# ----------------------------------------------------------------------------- procedures
@dataclass
class ProcedureResult:
    procedure: str
    n_passages: int
    n_tokens: int
    loss_before: float
    loss_after: float
    kl: float
    control_delta_loss: list[float]
    control_kl: list[float]
    control_neurons: list[list[int]]
    rank: int  # by KL; 1 = the target edit moves the model more than every control
    p: float

    @property
    def delta_loss(self) -> float:
        return self.loss_after - self.loss_before

    @property
    def n_controls(self) -> int:
        return len(self.control_kl)

    def caveat(self) -> str:
        return (f"Exploratory: {self.n_passages} passage(s), {self.n_tokens} predicted tokens, {self.n_controls} random "
                "same-layer controls of the same size and edit. Controls rule out 'any edit this size does that', "
                "nothing more; a claim needs fresh passages and a frozen pre-registration.")


def _loss_kl(h, texts, base_lp, valid, ids_next, sel) -> tuple[float, float]:
    lp, _ = _next_logprobs(h, texts)
    loss = float((-lp.gather(-1, ids_next[..., None])[..., 0])[sel].mean())
    kl = float((base_lp.exp() * (base_lp - lp)).sum(-1)[sel].mean())
    return loss, kl


def run_procedure(h, proc: Procedure, texts: Sequence[str] | str, n_controls: int = 19, seed: int = 0
                  ) -> ProcedureResult:
    """Loss and KL of the edit, and of the same edit on ``n_controls`` random same-size same-layer neuron sets."""
    texts = [texts] if isinstance(texts, str) else [t for t in texts if t.strip()]
    if not texts:
        raise ValueError("give at least one passage")
    check_range(h, proc)
    proc = resolve(h, proc, texts)
    base_lp, valid = _next_logprobs(h, texts)
    ids = h.model_inputs(texts)["input_ids"].to(base_lp.device)
    ids_next = torch.zeros_like(ids)
    ids_next[:, :-1] = ids[:, 1:]
    sel = valid.clone()
    sel[:, -1] = False
    sel &= torch.roll(valid, -1, 1)
    if not bool(sel.any()):
        raise ValueError("the passages are too short: no token has a next token to predict")
    loss_before = float((-base_lp.gather(-1, ids_next[..., None])[..., 0])[sel].mean())

    with intervene(h, as_interventions(proc)):
        loss_after, kl = _loss_kl(h, texts, base_lp, valid, ids_next, sel)

    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(h.d_mlp), proc.neurons)
    k = len(proc.neurons)
    ctl_n, ctl_dl, ctl_kl = [], [], []
    for _ in range(n_controls):
        ns = tuple(int(x) for x in sorted(rng.choice(pool, size=min(k, len(pool)), replace=False)))
        cp = resolve(h, replace(proc, neurons=ns, values=None), texts)
        with intervene(h, as_interventions(cp)):
            l2, k2 = _loss_kl(h, texts, base_lp, valid, ids_next, sel)
        ctl_n.append(list(ns))
        ctl_dl.append(l2 - loss_before)
        ctl_kl.append(k2)
    vals = [kl, loss_after, *ctl_kl, *ctl_dl]
    if not all(np.isfinite(v) for v in vals):
        raise FloatingPointError("non-finite loss or KL (the dose is probably far too large)")
    rank, p = empirical_p_upper(kl, ctl_kl)
    return ProcedureResult(str(proc), len(texts), int(sel.sum()), loss_before, loss_after, kl, ctl_dl, ctl_kl,
                           ctl_n, rank=rank, p=p)


# ----------------------------------------------------------------------------- surgery
def weights_fingerprint(h, layers: Sequence[int] | None = None) -> str:
    """sha256 over the output projection weights and biases of ``layers`` (all by default)."""
    d = hashlib.sha256()
    for i in layers if layers is not None else range(h.n_layers):
        mod = h.adapter.down_proj(i)
        for t in (mod.weight, getattr(mod, "bias", None)):
            if t is not None:
                d.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return d.hexdigest()


@contextmanager
def compile_edit(h, proc: Procedure) -> Iterator[dict]:
    """Edit the weights so the plain model computes what the hooked model computes; undo everything on exit.

    mul: column n of W_down is scaled. clamp/mean to c: c * W_down[:, n] goes into the bias and the column is zeroed.
    add (dose v): v * s_n * W_down[:, n] goes into the bias, with s_n the dose unit of ``core.hooks``.
    Yields a summary: which tensors changed and by how much.
    """
    if proc.mode == "mean" and proc.values is None:
        raise ValueError("call resolve() first: the means are not known yet")
    check_range(h, proc)
    mod = h.adapter.down_proj(proc.layer)
    W = h.w_out(proc.layer)  # [d_model, d_mlp] view
    ns = list(proc.neurons)
    saved_cols = W[:, ns].detach().clone()
    had_bias = getattr(mod, "bias", None) is not None
    saved_bias = mod.bias.detach().clone() if had_bias else None
    try:
        with torch.no_grad():
            if not had_bias and proc.mode != "mul":
                mod.bias = nn.Parameter(torch.zeros(W.shape[0], dtype=W.dtype, device=W.device))
            if proc.mode == "mul":
                W[:, ns] *= float(proc.value)
            elif proc.mode in ("clamp", "mean"):
                cs = proc.values if proc.mode == "mean" else [float(proc.value)] * len(ns)
                for j, c in zip(ns, cs):
                    mod.bias.add_(c * W[:, j])
                    W[:, j] = 0.0
            else:
                scale = neuron_dose_scale(h, proc.layer, ns).to(W.device)
                for j, s in zip(ns, scale):
                    mod.bias.add_(float(proc.value) * s.to(W.dtype) * W[:, j])
        changed = [f"layer {proc.layer} output projection: columns {ns[:8]}{'...' if len(ns) > 8 else ''}"]
        if proc.mode != "mul":
            changed.append(f"layer {proc.layer} output bias ({'edited' if had_bias else 'added'})")
        yield {"changed": changed, "bias_added": not had_bias and proc.mode != "mul"}
    finally:
        with torch.no_grad():
            W[:, ns] = saved_cols
            if had_bias:
                mod.bias.copy_(saved_bias)
            elif getattr(mod, "bias", None) is not None:
                mod.bias = None


def tolerance(dtype: torch.dtype) -> float:
    """Max |logit difference| accepted as 'equal' (summation order differs between a hook and a weight edit)."""
    return {torch.float64: 1e-9, torch.float32: 1e-3}.get(dtype, 5e-2)


@dataclass
class EqualityResult:
    procedure: str
    max_abs_diff: float
    tolerance: float
    equal: bool
    edit_effect: float  # max |logit change| the edit causes, so "equal" is not trivially true
    restored: bool  # fingerprint_after == fingerprint_before, bit for bit
    changed: list[str]
    dtype: str
    fingerprint_before: str = ""  # SHA-256 of the edited layer's output projection before compiling
    fingerprint_after: str = ""  # ... and after the compiled edit was undone

    def caveat(self) -> str:
        return (f"Compared logits on every real token of the passages in {self.dtype}. Equality within "
                f"{self.tolerance:g} shows the compiled weights do what the hooks do on these inputs; it does not "
                "check generation settings or other models.")


def equality_check(h, proc: Procedure, texts: Sequence[str] | str) -> EqualityResult:
    """Hooked vs weight-compiled logits on every real token of ``texts``, plus the bit-for-bit restoration check."""
    texts = [texts] if isinstance(texts, str) else [t for t in texts if t.strip()]
    if not texts:
        raise ValueError("give at least one passage")
    proc = resolve(h, proc, texts)
    before = weights_fingerprint(h, [proc.layer])
    mask = h.tokenize(texts)["attention_mask"].bool()
    with torch.no_grad():
        base = h.forward(texts)[mask].double()
        with intervene(h, as_interventions(proc)):
            live = h.forward(texts)[mask].double()
        with compile_edit(h, proc) as info:
            compiled = h.forward(texts)[mask].double()
    diff = float((live - compiled).abs().max())
    tol = tolerance(h.dtype)
    after = weights_fingerprint(h, [proc.layer])
    return EqualityResult(str(proc), diff, tol, diff <= tol, float((live - base).abs().max()), after == before,
                          info["changed"], str(h.dtype), fingerprint_before=before, fingerprint_after=after)


# ----------------------------------------------------------------------------- multi-layer recipes
def _prepare_recipe(h, recipe: RecipeSpec | str) -> RecipeSpec:
    spec = parse_recipe(recipe) if isinstance(recipe, str) else recipe
    if not isinstance(spec, RecipeSpec):
        raise TypeError("recipe must be a RecipeSpec or a recipe string")
    if not spec.terms:
        raise ValueError("empty recipe")
    keys = [(t.layer, t.neuron) for t in spec.terms]
    if len(set(keys)) < len(keys):
        spec = RecipeSpec(terms=tuple(_merge(list(spec.terms))), units=spec.units, model=spec.model,
                          name=spec.name, prompt=spec.prompt)
    for t in spec.terms:
        if not 0 <= t.layer < h.n_layers:
            raise ValueError(f"layer must be in 0..{h.n_layers - 1} (got {t.layer})")
        if not 0 <= t.neuron < h.d_mlp:
            raise ValueError(f"neurons must be in 0..{h.d_mlp - 1} (got {t.neuron})")
    return spec


@contextmanager
def compile_recipe(h, recipe: RecipeSpec | str) -> Iterator[dict]:
    """Compile an entire multi-layer :class:`RecipeSpec` into ``down_proj`` biases across every touched layer.

    Undoes every added or modified bias bit-for-bit in ``finally:``. Yields a summary of changed layers and biases.
    """
    spec = _prepare_recipe(h, recipe)
    by_layer: dict[int, list[tuple[int, float]]] = {}
    for t in spec.terms:
        by_layer.setdefault(t.layer, []).append((t.neuron, float(t.dose)))
    layers = sorted(by_layer)

    # Pre-compute dose scales BEFORE mutating any weight so calibration forwards see clean weights.
    scales_by_layer: dict[int, torch.Tensor | None] = {}
    for L in layers:
        ns = [n for n, _ in by_layer[L]]
        scales_by_layer[L] = neuron_dose_scale(h, L, ns) if spec.units == "resid" else None

    saved: list[tuple[nn.Module, bool, torch.Tensor | None]] = []
    changed: list[str] = []
    biases_added: list[int] = []
    try:
        with torch.no_grad():
            for L in layers:
                mod = h.adapter.down_proj(L)
                W = h.w_out(L)  # [d_model, d_mlp] view
                had_bias = getattr(mod, "bias", None) is not None
                saved_bias = mod.bias.detach().clone() if had_bias else None
                saved.append((mod, had_bias, saved_bias))
                if not had_bias:
                    mod.bias = nn.Parameter(torch.zeros(W.shape[0], dtype=W.dtype, device=W.device))
                    biases_added.append(L)
                pairs = by_layer[L]
                sc = scales_by_layer[L]
                for idx_i, (n, dose) in enumerate(pairs):
                    if sc is not None:
                        step = float(dose) * sc[idx_i].to(device=W.device, dtype=W.dtype)
                    else:
                        step = torch.tensor(dose, device=W.device, dtype=W.dtype)
                    mod.bias.add_(step * W[:, n])
                ns = [n for n, _ in pairs]
                changed.append(
                    f"layer {L} output bias ({'edited' if had_bias else 'added'}; "
                    f"neurons {ns[:8]}{'...' if len(ns) > 8 else ''})"
                )
        yield {
            "recipe": spec.canonical_str,
            "layers": layers,
            "changed": changed,
            "biases_added": biases_added,
        }
    finally:
        with torch.no_grad():
            for mod, had_bias, saved_bias in saved:
                if had_bias and saved_bias is not None:
                    mod.bias.copy_(saved_bias)
                elif getattr(mod, "bias", None) is not None:
                    mod.bias = None


def recipe_equality_check(h, recipe: RecipeSpec | str, texts: Sequence[str] | str) -> EqualityResult:
    """Hooked vs multi-layer weight-compiled logits on every real token of ``texts``, plus SHA-256 restoration."""
    texts = [texts] if isinstance(texts, str) else [t for t in texts if t.strip()]
    if not texts:
        raise ValueError("give at least one passage")
    spec = _prepare_recipe(h, recipe)
    layers = list(spec.layers)
    before = weights_fingerprint(h, layers)
    mask = h.tokenize(texts)["attention_mask"].bool()
    with torch.no_grad():
        base = h.forward(texts)[mask].double()
        with intervene(h, spec.to_interventions()):
            live = h.forward(texts)[mask].double()
        with compile_recipe(h, spec) as info:
            compiled = h.forward(texts)[mask].double()
    diff = float((live - compiled).abs().max())
    tol = tolerance(h.dtype)
    after = weights_fingerprint(h, layers)
    return EqualityResult(
        spec.canonical_str,
        diff,
        tol,
        diff <= tol,
        float((live - base).abs().max()),
        after == before,
        info["changed"],
        str(h.dtype),
        fingerprint_before=before,
        fingerprint_after=after,
    )


def run_recipe_procedure(
    h,
    recipe: RecipeSpec | str,
    texts: Sequence[str] | str,
    n_controls: int = 19,
    seed: int = 0,
) -> ProcedureResult:
    """Loss and KL of a multi-layer recipe against ``n_controls`` random same-layer-profile neuron sets."""
    texts = [texts] if isinstance(texts, str) else [t for t in texts if t.strip()]
    if not texts:
        raise ValueError("give at least one passage")
    spec = _prepare_recipe(h, recipe)
    base_lp, valid = _next_logprobs(h, texts)
    ids = h.model_inputs(texts)["input_ids"].to(base_lp.device)
    ids_next = torch.zeros_like(ids)
    ids_next[:, :-1] = ids[:, 1:]
    sel = valid.clone()
    sel[:, -1] = False
    sel &= torch.roll(valid, -1, 1)
    if not bool(sel.any()):
        raise ValueError("the passages are too short: no token has a next token to predict")
    loss_before = float((-base_lp.gather(-1, ids_next[..., None])[..., 0])[sel].mean())

    with intervene(h, spec.to_interventions()):
        loss_after, kl = _loss_kl(h, texts, base_lp, valid, ids_next, sel)

    by_layer: dict[int, list[tuple[int, float]]] = {}
    for t in spec.terms:
        by_layer.setdefault(t.layer, []).append((t.neuron, float(t.dose)))

    rng = np.random.default_rng(seed)
    ctl_n: list[list[int]] = []
    ctl_dl: list[float] = []
    ctl_kl: list[float] = []
    for _ in range(n_controls):
        ivs: list[Intervention] = []
        picked_flat: list[int] = []
        for L in sorted(by_layer):
            used = [n for n, _ in by_layer[L]]
            doses = [d for _, d in by_layer[L]]
            pool = np.setdiff1d(np.arange(h.d_mlp), used)
            k_L = len(used)
            src_pool = pool if len(pool) >= k_L else np.arange(h.d_mlp)
            ns = [int(x) for x in rng.choice(src_pool, size=k_L, replace=False)]
            picked_flat.extend(ns)
            ivs.append(Intervention(L, ns, "add", doses, units=spec.units))
        with intervene(h, ivs):
            l2, k2 = _loss_kl(h, texts, base_lp, valid, ids_next, sel)
        ctl_n.append(picked_flat)
        ctl_dl.append(l2 - loss_before)
        ctl_kl.append(k2)
    vals = [kl, loss_after, *ctl_kl, *ctl_dl]
    if not all(np.isfinite(v) for v in vals):
        raise FloatingPointError("non-finite loss or KL (the dose is probably far too large)")
    rank, p = empirical_p_upper(kl, ctl_kl)
    return ProcedureResult(
        spec.canonical_str,
        len(texts),
        int(sel.sum()),
        loss_before,
        loss_after,
        kl,
        ctl_dl,
        ctl_kl,
        ctl_n,
        rank=rank,
        p=p,
    )


prepare_recipe = _prepare_recipe

