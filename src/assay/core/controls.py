"""Control models: the same architecture with its learned structure destroyed.

Every interpretability rate needs a "legible by chance" baseline (SAEs on random-weight transformers
score about as well as on trained ones). A control handle runs through exactly the same pipeline (audits,
ablations, steering, phase sweeps), so a pass rate can be reported as *trained minus control*.

Modes:

* ``"reinit"``: every transformer block is re-initialised with the model's own initialiser
  (``config.initializer_range``); embeddings and the unembedding are kept by default so tokens keep
  their identity (otherwise nothing could look interpretable and the baseline would be trivially 0).
* ``"permute"``: every weight matrix of every block has its entries shuffled. The weight distribution
  (scale, sparsity, outliers) is preserved exactly; all learned structure is destroyed.

The control is a deep copy: the original handle is never modified. Its ``name`` gets a
``#control=<mode>-s<seed>`` suffix, so scans and logs of the control can never be mistaken for the real
model's.
"""

from __future__ import annotations

import copy

import torch

from .model import ModelHandle
from .registry import Adapter

__all__ = ["MODES", "control_name", "make_control"]

MODES = ("reinit", "permute")


def control_name(name: str, mode: str, seed: int) -> str:
    return f"{name}#control={mode}-s{seed}"


def _blocks(h: ModelHandle):
    return list(h.adapter.layers())


@torch.no_grad()
def make_control(h: ModelHandle, mode: str = "reinit", seed: int = 0, keep_embeddings: bool = True) -> ModelHandle:
    """A new handle whose transformer blocks have no learned structure (see module docstring)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    model = copy.deepcopy(h.model)
    for m in model.modules():  # the copy must not carry the original handle's hooks
        m._forward_pre_hooks.clear()
        m._forward_hooks.clear()
        if hasattr(m, "_forward_hooks_with_kwargs"):
            m._forward_hooks_with_kwargs.clear()
            m._forward_pre_hooks_with_kwargs.clear()
    gen = torch.Generator().manual_seed(seed)
    ctl = ModelHandle(model=model, tokenizer=h.tokenizer, name=control_name(h.name, mode, seed),
                      adapter=Adapter(h.adapter.spec, model),
                      device=h.device, dtype=h.dtype, max_length=h.max_length,
                      meta={**h.meta, "control": {"mode": mode, "seed": seed, "keep_embeddings": keep_embeddings,
                                                  "of": h.name}})
    std = float(getattr(ctl.adapter.text_config, "initializer_range", 0.02) or 0.02)
    for block in _blocks(ctl):
        for name, p in block.named_parameters():
            if mode == "permute":
                flat = p.data.reshape(-1)
                flat.copy_(flat[torch.randperm(flat.numel(), generator=gen)])
            elif p.dim() >= 2:  # linear weights: N(0, std), as HF's _init_weights does
                p.data.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * std)
            elif "norm" in name.lower() or name.endswith(("ln_1.weight", "ln_2.weight")):
                p.data.fill_(0.0 if _zero_centred_norm(block, name) else 1.0)
            else:  # biases
                p.data.zero_()
    if not keep_embeddings:
        emb = ctl.adapter.embed()
        emb.weight.data.copy_(torch.randn(emb.weight.shape, generator=gen).to(emb.weight.dtype) * std)
        if ctl.adapter.tied or ctl.meta.get("tie_word_embeddings"):
            ctl.adapter.ensure_tied(True)
    return ctl


def _zero_centred_norm(block, name: str) -> bool:
    """Gemma / Qwen3.5-style norms store (1 + w): their identity is w = 0."""
    mod = block
    for part in name.split(".")[:-1]:
        mod = getattr(mod, part)
    probe = torch.ones(1, mod.weight.shape[0], dtype=mod.weight.dtype, device=mod.weight.device)
    saved = mod.weight.data.clone()
    try:
        mod.weight.data.zero_()
        out = mod(probe)
    except Exception:  # noqa: BLE001  not a callable norm: fall back to w = 1
        return False
    finally:
        mod.weight.data.copy_(saved)
    return bool(out.abs().sum() > 0)  # with w = 0, a (1 + w) norm still passes the input through
