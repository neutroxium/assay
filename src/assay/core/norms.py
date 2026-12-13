"""Median residual-norm calibration: the unit of every ``add`` dose.

``residual_unit(h, layer)`` = median over calibration tokens of the L2 norm of the
residual stream at the **output of decoder layer ``layer``** (i.e. after its MLP
has written). Calibration text: the first ``n_texts`` passages of the built-in
calibration half (``core._passages.calibration_passages``, disjoint from every default
held-out evaluation passage), truncated to ``max_length`` tokens; the first token of
each sequence (attention-sink outlier) and padding are excluded. All assay hooks are
suspended during calibration, so active interventions never contaminate it.

Results are cached in memory on the handle and on disk under
``<cache_dir()>/resid_norms/`` keyed by model name, dtype and shape. ``cache_dir()`` is
``$ASSAY_CACHE_DIR`` if set, else ``~/.cache/assay``. Tiny test models (names starting
with ``tiny-``) are only cached in memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ._passages import calibration_passages
from .model import ModelHandle

__all__ = ["residual_norms", "residual_unit", "unit", "cache_dir", "CALIB_VERSION", "atomic_write_text"]

CALIB_VERSION = 2


def cache_dir() -> Path:
    """On-disk cache root: ``$ASSAY_CACHE_DIR`` if set, else ``~/.cache/assay``."""
    env = os.environ.get("ASSAY_CACHE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "assay"


def _weights_key(h: ModelHandle) -> str:
    """Fast deterministic fingerprint over model identity, revision, local file metadata, and parameter samples."""
    d = hashlib.sha256()
    d.update(f"{h.name}|{h.meta.get('revision') or ''}|{h.meta.get('source_dir') or ''}\n".encode())
    for ad in h.meta.get("adapters") or []:  # merged LoRA adapters change every targeted weight
        d.update(f"adapter|{ad.get('sha256') if isinstance(ad, dict) else ad}\n".encode())
    src = h.meta.get("source_dir")
    if src:
        root = Path(src)
        if root.is_dir():
            for fp in sorted(root.iterdir()):
                if fp.is_file() and (fp.suffix in {".safetensors", ".bin", ".json"}):
                    try:
                        st = fp.stat()
                        d.update(f"{fp.name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
                    except OSError:
                        pass
    for name, p in h.model.named_parameters():
        flat = p.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
        n = int(flat.numel())
        d.update(f"{name}|{p.dtype}|{tuple(p.shape)}|".encode())
        if n <= 192:
            d.update(flat.numpy().tobytes())
        else:
            mid = n // 2
            d.update(flat[:64].numpy().tobytes())
            d.update(flat[mid - 32 : mid + 32].numpy().tobytes())
            d.update(flat[-64:].numpy().tobytes())
    return d.hexdigest()[:16]


def _cache_path(h: ModelHandle, n_texts: int, max_length: int) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", h.name)[-64:]
    wkey = _weights_key(h)
    tag = f"{h.name}|{h.meta.get('revision') or ''}|{wkey}|{h.dtype}|{h.n_layers}|{h.d_model}|{h.d_mlp}|{n_texts}|{max_length}|v{CALIB_VERSION}"
    digest = hashlib.sha256(tag.encode()).hexdigest()[:16]
    return cache_dir() / "resid_norms" / f"{safe}__{digest}.json"


def _calib_texts(n_texts: int) -> list[str]:
    """Built-in calibration passages (striding through categories so a small n still covers diverse text)."""
    return calibration_passages(n_texts)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to a temp file in ``path.parent``, fsync, and atomically swap into ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def residual_norms(
    h: ModelHandle,
    texts: Sequence[str] | None = None,
    n_texts: int = 24,
    max_length: int = 128,
    batch_size: int = 8,
    force: bool = False,
) -> np.ndarray:
    """Median ||resid|| after each layer, float64 array ``[n_layers]`` (cached)."""
    key = ("resid_norms", n_texts, max_length) if texts is None else None
    if key is not None and not force and key in h._cache:
        return h._cache[key]
    path = _cache_path(h, n_texts, max_length) if texts is None else None
    use_disk = path is not None and not h.name.startswith("tiny-")
    if use_disk and not force and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            arr = np.asarray(data["norms"], dtype=np.float64)
            if arr.shape == (h.n_layers,):
                h._cache[key] = arr
                return arr
        except Exception:
            pass

    from .hooks import suspended

    txts = list(texts) if texts is not None else _calib_texts(n_texts)
    per_layer: list[list[torch.Tensor]] = [[] for _ in range(h.n_layers)]
    cur: dict[int, torch.Tensor] = {}

    def mk(l: int):
        def fn(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            cur[l] = hs.detach().float().norm(dim=-1)

        return fn

    handles = [h.adapter.layer(l).register_forward_hook(mk(l)) for l in range(h.n_layers)]
    try:
        with suspended(h), torch.no_grad():
            for s in range(0, len(txts), batch_size):
                enc = h.tokenize(txts[s : s + batch_size], max_length=max_length)
                mask = enc["attention_mask"].bool()
                keep = mask.clone()
                first = mask.long().argmax(1)  # first real token (attention-sink outlier)
                keep[torch.arange(keep.shape[0]), first] = False
                if keep.sum() == 0:
                    keep = mask
                cur.clear()
                h.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                for l in range(h.n_layers):
                    per_layer[l].append(cur[l][keep].cpu())
    finally:
        for hd in handles:
            hd.remove()
    arr = np.asarray([float(torch.cat(v).median()) for v in per_layer], dtype=np.float64)
    if key is not None:
        h._cache[key] = arr
    if use_disk:
        try:
            payload = json.dumps(
                {
                    "model": h.name,
                    "dtype": str(h.dtype),
                    "norms": arr.tolist(),
                    "n_texts": n_texts,
                    "max_length": max_length,
                    "version": CALIB_VERSION,
                },
                allow_nan=False,
            )
            _atomic_write_text(path, payload)
        except (OSError, ValueError):
            pass
    return arr


def residual_unit(h: ModelHandle, layer: int) -> float:
    """Median L2 norm of the residual stream after ``layer`` (dose unit for ``add``/``ResidAdd``)."""
    if not 0 <= layer < h.n_layers:
        raise IndexError(f"layer {layer} out of range [0, {h.n_layers})")
    return float(residual_norms(h)[layer])


unit = residual_unit
atomic_write_text = _atomic_write_text
