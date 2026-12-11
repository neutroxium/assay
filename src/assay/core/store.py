"""On-disk activation index: per-neuron stats and top-k contexts for both poles.

    from assay.core.store import ActivationStore
    st = ActivationStore.build(h, Corpus.builtin(), layers=[10, 11], ctx=128)
    st.top_k(10, 7757, k=10, pole="+")     # list of dicts with value, window, position, token, context
    st.mean(10), st.max(10), st.min(10), st.std(10), st.quantiles(10)     # arrays [d_mlp] / [d_mlp, Q]
    st.save("runs/stores/qwen3-0.6b"); ActivationStore.load("runs/stores/qwen3-0.6b")

Statistics are over every real (non-padding) token of every window, BOS included
unless ``skip_bos=True`` (default True: the BOS position is excluded from all stats
and top-k because its activations are outliers). Quantiles are estimated from a
seeded uniform reservoir of ``quantile_samples`` token positions per layer (shared
by all neurons). ``top_k`` keeps ``k_store`` candidates per neuron and pole;
``unique_windows=True`` returns at most one hit per window.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .corpus import Corpus, Window, batch_windows
from .model import ModelHandle

__all__ = ["ActivationStore", "QUANTILE_LEVELS", "TOP_NEURON_METRICS"]

QUANTILE_LEVELS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
TOP_NEURON_METRICS = ("std", "max", "abs_max", "sparsity", "skew")


@dataclass
class _LayerStats:
    d_mlp: int
    k: int
    count: int = 0
    sum: torch.Tensor = None  # float64 [d]
    sumsq: torch.Tensor = None
    max: torch.Tensor = None
    min: torch.Tensor = None
    n_pos: torch.Tensor = None  # count of act > 0
    top_v: torch.Tensor = None  # [d, k] float32 (desc)
    top_i: torch.Tensor = None  # [d, k] int64 global token id
    bot_v: torch.Tensor = None  # [d, k] (asc, most negative first)
    bot_i: torch.Tensor = None
    reservoir: list = field(default_factory=list)

    def __post_init__(self) -> None:
        d = self.d_mlp
        self.sum = torch.zeros(d, dtype=torch.float64)
        self.sumsq = torch.zeros(d, dtype=torch.float64)
        self.max = torch.full((d,), -float("inf"))
        self.min = torch.full((d,), float("inf"))
        self.n_pos = torch.zeros(d, dtype=torch.long)
        self.top_v = torch.full((d, 0), -float("inf"))
        self.top_i = torch.zeros((d, 0), dtype=torch.long)
        self.bot_v = torch.full((d, 0), float("inf"))
        self.bot_i = torch.zeros((d, 0), dtype=torch.long)

    def update(self, a: torch.Tensor, gid: torch.Tensor) -> None:
        """a: [N, d] float32 valid-token activations, gid: [N] global token ids."""
        if a.shape[0] == 0:
            return
        a64 = a.double()
        self.count += a.shape[0]
        self.sum += a64.sum(0)
        self.sumsq += (a64 * a64).sum(0)
        self.max = torch.maximum(self.max, a.max(0).values)
        self.min = torch.minimum(self.min, a.min(0).values)
        self.n_pos += (a > 0).sum(0)
        at = a.t()  # [d, N]
        kk = min(self.k, at.shape[1])
        tv, ti = at.topk(kk, dim=1, largest=True)
        bv, bi = at.topk(kk, dim=1, largest=False)
        g = gid[None, :].expand(at.shape[0], -1)
        cand_v = torch.cat([self.top_v, tv], 1)
        cand_i = torch.cat([self.top_i, g.gather(1, ti)], 1)
        k2 = min(self.k, cand_v.shape[1])
        v, j = cand_v.topk(k2, dim=1, largest=True)
        self.top_v, self.top_i = v, cand_i.gather(1, j)
        cand_v = torch.cat([self.bot_v, bv], 1)
        cand_i = torch.cat([self.bot_i, g.gather(1, bi)], 1)
        v, j = cand_v.topk(k2, dim=1, largest=False)
        self.bot_v, self.bot_i = v, cand_i.gather(1, j)


class ActivationStore:
    """Per-neuron activation statistics and top-k contexts for a set of layers."""

    def __init__(self, meta: dict, arrays: dict[str, np.ndarray], windows: np.ndarray, window_lens: np.ndarray,
                 window_docs: list[dict], tokenizer: Any = None) -> None:
        self.meta = meta
        self.arrays = arrays
        self.window_ids = windows          # int32 [n_windows, ctx] (padded with -1)
        self.window_lens = window_lens     # int32 [n_windows]
        self.window_docs = window_docs     # [{"doc_id", "start", "n_prefix"}]
        self.tokenizer = tokenizer

    # ----------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        h: ModelHandle,
        corpus: Corpus | Sequence[str],
        layers: Sequence[int] | int | None = None,
        ctx: int = 128,
        batch_size: int = 8,
        k_store: int = 32,
        max_windows: int | None = None,
        quantile_samples: int = 2048,
        skip_bos: bool = True,
        seed: int = 0,
        progress: bool = False,
    ) -> ActivationStore:
        """Stream ``corpus`` through ``h`` and index the neurons of ``layers`` (default: all)."""
        from .hooks import record

        if not isinstance(corpus, Corpus):
            corpus = Corpus.from_texts(list(corpus))
        if layers is None:
            layers = list(range(h.n_layers))
        elif isinstance(layers, (int, np.integer)):
            layers = [int(layers)]
        layers = [int(l) for l in layers]
        wins: list[Window] = corpus.windows(h.tokenizer, ctx=ctx, max_windows=max_windows)
        if not wins:
            raise ValueError("corpus produced no windows")
        stats = {l: _LayerStats(h.d_mlp, k_store) for l in layers}
        rng = np.random.default_rng(seed)
        res_cap = int(quantile_samples)
        reservoir: dict[int, torch.Tensor] = {}
        seen = 0
        res_gid: list[int] = []
        pad = getattr(h.tokenizer, "pad_token_id", None) or 0
        t0 = time.time()
        for bi, (ids, mask, widx) in enumerate(batch_windows(wins, batch_size, pad_id=pad)):
            acts = record(h, {"input_ids": ids, "attention_mask": mask}, layers=layers)
            valid = acts["mask"].clone()
            if skip_bos:
                for r, wi in enumerate(widx):
                    if wins[wi].n_prefix:
                        valid[r, : wins[wi].n_prefix] = False
            T = ids.shape[1]
            gid_full = torch.tensor(widx, dtype=torch.long)[:, None] * ctx + torch.arange(T)[None, :]
            gid = gid_full[valid]
            # reservoir sampling of token positions (shared across layers)
            n_new = int(gid.shape[0])
            keep_rows: list[int] = []
            replace_slots: list[int] = []
            for j in range(n_new):
                seen += 1
                if len(res_gid) + len(keep_rows) < res_cap:
                    keep_rows.append(j)
                    replace_slots.append(-1)
                else:
                    r = int(rng.integers(0, seen))
                    if r < res_cap:
                        keep_rows.append(j)
                        replace_slots.append(r)
            for l in layers:
                a = acts[l][valid]
                stats[l].update(a, gid)
                if keep_rows:
                    rows = a[keep_rows].to(torch.float16)
                    buf = reservoir.get(l)
                    app = [i for i, s in enumerate(replace_slots) if s < 0]
                    rep = [(i, s) for i, s in enumerate(replace_slots) if s >= 0]
                    if app:
                        buf = rows[app] if buf is None else torch.cat([buf, rows[app]], 0)
                    for i, s in rep:
                        buf[s] = rows[i]
                    reservoir[l] = buf
            for i, s in enumerate(replace_slots):
                if s < 0:
                    res_gid.append(int(gid[keep_rows[i]]))
                else:
                    res_gid[s] = int(gid[keep_rows[i]])
            if progress and bi % 10 == 0:
                print(f"[store] batch {bi} windows {min((bi + 1) * batch_size, len(wins))}/{len(wins)} "
                      f"{time.time() - t0:.1f}s", flush=True)

        arrays: dict[str, np.ndarray] = {}
        q = np.asarray(QUANTILE_LEVELS)
        for l, s in stats.items():
            n = max(s.count, 1)
            mean = (s.sum / n)
            var = (s.sumsq / n - mean * mean).clamp_min(0)
            arrays[f"L{l}.mean"] = mean.float().numpy()
            arrays[f"L{l}.std"] = var.sqrt().float().numpy()
            arrays[f"L{l}.max"] = s.max.numpy()
            arrays[f"L{l}.min"] = s.min.numpy()
            arrays[f"L{l}.frac_pos"] = (s.n_pos.double() / n).float().numpy()
            arrays[f"L{l}.top_v"] = s.top_v.numpy()
            arrays[f"L{l}.top_i"] = s.top_i.numpy()
            arrays[f"L{l}.bot_v"] = s.bot_v.numpy()
            arrays[f"L{l}.bot_i"] = s.bot_i.numpy()
            buf = reservoir.get(l)
            if buf is not None and buf.shape[0]:
                arrays[f"L{l}.quantiles"] = np.quantile(buf.float().numpy(), q, axis=0).T.astype(np.float32)
            else:
                arrays[f"L{l}.quantiles"] = np.zeros((h.d_mlp, len(q)), np.float32)

        W = np.full((len(wins), ctx), -1, dtype=np.int32)
        lens = np.zeros(len(wins), dtype=np.int32)
        for w in wins:
            W[w.index, : len(w)] = w.input_ids
            lens[w.index] = len(w)
        meta = {
            "model": h.name,
            "family": h.family,
            "dtype": str(h.dtype),
            "layers": layers,
            "d_mlp": h.d_mlp,
            "ctx": ctx,
            "k_store": k_store,
            "n_windows": len(wins),
            "n_tokens": int(next(iter(stats.values())).count),
            "skip_bos": skip_bos,
            "quantile_levels": list(QUANTILE_LEVELS),
            "quantile_samples": len(res_gid),
            "seed": seed,
            "corpus": corpus.name,
            "n_docs": len(corpus),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        docs = [{"doc_id": w.doc_id, "doc": w.doc, "start": w.start, "n_prefix": w.n_prefix} for w in wins]
        return cls(meta, arrays, W, lens, docs, tokenizer=h.tokenizer)

    # ------------------------------------------------------------- accessors
    @property
    def layers(self) -> list[int]:
        return list(self.meta["layers"])

    def _arr(self, layer: int, key: str) -> np.ndarray:
        k = f"L{layer}.{key}"
        if k not in self.arrays:
            raise KeyError(f"layer {layer} not in store (layers: {self.layers})")
        return self.arrays[k]

    def _stat(self, layer: int, key: str, neuron: int | None):
        a = self._arr(layer, key)
        return a if neuron is None else a[neuron]

    def mean(self, layer: int, neuron: int | None = None):
        """Mean activation over all indexed tokens: array [d_mlp] or float."""
        return self._stat(layer, "mean", neuron)

    def std(self, layer: int, neuron: int | None = None):
        return self._stat(layer, "std", neuron)

    def max(self, layer: int, neuron: int | None = None):
        return self._stat(layer, "max", neuron)

    def min(self, layer: int, neuron: int | None = None):
        return self._stat(layer, "min", neuron)

    def frac_pos(self, layer: int, neuron: int | None = None):
        """Fraction of tokens with activation > 0."""
        return self._stat(layer, "frac_pos", neuron)

    def quantiles(self, layer: int, neuron: int | None = None):
        """Quantiles at ``QUANTILE_LEVELS``: array [d_mlp, Q] or [Q]."""
        return self._stat(layer, "quantiles", neuron)

    @property
    def quantile_levels(self) -> list[float]:
        return list(self.meta["quantile_levels"])

    def _quantile_skew(self, layer: int) -> np.ndarray:
        """Galton/Bowley quantile skewness ``(q95 + q05 - 2*q50) / (q95 - q05)`` in ``[-1, 1]``."""
        qs = self.quantiles(layer).astype(np.float64)
        levels = np.asarray(self.quantile_levels, dtype=np.float64)
        i_lo = int(np.argmin(np.abs(levels - 0.05)))
        i_mid = int(np.argmin(np.abs(levels - 0.5)))
        i_hi = int(np.argmin(np.abs(levels - 0.95)))
        lo, mid, hi = qs[:, i_lo], qs[:, i_mid], qs[:, i_hi]
        span = hi - lo
        num = hi + lo - 2.0 * mid
        out = np.zeros_like(span)
        valid = span > 1e-12
        out[valid] = np.clip(num[valid] / span[valid], -1.0, 1.0)
        return out

    def top_neurons(self, layer: int, k: int = 20, *, by: str = "std") -> list[dict[str, Any]]:
        """Top-``k`` neurons of ``layer`` ranked descending by ``by`` (std, max, abs_max, sparsity, skew)."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        if by not in TOP_NEURON_METRICS:
            raise ValueError(f"by must be one of {TOP_NEURON_METRICS}, got {by!r}")
        mean = self.mean(layer).astype(np.float64)
        std = self.std(layer).astype(np.float64)
        mx = self.max(layer).astype(np.float64)
        mn = self.min(layer).astype(np.float64)
        fp = self.frac_pos(layer).astype(np.float64)
        if by == "std":
            score = std
        elif by == "max":
            score = mx
        elif by == "abs_max":
            score = np.maximum(np.abs(mx), np.abs(mn))
        elif by == "sparsity":
            score = 1.0 - fp
        else:
            score = self._quantile_skew(layer)
        order = np.argsort(-score, kind="stable")[: int(k)]
        return [
            {
                "layer": int(layer),
                "neuron": int(n),
                "metric": by,
                "score": float(score[n]),
                "mean": float(mean[n]),
                "std": float(std[n]),
                "max": float(mx[n]),
                "min": float(mn[n]),
                "frac_pos": float(fp[n]),
            }
            for n in order
        ]

    def dead_neurons(
        self,
        layer: int,
        *,
        abs_max_threshold: float = 1e-3,
        std_threshold: float | None = None,
    ) -> list[int]:
        """Sorted indices of dead/near-silent neurons in ``layer`` with ``abs_max <= abs_max_threshold`` (or
        ``std <= std_threshold`` when given)."""
        if isinstance(abs_max_threshold, bool) or not (
            isinstance(abs_max_threshold, (int, float)) and math.isfinite(abs_max_threshold) and abs_max_threshold >= 0
        ):
            raise ValueError(f"abs_max_threshold must be a finite number >= 0, got {abs_max_threshold!r}")
        if std_threshold is not None and (
            isinstance(std_threshold, bool)
            or not (isinstance(std_threshold, (int, float)) and math.isfinite(std_threshold) and std_threshold >= 0)
        ):
            raise ValueError(f"std_threshold must be a finite number >= 0 or None, got {std_threshold!r}")
        abs_max = np.maximum(np.abs(self.max(layer)), np.abs(self.min(layer)))
        mask = abs_max <= float(abs_max_threshold)
        if std_threshold is not None:
            mask = mask | (self.std(layer) <= float(std_threshold))
        return [int(i) for i in np.flatnonzero(mask)]

    def search_token(
        self,
        query: str,
        *,
        layers: Sequence[int] | None = None,
        pole: str = "+",
        case_sensitive: bool = False,
        top_k_per_neuron: int = 10,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Find neurons whose stored top-``k`` hits match token substring ``query``.

        ``pole`` may be ``"+"``, ``"-"``, or ``"both"``. Results are sorted by ``(-n_matches, -|best_value|, layer,
        neuron)`` and capped at ``limit``.
        """
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        if pole not in ("+", "-", "both"):
            raise ValueError(f"pole must be '+', '-', or 'both', got {pole!r}")
        if isinstance(top_k_per_neuron, bool) or not isinstance(top_k_per_neuron, (int, np.integer)) or int(top_k_per_neuron) < 1:
            raise ValueError(f"top_k_per_neuron must be >= 1, got {top_k_per_neuron!r}")
        if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or int(limit) < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        target_layers = list(self.layers) if layers is None else [int(l) for l in layers]
        poles = ("+", "-") if pole == "both" else (pole,)
        needle = query if case_sensitive else query.lower()
        ctx = int(self.meta["ctx"])
        d_mlp = int(self.meta["d_mlp"])
        tok = self.tokenizer
        tok_cache: dict[int, str] = {}

        def _dec_tok(tid: int) -> str:
            s = tok_cache.get(tid)
            if s is None:
                s = str(tid) if tok is None else tok.decode([tid])
                tok_cache[tid] = s
            return s

        k_lim = int(top_k_per_neuron)
        results: list[dict[str, Any]] = []
        for L in target_layers:
            for pl in poles:
                v_arr = self._arr(L, "top_v" if pl == "+" else "bot_v")
                g_arr = self._arr(L, "top_i" if pl == "+" else "bot_i")
                k_eff = min(k_lim, v_arr.shape[1])
                for n in range(d_mlp):
                    matched_tokens: list[str] = []
                    n_matches = 0
                    best_v = 0.0
                    best_rank = -1
                    best_w = best_p = 0
                    for r in range(k_eff):
                        v = float(v_arr[n, r])
                        if not math.isfinite(v):
                            continue
                        w, p = divmod(int(g_arr[n, r]), ctx)
                        w_len = int(self.window_lens[w])
                        tid = int(self.window_ids[w, p]) if p < w_len else -1
                        t_str = _dec_tok(tid)
                        hay = t_str if case_sensitive else t_str.lower()
                        if needle in hay:
                            if n_matches == 0:
                                best_v, best_rank, best_w, best_p = v, r, w, p
                            n_matches += 1
                            if t_str not in matched_tokens:
                                matched_tokens.append(t_str)
                    if n_matches > 0:
                        hit = self._hit(best_v, best_w, best_p, self.tokens(best_w), left=16, right=8)
                        results.append(
                            {
                                "layer": int(L),
                                "neuron": int(n),
                                "pole": pl,
                                "n_matches": n_matches,
                                "best_value": best_v,
                                "best_rank": best_rank,
                                "matched_tokens": matched_tokens,
                                "example_context": hit["context"],
                            }
                        )
        results.sort(key=lambda r: (-r["n_matches"], -abs(r["best_value"]), r["layer"], r["neuron"], r["pole"]))
        return results[: int(limit)]

    def neuron_profile(self, layer: int, neuron: int, *, top_k: int = 5) -> dict[str, Any]:
        """Concise JSON-safe per-neuron distribution summary and top positive/negative contexts."""
        from .stats import json_safe

        d_mlp = int(self.meta["d_mlp"])
        if isinstance(neuron, bool) or not isinstance(neuron, (int, np.integer)) or not 0 <= int(neuron) < d_mlp:
            raise IndexError(f"neuron {neuron} out of range [0, {d_mlp})")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be an integer >= 0, got {top_k!r}")
        n = int(neuron)
        mx = float(self.max(layer, n))
        mn = float(self.min(layer, n))
        fp = float(self.frac_pos(layer, n))
        qs = self.quantiles(layer, n)
        skew = float(self._quantile_skew(layer)[n])
        k = int(top_k)
        return json_safe(
            {
                "layer": int(layer),
                "neuron": n,
                "mean": float(self.mean(layer, n)),
                "std": float(self.std(layer, n)),
                "min": mn,
                "max": mx,
                "abs_max": max(abs(mx), abs(mn)),
                "frac_pos": fp,
                "sparsity": 1.0 - fp,
                "skew": skew,
                "quantiles": {str(q): float(v) for q, v in zip(self.quantile_levels, qs.tolist())},
                "top_pos": self.top_k(layer, n, k=k, pole="+") if k > 0 else [],
                "top_neg": self.top_k(layer, n, k=k, pole="-") if k > 0 else [],
            }
        )

    def attach(self, tokenizer_or_handle: Any) -> ActivationStore:
        self.tokenizer = getattr(tokenizer_or_handle, "tokenizer", tokenizer_or_handle)
        return self

    def tokens(self, window: int) -> list[int]:
        return self.window_ids[window, : self.window_lens[window]].tolist()

    def top_k(
        self,
        layer: int,
        neuron: int,
        k: int = 10,
        pole: str = "+",
        unique_windows: bool = False,
        left: int = 32,
        right: int = 8,
    ) -> list[dict]:
        """Top-``k`` token contexts for one pole ('+' = most positive, '-' = most negative).

        Each hit: ``{"value", "window", "position", "doc_id", "token_id", "token",
        "left", "right", "context", "ids"}`` where ``position`` indexes the window's
        ``input_ids`` and ``context`` is ``left + "[[" + token + "]]" + right``
        (decoded if a tokenizer is attached, else token-id strings).
        """
        if pole not in ("+", "-"):
            raise ValueError("pole must be '+' or '-'")
        vals = self._arr(layer, "top_v" if pole == "+" else "bot_v")[neuron]
        gids = self._arr(layer, "top_i" if pole == "+" else "bot_i")[neuron]
        ctx = self.meta["ctx"]
        out: list[dict] = []
        seen: set[int] = set()
        for v, g in zip(vals.tolist(), gids.tolist()):
            if not np.isfinite(v):
                continue
            w, p = divmod(int(g), ctx)
            if unique_windows and w in seen:
                continue
            seen.add(w)
            ids = self.tokens(w)
            out.append(self._hit(float(v), w, p, ids, left, right))
            if len(out) >= k:
                break
        return out

    def _hit(self, v: float, w: int, p: int, ids: list[int], left: int, right: int) -> dict:
        tok = self.tokenizer
        lo, hi = max(0, p - left), min(len(ids), p + 1 + right)

        def dec(x: list[int]) -> str:
            if tok is None:
                return " ".join(map(str, x))
            return tok.decode(x)

        tid = ids[p] if p < len(ids) else -1
        L, T, R = dec(ids[lo:p]), dec([tid]), dec(ids[p + 1 : hi])
        d = self.window_docs[w]
        return {
            "value": v,
            "window": w,
            "position": p,
            "doc_id": d["doc_id"],
            "token_id": tid,
            "token": T,
            "left": L,
            "right": R,
            "context": f"{L}[[{T}]]{R}",
            "ids": ids[lo:hi],
        }

    # ------------------------------------------------------------ save / load
    def save(self, path: str | Path) -> Path:
        """Write ``<path>/store.npz`` + ``<path>/meta.json``."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / "store.npz", _windows=self.window_ids, _window_lens=self.window_lens, **self.arrays)
        (p / "meta.json").write_text(json.dumps({"meta": self.meta, "windows": self.window_docs}, indent=1))
        return p

    @classmethod
    def load(cls, path: str | Path, tokenizer: Any = None) -> ActivationStore:
        p = Path(path)
        js = json.loads((p / "meta.json").read_text())
        with np.load(p / "store.npz") as z:
            arrays = {k: z[k] for k in z.files if not k.startswith("_")}
            W, lens = z["_windows"], z["_window_lens"]
        return cls(js["meta"], arrays, W, lens, js["windows"], tokenizer=getattr(tokenizer, "tokenizer", tokenizer))

    def __repr__(self) -> str:
        m = self.meta
        return (f"ActivationStore(model={m['model']!r}, layers={m['layers']}, n_windows={m['n_windows']}, "
                f"n_tokens={m['n_tokens']})")
