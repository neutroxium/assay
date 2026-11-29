"""Text corpora and token windows.

    from assay.core.corpus import Corpus
    c = Corpus.builtin()                      # ~120 diverse built-in passages (offline)
    c = Corpus.from_jsonl("data.jsonl")       # {"text": ...} per line
    c = Corpus.fineweb(n_docs=2000)           # FineWeb-edu via `datasets` streaming (optional)
    wins = c.windows(h.tokenizer, ctx=128)    # list[Window]

Each document is a dict ``{"id", "text", "source", "category"}``.
Windows never cross document boundaries. If the tokenizer normally prepends a BOS
token, every window starts with BOS (so window length <= ctx including BOS).
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ._passages import PASSAGES

__all__ = ["Corpus", "Window", "batch_windows"]


@dataclass(frozen=True)
class Window:
    """A token window: ``doc`` is the index into ``corpus.docs``; ``start`` is the token offset
    of ``input_ids[n_prefix]`` within the document's token sequence."""

    index: int
    doc: int
    doc_id: str
    start: int
    input_ids: tuple[int, ...]
    n_prefix: int = 0  # 1 if a BOS was prepended

    def __len__(self) -> int:
        return len(self.input_ids)


def _bos_prefix(tokenizer: Any) -> list[int]:
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        return []
    try:
        ids = tokenizer("a")["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.flatten().tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [bos] if ids and ids[0] == bos else []
    except Exception:
        return []


def _encode_plain(tokenizer: Any, text: str) -> list[int]:
    out = tokenizer(text, add_special_tokens=False)["input_ids"]
    if torch.is_tensor(out):
        out = out.flatten().tolist()
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(i) for i in out]


class Corpus:
    """An ordered list of documents."""

    def __init__(self, docs: Sequence[dict], name: str = "corpus") -> None:
        self.docs: list[dict] = []
        for i, d in enumerate(docs):
            if isinstance(d, str):
                d = {"text": d}
            d = dict(d)
            d.setdefault("id", f"{name}-{i}")
            d.setdefault("source", name)
            d.setdefault("category", "misc")
            self.docs.append(d)
        self.name = name

    # ----------------------------------------------------------- constructors
    @classmethod
    def builtin(cls) -> Corpus:
        """~120 hand-written passages: code, math, dialogue, news, fiction, legal,
        multilingual, prompt-injection-like text, lists, science, how-to, web/misc."""
        docs = [
            {"id": f"builtin-{cat}-{j}", "text": t, "source": "builtin", "category": cat}
            for cat, texts in PASSAGES.items()
            for j, t in enumerate(texts)
        ]
        return cls(docs, name="builtin")

    @classmethod
    def from_texts(cls, texts: Sequence[str], name: str = "texts", category: str = "misc") -> Corpus:
        return cls([{"text": t, "category": category} for t in texts], name=name)

    @classmethod
    def from_jsonl(cls, path: str | Path, text_key: str = "text", limit: int | None = None) -> Corpus:
        docs = []
        p = Path(path)
        with p.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get(text_key) if isinstance(rec, dict) else rec
                if not text:
                    continue
                d = {"text": text, "id": str(rec.get("id", f"{p.stem}-{i}")) if isinstance(rec, dict) else f"{p.stem}-{i}"}
                if isinstance(rec, dict):
                    for k in ("source", "category"):
                        if k in rec:
                            d[k] = rec[k]
                docs.append(d)
                if limit and len(docs) >= limit:
                    break
        return cls(docs, name=p.stem)

    @classmethod
    def fineweb(
        cls,
        n_docs: int = 1000,
        dataset: str = "HuggingFaceFW/fineweb-edu",
        config: str | None = "sample-10BT",
        split: str = "train",
        min_chars: int = 200,
        max_chars: int = 8000,
        cache: bool = True,
    ) -> Corpus:
        """Stream the first ``n_docs`` documents (>= ``min_chars``) of FineWeb-edu.

        Needs ``pip install datasets`` and network access; cached to
        ``cache_dir() / "corpus"`` (``$ASSAY_CACHE_DIR``, else ``~/.cache/assay``) so later calls work offline.
        """
        from .norms import cache_dir

        stem = f"fineweb_{dataset.replace('/', '_')}_{config}_"
        cpath = cache_dir() / "corpus" / f"{stem}{n_docs}.jsonl"
        if cache and cpath.exists():
            c = cls.from_jsonl(cpath)
            c.name = "fineweb"
            return c
        if cache:  # the stream order is fixed, so the first n docs of a larger cached sample are the same docs
            bigger = sorted(
                (int(p.stem[len(stem):]), p) for p in (cache_dir() / "corpus").glob(f"{stem}*.jsonl")
                if p.stem[len(stem):].isdigit() and int(p.stem[len(stem):]) > n_docs
            )
            if bigger:
                c = cls.from_jsonl(bigger[0][1], limit=n_docs)
                c.name = "fineweb"
                return c
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("Corpus.fineweb needs `pip install datasets`") from e
        ds = load_dataset(dataset, name=config, split=split, streaming=True)
        docs = []
        for rec in ds:
            t = rec.get("text") or ""
            if len(t) < min_chars:
                continue
            docs.append({"id": str(rec.get("id", f"fineweb-{len(docs)}")), "text": t[:max_chars],
                         "source": dataset, "category": "web"})
            if len(docs) >= n_docs:
                break
        c = cls(docs, name="fineweb")
        if cache:
            c.save_jsonl(cpath)
        return c

    # --------------------------------------------------------------- basics
    def __len__(self) -> int:
        return len(self.docs)

    def __iter__(self) -> Iterator[dict]:
        return iter(self.docs)

    def __getitem__(self, i: int) -> dict:
        return self.docs[i]

    def __add__(self, other: Corpus) -> Corpus:
        return Corpus(self.docs + other.docs, name=f"{self.name}+{other.name}")

    def __repr__(self) -> str:
        return f"Corpus(name={self.name!r}, n_docs={len(self)})"

    @property
    def texts(self) -> list[str]:
        return [d["text"] for d in self.docs]

    @property
    def categories(self) -> list[str]:
        return sorted({d.get("category", "misc") for d in self.docs})

    def filter(self, category: str | Sequence[str] | None = None, fn: Any = None) -> Corpus:
        cats = {category} if isinstance(category, str) else set(category or [])
        docs = [d for d in self.docs if (not cats or d.get("category") in cats) and (fn is None or fn(d))]
        return Corpus(docs, name=self.name)

    def sample(self, n: int, seed: int = 0) -> Corpus:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(self.docs)), min(n, len(self.docs))))
        return Corpus([self.docs[i] for i in idx], name=self.name)

    def save_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return p

    # -------------------------------------------------------------- windows
    def windows(
        self,
        tokenizer: Any,
        ctx: int = 128,
        stride: int | None = None,
        max_windows: int | None = None,
        min_tokens: int = 2,
        add_bos: bool | None = None,
    ) -> list[Window]:
        """Split each document into token windows of at most ``ctx`` tokens (BOS included).

        ``stride`` defaults to the window body length (non-overlapping). A ``ModelHandle``
        may be passed in place of a tokenizer.
        """
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        prefix = _bos_prefix(tok) if add_bos is None else ([tok.bos_token_id] if add_bos else [])
        body = ctx - len(prefix)
        if body <= 0:
            raise ValueError("ctx too small")
        step = stride or body
        out: list[Window] = []
        for di, d in enumerate(self.docs):
            ids = _encode_plain(tok, d["text"])
            for s in range(0, max(len(ids), 1), step):
                chunk = ids[s : s + body]
                if len(chunk) < min_tokens:
                    break
                out.append(Window(len(out), di, str(d["id"]), s, tuple(prefix + chunk), len(prefix)))
                if max_windows and len(out) >= max_windows:
                    return out
                if s + body >= len(ids):
                    break
        return out


def batch_windows(windows: Sequence[Window], batch_size: int, pad_id: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[int]]]:
    """Yield right-padded ``(input_ids, attention_mask, window_indices)`` batches."""
    for s in range(0, len(windows), batch_size):
        ws = windows[s : s + batch_size]
        L = max(len(w) for w in ws)
        ids = torch.full((len(ws), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(ws), L), dtype=torch.long)
        for i, w in enumerate(ws):
            ids[i, : len(w)] = torch.tensor(w.input_ids, dtype=torch.long)
            mask[i, : len(w)] = 1
        yield ids, mask, [w.index for w in ws]
