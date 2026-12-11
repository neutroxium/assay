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

import hashlib
import json
import math
import random
import stat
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
    def from_directory(
        cls,
        path: str | Path,
        *,
        extensions: Sequence[str] = (".txt", ".md"),
        recursive: bool = True,
        max_file_bytes: int = 2 * 1024 * 1024,
        max_files: int = 10_000,
        category: str | None = None,
        name: str | None = None,
    ) -> Corpus:
        """Load ``.txt`` / ``.md`` UTF-8 files from ``path`` in sorted relative-path order.

        Enforces per-file size (``max_file_bytes``) and file-count (``max_files``) caps, rejects invalid UTF-8, and
        skips empty/whitespace-only files. When ``category`` is None, files inside a subdirectory take that
        subdirectory's name as their category (root files use ``"misc"``).
        """
        if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) or max_file_bytes < 1:
            raise ValueError(f"max_file_bytes must be a positive integer, got {max_file_bytes!r}")
        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
            raise ValueError(f"max_files must be a positive integer, got {max_files!r}")
        exts = frozenset((e if e.startswith(".") else f".{e}").lower() for e in extensions if e)
        if not exts:
            raise ValueError("extensions must contain at least one file extension")
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"directory {root} does not exist")
        if not root.is_dir():
            raise ValueError(f"{root} is not a directory")

        it = root.rglob("*") if recursive else root.iterdir()
        matched: list[tuple[str, Path]] = []
        for fp in it:
            if fp.suffix.lower() not in exts:
                continue
            try:
                st = fp.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            matched.append((fp.relative_to(root).as_posix(), fp))
        matched.sort(key=lambda pair: pair[0])
        if len(matched) > max_files:
            raise ValueError(f"{root} holds {len(matched)} matching files, over max_files={max_files}")

        docs: list[dict] = []
        for rel, fp in matched:
            st = fp.stat()
            if st.st_size > max_file_bytes:
                raise ValueError(f"{rel} is {st.st_size} bytes, over max_file_bytes={max_file_bytes}")
            with open(fp, "rb") as f:
                raw = f.read(max_file_bytes + 1)
            if len(raw) > max_file_bytes:
                raise ValueError(f"{rel} exceeds max_file_bytes={max_file_bytes}")
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError as e:
                raise ValueError(f"{rel} is not valid UTF-8 text: {e}") from None
            if not text.strip():
                continue
            parts = rel.split("/")
            cat = category if category is not None else (parts[0] if len(parts) > 1 else "misc")
            docs.append({"id": rel, "text": text, "source": str(root), "category": cat})
        return cls(docs, name=name or root.name)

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

    def stratified_split(self, eval_frac: float = 0.2, *, seed: int = 0) -> tuple[Corpus, Corpus]:
        """Leak-free deterministic ``(train, eval)`` split stratified by document ``category``.

        Every category with at least 2 documents contributes at least one document to both splits (``eval_frac``
        rounded to ``1 .. n_cat - 1``); singleton categories go to ``train``. Splits are disjoint by construction.
        """
        if isinstance(eval_frac, bool) or not (isinstance(eval_frac, (int, float)) and math.isfinite(eval_frac)):
            raise ValueError(f"eval_frac must be a finite float in (0, 1), got {eval_frac!r}")
        if not 0.0 < float(eval_frac) < 1.0:
            raise ValueError(f"eval_frac must lie strictly in (0, 1), got {eval_frac!r}")
        by_cat: dict[str, list[int]] = {}
        for i, d in enumerate(self.docs):
            by_cat.setdefault(str(d.get("category", "misc")), []).append(i)
        rng = random.Random(seed)
        train_idx: list[int] = []
        eval_idx: list[int] = []
        for cat in sorted(by_cat):
            idxs = list(by_cat[cat])
            rng.shuffle(idxs)
            n_c = len(idxs)
            if n_c == 1:
                train_idx.extend(idxs)
            else:
                n_eval = max(1, min(n_c - 1, round(n_c * float(eval_frac))))
                eval_idx.extend(idxs[:n_eval])
                train_idx.extend(idxs[n_eval:])
        train_idx.sort()
        eval_idx.sort()
        return (
            Corpus([self.docs[i] for i in train_idx], name=f"{self.name}:train"),
            Corpus([self.docs[i] for i in eval_idx], name=f"{self.name}:eval"),
        )

    def save_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return p

    def sha256(self) -> str:
        """Deterministic SHA-256 hex digest over document ids, categories, sources and texts in order."""
        h = hashlib.sha256()
        for d in self.docs:
            rec = {
                "id": str(d.get("id", "")),
                "category": str(d.get("category", "misc")),
                "source": str(d.get("source", "")),
                "text": str(d.get("text", "")),
            }
            h.update((json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
        return h.hexdigest()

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
