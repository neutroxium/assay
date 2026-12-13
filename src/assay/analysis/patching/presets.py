"""Built-in counterfactual prompt suites and target/foil token resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from assay.core.model import ModelHandle

PATCHING_PRESETS: dict[str, dict[str, Any]] = {
    "ioi": {
        "description": "Indirect Object Identification: 12 clean/corrupted subject-swap pairs.",
        "pairs": (
            (
                "When Mary and John went to the store, John gave a drink to",
                "When Mary and John went to the store, Mary gave a drink to",
                " Mary",
                " John",
            ),
            (
                "When Anne and Paul visited the park, Paul handed a book to",
                "When Anne and Paul visited the park, Anne handed a book to",
                " Anne",
                " Paul",
            ),
            (
                "After Sarah and David finished lunch, David passed the salt to",
                "After Sarah and David finished lunch, Sarah passed the salt to",
                " Sarah",
                " David",
            ),
            (
                "While Emily and Lucas walked to school, Lucas lent a coat to",
                "While Emily and Lucas walked to school, Emily lent a coat to",
                " Emily",
                " Lucas",
            ),
            (
                "When Clara and Henry entered the room, Henry offered a seat to",
                "When Clara and Henry entered the room, Clara offered a seat to",
                " Clara",
                " Henry",
            ),
            (
                "After Alice and Brian left the station, Brian gave a ticket to",
                "After Alice and Brian left the station, Alice gave a ticket to",
                " Alice",
                " Brian",
            ),
            (
                "While Grace and Peter waited outside, Peter sent a message to",
                "While Grace and Peter waited outside, Grace sent a message to",
                " Grace",
                " Peter",
            ),
            (
                "When Helen and Oscar met at noon, Oscar brought flowers to",
                "When Helen and Oscar met at noon, Helen brought flowers to",
                " Helen",
                " Oscar",
            ),
            (
                "After Laura and Kevin crossed the bridge, Kevin showed a map to",
                "After Laura and Kevin crossed the bridge, Laura showed a map to",
                " Laura",
                " Kevin",
            ),
            (
                "While Julia and Simon sat by the lake, Simon told a story to",
                "While Julia and Simon sat by the lake, Julia told a story to",
                " Julia",
                " Simon",
            ),
            (
                "When Chloe and Frank reached the gate, Frank tossed the keys to",
                "When Chloe and Frank reached the gate, Chloe tossed the keys to",
                " Chloe",
                " Frank",
            ),
            (
                "After Maria and Jacob arrived at work, Jacob poured coffee for",
                "After Maria and Jacob arrived at work, Maria poured coffee for",
                " Maria",
                " Jacob",
            ),
        ),
    },
    "factual": {
        "description": "Capital/country and landmark recall: 12 paired factual prompts.",
        "pairs": (
            ("The capital of France is", "The capital of Italy is", " Paris", " Rome"),
            ("The capital of Japan is", "The capital of Spain is", " Tokyo", " Madrid"),
            ("The capital of Germany is", "The capital of Greece is", " Berlin", " Athens"),
            ("The capital of Egypt is", "The capital of Peru is", " Cairo", " Lima"),
            ("The capital of Norway is", "The capital of Poland is", " Oslo", " Warsaw"),
            ("The capital of India is", "The capital of Korea is", " Delhi", " Seoul"),
            ("The Eiffel Tower is in", "The Colosseum is in", " Paris", " Rome"),
            ("The Pyramids are in", "The Taj Mahal is in", " Egypt", " India"),
            ("Mount Fuji is in", "Big Ben is in", " Japan", " London"),
            ("The Amazon River flows through", "The Nile River flows through", " Brazil", " Egypt"),
            ("The currency of Japan is the", "The currency of Britain is the", " yen", " pound"),
            ("The language spoken in Spain is", "The language spoken in France is", " Spanish", " French"),
        ),
    },
    "arithmetic": {
        "description": "Single-digit arithmetic and successor recall: 12 paired prompts.",
        "pairs": (
            ("2 + 2 =", "2 + 3 =", " 4", " 5"),
            ("3 + 4 =", "3 + 5 =", " 7", " 8"),
            ("5 + 1 =", "5 + 2 =", " 6", " 7"),
            ("1 + 1 =", "1 + 2 =", " 2", " 3"),
            ("4 + 4 =", "4 + 5 =", " 8", " 9"),
            ("6 - 2 =", "6 - 1 =", " 4", " 5"),
            ("9 - 3 =", "9 - 2 =", " 6", " 7"),
            ("8 - 5 =", "8 - 4 =", " 3", " 4"),
            ("2 * 3 =", "2 * 4 =", " 6", " 8"),
            ("3 * 3 =", "3 * 2 =", " 9", " 6"),
            ("The number after 4 is", "The number after 6 is", " 5", " 7"),
            ("The number after 7 is", "The number after 2 is", " 8", " 3"),
        ),
    },
    "syntax": {
        "description": "Subject-verb singular/plural agreement with distractor phrases: 12 paired prompts.",
        "pairs": (
            ("The dog near the trees", "The dogs near the tree", " is", " are"),
            ("The cat on the chairs", "The cats on the chair", " is", " are"),
            ("The bird above the clouds", "The birds above the cloud", " is", " are"),
            ("The key to the cabinets", "The keys to the cabinet", " is", " are"),
            ("The book on the shelves", "The books on the shelf", " is", " are"),
            ("The ship near the rocks", "The ships near the rock", " is", " are"),
            ("The students in the hall", "The student in the halls", " are", " is"),
            ("The drivers on the road", "The driver on the roads", " are", " is"),
            ("The flowers in the vase", "The flower in the vases", " are", " is"),
            ("The lamps in the room", "The lamp in the rooms", " are", " is"),
            ("The rivers near the town", "The river near the towns", " are", " is"),
            ("The apples in the basket", "The apple in the baskets", " are", " is"),
        ),
    },
}


def get_patching_preset(name: str) -> dict[str, Any]:
    """Return a copy of one built-in counterfactual prompt suite (``ioi``, ``factual``, ``arithmetic``, ``syntax``)."""
    if not isinstance(name, str) or name.strip().lower() not in PATCHING_PRESETS:
        raise ValueError(f"unknown patching preset {name!r}; expected one of {tuple(PATCHING_PRESETS)}")
    key = name.strip().lower()
    entry = PATCHING_PRESETS[key]
    pairs = entry["pairs"]
    return {
        "name": key,
        "description": entry["description"],
        "clean_prompts": [p[0] for p in pairs],
        "corrupt_prompts": [p[1] for p in pairs],
        "targets": [p[2] for p in pairs],
        "foils": [p[3] for p in pairs],
    }


@dataclass(frozen=True)
class ResolvedTokenPairs:
    """Resolved target and foil vocabulary IDs with exact decoded tokens and multi-token fallback accounting."""

    target_ids: list[int]
    foil_ids: list[int]
    target_tokens: list[str]
    foil_tokens: list[str]
    n_multi_token_fallbacks: int
    warnings: list[str]


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if torch.is_tensor(ids):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def _decode_one_id(tokenizer: Any, token_id: int) -> str:
    try:
        return str(tokenizer.decode([token_id], skip_special_tokens=False))
    except TypeError:
        return str(tokenizer.decode([token_id]))


def resolve_target_foil_ids(
    h: ModelHandle,
    targets: Sequence[str | int],
    foils: Sequence[str | int],
) -> ResolvedTokenPairs:
    """Resolve target/foil strings (or integer token IDs) to distinct single next-token IDs.

    On BPE tokenizers, single-token strings map 1-to-1. On byte tokenizers or multi-subword words, takes the first
    distinct token (stripping a shared leading whitespace prefix when both targets and foils begin with the same
    leading-space token) and records ``n_multi_token_fallbacks`` plus an explicit warning.
    """
    if isinstance(targets, (str, bytes)) or isinstance(foils, (str, bytes)):
        raise TypeError("targets and foils must be sequences of strings or token IDs, not bare strings")
    t_list = list(targets)
    f_list = list(foils)
    if not t_list or len(t_list) != len(f_list):
        raise ValueError(f"targets ({len(t_list)}) and foils ({len(f_list)}) must be non-empty and equal length")

    vocab = h.vocab_size
    t_ids: list[int] = []
    f_ids: list[int] = []
    t_toks: list[str] = []
    f_toks: list[str] = []
    n_fallback = 0

    for idx, (t_item, f_item) in enumerate(zip(t_list, f_list)):
        if isinstance(t_item, bool) or isinstance(f_item, bool):
            raise TypeError(f"pair {idx}: target/foil cannot be bool")
        if isinstance(t_item, (int, np.integer)) and isinstance(f_item, (int, np.integer)):
            tid, fid = int(t_item), int(f_item)
            if not (0 <= tid < vocab and 0 <= fid < vocab):
                raise IndexError(f"pair {idx}: token id out of range [0, {vocab}) (got {tid}, {fid})")
            if tid == fid:
                raise ValueError(f"pair {idx}: target and foil resolve to identical token id {tid}")
        elif isinstance(t_item, str) and isinstance(f_item, str):
            if not t_item or not f_item:
                raise ValueError(f"pair {idx}: target and foil strings must be non-empty")
            enc_t = _encode_no_special(h.tokenizer, t_item)
            enc_f = _encode_no_special(h.tokenizer, f_item)
            if not enc_t or not enc_f:
                raise ValueError(f"pair {idx}: empty tokenization for target={t_item!r} or foil={f_item!r}")
            multi = len(enc_t) > 1 or len(enc_f) > 1
            if enc_t[0] == enc_f[0] and (t_item[:1].isspace() and f_item[:1].isspace()):
                enc_t2 = _encode_no_special(h.tokenizer, t_item.lstrip())
                enc_f2 = _encode_no_special(h.tokenizer, f_item.lstrip())
                if enc_t2 and enc_f2 and enc_t2[0] != enc_f2[0]:
                    enc_t, enc_f = enc_t2, enc_f2
                    multi = True
            tid, fid = int(enc_t[0]), int(enc_f[0])
            if not (0 <= tid < vocab and 0 <= fid < vocab):
                raise IndexError(f"pair {idx}: resolved token id out of range [0, {vocab}) (got {tid}, {fid})")
            if tid == fid:
                raise ValueError(
                    f"pair {idx}: target {t_item!r} and foil {f_item!r} resolve to the same first token id {tid} "
                    f"({_decode_one_id(h.tokenizer, tid)!r})"
                )
            if multi:
                n_fallback += 1
        else:
            raise TypeError(
                f"pair {idx}: target and foil must both be str or both be int, "
                f"got {type(t_item).__name__} and {type(f_item).__name__}"
            )
        t_ids.append(tid)
        f_ids.append(fid)
        t_toks.append(_decode_one_id(h.tokenizer, tid))
        f_toks.append(_decode_one_id(h.tokenizer, fid))

    warnings: list[str] = []
    if n_fallback > 0:
        warnings.append(
            f"{n_fallback}/{len(t_ids)} target/foil pair(s) tokenized to multiple tokens; used the first distinct "
            "token ID of each pair (see target_ids/foil_ids and target_tokens/foil_tokens)."
        )
    return ResolvedTokenPairs(
        target_ids=t_ids,
        foil_ids=f_ids,
        target_tokens=t_toks,
        foil_tokens=f_toks,
        n_multi_token_fallbacks=n_fallback,
        warnings=warnings,
    )
