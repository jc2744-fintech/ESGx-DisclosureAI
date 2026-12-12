"""Framework-agnostic helpers that turn raw attribution arrays into ranked, readable reasons."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SPECIAL_TOKENS = {"<s>", "</s>", "<pad>", "<unk>", "<mask>", "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}


@dataclass(frozen=True)
class Attribution:
    feature: str
    value: float | None
    attribution: float

    def to_dict(self) -> dict[str, float | str | None]:
        return {"feature": self.feature, "value": self.value, "attribution": self.attribution}


def top_numeric_attributions(
    names: Sequence[str],
    values: Sequence[float] | np.ndarray,
    attributions: Sequence[float] | np.ndarray,
    k: int | None = None,
) -> list[Attribution]:
    """Rank features by |attribution|, preserving sign (positive raises the score)."""
    values = np.asarray(values, dtype=float)
    attributions = np.asarray(attributions, dtype=float)
    if not (len(names) == len(values) == len(attributions)):
        raise ValueError("names, values and attributions must have the same length")
    order = np.argsort(-np.abs(attributions), kind="mergesort")
    if k is not None:
        order = order[:k]
    return [Attribution(str(names[i]), float(values[i]), float(attributions[i])) for i in order]


def aggregate_token_attributions(
    tokens: Sequence[str],
    attributions: Sequence[float] | np.ndarray,
    k: int | None = None,
    special_tokens: set[str] | None = None,
) -> list[Attribution]:
    """Merge sub-word pieces (``##ing``, ``▁word``, ``Ġword``), drop special tokens, sum repeats."""
    special = SPECIAL_TOKENS if special_tokens is None else special_tokens
    scores = np.asarray(attributions, dtype=float)
    words: list[str] = []
    totals: list[float] = []
    for token, score in zip(tokens, scores):
        if token in special:
            continue
        if token.startswith("##") and words:
            words[-1] += token[2:]
            totals[-1] += float(score)
            continue
        clean = token.lstrip("▁Ġ").strip()
        if not clean:
            continue
        words.append(clean.lower())
        totals.append(float(score))
    merged: dict[str, float] = {}
    for word, total in zip(words, totals):
        merged[word] = merged.get(word, 0.0) + total
    ranked = sorted(merged.items(), key=lambda item: -abs(item[1]))
    if k is not None:
        ranked = ranked[:k]
    return [Attribution(word, None, value) for word, value in ranked]


def top_edges(
    edge_index: np.ndarray,
    attention: np.ndarray,
    node: int,
    node_names: Sequence[str],
    edge_types: np.ndarray | None = None,
    type_names: Sequence[str] | None = None,
    k: int = 5,
) -> list[dict[str, object]]:
    """Incoming edges of ``node`` ranked by attention weight."""
    incoming = np.flatnonzero(edge_index[1] == node)
    incoming = incoming[edge_index[0, incoming] != node]
    order = incoming[np.argsort(-attention[incoming])][:k]
    out = []
    for edge in order:
        item: dict[str, object] = {
            "neighbor": str(node_names[edge_index[0, edge]]),
            "attention": float(attention[edge]),
        }
        if edge_types is not None and type_names is not None:
            item["edge_type"] = str(type_names[int(edge_types[edge])])
        out.append(item)
    return out
