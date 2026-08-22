"""
Cross-encoder reranking.

Bi-encoders (dense retrieval) score query and passage independently, which
is fast but loses cross-attention between them. A cross-encoder scores the
(query, passage) pair jointly — much more accurate, but too slow to run
over the whole corpus. Standard pattern: use hybrid retrieval to get a
shortlist (~20), then rerank the shortlist (~5) with a cross-encoder before
generation.
"""
from __future__ import annotations

from typing import Protocol


class CrossEncoderScorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class LazyCrossEncoder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        model = self._load()
        return [float(s) for s in model.predict(pairs)]


def rerank(
    query: str,
    candidates: list[tuple[int, str]],  # (doc_index, text)
    scorer: CrossEncoderScorer,
    top_k: int,
) -> list[tuple[int, str, float]]:
    if not candidates:
        return []
    pairs = [(query, text) for _, text in candidates]
    scores = scorer.predict(pairs)
    scored = [(idx, text, score) for (idx, text), score in zip(candidates, scores)]
    scored.sort(key=lambda t: t[2], reverse=True)
    return scored[:top_k]
