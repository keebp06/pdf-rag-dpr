"""BM25 sparse retrieval — catches exact keyword/term matches (numbers,
proper nouns, code identifiers) that dense embeddings often miss."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, passages: list[str]):
        self.tokenized = [tokenize(p) for p in passages]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in top_idx]
