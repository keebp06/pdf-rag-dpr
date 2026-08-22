"""
Hybrid retrieval: dense cosine similarity + BM25, combined with Reciprocal
Rank Fusion (RRF) rather than a raw weighted score sum.

RRF is used in production retrieval systems (e.g. Elastic, Vespa) because it
combines rankings without needing the two systems' scores to be on the same
scale — a chronic problem when mixing cosine similarity (0..1) with BM25
scores (unbounded, corpus-dependent).
"""
from __future__ import annotations

import numpy as np

from .sparse import BM25Index


def dense_search(query_emb: np.ndarray, doc_embs: np.ndarray, k: int) -> list[tuple[int, float]]:
    scores = (doc_embs @ query_emb.T).reshape(-1)
    top_idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_idx]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Each ranked_list is [(doc_index, score), ...] sorted best-first.
    Returns fused [(doc_index, fused_score), ...] sorted best-first."""
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _score) in enumerate(ranked):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


def hybrid_retrieve(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    bm25_index: BM25Index,
    top_k_dense: int,
    top_k_sparse: int,
    rrf_k: int,
    fused_top_n: int,
) -> list[tuple[int, float]]:
    dense_hits = dense_search(query_emb, doc_embs, top_k_dense)
    sparse_hits = bm25_index.search(query, top_k_sparse)
    fused = reciprocal_rank_fusion([dense_hits, sparse_hits], rrf_k=rrf_k)
    return fused[:fused_top_n]
