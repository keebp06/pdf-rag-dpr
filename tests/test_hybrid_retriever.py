import numpy as np

from src.hybrid_retriever import dense_search, hybrid_retrieve, reciprocal_rank_fusion
from src.sparse import BM25Index


def test_dense_search_returns_best_match_first():
    doc_embs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype="float32")
    query_emb = np.array([[1.0, 0.0]], dtype="float32")
    results = dense_search(query_emb, doc_embs, k=3)
    assert results[0][0] == 0  # exact match ranked first


def test_reciprocal_rank_fusion_rewards_agreement():
    # doc 2 appears near the top of both lists -> should win after fusion
    dense = [(0, 0.9), (2, 0.8), (1, 0.1)]
    sparse = [(2, 5.0), (1, 4.0), (0, 0.5)]
    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60)
    assert fused[0][0] == 2


def test_hybrid_retrieve_end_to_end():
    passages = [
        "Haskell has basic types like Bool and Char.",
        "Tuples are fixed-size collections such as (Bool, Char).",
        "This paragraph is unrelated to programming languages at all.",
    ]
    bm25 = BM25Index(passages)
    doc_embs = np.eye(3, dtype="float32")  # each passage "distinct" for the fake test
    query_emb = np.array([[1.0, 0.0, 0.0]], dtype="float32")  # aligned with passage 0

    results = hybrid_retrieve(
        query="What are the basic types in Haskell?",
        query_emb=query_emb,
        doc_embs=doc_embs,
        bm25_index=bm25,
        top_k_dense=3,
        top_k_sparse=3,
        rrf_k=60,
        fused_top_n=2,
    )
    top_idx = [idx for idx, _ in results]
    assert 0 in top_idx  # the actually-relevant passage should surface
