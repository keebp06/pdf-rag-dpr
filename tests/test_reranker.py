from src.reranker import rerank


def test_rerank_orders_by_score(fake_cross_encoder):
    candidates = [
        (0, "completely unrelated text about gardening"),
        (1, "haskell types include bool char and list"),
    ]
    results = rerank("what are haskell types", candidates, fake_cross_encoder, top_k=2)
    assert results[0][0] == 1  # higher lexical overlap wins


def test_rerank_empty_candidates(fake_cross_encoder):
    assert rerank("anything", [], fake_cross_encoder, top_k=5) == []
