import hashlib

import numpy as np
import pytest


class FakeEmbedder:
    """Deterministic, hash-based 'embedding' — no model download required.
    Good enough to test retrieval logic (ranking, fusion, caching) without
    needing real semantic embeddings."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            v = np.frombuffer(h, dtype=np.uint8).astype("float32")
            v = v / (np.linalg.norm(v) + 1e-12)
            vecs.append(v)
        return np.vstack(vecs)


class FakeCrossEncoder:
    """Scores pairs by lexical overlap instead of a real cross-encoder model."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = []
        for query, text in pairs:
            q_tokens = set(query.lower().split())
            t_tokens = set(text.lower().split())
            overlap = len(q_tokens & t_tokens)
            scores.append(float(overlap))
        return scores


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_cross_encoder():
    return FakeCrossEncoder()
