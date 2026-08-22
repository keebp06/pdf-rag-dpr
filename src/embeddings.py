"""
Dense embedding backend.

Uses a modern sentence-transformer bi-encoder (BGE small) instead of the
2020-era DPR encoders — smaller, faster on CPU, and consistently ranks
higher on retrieval benchmarks (MTEB) than DPR for general-purpose QA.

Embeddings are cached to disk keyed by (doc content hash, chunk index) so
re-running the pipeline on the same PDF doesn't recompute anything.
"""
from __future__ import annotations

import os
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Anything with this shape can be swapped in — real model or test stub."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class BGEEmbedder:
    """Lazy-loaded sentence-transformers embedder. Only imports/downloads
    the model the first time `.encode()` is actually called, so importing
    this module doesn't require network access or the model weights."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        embs = model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine == dot product afterward
            show_progress_bar=False,
        )
        return embs.astype("float32")


def encode_with_cache(
    embedder: Embedder,
    doc_id: str,
    chunk_ids: list[str],
    texts: list[str],
    cache_dir: str,
) -> np.ndarray:
    """Encode `texts`, reusing a cached .npz if one exists for this doc_id."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{doc_id}.npz")

    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["chunk_ids"]) == chunk_ids:
            return cached["embeddings"]

    embeddings = embedder.encode(texts)
    np.savez_compressed(cache_path, chunk_ids=np.array(chunk_ids), embeddings=embeddings)
    return embeddings
