"""
Centralized configuration. Values can be overridden via environment
variables or a .env file (see .env.example).
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Chunking
    chunk_size_chars: int = 1200
    chunk_overlap: int = 200
    max_chunks_per_doc: int = 2000

    # Retrieval
    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieve_top_k_dense: int = 20
    retrieve_top_k_sparse: int = 20
    rrf_k: int = 60  # reciprocal rank fusion constant
    rerank_top_n: int = 5  # how many fused candidates to rerank
    final_top_k: int = 3   # how many reranked chunks go to the generator

    # Generation
    extractive_qa_model_name: str = "deepset/deberta-v3-base-squad2"
    extractive_confidence_floor: float = 0.20
    generation_backend: str = "extractive"  # "extractive" | "anthropic"
    anthropic_model: str = "claude-sonnet-4-6"

    # Caching
    cache_dir: str = ".rag_cache"

    class Config:
        env_file = ".env"
        env_prefix = "RAG_"


settings = Settings()
