from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .embeddings import BGEEmbedder, Embedder, encode_with_cache
from .generation import Answer, generate_answer
from .hybrid_retriever import hybrid_retrieve
from .ingestion import Chunk, chunk_pdf
from .reranker import CrossEncoderScorer, LazyCrossEncoder, rerank
from .sparse import BM25Index


@dataclass
class IndexedDocument:
    doc_id: str
    chunks: list[Chunk]
    embeddings: "object"  # np.ndarray, left loosely typed to avoid importing numpy here
    bm25: BM25Index


class RAGPipeline:
    """
    Usage:
        pipeline = RAGPipeline(settings)
        doc = pipeline.ingest("paper.pdf")
        answer = pipeline.ask(doc, "What method do they use for X?")
    """

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker_scorer: CrossEncoderScorer | None = None,
    ):
        self.settings = settings
        # Real models are lazy-loaded on first use; tests inject stubs here.
        self.embedder = embedder or BGEEmbedder(settings.dense_model_name)
        self.reranker_scorer = reranker_scorer or LazyCrossEncoder(settings.cross_encoder_model_name)

    def ingest(self, pdf_path: str) -> IndexedDocument:
        s = self.settings
        chunks = chunk_pdf(pdf_path, s.chunk_size_chars, s.chunk_overlap, s.max_chunks_per_doc)
        if not chunks:
            raise ValueError(f"No extractable text found in {pdf_path}")

        doc_id = chunks[0].doc_id
        texts = [c.text for c in chunks]
        chunk_ids = [c.id for c in chunks]

        embeddings = encode_with_cache(self.embedder, doc_id, chunk_ids, texts, s.cache_dir)
        bm25 = BM25Index(texts)

        return IndexedDocument(doc_id=doc_id, chunks=chunks, embeddings=embeddings, bm25=bm25)

    def ask(self, doc: IndexedDocument, question: str) -> Answer:
        s = self.settings
        query_emb = self.embedder.encode([question])

        fused = hybrid_retrieve(
            query=question,
            query_emb=query_emb,
            doc_embs=doc.embeddings,
            bm25_index=doc.bm25,
            top_k_dense=s.retrieve_top_k_dense,
            top_k_sparse=s.retrieve_top_k_sparse,
            rrf_k=s.rrf_k,
            fused_top_n=s.rerank_top_n,
        )

        candidates = [(idx, doc.chunks[idx].text) for idx, _ in fused]
        reranked = rerank(question, candidates, self.reranker_scorer, top_k=s.final_top_k)
        reranked_for_gen = [(doc.chunks[idx].id, text, score) for idx, text, score in reranked]

        return generate_answer(
            question=question,
            reranked=reranked_for_gen,
            backend=s.generation_backend,
            extractive_qa_model_name=s.extractive_qa_model_name,
            anthropic_model=s.anthropic_model,
        )
