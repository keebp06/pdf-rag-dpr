# PDF RAG — Hybrid Retrieval + Reranking + Pluggable Generation

A retrieval-augmented QA system over PDF documents, built as a from-scratch
exploration of the retrieval techniques used in production RAG systems
(hybrid search, reciprocal rank fusion, cross-encoder reranking) rather than
a single-pass "embed and cosine-similarity" pipeline.

## Why this exists

Most RAG demos stop at: chunk a PDF → embed chunks → cosine similarity →
feed top-k to an LLM. That pipeline misses obvious cases — e.g. dense
embeddings are bad at exact keyword/number matches, and a single retrieval
pass has no way to correct an initially poor ranking. This project adds the
two techniques that address those gaps, and includes an evaluation harness
that measures whether they actually help on a given document.

## Architecture

```
PDF → sentence-aware chunking → [dense embeddings] + [BM25 index]
                                        │                │
                                        └──── RRF fusion ┘
                                              (top ~20)
                                                 │
                                     cross-encoder reranking
                                              (top ~5)
                                                 │
                                    extractive QA  OR  Claude (cited)
                                                 │
                                              Answer
```

1. **Ingestion** (`src/ingestion.py`) — PyMuPDF text extraction, sentence-
   aware chunking with overlap so answers don't get split across a chunk
   boundary. Chunks are content-hashed for cache invalidation.
2. **Dense retrieval** (`src/embeddings.py`) — `BAAI/bge-small-en-v1.5`
   (a modern MTEB-competitive bi-encoder) instead of the original 2020 DPR
   encoders. Embeddings are cached to disk per document.
3. **Sparse retrieval** (`src/sparse.py`) — BM25 over the same chunks,
   catches exact-term matches dense embeddings tend to miss.
4. **Fusion** (`src/hybrid_retriever.py`) — Reciprocal Rank Fusion combines
   the two ranked lists without needing their raw scores to be comparable.
5. **Reranking** (`src/reranker.py`) — a cross-encoder scores the ~20 fused
   candidates jointly with the query (expensive but far more accurate than
   a bi-encoder), narrowing to the top ~5 before generation.
6. **Generation** (`src/generation.py`) — two interchangeable backends:
   - `extractive`: local DeBERTa-v3 SQuAD2 QA head, no external calls
   - `anthropic`: sends the reranked chunks to Claude and requires the
     answer to cite which chunk(s) it used

## Quickstart

```bash
pip install -r requirements.txt

# generate a tiny sample PDF to try it on
python scripts/make_test_pdf.py

python cli.py sample.pdf "What are the basic types in Haskell?"
```

Run the API:

```bash
uvicorn api.main:app --reload
# then POST a PDF to /documents, then POST a question to /documents/{doc_id}/ask
# interactive docs at http://localhost:8000/docs
```

## Evaluation

The `eval/` harness measures whether hybrid retrieval actually beats
dense-only retrieval on your document, rather than assuming it does:

```bash
cp eval/eval_set.example.json eval/my_eval_set.json
# edit my_eval_set.json: point pdf_path at a real PDF, add question/answer pairs
python -m eval.evaluate eval/my_eval_set.json
```

Output reports dense-only vs. hybrid accuracy side by side, e.g.:

```
Dense-only accuracy : 6/10 (60%)
Hybrid accuracy     : 9/10 (90%)
```

## Tests

```bash
pytest tests/ -v
```

The test suite uses a deterministic hash-based fake embedder and a
lexical-overlap fake cross-encoder (see `tests/conftest.py`), so the
retrieval, fusion, and reranking *logic* is fully covered without
requiring model downloads or network access. The real models are only
loaded when you actually run `cli.py` or the API.

## Project layout

```
src/
  config.py            settings (env-overridable)
  ingestion.py          PDF -> sentence-aware chunks
  embeddings.py         dense embedder + disk cache
  sparse.py             BM25 index
  hybrid_retriever.py   dense + sparse -> RRF fusion
  reranker.py           cross-encoder reranking
  generation.py         extractive QA / Claude generation
  pipeline.py           orchestrates the above
api/main.py              FastAPI service
cli.py                    command-line entrypoint
eval/                     retrieval/answer evaluation harness
tests/                    pytest suite with mocked models
```

## What I'd add next

- Multi-document retrieval (currently one PDF per index)
- Persist the doc store in `api/main.py` to Redis/Postgres instead of memory
- Swap BGE for a domain-tuned embedding model if evaluated on domain-specific PDFs
- Async batch ingestion for large documents
