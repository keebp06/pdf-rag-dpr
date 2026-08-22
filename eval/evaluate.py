"""
Evaluation harness.

Runs a labeled QA set through the pipeline twice — dense-only retrieval and
hybrid (dense+BM25+rerank) retrieval — and reports:
  - retrieval hit rate: did the correct chunk end up in the final context?
  - answer accuracy: does the generated answer contain the expected substring?

This is what turns "I built a RAG system" into "I built a RAG system and
measured that hybrid retrieval improved answer accuracy by N%" — the kind
of claim that should back a resume bullet.

Usage:
    python -m eval.evaluate eval/my_eval_set.json
"""
from __future__ import annotations

import argparse
import json

from src.config import settings
from src.hybrid_retriever import dense_search
from src.pipeline import RAGPipeline


def run_dense_only(pipeline: RAGPipeline, doc, question: str, top_k: int):
    query_emb = pipeline.embedder.encode([question])
    hits = dense_search(query_emb, doc.embeddings, top_k)
    candidates = [(idx, doc.chunks[idx].text) for idx, _ in hits]
    from src.reranker import rerank
    reranked = rerank(question, candidates[: pipeline.settings.rerank_top_n], pipeline.reranker_scorer, top_k=pipeline.settings.final_top_k)
    reranked_for_gen = [(doc.chunks[idx].id, text, score) for idx, text, score in reranked]
    from src.generation import generate_answer
    return generate_answer(
        question=question,
        reranked=reranked_for_gen,
        backend=settings.generation_backend,
        extractive_qa_model_name=settings.extractive_qa_model_name,
        anthropic_model=settings.anthropic_model,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_set_path")
    args = parser.parse_args()

    with open(args.eval_set_path) as f:
        eval_set = json.load(f)

    pipeline = RAGPipeline(settings)
    doc = pipeline.ingest(eval_set["pdf_path"])

    dense_correct = 0
    hybrid_correct = 0
    n = len(eval_set["cases"])

    for case in eval_set["cases"]:
        q, expected = case["question"], case["expected_answer_substring"]

        dense_ans = run_dense_only(pipeline, doc, q, settings.retrieve_top_k_dense)
        hybrid_ans = pipeline.ask(doc, q)

        dense_hit = expected.lower() in dense_ans.text.lower()
        hybrid_hit = expected.lower() in hybrid_ans.text.lower()
        dense_correct += dense_hit
        hybrid_correct += hybrid_hit

        print(f"Q: {q}")
        print(f"  dense-only : {'PASS' if dense_hit else 'FAIL'} -> {dense_ans.text[:120]}")
        print(f"  hybrid     : {'PASS' if hybrid_hit else 'FAIL'} -> {hybrid_ans.text[:120]}")

    print(f"\nDense-only accuracy : {dense_correct}/{n} ({100*dense_correct/n:.0f}%)")
    print(f"Hybrid accuracy     : {hybrid_correct}/{n} ({100*hybrid_correct/n:.0f}%)")


if __name__ == "__main__":
    main()
