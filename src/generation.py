"""
Two generation backends behind one interface:

- "extractive": deberta-v3 SQuAD2 QA head, picks the best-scoring span
  across reranked chunks. No external API calls, fully local, deterministic.

- "anthropic": sends the reranked chunks + question to Claude and asks for
  a synthesized answer that must cite which chunk(s) it drew from. Better
  answers for questions that need combining info across chunks; extractive
  QA can only return a single contiguous span from a single chunk.

Swappable via RAG_GENERATION_BACKEND env var so the same pipeline can run
fully offline (extractive) or with higher-quality synthesis (anthropic).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Answer:
    text: str
    confidence: float | None
    source_chunk_ids: list[str]
    backend: str


def answer_extractive(question: str, reranked: list[tuple[str, str, float]], qa_model_name: str) -> Answer:
    """reranked: list of (chunk_id, text, rerank_score), best-first.

    Loads the QA model/tokenizer directly (AutoModelForQuestionAnswering)
    instead of using transformers' high-level pipeline() API. The pipeline
    API's task-name strings have changed across transformers versions
    (e.g. "question-answering" was renamed/removed in some releases),
    which makes it a fragile dependency. Direct model/tokenizer usage is
    stable across versions and gives us full control over span selection
    and confidence scoring.
    """
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)
    model.eval()

    best = None
    for chunk_id, text, _rerank_score in reranked:
        context = text[:4000]
        inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=384)

        with torch.no_grad():
            outputs = model(**inputs)

        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        start_idx = int(torch.argmax(start_logits))
        end_idx = int(torch.argmax(end_logits))
        if end_idx < start_idx:
            end_idx = start_idx

        answer_ids = inputs["input_ids"][0][start_idx : end_idx + 1]
        answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

        start_prob = float(torch.softmax(start_logits, dim=0)[start_idx])
        end_prob = float(torch.softmax(end_logits, dim=0)[end_idx])
        score = (start_prob + end_prob) / 2

        if answer_text and (best is None or score > best[0]):
            best = (score, answer_text, chunk_id)

    if best is None:
        return Answer(text="", confidence=0.0, source_chunk_ids=[], backend="extractive")

    score, text, chunk_id = best
    return Answer(text=text, confidence=score, source_chunk_ids=[chunk_id], backend="extractive")


def answer_with_anthropic(question: str, reranked: list[tuple[str, str, float]], model: str) -> Answer:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    context_block = "\n\n".join(
        f"[chunk:{chunk_id}]\n{text}" for chunk_id, text, _ in reranked
    )
    prompt = (
        "Answer the question using ONLY the context chunks below. "
        "Cite the chunk id(s) you used in square brackets, e.g. [chunk:abc-3]. "
        "If the context doesn't contain the answer, say so explicitly.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question}"
    )

    resp = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    cited = [chunk_id for chunk_id, _, _ in reranked if chunk_id in text]

    return Answer(text=text, confidence=None, source_chunk_ids=cited or [c for c, _, _ in reranked], backend="anthropic")


def generate_answer(
    question: str,
    reranked: list[tuple[str, str, float]],
    backend: str,
    extractive_qa_model_name: str,
    anthropic_model: str,
) -> Answer:
    if backend == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "RAG_GENERATION_BACKEND=anthropic requires ANTHROPIC_API_KEY to be set."
            )
        return answer_with_anthropic(question, reranked, anthropic_model)
    return answer_extractive(question, reranked, extractive_qa_model_name)
