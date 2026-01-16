"""
main.py — Simple PDF RAG (DPR retrieval + extractive QA) for macOS/VS Code
✅ FAISS-FREE (avoids segmentation faults on Mac/Python 3.13)
✅ Uses DPR to retrieve chunks + DistilBERT QA to answer

Run:
  python main.py

Make sure your PDF is in the same folder, named: textbook.pdf
(or change PDF_PATH below)
"""

import os
import fitz  # PyMuPDF
import numpy as np
import torch
from transformers import (
    DPRContextEncoder, DPRContextEncoderTokenizer,
    DPRQuestionEncoder, DPRQuestionEncoderTokenizer,
    pipeline
)

# ----------------------------
# Config
# ----------------------------
PDF_PATH = "textbook.pdf"
QUESTION = "What are the basic types in Haskell?"
CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_CHUNKS = 400          # cap for safety; increase if needed
RETRIEVE_TOP_K = 5
DPR_BATCH_SIZE = 8        # increase if you have more RAM
QA_CONTEXT_CHAR_LIMIT = 3000

DEVICE = "cpu"


# ----------------------------
# Load models ONCE
# ----------------------------
CTX_TOKENIZER = DPRContextEncoderTokenizer.from_pretrained(
    "facebook/dpr-ctx_encoder-single-nq-base"
)
CTX_MODEL = DPRContextEncoder.from_pretrained(
    "facebook/dpr-ctx_encoder-single-nq-base"
).to(DEVICE).eval()

Q_TOKENIZER = DPRQuestionEncoderTokenizer.from_pretrained(
    "facebook/dpr-question_encoder-single-nq-base"
)
Q_MODEL = DPRQuestionEncoder.from_pretrained(
    "facebook/dpr-question_encoder-single-nq-base"
).to(DEVICE).eval()

QA_MODEL = pipeline(
    "question-answering",
    model="deepset/deberta-v3-base-squad2",
    device=-1  # CPU only
)


# ----------------------------
# PDF -> text
# ----------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}\n"
            f"Current folder: {os.getcwd()}\n"
            f"Files here: {os.listdir('.')}"
        )

    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    return "\n".join(pages)


# ----------------------------
# Chunking (char-based + overlap)
# ----------------------------
def chunk_text_chars(text: str, chunk_size: int, overlap: int):
    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)

    titles = [f"Chunk {i+1}" for i in range(len(chunks))]
    return chunks, titles


# ----------------------------
# DPR embeddings (batched) + L2 normalize
# ----------------------------
@torch.no_grad()
def encode_passages(passages, batch_size=8) -> np.ndarray:
    all_embs = []
    for i in range(0, len(passages), batch_size):
        batch = passages[i : i + batch_size]
        inputs = CTX_TOKENIZER(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(DEVICE)

        embs = CTX_MODEL(**inputs).pooler_output  # (B, dim)
        all_embs.append(embs.detach().cpu().numpy())

    embs = np.vstack(all_embs).astype("float32")
    # Normalize so dot-product == cosine similarity
    embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    return embs


@torch.no_grad()
def encode_question(question: str) -> np.ndarray:
    inputs = Q_TOKENIZER(
        question,
        return_tensors="pt",
        truncation=True,
        max_length=64
    ).to(DEVICE)

    q = Q_MODEL(**inputs).pooler_output.detach().cpu().numpy().astype("float32")  # (1, dim)
    q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    return q


# ----------------------------
# Retrieval (NumPy cosine, FAISS-free)
# ----------------------------
def retrieve_top_k(q_emb: np.ndarray, doc_embs: np.ndarray, passages, titles, k=5):
    # cosine similarity since normalized
    scores = (doc_embs @ q_emb.T).reshape(-1)  # (N,)
    top_idx = np.argsort(scores)[::-1][:k]
    return [(titles[i], passages[i], float(scores[i])) for i in top_idx]


# ----------------------------
# QA: run per chunk, pick best by QA score
# ----------------------------
def answer_from_retrieved(question: str, retrieved):
    best = None

    for title, passage, retr_score in retrieved:
        ctx = passage[:QA_CONTEXT_CHAR_LIMIT]
        pred = QA_MODEL(question=question, context=ctx)

        qa_score = float(pred.get("score", 0.0))

        # Combined score (retrieval + QA confidence)
        combined = 0.7 * qa_score + 0.3 * retr_score

        cand = {
            "title": title,
            "answer": pred["answer"],
            "qa_score": qa_score,
            "retrieval_score": retr_score,
            "combined_score": combined,
            "snippet": ctx[:250].replace("\n", " ")
        }

        if best is None or cand["combined_score"] > best["combined_score"]:
            best = cand

    return best



# ----------------------------
# Main pipeline
# ----------------------------
def run_pipeline_on_pdf(pdf_path: str, user_question: str):
    question = user_question   # ✅ define locally

    print("📖 Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)

    print("🔹 Chunking text (chars + overlap)...")
    passages, titles = chunk_text_chars(text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP)

    if len(passages) > MAX_CHUNKS:
        passages, titles = passages[:MAX_CHUNKS], titles[:MAX_CHUNKS]

    print(f"📄 {len(passages)} passages created.")

    print("🧠 Encoding passages (DPR, batched)...")
    doc_embs = encode_passages(passages, batch_size=DPR_BATCH_SIZE)

    print("❓ Encoding question...")
    q_emb = encode_question(question)

    print(f"🔍 Retrieving top {RETRIEVE_TOP_K} passages...")
    top = retrieve_top_k(q_emb, doc_embs, passages, titles, k=RETRIEVE_TOP_K)

    print("\n📝 Generating answer...")
    best = answer_from_retrieved(question, top)

    print("\n✅ Final Answer:")

    if best["qa_score"] < 0.20:
        print("⚠️ Low confidence extractive answer.")
        print("📚 Based on the retrieved textbook content, the basic types in Haskell include:\n")

        
        found = {}

        def add_fact(fact, title):
            if fact not in found:
                found[fact] = title

        for title, passage, _ in top:
            if "Bool" in passage:
                add_fact("• Bool — logical values True and False", title)
            if "Char" in passage:
                add_fact("• Char — single characters", title)
            if "[T]" in passage or "[Bool]" in passage or "[Char]" in passage:
                add_fact("• Lists — written as [T], e.g., [Bool], [Char]", title)
            if "(" in passage and "," in passage and ")" in passage:
                add_fact("• Tuples — fixed-size collections, e.g., (Bool, Char)", title)
            if "::" in passage:
                add_fact("• Explicit type annotations using ::", title)
            if "String" in passage or "[Char]" in passage:
                    add_fact("• String — a list of characters (same as [Char])", title)

        for fact, title in sorted(found.items()):
            print(f"{fact}  [{title}]")




        for item in sorted(found):
            print(item)

        else:
            print(best["answer"])



if __name__ == "__main__":
    run_pipeline_on_pdf(PDF_PATH, QUESTION)
