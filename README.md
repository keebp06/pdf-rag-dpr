# PDF RAG System (DPR + QA)

A FAISS-free Retrieval-Augmented Generation system that answers natural
language questions directly from PDF documents.

# Features
- Dense Passage Retrieval (DPR)
- FAISS-free cosine similarity retrieval
- Extractive QA using DeBERTa
- macOS + Python 3.13 safe

# Run
```bash
pip install torch transformers pymupdf numpy
python main.py
