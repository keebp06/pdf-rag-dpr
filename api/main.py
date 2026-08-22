"""
FastAPI service.

POST /documents      -> upload a PDF, get back a doc_id
POST /documents/{id}/ask  -> ask a question about a previously ingested doc

Run:
    uvicorn api.main:app --reload
Docs:
    http://localhost:8000/docs
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import settings
from src.pipeline import IndexedDocument, RAGPipeline

app = FastAPI(title="PDF RAG API", version="2.0.0")
pipeline = RAGPipeline(settings)

# In-memory doc store keyed by doc_id. Fine for a demo/portfolio service;
# swap for Redis/Postgres if this needs to survive a restart or scale out.
_DOCS: dict[str, IndexedDocument] = {}


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    confidence: float | None
    source_chunk_ids: list[str]
    backend: str


@app.post("/documents")
async def upload_document(file: UploadFile) -> dict:
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        doc = pipeline.ingest(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    _DOCS[doc.doc_id] = doc
    return {"doc_id": doc.doc_id, "num_chunks": len(doc.chunks)}


@app.post("/documents/{doc_id}/ask", response_model=AskResponse)
async def ask_document(doc_id: str, req: AskRequest) -> AskResponse:
    doc = _DOCS.get(doc_id)
    if doc is None:
        raise HTTPException(404, f"Unknown doc_id: {doc_id}. Upload it via POST /documents first.")

    answer = pipeline.ask(doc, req.question)
    return AskResponse(
        answer=answer.text,
        confidence=answer.confidence,
        source_chunk_ids=answer.source_chunk_ids,
        backend=answer.backend,
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
