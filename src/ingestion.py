"""
PDF -> text -> chunks.

Chunking is sentence-aware: we split on sentence boundaries first, then pack
sentences into ~chunk_size_chars windows with overlap, so we don't cut a
sentence (and therefore an answer) in half at a chunk boundary.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

import fitz  # PyMuPDF


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def extract_pages(pdf_path: str) -> list[str]:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc = fitz.open(pdf_path)
    try:
        return [page.get_text() for page in doc]
    finally:
        doc.close()


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return _SENTENCE_SPLIT_RE.split(text)


def doc_id_for_file(pdf_path: str) -> str:
    """Content hash so caching is invalidated automatically if the PDF changes."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def chunk_pdf(pdf_path: str, chunk_size: int, overlap: int, max_chunks: int) -> list[Chunk]:
    pages = extract_pages(pdf_path)
    doc_id = doc_id_for_file(pdf_path)

    chunks: list[Chunk] = []
    buffer = ""
    buffer_page_start = 0

    def flush(end_page: int):
        nonlocal buffer, buffer_page_start
        stripped = buffer.strip()
        if stripped:
            chunks.append(
                Chunk(
                    id=f"{doc_id}-{len(chunks)}",
                    doc_id=doc_id,
                    text=stripped,
                    page_start=buffer_page_start,
                    page_end=end_page,
                )
            )

    for page_num, page_text in enumerate(pages):
        for sentence in _split_sentences(page_text):
            if not buffer:
                buffer_page_start = page_num
            candidate = f"{buffer} {sentence}".strip()

            if len(candidate) > chunk_size and buffer:
                flush(page_num)
                # start next buffer with overlap from the tail of the last chunk
                tail = buffer[-overlap:] if overlap else ""
                buffer = f"{tail} {sentence}".strip()
                buffer_page_start = page_num
            else:
                buffer = candidate

            if len(chunks) >= max_chunks:
                return chunks

    flush(len(pages) - 1 if pages else 0)
    return chunks[:max_chunks]
