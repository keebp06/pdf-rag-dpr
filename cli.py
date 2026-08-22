"""
CLI usage:
    python cli.py path/to/file.pdf "What method does the paper use for X?"
    python cli.py path/to/file.pdf "..." --backend anthropic
"""
from __future__ import annotations

import argparse

from src.config import settings
from src.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Ask a question about a PDF (hybrid RAG).")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("question", help="Question to ask about the PDF")
    parser.add_argument(
        "--backend",
        choices=["extractive", "anthropic"],
        default=settings.generation_backend,
        help="Answer generation backend (default: %(default)s)",
    )
    args = parser.parse_args()

    settings.generation_backend = args.backend
    pipeline = RAGPipeline(settings)

    print(f"Ingesting {args.pdf_path} ...")
    doc = pipeline.ingest(args.pdf_path)
    print(f"  {len(doc.chunks)} chunks indexed.")

    print(f"\nQuestion: {args.question}")
    answer = pipeline.ask(doc, args.question)

    print(f"\nAnswer ({answer.backend}):")
    print(answer.text)
    if answer.confidence is not None:
        print(f"\nConfidence: {answer.confidence:.3f}")
    print(f"Source chunks: {', '.join(answer.source_chunk_ids)}")


if __name__ == "__main__":
    main()
