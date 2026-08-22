from src.ingestion import _split_sentences, chunk_pdf


def test_split_sentences_basic():
    text = "This is one. This is two! Is this three?"
    assert _split_sentences(text) == [
        "This is one.",
        "This is two!",
        "Is this three?",
    ]


def test_split_sentences_handles_empty():
    assert _split_sentences("") == []
    assert _split_sentences("   ") == []


def test_chunk_pdf_raises_on_missing_file():
    import pytest
    with pytest.raises(FileNotFoundError):
        chunk_pdf("does_not_exist.pdf", chunk_size=1200, overlap=200, max_chunks=10)
