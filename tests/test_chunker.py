"""Unit tests for the Phase 1 sliding-window chunker."""

import pytest

from rag_system.ingestion.chunker import chunk_pages, split_text
from rag_system.schemas import PageText


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        split_text("hello world", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        split_text("hello world", chunk_size=100, chunk_overlap=120)


def test_invalid_chunk_size_raises() -> None:
    with pytest.raises(ValueError):
        split_text("hello world", chunk_size=0, chunk_overlap=0)


def test_empty_text_returns_empty_list() -> None:
    assert split_text("   \n\n  ", chunk_size=100, chunk_overlap=20) == []


def test_short_text_returns_single_chunk() -> None:
    text = "Short paragraph about RAG."
    assert split_text(text, chunk_size=100, chunk_overlap=20) == [text]


def test_overlap_shares_text_between_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(60))
    chunks = split_text(text, chunk_size=80, chunk_overlap=20, snap_to_boundary=False)
    assert len(chunks) > 2
    # The tail of chunk 0 should overlap the head of chunk 1
    assert chunks[0][-15:] in chunks[1]


def test_smart_snap_starts_overlap_on_whole_word() -> None:
    text = (
        "Instead of answering from memory alone, the system first searches for the most "
        "relevant passages inside your documents and includes them in the prompt before "
        "calling the language model."
    )
    chunks = split_text(text, chunk_size=100, chunk_overlap=30, snap_to_boundary=True)
    assert len(chunks) >= 2
    # The overlapping start of chunk 1 must align with a word start in the original text.
    first_word = chunks[1].split()[0]
    assert f" {first_word} " in f" {text} "


def test_chunk_pages_preserves_metadata_and_unique_ids() -> None:
    pages = [
        PageText(source="sample.pdf", page_number=1, text="A " * 120),
        PageText(source="sample.pdf", page_number=2, text="B " * 40),
    ]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))  # All IDs unique
    assert chunks[0].source == "sample.pdf"
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
