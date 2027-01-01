"""Unit tests for ChromaVectorStore (cosine similarity, stale cleanup, model guard)."""

from pathlib import Path

import pytest

from rag_system.retrieval.vector_store import ChromaVectorStore
from rag_system.schemas import Chunk


def _make_chunk(source: str, idx: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{source}::p1::c{idx}",
        source=source,
        page_number=1,
        chunk_index=idx,
        text=text,
    )


def test_delete_by_source_removes_only_matching_chunks(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "db", "test_col", embedding_model="model-a")
    chunks = [
        _make_chunk("a.pdf", 0, "alpha zero"),
        _make_chunk("a.pdf", 1, "alpha one"),
        _make_chunk("b.pdf", 0, "beta zero"),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]]
    store.upsert_chunks(chunks, embeddings)
    assert store.count() == 3

    removed = store.delete_by_source("a.pdf")
    assert removed == 2
    assert store.count() == 1
    results = store.search([0.0, 1.0, 0.0], top_k=5)
    assert len(results) == 1
    assert results[0].chunk.source == "b.pdf"
    assert results[0].score == pytest.approx(1.0, abs=1e-4)


def test_embedding_model_mismatch_raises(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    ChromaVectorStore(db_dir, "versioned_col", embedding_model="BAAI/bge-small-en-v1.5")

    with pytest.raises(ValueError, match="Never mix vectors from different models"):
        ChromaVectorStore(db_dir, "versioned_col", embedding_model="BAAI/bge-m3")
