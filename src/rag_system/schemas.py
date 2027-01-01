"""Shared data structures passed between pipeline stages.

Using clean dataclasses means later phases (like swapping ChromaDB for Qdrant
in Phase 3) only change one adapter module while the rest of the app stays intact.
"""

from dataclasses import dataclass


@dataclass
class PageText:
    """Plain text extracted from a single PDF page."""

    source: str       # Filename, e.g. "rag_intro_sample.pdf"
    page_number: int  # 1-indexed page number (matches what humans see in PDF viewers)
    text: str         # Cleaned extracted text


@dataclass
class Chunk:
    """A small slice of a page ready to be embedded and stored."""

    chunk_id: str     # Unique deterministic ID, e.g. "rag_intro_sample.pdf::p1::c0"
    source: str
    page_number: int
    chunk_index: int
    text: str


@dataclass
class SearchResult:
    """A chunk returned by vector search along with its similarity score."""

    chunk: Chunk
    score: float      # Cosine similarity (higher = better, up to 1.0)


@dataclass
class RAGResponse:
    """Final output of a single RAG query."""

    question: str
    answer: str
    sources: list[SearchResult]
