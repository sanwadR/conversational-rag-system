"""Unit tests for prompt formatting and citation headers."""

from rag_system.generation.prompts import build_user_prompt, format_context
from rag_system.schemas import Chunk, SearchResult


def test_format_context_empty() -> None:
    assert "No context passages" in format_context([])


def test_build_user_prompt_includes_source_page_and_question() -> None:
    res = SearchResult(
        chunk=Chunk(
            chunk_id="paper.pdf::p3::c0",
            source="paper.pdf",
            page_number=3,
            chunk_index=0,
            text="RAG reduces hallucinations by grounding answers.",
        ),
        score=0.84,
    )
    prompt = build_user_prompt("How does RAG help?", [res])
    assert 'source="paper.pdf" page="3"' in prompt
    assert "<passage id=\"1\"" in prompt
    assert "</passage>" in prompt
    assert "RAG reduces hallucinations" in prompt
    assert "Question: How does RAG help?" in prompt
