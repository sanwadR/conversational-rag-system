"""
Creates a tiny, clean 3-page sample PDF inside data/sample_pdfs/
so you can immediately test Phase 1 `ingest` and `ask` commands.

Usage:
    uv run python scripts/create_sample_pdf.py
"""

from pathlib import Path

import pymupdf

PAGES = [
    (
        "Page 1: Introduction to Retrieval-Augmented Generation (RAG)\n\n"
        "Large Language Models (LLMs) are trained on vast amounts of text, which gives them "
        "strong language understanding. However, LLMs have two major limitations when used "
        "for question answering over private or recent documents. First, they have a knowledge "
        "cutoff and cannot know about files created after training. Second, when an LLM does "
        "not know an answer, it may hallucinate — generating a confident but factually wrong "
        "response.\n\n"
        "Retrieval-Augmented Generation (RAG) solves these problems by giving the LLM access "
        "to an external knowledge base at query time. Instead of answering from memory alone, "
        "the system first searches for the most relevant text passages from your documents and "
        "includes them in the prompt. Think of RAG as an open-book exam rather than a "
        "closed-book exam."
    ),
    (
        "Page 2: Core Components of a Naive RAG Pipeline\n\n"
        "A Naive RAG pipeline consists of two main stages: Indexing and Querying.\n\n"
        "During Indexing (which runs once per document), the PDF is parsed into plain text "
        "page by page. The text is then split into smaller overlapping pieces called chunks. "
        "A common starting configuration is a chunk size of 800 characters with 150 characters "
        "of overlap so sentences crossing a boundary are not cut in half. Each chunk is passed "
        "through an embedding model such as BAAI/bge-small-en-v1.5 to produce a 384-dimensional "
        "vector, which is stored in a vector database like ChromaDB along with metadata such "
        "as the source filename and page number.\n\n"
        "During Querying (which runs for every user question), the question is converted into "
        "a vector using the exact same embedding model. Cosine similarity is used to find the "
        "Top-K closest chunks. Those chunks are inserted into a grounded prompt instructing "
        "the LLM to answer strictly from the provided context and cite the source page."
    ),
    (
        "Page 3: Common Failure Modes and Next Steps\n\n"
        "While Naive RAG is easy to understand and build, it has several well-known failure "
        "modes in real-world applications:\n\n"
        "1. Follow-up questions break search: If a user asks 'What are its disadvantages?', "
        "the pronoun 'its' has no meaning without conversation history. Phase 2 fixes this with "
        "history-aware query rewriting.\n\n"
        "2. Exact keywords and acronyms can be missed by dense embeddings alone. Phase 3 fixes "
        "this by combining vector search with BM25 keyword search (Hybrid Search) and adding "
        "a cross-encoder reranker.\n\n"
        "3. Complex PDF tables and multi-column layouts get scrambled by basic text extraction. "
        "Phase 4 addresses this with layout-aware parsing (such as Docling or PyMuPDF4LLM) "
        "and parent-child chunking."
    ),
]


def main() -> None:
    out_dir = Path("data/sample_pdfs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rag_intro_sample.pdf"

    doc = pymupdf.open()
    for page_text in PAGES:
        page = doc.new_page()
        rect = pymupdf.Rect(54, 54, page.rect.width - 54, page.rect.height - 54)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")

    doc.save(out_path)
    doc.close()
    print(f"Created sample PDF with {len(PAGES)} pages: {out_path}")


if __name__ == "__main__":
    main()
