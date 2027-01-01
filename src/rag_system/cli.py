"""Simple command-line interface for Phase 1 Naive RAG.

Commands:
    uv run python -m rag_system.cli ingest data/sample_pdfs/
    uv run python -m rag_system.cli ask "What is RAG?"
    uv run python -m rag_system.cli stats
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rag_system.config import get_settings
from rag_system.generation.generator import generate_answer
from rag_system.ingestion.chunker import chunk_pages
from rag_system.ingestion.parser import collect_pdfs, parse_pdf
from rag_system.retrieval.embedder import Embedder
from rag_system.retrieval.vector_store import ChromaVectorStore


def cmd_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    chunk_size = args.chunk_size if args.chunk_size is not None else settings.chunk_size
    chunk_overlap = args.chunk_overlap if args.chunk_overlap is not None else settings.chunk_overlap

    target = Path(args.path)
    pdfs = collect_pdfs(target)

    store = ChromaVectorStore(
        settings.chroma_dir,
        settings.collection_name,
        embedding_model=settings.embedding_model,
    )
    if args.reset:
        print(f"Clearing existing collection '{settings.collection_name}'...")
        store.clear()

    embedder = Embedder(settings.embedding_model)
    started = time.perf_counter()
    total_pages = 0
    total_chunks = 0

    for pdf_path in pdfs:
        print(f"\nParsing: {pdf_path.name}")
        pages = parse_pdf(pdf_path)
        total_pages += len(pages)
        if not pages:
            continue

        chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"  -> {len(pages)} pages -> {len(chunks)} chunks "
              f"(size={chunk_size}, overlap={chunk_overlap})")

        embeddings = embedder.embed_documents([c.text for c in chunks])
        # Embed first so a crash doesn't wipe existing chunks before new ones are ready.
        removed = 0 if args.reset else store.delete_by_source(pdf_path.name)
        stored = store.upsert_chunks(chunks, embeddings)
        if removed:
            print(f"  -> Replaced {removed} previous chunk(s) for '{pdf_path.name}'")
        total_chunks += stored

    elapsed = time.perf_counter() - started
    print(
        f"\nDone! Indexed {total_chunks} chunks from {total_pages} pages "
        f"({len(pdfs)} PDF(s)) in {elapsed:.2f}s."
    )
    print(f"Total chunks now in '{settings.collection_name}': {store.count()}")


def cmd_ask(args: argparse.Namespace) -> None:
    settings = get_settings()
    top_k = args.top_k if args.top_k is not None else settings.top_k
    if top_k <= 0:
        print("[error] --top-k must be a positive integer.")
        sys.exit(1)

    store = ChromaVectorStore(
        settings.chroma_dir,
        settings.collection_name,
        embedding_model=settings.embedding_model,
    )
    if store.count() == 0:
        print(
            "No documents indexed yet! Run `ingest` first, for example:\n"
            "  uv run python -m rag_system.cli ingest data/sample_pdfs/"
        )
        sys.exit(1)

    embedder = Embedder(settings.embedding_model)
    query_vec = embedder.embed_query(args.question)
    results = store.search(query_vec, top_k=top_k)

    print(f"\n--- Retrieved Chunks (Top {len(results)}) ---")
    for idx, res in enumerate(results, start=1):
        c = res.chunk
        preview = c.text.replace("\n", " ")
        if not args.show_chunks and len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"[{idx}] {c.source} (page {c.page_number}) | similarity: {res.score:.4f}")
        print(f"    {preview}\n")

    if args.no_llm:
        print("(--no-llm set: skipping LLM answer generation)")
        return

    print("--- Answer ---")
    try:
        answer = generate_answer(args.question, results, settings)
    except RuntimeError as exc:
        print(f"[error] {exc}")
        sys.exit(1)
    print(answer)


def cmd_stats(_: argparse.Namespace) -> None:
    settings = get_settings()
    store = ChromaVectorStore(settings.chroma_dir, settings.collection_name)
    print(f"Collection : {settings.collection_name}")
    print(f"Storage    : {settings.chroma_dir}")
    print(f"Model      : {settings.embedding_model}")
    print(f"Chunks     : {store.count()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_system.cli",
        description="Phase 1 Naive RAG from scratch (plain Python + ChromaDB).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Parse, chunk, embed, and store PDF(s).")
    p_ingest.add_argument("path", help="Path to a .pdf file or folder of PDFs.")
    p_ingest.add_argument("--chunk-size", type=int, default=None, help="Characters per chunk.")
    p_ingest.add_argument("--chunk-overlap", type=int, default=None, help="Overlap characters.")
    p_ingest.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing chunks before ingesting (handy for experiments).",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Retrieve top chunks and generate a grounded answer.")
    p_ask.add_argument("question", help="Question to ask about your indexed PDFs.")
    p_ask.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    p_ask.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print full retrieved chunk text instead of a short preview.",
    )
    p_ask.add_argument(
        "--no-llm",
        action="store_true",
        help="Only show retrieval results (zero API calls needed!).",
    )
    p_ask.set_defaults(func=cmd_ask)

    p_stats = sub.add_parser("stats", help="Show vector database stats.")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
