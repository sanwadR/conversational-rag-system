"""Persistent local vector database using ChromaDB.

IMPORTANT GOTCHA:
ChromaDB returns cosine *distance* (`1 - cosine_similarity`), where LOWER is better.
We convert it to cosine *similarity* (`score = 1.0 - distance`, range -1.0 to 1.0,
typically 0.0 to 1.0 for text) so HIGHER is always better!
"""

from __future__ import annotations

from pathlib import Path

import chromadb

from rag_system.schemas import Chunk, SearchResult


class ChromaVectorStore:
    """Simple persistent ChromaDB store configured for cosine similarity."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "rag_phase1",
        embedding_model: str | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Set cosine space explicitly (ChromaDB defaults to L2 distance otherwise!)
        meta: dict[str, str] = {"hnsw:space": "cosine"}
        if embedding_model:
            meta["embedding_model"] = embedding_model
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata=meta,
        )

        # Fail loudly if someone tries to mix vectors from two different embedding models.
        stored_model = (self.collection.metadata or {}).get("embedding_model")
        if embedding_model and stored_model and stored_model != embedding_model:
            raise ValueError(
                f"Collection '{collection_name}' was built with embedding model "
                f"'{stored_model}', not '{embedding_model}'. "
                "Never mix vectors from different models! Use a new COLLECTION_NAME "
                "or re-ingest with `--reset`."
            )

    def delete_by_source(self, source: str) -> int:
        """Delete existing chunks for a filename before re-ingesting.

        Prevents stale 'ghost' chunks when a PDF shrinks or chunk_size increases.
        (Phase 4 upgrades this key from filename to content SHA-256 `doc_id`.)
        """
        existing = self.collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Insert or update chunks by ID (re-ingesting the same PDF won't crash!)."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": c.source,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "char_count": len(c.text),
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchResult]:
        """Return the Top-K most similar chunks sorted highest similarity first."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw["ids"][0]
        documents = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        results: list[SearchResult] = []
        for chunk_id, doc_text, meta, distance in zip(ids, documents, metadatas, distances):
            # Convert cosine distance -> cosine similarity (higher = closer match)
            similarity = 1.0 - float(distance)
            chunk = Chunk(
                chunk_id=chunk_id,
                source=str(meta["source"]),
                page_number=int(meta["page_number"]),
                chunk_index=int(meta["chunk_index"]),
                text=doc_text,
            )
            results.append(SearchResult(chunk=chunk, score=similarity))

        return results

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()

    def clear(self) -> None:
        """Delete all stored chunks in this collection (useful for chunk-size experiments!)."""
        name = self.collection.name
        self.client.delete_collection(name=name)
        meta: dict[str, str] = {"hnsw:space": "cosine"}
        if self.embedding_model:
            meta["embedding_model"] = self.embedding_model
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata=meta,
        )
