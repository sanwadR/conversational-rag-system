"""Local text embedding wrapper using `sentence-transformers`.

Golden rule of embeddings:
ALWAYS use the exact same model for both indexing chunks and embedding queries!
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

# Recommended retrieval instruction prefix for BAAI/bge-*-en-v1.5 query vectors.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Lazy-loading wrapper around a local SentenceTransformer model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            print(f"Loading embedding model '{self.model_name}' (first run downloads it once)...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks into unit-length vectors."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 20,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question into a unit-length vector."""
        text = query.strip()
        model_lower = self.model_name.lower()
        # Only BGE v1.5 models use this retrieval prefix; newer models like bge-m3 do NOT.
        if "bge-" in model_lower and "v1.5" in model_lower:
            text = BGE_QUERY_PREFIX + text
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()
