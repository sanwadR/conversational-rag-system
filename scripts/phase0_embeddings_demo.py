"""
Phase 0: Embeddings & Cosine Similarity Demo
============================================
Run this script FIRST to understand the core math behind RAG:
1. Text -> Vector (an embedding model turns meaning into a list of numbers).
2. Cosine Similarity -> Measures how "close" two meanings are (-1 to +1).

Usage:
    uv run python scripts/phase0_embeddings_demo.py
"""

from __future__ import annotations

import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors.

    Formula: (A . B) / (||A|| * ||B||)
    -  1.0 -> identical direction (same meaning)
    -  0.0 -> perpendicular (unrelated meaning)
    - -1.0 -> opposite direction (opposite meaning)
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model_name = "BAAI/bge-small-en-v1.5"
    print(f"Loading free local embedding model: {model_name}")
    print("(First run downloads ~130 MB and caches it on your laptop.)\n")
    model = SentenceTransformer(model_name)

    query = "How do I reset my password?"
    candidates = [
        "Steps for account recovery and creating a new login credential.",
        "Forgot your login? Click the recovery link sent to your email.",
        "RAG improves LLM accuracy by retrieving relevant documents first.",
        "A simple recipe for homemade tomato basil pasta sauce.",
        "Today's weather forecast predicts sunny skies and 25 degrees.",
    ]

    # BGE retrieval models work best when the query gets this short instruction prefix.
    query_prefix = "Represent this sentence for searching relevant passages: "
    query_vec = model.encode(query_prefix + query, normalize_embeddings=True)
    candidate_vecs = model.encode(candidates, normalize_embeddings=True)

    print(f"Query: {query!r}")
    print(f"Vector dimensions: {len(query_vec)} numbers")
    print(f"First 5 numbers of query vector: {np.round(query_vec[:5], 4).tolist()}\n")

    scored = [
        (cosine_similarity(query_vec, vec), text)
        for vec, text in zip(candidate_vecs, candidates)
    ]
    # Sort highest similarity first
    scored.sort(key=lambda item: item[0], reverse=True)

    print("Ranked matches (higher score = closer meaning):")
    print("-" * 75)
    for rank, (score, text) in enumerate(scored, start=1):
        print(f"  {rank}. [score: {score:.4f}]  {text}")
    print("-" * 75)
    print("\nNotice how the top 2 matches share almost NO exact words with the query,")
    print("yet embeddings still know they are about password recovery!")


if __name__ == "__main__":
    main()
