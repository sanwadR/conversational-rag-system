"""Unit tests for the Phase 0 pure NumPy cosine similarity function."""

import numpy as np
import pytest

from scripts.phase0_embeddings_demo import cosine_similarity


def test_identical_vectors_have_similarity_one() -> None:
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_opposite_vectors_have_similarity_minus_one() -> None:
    v = np.array([1.0, -2.0, 3.0])
    assert cosine_similarity(v, -v) == pytest.approx(-1.0)


def test_orthogonal_vectors_have_similarity_zero() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_zero_vector_returns_zero() -> None:
    assert cosine_similarity(np.zeros(3), np.array([1.0, 2.0, 3.0])) == 0.0
