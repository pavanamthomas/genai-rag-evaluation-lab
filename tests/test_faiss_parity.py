"""Parity checks for the optional FAISS exact-search path."""

from __future__ import annotations

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from raglab.index import FaissIndex, NumpyExactIndex
from raglab.types import Chunk


def _chunk(i: int, *, cohort: str) -> Chunk:
    text = f"document {i}"
    return Chunk(
        chunk_id=f"c{i}",
        doc_id=f"d{i}",
        text=text,
        start=0,
        end=len(text),
        metadata={"cohort": cohort},
    )


def _ids(hits: list) -> list[str]:
    return [h.chunk_id for h in hits]


def test_faiss_cosine_ranking_matches_numpy_exact() -> None:
    rng = np.random.default_rng(2026)
    vectors = rng.normal(size=(20, 12))
    query = rng.normal(size=12)
    chunks = [_chunk(i, cohort="keep" if i % 3 == 0 else "other") for i in range(len(vectors))]

    numpy_index = NumpyExactIndex(metric="cosine")
    numpy_index.add(vectors, chunks)

    faiss_index = FaissIndex(dim=vectors.shape[1], metric="cosine")
    faiss_index.add(vectors, chunks)

    numpy_hits = numpy_index.search(query, k=7)
    faiss_hits = faiss_index.search(query, k=7)

    assert _ids(faiss_hits) == _ids(numpy_hits)
    np.testing.assert_allclose(
        [h.score for h in faiss_hits],
        [h.score for h in numpy_hits],
        rtol=2e-6,
        atol=2e-6,
    )


def test_faiss_metadata_filter_matches_numpy_exact() -> None:
    rng = np.random.default_rng(9)
    vectors = rng.normal(size=(24, 8))
    query = rng.normal(size=8)
    chunks = [_chunk(i, cohort="keep" if i in {2, 7, 19} else "other") for i in range(len(vectors))]
    keep = lambda metadata: metadata.get("cohort") == "keep"

    numpy_index = NumpyExactIndex(metric="cosine")
    numpy_index.add(vectors, chunks)
    faiss_index = FaissIndex(dim=vectors.shape[1], metric="cosine")
    faiss_index.add(vectors, chunks)

    assert _ids(faiss_index.search(query, k=3, metadata_filter=keep)) == _ids(
        numpy_index.search(query, k=3, metadata_filter=keep)
    )


def test_faiss_dot_and_cosine_preserve_known_ranking_difference() -> None:
    vectors = np.array([[0.9, 0.0], [2.0, 2.0]], dtype=np.float64)
    chunks = [_chunk(0, cohort="all"), _chunk(1, cohort="all")]
    query = np.array([1.0, 0.0], dtype=np.float64)

    cosine = FaissIndex(dim=2, metric="cosine")
    cosine.add(vectors, chunks)
    dot = FaissIndex(dim=2, metric="dot")
    dot.add(vectors, chunks)

    assert cosine.search(query, k=2)[0].chunk_id == "c0"
    assert dot.search(query, k=2)[0].chunk_id == "c1"


def test_faiss_rejects_dimension_mismatch() -> None:
    index = FaissIndex(dim=3)
    chunks = [_chunk(0, cohort="all")]
    with pytest.raises(ValueError, match="dimension"):
        index.add(np.ones((1, 2)), chunks)
    index.add(np.ones((1, 3)), chunks)
    with pytest.raises(ValueError, match="dimension"):
        index.search(np.ones(2), k=1)
