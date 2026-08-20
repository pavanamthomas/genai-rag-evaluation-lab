"""Retrieval ranking, top-k, metadata filters, hybrid fusion, rerank."""

from __future__ import annotations

import numpy as np
import pytest

from raglab.embed import IdentityEmbedder
from raglab.index import NumpyExactIndex
from raglab.rerank import rerank_lexical
from raglab.retrieve import hybrid_search, lexical_search, reciprocal_rank_fusion
from raglab.types import Chunk, Hit


def _chunk(doc_id: str, text: str, **meta: str) -> Chunk:
    metadata = {"passage_id": doc_id, **meta}
    return Chunk(
        chunk_id=f"{doc_id}#c0",
        doc_id=doc_id,
        text=text,
        start=0,
        end=len(text),
        metadata=metadata,
    )


def test_semantic_cosine_ranking_with_known_vectors() -> None:
    q = np.array([1.0, 0.0, 0.0])
    gold = np.array([0.9, 0.1, 0.0])
    far = np.array([0.0, 0.0, 1.0])
    mid = np.array([0.2, 0.8, 0.0])
    table = {"q": q, "gold text": gold, "far text": far, "mid text": mid}
    embedder = IdentityEmbedder(table=table)
    chunks = [
        _chunk("gold", "gold text"),
        _chunk("far", "far text"),
        _chunk("mid", "mid text"),
    ]
    index = NumpyExactIndex(metric="cosine")
    index.add(embedder.encode([c.text for c in chunks]), chunks)
    hits = index.search(q, k=3)
    assert [h.doc_id for h in hits] == ["gold", "mid", "far"]
    assert hits[0].rank == 1
    assert hits[1].rank == 2


def test_top_k_truncates() -> None:
    rng = np.random.default_rng(2026)
    chunks = [_chunk(f"d{i}", f"text {i}") for i in range(6)]
    vectors = rng.normal(size=(6, 4))
    index = NumpyExactIndex(metric="cosine")
    index.add(vectors, chunks)
    hits = index.search(rng.normal(size=4), k=2)
    assert len(hits) == 2
    assert [h.rank for h in hits] == [1, 2]


def test_metadata_filter_excludes_discontinued_version() -> None:
    q = np.array([1.0, 0.0])
    chunks = [
        _chunk("gold", "gold", version="v2"),
        _chunk("old", "old", version="v1-discontinued"),
    ]
    vectors = np.array([[1.0, 0.0], [0.99, 0.01]])
    index = NumpyExactIndex(metric="cosine")
    index.add(vectors, chunks)
    hits = index.search(q, k=2, metadata_filter=lambda m: m.get("version") == "v2")
    assert [h.doc_id for h in hits] == ["gold"]
    unfiltered = index.search(q, k=2)
    assert {h.doc_id for h in unfiltered} == {"gold", "old"}


def test_lexical_overlap_ranks_shared_tokens_first() -> None:
    chunks = [
        _chunk("a", "the sealed plate incubates at thirty seven"),
        _chunk("b", "centrifuge the orion pellet only"),
    ]
    hits = lexical_search(chunks, "incubates sealed plate", k=2)
    assert hits[0].doc_id == "a"
    assert hits[0].source == "lexical"


def test_rrf_keeps_unanimous_first_place() -> None:
    def hits(order: list[str]) -> list[Hit]:
        return [
            Hit(chunk_id=d, doc_id=d, text=d, score=1.0 / (i + 1), rank=i + 1, metadata={})
            for i, d in enumerate(order)
        ]

    fused = reciprocal_rank_fusion([hits(["g", "d", "x"]), hits(["g", "x", "d"])], k=3, rrf_k=60)
    assert fused[0].doc_id == "g"
    assert fused[0].source == "hybrid-rrf"


def test_hybrid_search_returns_k() -> None:
    q = np.array([1.0, 0.0])
    chunks = [
        _chunk("g", "helion incubation temperature duration"),
        _chunk("d", "orion centrifuge only"),
        _chunk("n", "unrelated wash volume"),
    ]
    table = {
        "q": q,
        "helion incubation temperature duration": np.array([1.0, 0.0]),
        "orion centrifuge only": np.array([0.0, 1.0]),
        "unrelated wash volume": np.array([0.1, 0.9]),
    }
    embedder = IdentityEmbedder(table=table)
    index = NumpyExactIndex(metric="cosine")
    index.add(embedder.encode([c.text for c in chunks]), chunks)
    hits = hybrid_search(
        index,
        chunks,
        "helion incubation temperature",
        q,
        k=2,
        fusion="rrf",
    )
    assert len(hits) == 2
    assert hits[0].doc_id == "g"


def test_rerank_lexical_coverage() -> None:
    hits = [
        Hit(chunk_id="d", doc_id="d", text="incubation at a wrong temperature", score=0.9, rank=1, metadata={}),
        Hit(chunk_id="g", doc_id="g", text="helion incubation temperature duration 37", score=0.1, rank=2, metadata={}),
    ]
    reranked = rerank_lexical("helion incubation temperature duration", hits)
    assert reranked[0].doc_id == "g"
    assert reranked[0].source == "rerank-lexical"
