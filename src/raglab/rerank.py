"""Rerank a retrieved set with a cheap cross-scorer.

First-stage retrieval maximises a query–chunk embedding or a lexical score independently
of the other retrieved neighbours. A second stage can reorder a shortlist using a
query–chunk comparison that is too expensive to run on the whole corpus.

Tests start from a known shortlist and check the new order."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.text import query_coverage
from raglab.types import Hit


def rerank_lexical(query: str, hits: Sequence[Hit], k: int | None = None) -> list[Hit]:
    """Reorder hits by the fraction of query tokens present in the chunk."""
    if k is not None and k <= 0:
        raise ValueError("k must be positive")
    scored = [(query_coverage(query, hit.text), hit) for hit in hits]
    scored.sort(key=lambda item: item[0], reverse=True)
    take = scored if k is None else scored[:k]
    reranked: list[Hit] = []
    for rank, (score, hit) in enumerate(take, start=1):
        reranked.append(
            Hit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                text=hit.text,
                score=float(score),
                rank=rank,
                metadata=hit.metadata,
                source="rerank-lexical",
            )
        )
    return reranked
