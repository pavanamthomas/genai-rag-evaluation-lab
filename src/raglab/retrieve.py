"""Retrieve chunks by vector, lexical overlap, or hybrid fusion.

Problem
    A RAG system can fail at retrieval while generation is faithful to
    the wrong context. The laboratory needs several retrievers that
    share an output type so experiments can hold the generator fixed.
Assumptions
    Vector search uses the index metric (default cosine on L2-normalised
    vectors). Lexical search uses Jaccard overlap on the laboratory
    tokenizer. Hybrid fusion is either reciprocal rank fusion (RRF) or
    min-max weighted scores.
Why this method
    RRF (Cormack, Clarke, Buettcher 2009) combines rankings without
    requiring that cosine and Jaccard share a scale. Weighted fusion is
    offered as a contrast and needs explicit score calibration.
Alternative
    Learned sparse retrievers, ColBERT, or a cross-encoder as the first
    stage. Those need weights and would hide the fusion arithmetic.
What can go wrong
    RRF with a large ``k`` flattens distinctions on tiny corpora.
    Weighted fusion can let one score dominate if ranges differ.
    Metadata filters applied only to one arm of a hybrid search.
Independent check
    Tests with IdentityEmbedder pin ranks. A fusion test checks that a
    document ranked first by both arms stays first under RRF.
Can conclude
    Rankings under the stated similarity and fusion rule.
Cannot conclude
    That hybrid search is uniformly better. Experiment A exists because
    that claim is empirical even on this toy corpus.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from raglab.index import Index, MetadataFilter
from raglab.text import lexical_overlap
from raglab.types import Chunk, Hit


def vector_search(
    index: Index,
    query_vector,
    k: int,
    metadata_filter: MetadataFilter | None = None,
) -> list[Hit]:
    return index.search(query_vector, k=k, metadata_filter=metadata_filter)


def lexical_search(
    chunks: Sequence[Chunk],
    query: str,
    k: int,
    metadata_filter: MetadataFilter | None = None,
) -> list[Hit]:
    if k <= 0:
        raise ValueError("k must be positive")
    scored: list[tuple[float, Chunk]] = []
    for chunk in chunks:
        if metadata_filter is not None and not metadata_filter(dict(chunk.metadata)):
            continue
        score = lexical_overlap(query, chunk.text)
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    hits: list[Hit] = []
    for rank, (score, chunk) in enumerate(scored[:k], start=1):
        hits.append(
            Hit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=float(score),
                rank=rank,
                metadata=chunk.metadata,
                source="lexical",
            )
        )
    return hits


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]],
    k: int,
    rrf_k: int = 60,
) -> list[Hit]:
    """Fuse rankings by ``1 / (rrf_k + rank)``.

    ``rrf_k=60`` is the constant used in the original RRF paper. On a
    tiny corpus the constant still produces a well-defined order; it
    does not become a learned weight.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    scores: dict[str, float] = defaultdict(float)
    payload: dict[str, Hit] = {}
    for ranking in rankings:
        for hit in ranking:
            scores[hit.chunk_id] += 1.0 / (rrf_k + hit.rank)
            payload.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    fused: list[Hit] = []
    for rank, (chunk_id, score) in enumerate(ordered[:k], start=1):
        base = payload[chunk_id]
        fused.append(
            Hit(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                text=base.text,
                score=float(score),
                rank=rank,
                metadata=base.metadata,
                source="hybrid-rrf",
            )
        )
    return fused


def weighted_score_fusion(
    vector_hits: Sequence[Hit],
    lexical_hits: Sequence[Hit],
    k: int,
    vector_weight: float = 0.5,
) -> list[Hit]:
    """Min-max normalise each arm, then take a convex combination.

    This is the alternative to RRF. It is identified only after both
    score ranges are calibrated. Uncalibrated weights are a designed
    failure mode: a cosine in [-1, 1] and a Jaccard in [0, 1] are not
    the same object.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not 0.0 <= vector_weight <= 1.0:
        raise ValueError("vector_weight must be in [0, 1]")
    vmap = _minmax({h.chunk_id: h.score for h in vector_hits})
    lmap = _minmax({h.chunk_id: h.score for h in lexical_hits})
    payload: dict[str, Hit] = {}
    for hit in list(vector_hits) + list(lexical_hits):
        payload.setdefault(hit.chunk_id, hit)
    fused_scores: dict[str, float] = {}
    for chunk_id in payload:
        fused_scores[chunk_id] = (
            vector_weight * vmap.get(chunk_id, 0.0) + (1.0 - vector_weight) * lmap.get(chunk_id, 0.0)
        )
    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    out: list[Hit] = []
    for rank, (chunk_id, score) in enumerate(ordered[:k], start=1):
        base = payload[chunk_id]
        out.append(
            Hit(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                text=base.text,
                score=float(score),
                rank=rank,
                metadata=base.metadata,
                source="hybrid-weighted",
            )
        )
    return out


def hybrid_search(
    index: Index,
    chunks: Sequence[Chunk],
    query: str,
    query_vector,
    k: int,
    metadata_filter: MetadataFilter | None = None,
    fusion: str = "rrf",
    rrf_k: int = 60,
    vector_weight: float = 0.5,
    pool: int | None = None,
) -> list[Hit]:
    """Retrieve from vector and lexical arms, then fuse.

    Each arm is asked for ``pool`` hits (default ``max(k, 10)``) so that
    a document missing from one shortlist can still appear after fusion.
    """
    if fusion not in {"rrf", "weighted"}:
        raise ValueError("fusion must be 'rrf' or 'weighted'")
    pool_k = pool if pool is not None else max(k, 10)
    vector_hits = vector_search(index, query_vector, k=pool_k, metadata_filter=metadata_filter)
    lex_hits = lexical_search(chunks, query, k=pool_k, metadata_filter=metadata_filter)
    if fusion == "rrf":
        return reciprocal_rank_fusion([vector_hits, lex_hits], k=k, rrf_k=rrf_k)
    return weighted_score_fusion(vector_hits, lex_hits, k=k, vector_weight=vector_weight)


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return {key: 1.0 for key in scores}
    return {key: (val - lo) / (hi - lo) for key, val in scores.items()}
