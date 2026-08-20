"""Vector indexes: exact cosine/dot in NumPy, optional FAISS, pgvector sketch.

Problem
    After embedding, the laboratory must retrieve nearest neighbours.
    CI cannot depend on FAISS or on a running database.
Assumptions
    ``metric='cosine'`` L2-normalises stored and query vectors, then uses
    the inner product. ``metric='dot'`` uses the raw inner product.
    Cosine and dot disagree when vectors are unnormalised.
Why this method
    Exact NumPy search is inspectable. For a corpus of tens of chunks it
    is also the right algorithm. Approximate indexes change recall in
    ways this lab would then have to identify separately.
Alternative
    FAISS IVF/HNSW, or pgvector on Postgres. Both are behind interfaces.
    CI does not import them.
What can go wrong
    Forgetting to normalise and then quoting "cosine." Mixing cosine
    scores with unnormalised dot scores in a hybrid fusion.
Independent check
    Tests construct two unnormalised vectors where cosine rank ≠ dot
    rank. Tests check that cosine on unit vectors equals the inner
    product.
Can conclude
    Ranking under the stated metric on the stored matrix.
Cannot conclude
    That an approximate index would return the same neighbours.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from raglab.types import Chunk, Hit

MetadataFilter = Callable[[dict[str, str]], bool]


@runtime_checkable
class Index(Protocol):
    def add(self, vectors: NDArray[np.float64], chunks: Sequence[Chunk]) -> None: ...

    def search(
        self,
        query: NDArray[np.float64],
        k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[Hit]: ...


class NumpyExactIndex:
    """Brute-force search over a dense matrix.

    Cosine is implemented as inner product after L2 normalisation.
    That identity is the reason the default metric is named cosine
    rather than "angular distance."
    """

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in {"cosine", "dot"}:
            raise ValueError("metric must be 'cosine' or 'dot'")
        self.metric = metric
        self.vectors: NDArray[np.float64] | None = None
        self.chunks: list[Chunk] = []

    def add(self, vectors: NDArray[np.float64], chunks: Sequence[Chunk]) -> None:
        matrix = np.asarray(vectors, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("vectors must be 2-dimensional")
        if matrix.shape[0] != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        if self.metric == "cosine":
            matrix = _l2_normalize_rows(matrix)
        if self.vectors is None:
            self.vectors = matrix
            self.chunks = list(chunks)
        else:
            if matrix.shape[1] != self.vectors.shape[1]:
                raise ValueError("vector dimension mismatch")
            self.vectors = np.vstack([self.vectors, matrix])
            self.chunks.extend(chunks)

    def search(
        self,
        query: NDArray[np.float64],
        k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be positive")
        if self.vectors is None or not self.chunks:
            return []
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError("query dimension does not match the index")
        if self.metric == "cosine":
            q = _l2_normalize_vec(q)
            scores = self.vectors @ q
        else:
            scores = self.vectors @ q
        if metadata_filter is not None:
            mask = np.array([metadata_filter(dict(c.metadata)) for c in self.chunks], dtype=bool)
            scores = np.where(mask, scores, -np.inf)
        return _topk_hits(self.chunks, scores, k=k, source=f"vector-{self.metric}")


class FaissIndex:
    """Optional FAISS wrapper. Import is local; CI does not require FAISS."""

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("faiss is optional and is not required for CI") from exc
        if metric not in {"cosine", "dot"}:
            raise ValueError("metric must be 'cosine' or 'dot'")
        self.metric = metric
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
        self._raw: list[NDArray[np.float64]] = []

    def add(self, vectors: NDArray[np.float64], chunks: Sequence[Chunk]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if self.metric == "cosine":
            matrix = _l2_normalize_rows(matrix.astype(np.float64)).astype(np.float32)
        self._index.add(matrix)
        self.chunks.extend(chunks)

    def search(
        self,
        query: NDArray[np.float64],
        k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[Hit]:
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if self.metric == "cosine":
            q = _l2_normalize_rows(q.astype(np.float64)).astype(np.float32)
        scores, indices = self._index.search(q, min(k * 8, max(len(self.chunks), 1)))
        hits: list[Hit] = []
        rank = 0
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if metadata_filter is not None and not metadata_filter(dict(chunk.metadata)):
                continue
            rank += 1
            hits.append(
                Hit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=float(score),
                    rank=rank,
                    metadata=chunk.metadata,
                    source="faiss",
                )
            )
            if len(hits) >= k:
                break
        return hits


def _topk_hits(chunks: Sequence[Chunk], scores: NDArray[np.float64], *, k: int, source: str) -> list[Hit]:
    n = len(chunks)
    take = min(k, n)
    if take <= 0:
        return []
    # argpartition then sort the slice so ranks are score-descending.
    finite = np.isfinite(scores)
    if not np.any(finite):
        return []
    eligible = np.where(finite)[0]
    if eligible.size == 0:
        return []
    take = min(k, eligible.size)
    local = eligible[np.argpartition(scores[eligible], -take)[-take:]]
    ordered = local[np.argsort(scores[local])[::-1]]
    hits: list[Hit] = []
    for rank, idx in enumerate(ordered, start=1):
        chunk = chunks[int(idx)]
        hits.append(
            Hit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=float(scores[int(idx)]),
                rank=rank,
                metadata=chunk.metadata,
                source=source,
            )
        )
    return hits


def _l2_normalize_rows(matrix: NDArray[np.floating]) -> NDArray[np.float64]:
    arr = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _l2_normalize_vec(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(vec))
    if n == 0.0:
        return vec
    return vec / n
