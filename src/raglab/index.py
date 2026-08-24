"""Vector indexes used by the retrieval evaluation laboratory.

The default path is exact NumPy cosine so every ranking can be reconstructed
without an external service.  ``FaissIndex`` is a second executable engine,
not a claim that approximate retrieval has been validated: it deliberately
uses ``IndexFlatIP`` so parity with exact cosine can be tested on deterministic
fixtures.  A future approximate index would need its own recall analysis.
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
    """Brute-force search over a dense matrix."""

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
        if metadata_filter is not None:
            mask = np.array([metadata_filter(dict(c.metadata)) for c in self.chunks], dtype=bool)
            scores = np.where(mask, scores, -np.inf)
        return _topk_hits(self.chunks, scores, k=k, source=f"vector-{self.metric}")


class FaissIndex:
    """Exact FAISS inner-product index used as an independent retrieval engine.

    Cosine search L2-normalises both stored vectors and the query before using
    ``IndexFlatIP``.  ``IndexFlatIP`` is intentionally exact: this class tests
    implementation parity with the NumPy engine.  It does not make claims about
    IVF/HNSW recall, latency, persistence, or production vector databases.
    """

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("install raglab[faiss] to use FaissIndex") from exc
        if metric not in {"cosine", "dot"}:
            raise ValueError("metric must be 'cosine' or 'dot'")
        self.dim = dim
        self.metric = metric
        self._index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, vectors: NDArray[np.float64], chunks: Sequence[Chunk]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("vectors must be 2-dimensional")
        if matrix.shape[0] != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        if matrix.shape[1] != self.dim:
            raise ValueError("vector dimension mismatch")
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
        if k <= 0:
            raise ValueError("k must be positive")
        if not self.chunks:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError("query dimension does not match the index")
        if self.metric == "cosine":
            q = _l2_normalize_vec(q.astype(np.float64)).astype(np.float32)

        # IndexFlatIP is exact.  With a metadata filter we request every row so
        # a sparse filter cannot hide an eligible neighbour beyond an arbitrary
        # oversampling factor.
        search_k = len(self.chunks) if metadata_filter is not None else min(k, len(self.chunks))
        scores, indices = self._index.search(q.reshape(1, -1), search_k)

        hits: list[Hit] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if metadata_filter is not None and not metadata_filter(dict(chunk.metadata)):
                continue
            hits.append(
                Hit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=float(score),
                    rank=len(hits) + 1,
                    metadata=chunk.metadata,
                    source="faiss-flat-ip",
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
    finite = np.isfinite(scores)
    if not np.any(finite):
        return []
    eligible = np.where(finite)[0]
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
