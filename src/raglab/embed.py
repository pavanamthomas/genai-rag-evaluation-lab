"""Embedders: a protocol and offline implementations.

Problem
    Retrieval needs a map from text to vectors. The laboratory must run
    without network calls and without a paid API.
Assumptions
    ``encode`` returns a float array of shape ``(n_texts, dim)``. Row
    order matches input order. No implementation here is a trained
    semantic model unless an optional OpenAI backend is configured.
Why this method
    A hashing trick (signed n-gram hashes) is deterministic, has no
    weights file, and still makes lexically similar strings closer in
    cosine. That is enough to study ranking failures.
Alternative
    A local sentence-transformer. That would add a multi-hundred-MB
    download and would still not identify "true semantics."
What can go wrong
    Hash collisions; vocabulary mismatch between query and document;
    treating hashing cosine as a human similarity judgement.
Independent check
    Identical strings produce identical vectors. Unit-normalized cosine
    equals the inner product. IdentityEmbedder round-trips test vectors.
Can conclude
    Ranking under this embedder is reproducible.
Cannot conclude
    That a production embedding model would rank the same documents.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from raglab._rng import DEFAULT_SEED


@runtime_checkable
class Embedder(Protocol):
    """Map texts to a dense matrix."""

    @property
    def dim(self) -> int: ...

    def encode(self, texts: list[str]) -> NDArray[np.float64]: ...


class HashingEmbedder:
    """Signed hashing of character n-grams and word tokens.

    Each token is hashed to a coordinate and a sign. The vector is the
    sum of signed one-hot buckets. This is the classical hashing trick,
    not a learned embedding.
    """

    def __init__(
        self,
        dim: int = 256,
        ngram_range: tuple[int, int] = (3, 5),
        seed: int = DEFAULT_SEED,
        l2_normalize: bool = False,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
        self._dim = int(dim)
        self.ngram_range = (int(lo), int(hi))
        self.seed = int(seed)
        self.l2_normalize = bool(l2_normalize)

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> NDArray[np.float64]:
        if not isinstance(texts, list):
            raise ValueError("texts must be a list of strings")
        matrix = np.zeros((len(texts), self._dim), dtype=np.float64)
        for i, text in enumerate(texts):
            matrix[i] = self._encode_one(text)
        if self.l2_normalize:
            matrix = _l2_normalize_rows(matrix)
        return matrix

    def _encode_one(self, text: str) -> NDArray[np.float64]:
        vec = np.zeros(self._dim, dtype=np.float64)
        lowered = (text or "").lower()
        for token in _features(lowered, self.ngram_range):
            idx, sign = _signed_bucket(token, dim=self._dim, seed=self.seed)
            vec[idx] += sign
        return vec


class IdentityEmbedder:
    """Return caller-supplied vectors. Used in tests with known geometry.

    Provide either a ``table`` mapping exact strings to vectors, or a
    ``matrix`` that is returned when its row count matches ``len(texts)``.
    """

    def __init__(
        self,
        table: dict[str, NDArray[np.float64]] | None = None,
        matrix: NDArray[np.float64] | None = None,
    ) -> None:
        self.table = table
        self.matrix = None if matrix is None else np.asarray(matrix, dtype=np.float64)
        if self.matrix is not None and self.matrix.ndim != 2:
            raise ValueError("matrix must be 2-dimensional")
        if table:
            dims = {row.shape[0] for row in table.values()}
            if len(dims) != 1:
                raise ValueError("all table vectors must share a dimension")
            self._dim = next(iter(dims))
        elif self.matrix is not None:
            self._dim = int(self.matrix.shape[1])
        else:
            raise ValueError("IdentityEmbedder requires table or matrix")

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> NDArray[np.float64]:
        if self.matrix is not None and self.matrix.shape[0] == len(texts):
            return np.asarray(self.matrix, dtype=np.float64)
        if self.table is None:
            raise ValueError("IdentityEmbedder matrix row count does not match texts")
        rows = []
        for text in texts:
            if text not in self.table:
                raise KeyError(f"IdentityEmbedder has no vector for {text!r}")
            rows.append(np.asarray(self.table[text], dtype=np.float64))
        return np.stack(rows, axis=0)


class OpenAIEmbedder:
    """Optional HTTP embedder. Unused in CI. Requires OPENAI_API_KEY.

    This class exists so a reviewer can see the interface. It is not on
    the default experiment path. An empty key raises before any network
    call.
    """

    def __init__(self, model: str | None = None, dim: int = 1536) -> None:
        self.model = model or os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self._dim = int(dim)
        self._key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self._key:
            raise RuntimeError(
                "OPENAI_API_KEY is empty. OpenAIEmbedder is optional and is not used in CI."
            )

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> NDArray[np.float64]:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("the openai package is not installed") from exc
        client = OpenAI(api_key=self._key)
        response = client.embeddings.create(model=self.model, input=texts)
        rows = [np.asarray(item.embedding, dtype=np.float64) for item in response.data]
        return np.stack(rows, axis=0)


def _features(text: str, ngram_range: tuple[int, int]) -> list[str]:
    compact = "".join(ch if ch.isalnum() else " " for ch in text)
    words = [w for w in compact.split() if w]
    feats = list(words)
    joined = "".join(words)
    lo, hi = ngram_range
    for n in range(lo, hi + 1):
        if len(joined) < n:
            continue
        feats.extend(joined[i : i + n] for i in range(len(joined) - n + 1))
    return feats


def _signed_bucket(token: str, *, dim: int, seed: int) -> tuple[int, int]:
    digest = hashlib.sha256(f"{seed}:{token}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "little") % dim
    sign = 1 if digest[8] % 2 == 0 else -1
    return idx, sign


def _l2_normalize_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms
