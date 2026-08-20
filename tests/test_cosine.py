"""Cosine identities and cosine versus unnormalised dot product."""

from __future__ import annotations

import numpy as np
import pytest

from raglab.embed import HashingEmbedder, IdentityEmbedder, OpenAIEmbedder
from raglab.index import NumpyExactIndex
from raglab.types import Chunk


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid, text=text, start=0, end=len(text), metadata={"passage_id": cid})


def test_cosine_equals_dot_when_both_unit() -> None:
    rng = np.random.default_rng(2026)
    u = rng.normal(size=8)
    v = rng.normal(size=8)
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    cosine = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    assert cosine == pytest.approx(float(u @ v), rel=0, abs=1e-12)


def test_pearson_equals_cosine_of_centered_vectors() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(size=16)
    y = rng.normal(size=16)
    xc = x - x.mean()
    yc = y - y.mean()
    pearson = float(np.corrcoef(x, y)[0, 1])
    cosine_centered = float(np.dot(xc, yc) / (np.linalg.norm(xc) * np.linalg.norm(yc)))
    assert pearson == pytest.approx(cosine_centered, rel=0, abs=1e-12)


def test_cosine_and_dot_disagree_when_unnormalized() -> None:
    # Query [1, 0]: unit vector along e1.
    # A = [0.9, 0] has cosine 1 and small dot.
    # B = [2, 2] has cosine 1/sqrt(2) and larger dot.
    query = np.array([1.0, 0.0])
    table = {
        "q": query,
        "a": np.array([0.9, 0.0]),
        "b": np.array([2.0, 2.0]),
    }
    embedder = IdentityEmbedder(table=table)
    chunks = [_chunk("a", "a"), _chunk("b", "b")]
    vectors = embedder.encode(["a", "b"])

    cosine_index = NumpyExactIndex(metric="cosine")
    cosine_index.add(vectors, chunks)
    cosine_hits = cosine_index.search(query, k=2)
    assert cosine_hits[0].doc_id == "a"

    dot_index = NumpyExactIndex(metric="dot")
    dot_index.add(vectors, chunks)
    dot_hits = dot_index.search(query, k=2)
    assert dot_hits[0].doc_id == "b"
    assert cosine_hits[0].doc_id != dot_hits[0].doc_id


def test_hashing_embedder_is_deterministic() -> None:
    emb = HashingEmbedder(dim=64, seed=2026)
    a = emb.encode(["Helion titer 37 C"])
    b = emb.encode(["Helion titer 37 C"])
    np.testing.assert_array_equal(a, b)
    different = emb.encode(["unrelated centrifuge protocol"])
    assert not np.allclose(a, different)


def test_openai_embedder_refuses_empty_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIEmbedder()
