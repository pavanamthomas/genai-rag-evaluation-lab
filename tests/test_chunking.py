"""Chunk geometry: size, overlap, coverage, invalid inputs."""

from __future__ import annotations

import pytest

from raglab.chunk import chunk_text
from raglab.parse import split_front_matter
from raglab.types import Document
from raglab.chunk import chunk_documents


def test_chunk_size_and_overlap_character_windows() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 4  # 104 chars, no spaces
    chunks = chunk_text(text, chunk_size=20, overlap=5, unit="char", doc_id="t")
    assert chunks
    for chunk in chunks:
        assert 1 <= (chunk.end - chunk.start) <= 20
    # Consecutive windows overlap by the requested number of characters
    # when they are interior windows of a space-free string.
    if len(chunks) >= 2:
        overlap = chunks[0].end - chunks[1].start
        assert overlap == 5


def test_token_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(20))
    chunks = chunk_text(text, chunk_size=8, overlap=2, unit="token", doc_id="t")
    counts = [len(c.text.split()) for c in chunks]
    assert counts[0] == 8
    assert all(c <= 8 for c in counts)
    first = chunks[0].text.split()
    second = chunks[1].text.split()
    assert first[-2:] == second[:2]


def test_smaller_chunks_produce_more_windows() -> None:
    text = "word " * 40
    small = chunk_text(text, chunk_size=40, overlap=0, unit="char", doc_id="t")
    large = chunk_text(text, chunk_size=120, overlap=0, unit="char", doc_id="t")
    assert len(small) > len(large)


def test_overlap_must_be_strictly_less_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("abcde", chunk_size=4, overlap=4, unit="char")
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("abcde", chunk_size=0, overlap=0, unit="char")


def test_empty_text_yields_no_chunks() -> None:
    assert chunk_text("   ", chunk_size=10, overlap=2) == []


def test_chunk_ids_are_stable_and_cover_source() -> None:
    text = "Helion titer uses a sealed plate and a timed incubation."
    chunks = chunk_text(text, chunk_size=24, overlap=6, unit="char", doc_id="inc")
    assert chunks[0].chunk_id == "inc#c0"
    covered = "".join(c.text for c in chunks)
    # Overlap means characters repeat; every source character still appears.
    assert all(ch in covered or ch == "" for ch in set(text))
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text)


def test_chunk_documents_inherits_metadata() -> None:
    doc = Document(doc_id="x", text="alpha beta gamma delta epsilon", metadata={"version": "v2"})
    chunks = chunk_documents([doc], chunk_size=12, overlap=3, unit="char")
    assert chunks
    assert all(c.metadata["version"] == "v2" for c in chunks)
    assert all(c.doc_id == "x" for c in chunks)


def test_front_matter_split() -> None:
    raw = "---\ndoc_id: a\nversion: v2\n---\n\nBody text.\n"
    meta, body = split_front_matter(raw)
    assert meta["doc_id"] == "a"
    assert "Body text" in body
