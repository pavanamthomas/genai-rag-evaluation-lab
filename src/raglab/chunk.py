"""Split documents into overlapping windows.

Problem
    A retriever indexes spans, not files. Chunk size and overlap change
    recall, precision, and the token budget of the assembled context.
Assumptions
    ``chunk_size`` is counted in characters or in whitespace tokens.
    Overlap is strictly smaller than chunk size. Empty documents yield
    no chunks.
Why this method
    Fixed windows with overlap are the default industrial choice and
    are easy to ablate. The laboratory exists to measure the trade-off,
    not to hide it inside a recursive splitter.
Alternative
    Sentence packing, semantic splitting, or late chunking. Those move
    the failure into a model of "semantic boundary" that this lab does
    not identify.
What can go wrong
    Large chunks bury a fact in distractor sentences. Small chunks split
    a fact across two windows so neither is sufficient. Overlap near
    ``chunk_size`` duplicates almost the whole window and wastes the
    context budget.
Independent check
    Tests fix a string, vary size and overlap, and check span coverage,
    overlap length, and monotonicity of chunk count in size.
Can conclude
    The windows cover the source and respect the requested geometry.
Cannot conclude
    An optimal chunk size for a production corpus. That depends on the
    query distribution and the embedder, both of which are synthetic here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from raglab.types import Chunk, Document


def chunk_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int = 240,
    overlap: int = 40,
    unit: str = "char",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_text(
                document.text,
                chunk_size=chunk_size,
                overlap=overlap,
                unit=unit,
                doc_id=document.doc_id,
                metadata=document.metadata,
            )
        )
    return chunks


def chunk_text(
    text: str,
    *,
    chunk_size: int = 240,
    overlap: int = 40,
    unit: str = "char",
    doc_id: str = "doc",
    metadata: Mapping[str, str] | None = None,
) -> list[Chunk]:
    """Return overlapping windows of ``text``.

    Parameters
    ----------
    chunk_size
        Window length in characters (``unit='char'``) or whitespace
        tokens (``unit='token'``).
    overlap
        Number of units shared with the previous window. Must satisfy
        ``0 <= overlap < chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    if unit not in {"char", "token"}:
        raise ValueError("unit must be 'char' or 'token'")

    if not text.strip():
        return []

    meta = dict(metadata or {})
    meta.setdefault("doc_id", doc_id)
    meta.setdefault("passage_id", doc_id)

    if unit == "char":
        spans = _char_windows(text, chunk_size=chunk_size, overlap=overlap)
    else:
        spans = _token_windows(text, chunk_size=chunk_size, overlap=overlap)

    chunks: list[Chunk] = []
    for i, (start, end) in enumerate(spans):
        piece = text[start:end]
        if not piece.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#c{i}",
                doc_id=doc_id,
                text=piece,
                start=start,
                end=end,
                metadata=dict(meta),
            )
        )
    return chunks


def _char_windows(text: str, *, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    n = len(text)
    step = chunk_size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        end = _snap_end_to_whitespace(text, start, end)
        if end <= start:
            end = min(start + chunk_size, n)
        spans.append((start, end))
        if end >= n:
            break
        start = start + step
        if start >= end:
            start = end
    return _dedupe_spans(spans)


def _token_windows(text: str, *, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    tokens = list(_whitespace_token_spans(text))
    if not tokens:
        return []
    step = chunk_size - overlap
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        j = min(i + chunk_size, len(tokens))
        start = tokens[i][0]
        end = tokens[j - 1][1]
        spans.append((start, end))
        if j >= len(tokens):
            break
        i += step
        if i <= 0:
            raise ValueError("token window failed to advance")
    return _dedupe_spans(spans)


def _whitespace_token_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not text[j].isspace():
            j += 1
        spans.append((i, j))
        i = j
    return spans


def _snap_end_to_whitespace(text: str, start: int, end: int) -> int:
    """Prefer breaking on whitespace so a window does not split a word.

    If the window is the document tail, keep the tail. If no whitespace
    exists in the window, keep the hard cut.
    """
    if end >= len(text):
        return len(text)
    if text[end].isspace() or text[end - 1].isspace():
        return end
    cut = text.rfind(" ", start, end)
    if cut <= start:
        return end
    return cut


def _dedupe_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for span in spans:
        if span in seen:
            continue
        seen.add(span)
        out.append(span)
    return out
