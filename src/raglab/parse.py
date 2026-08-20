"""Parse short Markdown laboratory notes into ``Document`` objects.

Problem
    Chunking and retrieval need plain text plus a small metadata map.
    The corpus is Markdown with optional YAML-like front matter.
Assumptions
    Front matter, if present, is a ``---`` block of ``key: value`` lines.
    No nested YAML. The body is the remainder of the file.
Why this method
    A ten-line parser avoids a YAML dependency and keeps CI offline.
Alternative
    ``python-frontmatter`` or a full Markdown AST. Unnecessary for this
    synthetic corpus.
What can go wrong
    A missing closing fence, or a ``doc_id`` that disagrees with the
    filename. The parser raises rather than silently renaming.
Independent check
    Tests parse a fixture string with front matter and without.
Can conclude
    The shipped files become ``Document`` records.
Cannot conclude
    That HTML, LaTeX, or PDF parsing would behave the same.
"""

from __future__ import annotations

from pathlib import Path

from raglab.types import Document


def parse_markdown(path: Path | str) -> Document:
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    metadata, body = split_front_matter(raw)
    stem = path.stem
    doc_id = str(metadata.get("doc_id", stem))
    if "doc_id" in metadata and metadata["doc_id"] != stem:
        raise ValueError(
            f"{path} front matter doc_id={metadata['doc_id']!r} does not match filename stem {stem!r}"
        )
    metadata = dict(metadata)
    metadata.setdefault("doc_id", doc_id)
    return Document(doc_id=doc_id, text=body.strip() + "\n", metadata=metadata, source_path=str(path))


def split_front_matter(raw: str) -> tuple[dict[str, str], str]:
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if lines[0].strip() != "---":
        return {}, text
    meta_lines: list[str] = []
    end = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end = i
            break
        meta_lines.append(line)
    if end is None:
        raise ValueError("unterminated Markdown front matter")
    metadata = parse_simple_mapping(meta_lines)
    body = "\n".join(lines[end + 1 :])
    return metadata, body


def parse_simple_mapping(lines: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"front matter line is not key: value: {line!r}")
        key, value = stripped.split(":", 1)
        mapping[key.strip()] = value.strip().strip('"').strip("'")
    return mapping
