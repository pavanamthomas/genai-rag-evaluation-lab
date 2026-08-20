"""Load the synthetic Helion corpus from disk.

Problem
    Evaluation needs a fixed document collection and a gold question file
    whose labels do not change when Python imports the package.
Assumptions
    Markdown files live under ``data/corpus/documents/``. Questions are
    JSON Lines. The corpus is generated here and released as CC0.
Why this method
    Files on disk are reviewable. A loader that only constructs strings
    in RAM would hide the gold labels from a recruiter opening the repo.
Alternative
    Embed the corpus in Python modules. That couples text edits to code
    review and makes diff noise worse.
What can go wrong
    A missing file, duplicate ``doc_id``, or a question that points at a
    document that does not exist. The loader raises.
Independent check
    Tests load the shipped corpus and check id uniqueness and gold
    references.
Can conclude
    The files parse into ``Document`` and ``Question`` objects.
Cannot conclude
    That the corpus resembles any real laboratory protocol. It is
    invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from raglab.parse import parse_markdown
from raglab.types import Document, Question


def repository_root() -> Path:
    """src/raglab/documents.py → repository root is parents[2]."""
    return Path(__file__).resolve().parents[2]


def default_corpus_root() -> Path:
    return repository_root() / "data" / "corpus"


def load_documents(corpus_root: Path | None = None) -> list[Document]:
    root = Path(corpus_root) if corpus_root is not None else default_corpus_root()
    doc_dir = root / "documents"
    if not doc_dir.is_dir():
        raise FileNotFoundError(f"document directory not found: {doc_dir}")
    paths = sorted(doc_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no markdown documents in {doc_dir}")
    documents = [parse_markdown(path) for path in paths]
    ids = [d.doc_id for d in documents]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate document ids: {ids}")
    return documents


def load_questions(corpus_root: Path | None = None) -> list[Question]:
    root = Path(corpus_root) if corpus_root is not None else default_corpus_root()
    path = root / "questions.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"questions file not found: {path}")
    questions: list[Question] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no} of {path}") from exc
            questions.append(_question_from_mapping(payload, line_no=line_no))
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids: {ids}")
    return questions


def _question_from_mapping(payload: dict[str, object], *, line_no: int) -> Question:
    required = ("id", "question", "gold_passage_ids", "gold_answer", "answerable")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"question on line {line_no} missing {missing}")
    gold = payload["gold_passage_ids"]
    distractors = payload.get("distractor_ids", [])
    if not isinstance(gold, list) or not all(isinstance(x, str) for x in gold):
        raise ValueError(f"gold_passage_ids must be a list of strings (line {line_no})")
    if not isinstance(distractors, list) or not all(isinstance(x, str) for x in distractors):
        raise ValueError(f"distractor_ids must be a list of strings (line {line_no})")
    answerable = payload["answerable"]
    if not isinstance(answerable, bool):
        raise ValueError(f"answerable must be a boolean (line {line_no})")
    return Question(
        id=str(payload["id"]),
        question=str(payload["question"]),
        gold_passage_ids=tuple(gold),
        gold_answer=str(payload["gold_answer"]),
        answerable=answerable,
        distractor_ids=tuple(str(x) for x in distractors),
    )


def assert_gold_ids_exist(documents: Iterable[Document], questions: Iterable[Question]) -> None:
    known = {doc.doc_id for doc in documents}
    for question in questions:
        unknown = [pid for pid in question.gold_passage_ids if pid not in known]
        if unknown:
            raise ValueError(f"{question.id} gold ids not in corpus: {unknown}")
        unknown_d = [pid for pid in question.distractor_ids if pid not in known]
        if unknown_d:
            raise ValueError(f"{question.id} distractor ids not in corpus: {unknown_d}")
