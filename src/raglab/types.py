"""Shared dataclasses for the RAG evaluation laboratory.

Objects are small and inspectable. A generated string is not a result
until retrieval hits, context, citations, and separate answer scores
travel with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


EarliestFailure = Literal["retrieval", "context", "generation", "none"]


@dataclass(frozen=True)
class Document:
    """A source document after parsing, before chunking."""

    doc_id: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    source_path: str = ""


@dataclass(frozen=True)
class Chunk:
    """A contiguous span of a document, with stable identifiers."""

    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: Mapping[str, str] = field(default_factory=dict)

    @property
    def passage_id(self) -> str:
        """Gold labels may use either chunk ids or parent document ids."""
        return str(self.metadata.get("passage_id", self.doc_id))


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk with a rank and a score."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    rank: int
    metadata: Mapping[str, str] = field(default_factory=dict)
    source: str = "vector"

    @property
    def passage_id(self) -> str:
        return str(self.metadata.get("passage_id", self.doc_id))


@dataclass(frozen=True)
class ContextPack:
    """The string actually shown to the generator, plus provenance."""

    text: str
    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str, ...]
    token_count: int
    truncated: bool
    dropped_chunk_ids: tuple[str, ...] = ()
    citation_format: str = "bracket"
    chunk_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class GeneratedAnswer:
    """Generator output with citations and an abstention flag."""

    text: str
    cited_chunk_ids: tuple[str, ...]
    abstained: bool
    abstention_reason: str | None = None
    prompt: str | None = None
    assertions: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalScores:
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    k: int
    gold_ids: tuple[str, ...]
    retrieved_ids: tuple[str, ...]


@dataclass(frozen=True)
class AnswerScores:
    """Answer-level scores. These are not collapsed into one number."""

    correctness: float
    faithfulness: float
    context_relevance: float
    unsupported_assertion_count: int
    retrieval_failure: bool
    generation_failure: bool
    abstained: bool
    earliest_failure: EarliestFailure


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold_passage_ids: tuple[str, ...]
    gold_answer: str
    answerable: bool
    distractor_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RAGResult:
    question: Question
    hits: tuple[Hit, ...]
    context: ContextPack
    answer: GeneratedAnswer
    retrieval: RetrievalScores
    answers: AnswerScores
