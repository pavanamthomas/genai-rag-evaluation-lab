"""Diagnose a RAG result by walking backward from the answer.

A wrong string is not a diagnosis. The laboratory names the earliest stage whose output
already made a correct final answer impossible."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from raglab.types import RAGResult


@dataclass(frozen=True)
class FailureTrace:
    question_id: str
    question: str
    answer_text: str
    abstained: bool
    cited_chunk_ids: tuple[str, ...]
    context_chunk_ids: tuple[str, ...]
    context_doc_ids: tuple[str, ...]
    dropped_chunk_ids: tuple[str, ...]
    retrieved: tuple[tuple[int, str, str, float], ...]
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    correctness: float
    faithfulness: float
    context_relevance: float
    unsupported_assertion_count: int
    retrieval_failure: bool
    generation_failure: bool
    earliest_failure: str
    gold_passage_ids: tuple[str, ...]
    gold_answer: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def trace_result(result: RAGResult) -> FailureTrace:
    retrieved = tuple(
        (hit.rank, hit.doc_id, hit.chunk_id, float(hit.score)) for hit in result.hits
    )
    return FailureTrace(
        question_id=result.question.id,
        question=result.question.question,
        answer_text=result.answer.text,
        abstained=result.answer.abstained,
        cited_chunk_ids=result.answer.cited_chunk_ids,
        context_chunk_ids=result.context.chunk_ids,
        context_doc_ids=result.context.doc_ids,
        dropped_chunk_ids=result.context.dropped_chunk_ids,
        retrieved=retrieved,
        precision_at_k=result.retrieval.precision_at_k,
        recall_at_k=result.retrieval.recall_at_k,
        mrr=result.retrieval.mrr,
        ndcg_at_k=result.retrieval.ndcg_at_k,
        correctness=result.answers.correctness,
        faithfulness=result.answers.faithfulness,
        context_relevance=result.answers.context_relevance,
        unsupported_assertion_count=result.answers.unsupported_assertion_count,
        retrieval_failure=result.answers.retrieval_failure,
        generation_failure=result.answers.generation_failure,
        earliest_failure=result.answers.earliest_failure,
        gold_passage_ids=result.question.gold_passage_ids,
        gold_answer=result.question.gold_answer,
    )
