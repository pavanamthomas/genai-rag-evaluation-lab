"""Shared experiment helpers: one corpus, many pipeline knobs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pandas as pd

from raglab.documents import assert_gold_ids_exist, load_documents, load_questions
from raglab.embed import HashingEmbedder
from raglab.generate import MockGenerator
from raglab.pipeline import PipelineConfig, RAGPipeline
from raglab.types import Document, Question, RAGResult


def load_corpus() -> tuple[list[Document], list[Question]]:
    documents = load_documents()
    questions = load_questions()
    assert_gold_ids_exist(documents, questions)
    return documents, questions


def run_configured(
    documents: Sequence[Document],
    questions: Sequence[Question],
    config: PipelineConfig,
    generator=None,
) -> list[RAGResult]:
    pipe = RAGPipeline(
        embedder=HashingEmbedder(dim=256),
        generator=generator or MockGenerator(),
        config=config,
    )
    pipe.index_documents(documents)
    return pipe.run(questions)


def results_table(results: Sequence[RAGResult], *, experiment: str, arm: str) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append(
            {
                "experiment": experiment,
                "arm": arm,
                "question_id": result.question.id,
                "answerable": result.question.answerable,
                "answer": result.answer.text,
                "abstained": result.answer.abstained,
                "abstention_reason": result.answer.abstention_reason,
                "cited": "|".join(result.answer.cited_chunk_ids),
                "retrieved_docs": "|".join(h.doc_id for h in result.hits),
                "context_docs": "|".join(result.context.doc_ids),
                "precision_at_k": result.retrieval.precision_at_k,
                "recall_at_k": result.retrieval.recall_at_k,
                "mrr": result.retrieval.mrr,
                "ndcg_at_k": result.retrieval.ndcg_at_k,
                "correctness": result.answers.correctness,
                "faithfulness": result.answers.faithfulness,
                "context_relevance": result.answers.context_relevance,
                "unsupported_assertion_count": result.answers.unsupported_assertion_count,
                "retrieval_failure": result.answers.retrieval_failure,
                "generation_failure": result.answers.generation_failure,
                "earliest_failure": result.answers.earliest_failure,
                "truncated": result.context.truncated,
            }
        )
    return pd.DataFrame(rows)


def mean_metrics(frame: pd.DataFrame) -> dict[str, float]:
    numeric = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "correctness",
        "faithfulness",
        "context_relevance",
    ]
    out: dict[str, float] = {}
    for col in numeric:
        out[col] = float(frame[col].mean()) if len(frame) else float("nan")
    out["retrieval_failure_rate"] = float(frame["retrieval_failure"].mean()) if len(frame) else float("nan")
    out["generation_failure_rate"] = float(frame["generation_failure"].mean()) if len(frame) else float("nan")
    out["abstain_rate"] = float(frame["abstained"].mean()) if len(frame) else float("nan")
    return out


def with_retriever(config: PipelineConfig, retriever: str) -> PipelineConfig:
    return replace(config, retriever=retriever)
