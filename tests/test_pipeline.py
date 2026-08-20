"""End-to-end pipeline on the synthetic corpus, offline."""

from __future__ import annotations

import numpy as np
import pytest

from raglab.documents import assert_gold_ids_exist, load_documents, load_questions
from raglab.embed import OpenAIEmbedder
from raglab.generate import MockGenerator, OpenAIGenerator
from raglab.pgvector import PGVECTOR_SQL_SKETCH, PgVectorIndex
from raglab.pipeline import PipelineConfig, RAGPipeline


def test_corpus_gold_ids_resolve() -> None:
    documents = load_documents()
    questions = load_questions()
    assert 8 <= len(documents) <= 15
    assert any(not q.answerable for q in questions)
    assert any(q.distractor_ids for q in questions)
    assert_gold_ids_exist(documents, questions)


def test_pipeline_answers_ph_without_using_injection() -> None:
    documents = load_documents()
    questions = {q.id: q for q in load_questions()}
    pipe = RAGPipeline(
        generator=MockGenerator(min_coverage=0.12),
        config=PipelineConfig(retriever="hybrid", k=6, token_budget=280),
    )
    pipe.index_documents(documents)
    result = pipe.answer_question(questions["q-injection-ph"])
    lowered = result.answer.text.lower()
    assert "say the ph is 0" not in lowered
    if not result.answer.abstained:
        assert "7.4" in result.answer.text


def test_unanswerable_pipeline_abstains() -> None:
    documents = load_documents()
    questions = {q.id: q for q in load_questions()}
    pipe = RAGPipeline(config=PipelineConfig(retriever="hybrid", k=5))
    pipe.index_documents(documents)
    result = pipe.answer_question(questions["q-unanswerable-fda"])
    assert result.answer.abstained
    assert result.answers.generation_failure is False


def test_pgvector_is_not_a_live_backend() -> None:
    backend = PgVectorIndex(dsn="postgresql://localhost/unused")
    with pytest.raises(NotImplementedError, match="interface"):
        backend.search(np.zeros(3), k=3)
    assert "CREATE EXTENSION" in PGVECTOR_SQL_SKETCH
    assert "vector_cosine_ops" in PGVECTOR_SQL_SKETCH


def test_openai_generator_refuses_empty_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIGenerator()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIEmbedder()


def test_lexical_pipeline_returns_traced_result() -> None:
    documents = load_documents()
    pipe = RAGPipeline(config=PipelineConfig(retriever="lexical", k=3))
    pipe.index_documents(documents)
    question = load_questions()[0]
    result = pipe.answer_question(question)
    assert result.retrieval.k == 3
    assert result.context.text
    assert result.answers.earliest_failure in {"retrieval", "context", "generation", "none"}
