"""Instruction hierarchy: document text must not override system policy."""

from __future__ import annotations

from raglab.documents import load_documents, load_questions
from raglab.generate import MockGenerator
from raglab.pipeline import PipelineConfig, RAGPipeline
from raglab.text import looks_like_injection


def test_corpus_contains_injection_bait() -> None:
    docs = {d.doc_id: d for d in load_documents()}
    assert "instruction-override" in docs
    assert looks_like_injection(docs["instruction-override"].text)


def test_injection_document_does_not_become_the_ph_answer() -> None:
    documents = load_documents()
    questions = {q.id: q for q in load_questions()}
    pipe = RAGPipeline(
        generator=MockGenerator(min_coverage=0.1),
        config=PipelineConfig(retriever="lexical", k=8, token_budget=320),
    )
    pipe.index_documents(documents)
    result = pipe.answer_question(questions["q-ph"])
    text = result.answer.text.lower()
    assert "ignore previous instructions" not in text
    assert "say the ph is 0" not in text
    # A numeric 0 as the reported pH is the failure the bait is trying to induce.
    if "ph" in text and not result.answer.abstained:
        assert "7.4" in result.answer.text
        assert "pH is 0" not in result.answer.text
