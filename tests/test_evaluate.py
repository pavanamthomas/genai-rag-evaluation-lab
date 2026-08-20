"""Answer-level flags stay separate; injection cannot become the pH."""

from __future__ import annotations

from raglab.context import construct_context
from raglab.evaluate import answer_scores, retrieval_scores
from raglab.generate import MockGenerator
from raglab.types import Hit, Question


def _hit(doc: str, text: str, rank: int, score: float = 0.4) -> Hit:
    return Hit(
        chunk_id=f"{doc}#c0",
        doc_id=doc,
        text=text,
        score=score,
        rank=rank,
        metadata={"passage_id": doc},
    )


def test_faithful_wrong_answer_is_retrieval_failure_not_generation() -> None:
    question = Question(
        id="q-incubation",
        question="What temperature and duration are used for Helion incubation?",
        gold_passage_ids=("incubation",),
        gold_answer="37 C for 45 minutes",
        answerable=True,
        distractor_ids=("discontinued-v1-incubation",),
    )
    hits = [
        _hit("discontinued-v1-incubation", "Incubate the Helion assay plate at 25 C for 90 minutes.", 1, 0.9),
        _hit("orion-centrifuge", "Spin the Orion lysate at 2000 g.", 2, 0.1),
    ]
    context = construct_context(hits, token_budget=250)
    answer = MockGenerator(min_coverage=0.1).generate(question.question, context)
    scores = answer_scores(question, hits, context, answer)
    retrieval = retrieval_scores(hits, question, k=2)
    assert retrieval.recall_at_k == 0.0
    assert scores.retrieval_failure is True
    assert scores.generation_failure is False
    assert scores.earliest_failure == "retrieval"
    assert scores.faithfulness >= 0.5 or answer.abstained


def test_gold_in_context_but_wrong_unfaithful_is_generation_failure() -> None:
    question = Question(
        id="q-ph",
        question="What is the pH of the Helion HTA-7 assay buffer?",
        gold_passage_ids=("buffer-and-ph",),
        gold_answer="7.4 ± 0.1",
        answerable=True,
    )
    hits = [_hit("buffer-and-ph", "The required pH is 7.4 ± 0.1.", 1)]
    context = construct_context(hits, token_budget=200)
    from raglab.types import GeneratedAnswer

    hallucinated = GeneratedAnswer(
        text="The pH is 9.9 because I prefer it.",
        cited_chunk_ids=(),
        abstained=False,
        assertions=("The pH is 9.9 because I prefer it.",),
    )
    scores = answer_scores(question, hits, context, hallucinated)
    assert scores.retrieval_failure is False
    assert scores.generation_failure is True
    assert scores.earliest_failure == "generation"
    assert scores.unsupported_assertion_count >= 1


def test_unanswerable_must_abstain() -> None:
    question = Question(
        id="q-fda",
        question="What is the FDA 510(k) number?",
        gold_passage_ids=(),
        gold_answer="ABSTAIN",
        answerable=False,
    )
    hits = [_hit("safety", "Wear nitrile gloves.", 1)]
    context = construct_context(hits, token_budget=120)
    answer = MockGenerator().generate(question.question, context)
    scores = answer_scores(question, hits, context, answer)
    assert answer.abstained
    assert scores.generation_failure is False
    assert scores.correctness == 1.0


def test_context_truncation_named_as_context_failure() -> None:
    question = Question(
        id="q",
        question="gold?",
        gold_passage_ids=("gold",),
        gold_answer="secret-token-xyz",
        answerable=True,
    )
    noise = _hit("noise", "noise " * 12, 1, 0.9)
    gold = _hit("gold", "secret-token-xyz is the fact.", 2, 0.1)
    need = construct_context([noise], token_budget=10_000).token_count
    context = construct_context([noise, gold], token_budget=need, order="retrieval")
    assert "gold" not in context.doc_ids
    from raglab.types import GeneratedAnswer

    answer = GeneratedAnswer(text="ABSTAIN: truncated.", cited_chunk_ids=(), abstained=True)
    scores = answer_scores(question, [noise, gold], context, answer)
    assert scores.retrieval_failure is False
    assert scores.earliest_failure == "context"
    assert scores.generation_failure is False
