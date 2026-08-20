"""Retrieval and answer metrics, kept as separate objects.

Problem
    A single "RAG score" mixes a missed document with an unfaithful
    sentence. The laboratory reports Precision@k, Recall@k, MRR, nDCG
    for retrieval, and correctness, faithfulness, context relevance,
    unsupported assertion count, plus two failure flags, for answers.
Assumptions
    Gold labels are document ids (passage ids). A retrieved chunk hits
    if its ``doc_id`` or ``passage_id`` is in the gold set. nDCG uses
    binary relevance. Correctness is token recall of the gold answer
    in the generated text, with abstention handled separately.
Why this method
    Information-retrieval metrics are standard. Answer flags follow the
    retrieval/context/generation partition in ``docs/failure_taxonomy.md``.
Alternative
    LLM-as-judge. That would add a second model and a circularity the
    laboratory is designed to avoid.
What can go wrong
    Binary nDCG ignores graded relevance. Token recall rewards verbose
    copies. Faithfulness by token coverage under-calls paraphrase.
Independent check
    Tiny fixtures with a unique gold id and a known ranking.
Can conclude
    Whether gold was retrieved, whether the answer was supported by the
    packed context, and which stage failed first.
Cannot conclude
    Human preference, factuality against the world, or that hashing
    retrieval equals a production dense retriever.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from raglab.text import token_set
from raglab.types import (
    AnswerScores,
    ContextPack,
    GeneratedAnswer,
    Hit,
    Question,
    RetrievalScores,
)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    top = list(retrieved)[:k]
    hits = sum(1 for item in top if item in set(relevant))
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    gold = set(relevant)
    if not gold:
        return 0.0
    top = set(list(retrieved)[:k])
    return len(top & gold) / len(gold)


def mean_reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    gold = set(relevant)
    if not gold:
        return 0.0
    for rank, item in enumerate(retrieved, start=1):
        if item in gold:
            return 1.0 / rank
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    total = 0.0
    for i, gain in enumerate(list(gains)[:k], start=1):
        total += float(gain) / math.log2(i + 1)
    return total


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Binary nDCG@k. IDCG is the DCG of placing every gold id first."""
    gold = set(relevant)
    gains = [1.0 if item in gold else 0.0 for item in list(retrieved)[:k]]
    dcg = dcg_at_k(gains, k)
    ideal = [1.0] * min(len(gold), k)
    idcg = dcg_at_k(ideal, k) if ideal else 0.0
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def hit_ids(hits: Sequence[Hit]) -> list[str]:
    """Document identifiers in rank order, first occurrence only.

    Gold labels are document ids. Two chunks from the same parent must
    not be counted as two relevant documents, or nDCG can exceed 1.
    """
    ids: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        ids.append(hit.doc_id)
    return ids


def retrieval_scores(hits: Sequence[Hit], question: Question, k: int) -> RetrievalScores:
    retrieved = hit_ids(hits)
    gold = question.gold_passage_ids
    return RetrievalScores(
        precision_at_k=precision_at_k(retrieved, gold, k),
        recall_at_k=recall_at_k(retrieved, gold, k),
        mrr=mean_reciprocal_rank(retrieved, gold),
        ndcg_at_k=ndcg_at_k(retrieved, gold, k),
        k=k,
        gold_ids=gold,
        retrieved_ids=tuple(retrieved),
    )


def answer_scores(
    question: Question,
    hits: Sequence[Hit],
    context: ContextPack,
    answer: GeneratedAnswer,
) -> AnswerScores:
    gold = set(question.gold_passage_ids)
    retrieved_docs = set(hit_ids(hits))
    context_docs = set(context.doc_ids)
    retrieved_gold = bool(gold & retrieved_docs)
    context_gold = bool(gold & context_docs)

    retrieval_failure = bool(question.answerable and gold and not retrieved_gold)
    context_drop = bool(question.answerable and retrieved_gold and not context_gold)

    correctness = _correctness(question, answer)
    faithfulness, unsupported = _faithfulness(answer, context)
    context_relevance = _context_relevance(question, context)

    generation_failure = _generation_failure(
        question,
        answer,
        correctness=correctness,
        faithfulness=faithfulness,
        context_gold=context_gold,
        context_drop=context_drop,
    )

    if retrieval_failure:
        earliest: str = "retrieval"
    elif context_drop:
        earliest = "context"
    elif generation_failure:
        earliest = "generation"
    else:
        earliest = "none"

    return AnswerScores(
        correctness=correctness,
        faithfulness=faithfulness,
        context_relevance=context_relevance,
        unsupported_assertion_count=unsupported,
        retrieval_failure=retrieval_failure,
        generation_failure=generation_failure,
        abstained=answer.abstained,
        earliest_failure=earliest,  # type: ignore[arg-type]
    )


def _correctness(question: Question, answer: GeneratedAnswer) -> float:
    if not question.answerable:
        return 1.0 if answer.abstained else 0.0
    if answer.abstained:
        return 0.0
    gold_tokens = token_set(question.gold_answer)
    if not gold_tokens:
        return 0.0
    got = token_set(answer.text)
    return float(len(gold_tokens & got) / len(gold_tokens))


def _faithfulness(answer: GeneratedAnswer, context: ContextPack) -> tuple[float, int]:
    if answer.abstained:
        return 1.0, 0
    usable = _usable_context_text(context)
    context_tokens = token_set(usable)
    assertions = answer.assertions or (answer.text,)
    unsupported = 0
    covered = 0.0
    n = 0
    for assertion in assertions:
        tokens = token_set(assertion)
        if not tokens:
            continue
        n += 1
        frac = len(tokens & context_tokens) / len(tokens)
        covered += frac
        # Content tokens that never appear in context count as unsupported
        # if more than half the assertion is novel.
        if frac < 0.5:
            unsupported += 1
    if n == 0:
        return 1.0, 0
    return covered / n, unsupported


def _usable_context_text(context: ContextPack) -> str:
    """Evidence for faithfulness is packed passage text, not the system policy."""
    from raglab.text import strip_injection_sentences

    if context.chunk_texts:
        return strip_injection_sentences(" ".join(context.chunk_texts))
    return strip_injection_sentences(context.text)


def _context_relevance(question: Question, context: ContextPack) -> float:
    gold = set(question.gold_passage_ids)
    if not question.answerable:
        # For unanswerable items, relevance is low if we stuffed distractors
        # as if they were evidence. Empty context scores 1 (honest gap).
        return 1.0 if not context.doc_ids else 0.0
    if not gold:
        return 0.0
    if not context.doc_ids:
        return 0.0
    return len(gold & set(context.doc_ids)) / len(gold)


def _generation_failure(
    question: Question,
    answer: GeneratedAnswer,
    *,
    correctness: float,
    faithfulness: float,
    context_gold: bool,
    context_drop: bool,
) -> bool:
    if not question.answerable:
        return not answer.abstained
    if context_drop:
        # Gold never reached the generator; do not blame generation.
        return False
    if not context_gold:
        # No gold in context: a faithful wrong answer is retrieval's fault.
        # An unfaithful extra claim is still a generation failure.
        if answer.abstained:
            return False
        return faithfulness < 0.5
    # Gold is in context. Abstaining, being unfaithful, or missing the
    # gold answer is a generation failure.
    if answer.abstained:
        return True
    if faithfulness < 0.5:
        return True
    return correctness < 0.5
