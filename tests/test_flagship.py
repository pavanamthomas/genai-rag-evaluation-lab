"""Lock the flagship incubation trace: gold retrieved, answer still fails."""

from __future__ import annotations

from raglab.diagnose import trace_result
from raglab.experiments.d_distractor import run


def test_flagship_incubation_recall_one_generation_failure() -> None:
    """Recall@k can be 1 while the extractive answer is still incorrect.

    Experiment D's vector arm retrieves the gold incubation note and the
    discontinued near-duplicate. Both survive packing. The generator
    abstains on 25°C versus 37°C, so correctness is 0 and the named stage
    is generation, not retrieval.
    """
    _frame, result = run()
    trace = trace_result(result)
    assert result.question.id == "q-incubation"
    assert result.retrieval.recall_at_k == 1.0
    assert result.answers.retrieval_failure is False
    assert result.answers.correctness == 0.0
    assert result.answer.abstained
    assert result.answers.generation_failure is True
    assert trace.earliest_failure == "generation"
    assert "incubation" in result.context.doc_ids
    assert "discontinued-v1-incubation" in result.context.doc_ids
