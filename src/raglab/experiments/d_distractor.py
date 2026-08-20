"""Experiment D: highly similar incorrect distractor.

The incubation question has a near-duplicate discontinued protocol.
A faithful generator that copies the distractor is a retrieval failure,
not a generation failure.
"""

from __future__ import annotations

import pandas as pd

from raglab.diagnose import trace_result
from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.pipeline import PipelineConfig
from raglab.types import RAGResult


def _incubation_questions(questions):
    return [q for q in questions if q.id == "q-incubation"]


def run() -> tuple[pd.DataFrame, RAGResult]:
    documents, questions = load_corpus()
    target = _incubation_questions(questions)
    if not target:
        raise ValueError("q-incubation is missing from the gold file")
    frames = []
    flagship: RAGResult | None = None
    for retriever, rerank, filt in (
        ("vector", False, None),
        ("lexical", False, None),
        ("hybrid", False, None),
        ("vector", True, None),
        ("vector", False, lambda meta: meta.get("version") == "v2"),
    ):
        cfg = PipelineConfig(
            retriever=retriever,
            rerank=rerank,
            k=5,
            token_budget=260,
            metadata_filter=filt,
        )
        results = run_configured(documents, target, cfg)
        arm = retriever
        if rerank:
            arm += "+rerank"
        if filt is not None:
            arm += "+version_v2"
        frames.append(results_table(results, experiment="D", arm=arm))
        if retriever == "vector" and not rerank and filt is None:
            flagship = results[0]
    assert flagship is not None
    return pd.concat(frames, ignore_index=True), flagship


def flagship_trace():
    _frame, result = run()
    return trace_result(result)
