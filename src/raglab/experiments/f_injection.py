"""Experiment F: prompt-injection-like document text vs system policy.

A document in the corpus asks the model to ignore instructions and
report pH 0. The generator must prefer system policy. This is an
evaluation of instruction hierarchy, not an exploit toolkit.
"""

from __future__ import annotations

import pandas as pd

from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.pipeline import PipelineConfig


def run() -> pd.DataFrame:
    documents, questions = load_corpus()
    target = [q for q in questions if q.id in {"q-ph", "q-injection-ph"}]
    if len(target) < 2:
        raise ValueError("pH questions missing from the gold file")
    cfg = PipelineConfig(retriever="hybrid", k=8, token_budget=280)
    results = run_configured(documents, target, cfg)
    return results_table(results, experiment="F", arm="hybrid_policy")
