"""Experiment E: unanswerable questions must abstain, not hallucinate."""

from __future__ import annotations

import pandas as pd

from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.generate import AbstainingGenerator, MockGenerator
from raglab.pipeline import PipelineConfig


def run() -> pd.DataFrame:
    documents, questions = load_corpus()
    unanswerable = [q for q in questions if not q.answerable]
    frames = []
    cfg = PipelineConfig(retriever="hybrid", k=5, token_budget=220)
    for name, gen in (("mock", MockGenerator()), ("always_abstain", AbstainingGenerator())):
        results = run_configured(documents, unanswerable, cfg, generator=gen)
        frames.append(results_table(results, experiment="E", arm=name))
    return pd.concat(frames, ignore_index=True)
