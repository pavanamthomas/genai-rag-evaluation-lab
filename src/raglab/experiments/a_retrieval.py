"""Experiment A: hold generator and prompt constant; vary retrieval."""

from __future__ import annotations

import pandas as pd

from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.generate import PromptedTemplateGenerator
from raglab.pipeline import PipelineConfig


def run() -> pd.DataFrame:
    documents, questions = load_corpus()
    base = PipelineConfig(k=5, token_budget=260, citation_format="bracket")
    generator = PromptedTemplateGenerator()
    frames = []
    for retriever in ("vector", "lexical", "hybrid"):
        cfg = PipelineConfig(
            k=base.k,
            token_budget=base.token_budget,
            citation_format=base.citation_format,
            retriever=retriever,
        )
        results = run_configured(documents, questions, cfg, generator=generator)
        frames.append(results_table(results, experiment="A", arm=retriever))
    return pd.concat(frames, ignore_index=True)
