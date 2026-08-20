"""Experiment B: hold retrieval constant; vary context construction."""

from __future__ import annotations

import pandas as pd

from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.generate import PromptedTemplateGenerator
from raglab.pipeline import PipelineConfig


def run() -> pd.DataFrame:
    documents, questions = load_corpus()
    generator = PromptedTemplateGenerator()
    frames = []
    for budget, order, citation in (
        (80, "retrieval", "bracket"),
        (220, "retrieval", "bracket"),
        (220, "reverse", "bracket"),
        (220, "retrieval", "xml"),
        (220, "retrieval", "footnote"),
    ):
        cfg = PipelineConfig(
            retriever="hybrid",
            k=5,
            token_budget=budget,
            context_order=order,
            citation_format=citation,
        )
        arm = f"budget{budget}_{order}_{citation}"
        results = run_configured(documents, questions, cfg, generator=generator)
        frames.append(results_table(results, experiment="B", arm=arm))
    return pd.concat(frames, ignore_index=True)
