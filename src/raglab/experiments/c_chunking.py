"""Experiment C: chunk size versus recall, precision, and context budget."""

from __future__ import annotations

import pandas as pd

from raglab.experiments.common import load_corpus, results_table, run_configured
from raglab.pipeline import PipelineConfig


def run() -> pd.DataFrame:
    documents, questions = load_corpus()
    frames = []
    for size in (80, 160, 240, 400):
        overlap = max(0, size // 5)
        if overlap >= size:
            overlap = 0
        cfg = PipelineConfig(
            retriever="hybrid",
            k=5,
            chunk_size=size,
            overlap=overlap,
            token_budget=220,
        )
        results = run_configured(documents, questions, cfg)
        frames.append(results_table(results, experiment="C", arm=f"size{size}_ov{overlap}"))
    return pd.concat(frames, ignore_index=True)
