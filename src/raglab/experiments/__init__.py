"""Run the A–F experiment suite."""

from __future__ import annotations

import pandas as pd

from raglab.experiments import a_retrieval, b_context, c_chunking, d_distractor, e_unanswerable, f_injection
from raglab.experiments.common import mean_metrics
from raglab.types import RAGResult


def run_suite() -> tuple[dict[str, pd.DataFrame], RAGResult]:
    d_frame, flagship = d_distractor.run()
    frames = {
        "A": a_retrieval.run(),
        "B": b_context.run(),
        "C": c_chunking.run(),
        "D": d_frame,
        "E": e_unanswerable.run(),
        "F": f_injection.run(),
    }
    return frames, flagship


def summarise(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for key, frame in frames.items():
        for arm, group in frame.groupby("arm"):
            metrics = mean_metrics(group)
            metrics["experiment"] = key
            metrics["arm"] = arm
            metrics["n"] = int(len(group))
            rows.append(metrics)
    columns = [
        "experiment",
        "arm",
        "n",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "correctness",
        "faithfulness",
        "context_relevance",
        "retrieval_failure_rate",
        "generation_failure_rate",
        "abstain_rate",
    ]
    return pd.DataFrame(rows)[columns]
