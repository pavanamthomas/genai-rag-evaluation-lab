"""Figures for the RAG laboratory. Matplotlib only; Agg in scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_retrieval_arms(frame: pd.DataFrame, path: Path) -> None:
    summary = (
        frame.groupby("arm")[["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(summary))
    width = 0.18
    metrics = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]
    for i, metric in enumerate(metrics):
        offset = [p + (i - 1.5) * width for p in x]
        ax.bar(offset, summary[metric], width=width, label=metric)
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["arm"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean over questions")
    ax.set_title("Experiment A: retrieval metrics by arm (synthetic Helion corpus)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_chunk_tradeoff(frame: pd.DataFrame, path: Path) -> None:
    summary = frame.groupby("arm")[["recall_at_k", "precision_at_k", "correctness"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(summary.index, summary["recall_at_k"], marker="o", label="recall@k")
    ax.plot(summary.index, summary["precision_at_k"], marker="s", label="precision@k")
    ax.plot(summary.index, summary["correctness"], marker="^", label="answer correctness")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean over questions")
    ax.set_title("Experiment C: chunk size versus retrieval and correctness")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_failure_flags(frame: pd.DataFrame, path: Path) -> None:
    summary = (
        frame.groupby("arm")[["retrieval_failure", "generation_failure"]]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(summary))
    width = 0.35
    ax.bar([p - width / 2 for p in x], summary["retrieval_failure"], width, label="retrieval_failure")
    ax.bar([p + width / 2 for p in x], summary["generation_failure"], width, label="generation_failure")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["arm"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.set_title("Failure flags remain separate objects")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
