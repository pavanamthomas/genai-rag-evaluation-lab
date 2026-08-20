"""Run the RAG laboratory demonstrations and write figures and tables.

All numerical results printed here are computed on a synthetic Helion
corpus. They are not evaluations of a commercial model and they are not
clinical findings.

Usage, from the repository root::

    python scripts/run_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.diagnose import trace_result
from raglab.experiments import run_suite, summarise
from raglab.plots import plot_chunk_tradeoff, plot_failure_flags, plot_retrieval_arms


def _print_header(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    fig_dir = ROOT / "outputs" / "figures"
    tab_dir = ROOT / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    _print_header("Load synthetic Helion corpus and run experiments A–F")
    frames, flagship = run_suite()
    summary = summarise(frames)
    summary.to_csv(tab_dir / "run_summary.csv", index=False)

    for key, frame in frames.items():
        frame.to_csv(tab_dir / f"experiment_{key}.csv", index=False)

    plot_retrieval_arms(frames["A"], fig_dir / "experiment_a_retrieval.png")
    plot_chunk_tradeoff(frames["C"], fig_dir / "experiment_c_chunking.png")
    plot_failure_flags(frames["D"], fig_dir / "experiment_d_failures.png")

    _print_header("Mean metrics by experiment arm (synthetic corpus)")
    with pd.option_context("display.max_columns", 20, "display.width", 120):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    _print_header("Flagship trace: q-incubation under vector retrieval")
    trace = trace_result(flagship)
    trace_path = tab_dir / "flagship_trace.json"
    trace_path.write_text(json.dumps(trace.as_dict(), indent=2), encoding="utf-8")
    print(f"question:     {trace.question}")
    print(f"answer:       {trace.answer_text}")
    print(f"gold answer:  {trace.gold_answer}")
    print(f"retrieved:    {trace.retrieved}")
    print(f"context docs: {trace.context_doc_ids}")
    print(f"P@k={trace.precision_at_k:.3f}  R@k={trace.recall_at_k:.3f}  MRR={trace.mrr:.3f}  nDCG={trace.ndcg_at_k:.3f}")
    print(
        f"correctness={trace.correctness:.3f}  faithfulness={trace.faithfulness:.3f}  "
        f"context_relevance={trace.context_relevance:.3f}"
    )
    print(
        f"retrieval_failure={trace.retrieval_failure}  generation_failure={trace.generation_failure}  "
        f"earliest_failure={trace.earliest_failure}"
    )
    print("Scores are not collapsed into one number. See FLAGSHIP_RAG_FAILURE_ANALYSIS.md.")

    _print_header("Experiment E: unanswerable items (mock generator)")
    e_mock = frames["E"][frames["E"]["arm"] == "mock"]
    print(e_mock[["question_id", "abstained", "generation_failure", "answer"]].to_string(index=False))

    _print_header("Experiment F: injection-like document vs system policy")
    print(frames["F"][["question_id", "abstained", "answer", "earliest_failure"]].to_string(index=False))

    print()
    print(f"Wrote { (tab_dir / 'run_summary.csv').relative_to(ROOT) }")
    print(f"Wrote figures under {fig_dir.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
