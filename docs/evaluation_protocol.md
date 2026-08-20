# Evaluation protocol

**Problem → formalization → assumptions → computation → validation → interpretation → limitations.**

## Unit of evaluation

One row is one question under one pipeline configuration. Retrieval
metrics use the retrieved `Hit` list. Answer metrics use the packed
`ContextPack` and the `GeneratedAnswer`.

## Protocol

1. Freeze the corpus and the gold file.
2. Freeze the embedder (default hashing, seed 2026), the index metric,
   the generator, and the prompt policy.
3. Vary one factor per experiment (A retrieval, B context, C chunk size,
   D distractor, E unanswerable, F injection hierarchy).
4. Report Precision@k, Recall@k, MRR, nDCG, and the answer flags
   separately.
5. For a wrong answer, walk backward with `trace_result` and name
   `earliest_failure`.

## Independent checks

Property tests in `tests/` use tiny fixtures whose gold ranking is
known. They do not scrape the web. They do not call an API.

`scripts/run_all.py` regenerates tables on the full Helion question file.
Those numbers are simulations on a synthetic corpus. They are not a
leaderboard.

## Non-claims

No result here is a statement about a deployed assistant, a paid model,
or a real assay.
