# Contributing to the RAG evaluation lab

Useful work is a failure that can be named as retrieval, context packing, or generation, and a test that keeps those three objects from collapsing into one score.

1. Open an issue that names the stage, the fixture or corpus slice, and the mismatch.
2. If the claim is numerical, add a test that fails on `main` before the change.
3. Keep commits to one stage or one metric. Do not mix a retriever change with a generator-policy rewrite.
4. Comment ranking invariants and context-budget risks, not obvious cosine arithmetic.
5. Do not add paid-API calls to the default path. Do not make LangChain the core retriever. Do not start a database in CI.

Recorded failures: `docs/failures_and_corrections.md`. Bounds: `ROADMAP.md`. Checks: `pytest` and `.github/workflows/ci.yml`.
