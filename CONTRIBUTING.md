# Working on this laboratory

This is a personal research repository. The useful unit of work is a
limitation, a failed specification, or a tighter check.

1. Open or update a GitHub issue. Name the estimand (retrieval metric,
   answer flag, or earliest-failure label), the corpus or fixture, and
   the mismatch.
2. If the claim is numerical, add a test that fails on `main` before the
   change and passes after.
3. Keep commits narrow. Do not bundle formatting with a scientific change.
4. Do not add generator comments, co-author trailers, or editor metadata.
5. Do not add paid-API calls to the default path. Do not add LangChain as
   the core retrieval stack. Do not start a database in CI.

Recorded failures: `docs/failures_and_corrections.md`.  
Queue and bounds: `ROADMAP.md` and GitHub Issues.  
Checks: `python -m pytest` and `.github/workflows/ci.yml`.
