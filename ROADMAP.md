# Roadmap

Retrieval/context/generation limits remaining after FAISS-NumPy parity landed in CI (August 2026).

## In scope now

- Transparent NumPy retrieval: cosine on L2-normalised hashing vectors.
- Exact FAISS `IndexFlatIP` as a second executable retrieval engine for parity checks.
- Lexical overlap, RRF hybrid fusion, and a lexical reranker.
- Extractive generation with abstention and instruction-hierarchy policy.
- Separate retrieval metrics and answer-level flags.
- Experiments A–F on the synthetic Helion corpus.
- CI runs the test suite, the laboratory reproduction script, and deterministic NumPy-versus-FAISS parity checks. No network service or API key is required.

## Failures that are part of the design

- A near-duplicate discontinued incubation passage can outrank the HTA-7 gold under hashing cosine. A faithful copy of that passage is a retrieval failure.
- Unnormalised dot product and cosine disagree on a two-vector fixture.
- Prompt-injection-like text in a document is retrieved as a neighbour and must not become the reported pH.
- A sparse metadata filter must not lose an eligible FAISS hit merely because the index searched an arbitrary oversampled top-k.

Details: `docs/failures_and_corrections.md` and `docs/faiss_parity.md`.

## Open (issues)

1. Graded relevance for nDCG is not implemented; labels are binary.
2. The hashing embedder is not a trained semantic model. A local sentence-transformer comparison is out of CI.
3. Token budgets use whitespace splits, not a model tokenizer.
4. pgvector/PostgreSQL is not an executable path. FAISS parity tests exact in-memory retrieval, not database-backed vector storage.
5. Approximate FAISS indexes such as IVF/HNSW are not evaluated; no approximate-recall claim is made.

## Explicitly not in scope

- A chatbot or a hosted RAG product.
- A single opaque quality score for a RAG system.
- Production vector-database latency or scaling claims.
- Scraped copyrighted protocols.
- Treating synthetic Helion numbers as laboratory medicine.

Close an issue only with executable evidence or a limitation sentence that narrows the claim.
