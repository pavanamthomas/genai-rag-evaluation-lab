# Roadmap

Current as of August 2026.

## In scope now

- Transparent NumPy retrieval (cosine on L2-normalised hashing vectors).
- Lexical overlap, RRF hybrid fusion, and a lexical reranker.
- Extractive generation with abstention and instruction-hierarchy policy.
- Separate retrieval metrics and answer-level flags.
- Experiments A–F on the synthetic Helion corpus.
- CI: `python -m pytest` and `python scripts/run_all.py` with no network,
  no FAISS, and no database.

## Failures that are part of the design

- A near-duplicate discontinued incubation passage can outrank the HTA-7
  gold under hashing cosine. A faithful copy of that passage is a
  retrieval failure.
- Unnormalised dot product and cosine disagree on a two-vector fixture.
- Prompt-injection-like text in a document is retrieved as a neighbour
  and must not become the reported pH.

Details: `docs/failures_and_corrections.md`.

## Open (issues)

1. Graded relevance for nDCG is not implemented; labels are binary.
2. The hashing embedder is not a trained semantic model. A local
   sentence-transformer comparison is out of CI.
3. Token budgets use whitespace splits, not a model tokenizer.

## Explicitly not in scope

- A chatbot or a hosted RAG product.
- A single opaque quality score for a RAG system.
- Live OpenAI, FAISS, or pgvector as a CI requirement.
- Scraped copyrighted protocols.
- Treating synthetic Helion numbers as laboratory medicine.

Close an issue only with a test or a limitation sentence.
