# Open retrieval/storage work

FAISS–NumPy exact-search parity is in CI. Hashing cosine is still the flagship retriever.

nDCG labels are binary. I have not labelled graded relevance for near-duplicates.

Hashing embedder is not a trained semantic model. A local sentence-transformer comparison is out of CI.

Token budgets are whitespace splits.

pgvector/PostgreSQL is not an executable path. Approximate FAISS (IVF/HNSW) is not evaluated; no approximate-recall claim.

Helion numbers are invented. Not laboratory medicine, not a hosted RAG product.

`docs/faiss_parity.md` for what the second engine actually verifies.
