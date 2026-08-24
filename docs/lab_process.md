# How this lab records work

RAG claims here split into ranking, packed context, and the extractive answer. Write which of those three failed before changing code.

If the claim is numerical, add a test that would fail if Precision@k were treated as answer quality, or if FAISS `IndexFlatIP` drifted from L2-normalised NumPy cosine. CI on `main` installs the FAISS extra and runs that parity check. Passing CI means the offline pipeline still runs. It is not a hosted RAG service and not a vector-database benchmark.

The flagship incubation trace uses the NumPy retriever. FAISS is the second exact engine in CI, not the experiment path.

Issues are the public queue. `ROADMAP.md` is the bound. A green badge is not a correction of an earliest-failure label.
