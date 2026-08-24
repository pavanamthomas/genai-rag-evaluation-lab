# FAISS parity check

The default retrieval path remains exact cosine in NumPy. The FAISS path exists for one narrower reason: to check whether a second implementation of exact inner-product search returns the same ranking after the same L2 normalisation.

`FaissIndex` therefore uses `IndexFlatIP`, not IVF or HNSW. For cosine, both stored vectors and the query are normalised before search. The CI fixture compares the returned ids and scores against `NumpyExactIndex` and allows only float32-level numerical tolerance.

The metadata-filter test is deliberately sparse. When a filter is present, FAISS retrieves all rows before applying the Python metadata predicate; this avoids an arbitrary oversampling factor hiding the only eligible neighbour.

A second fixture keeps the known distinction between cosine and raw dot product: the two metrics reverse the first-ranked document when vector norms differ. That case protects the metric definition rather than merely checking that FAISS returns something.

What this check supports:

- exact FAISS/NumPy ranking parity on deterministic fixtures;
- explicit cosine normalisation;
- metadata-filter behaviour after exact candidate retrieval;
- a reproducible CI path with no API key or network service.

What it does not support:

- approximate-index recall claims;
- latency or memory benchmarks;
- persistence or distributed vector storage;
- pgvector/PostgreSQL behaviour;
- production RAG quality.

An approximate index would introduce a new source of retrieval error and needs its own recall and tie-handling analysis. A database-backed vector path remains a separate open problem rather than being implied by this exact-index check.
