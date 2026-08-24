# Vector search

## Cosine versus inner product

For vectors \(u,v\) with \(\|u\|_2=\|v\|_2=1\), cosine similarity equals
the inner product: \(\cos\theta = u^\top v\).

`NumpyExactIndex(metric="cosine")` L2-normalises stored rows and the
query, then computes the inner product. That is the implementation of
cosine in this laboratory.

`metric="dot"` skips normalisation. On unnormalised vectors the two
rankings can disagree. A fixture in `tests/test_cosine.py` uses

- query \(q=(1,0)\)
- \(a=(0.9,0)\) — cosine 1, small dot
- \(b=(2,2)\) — cosine \(1/\sqrt{2}\), larger dot

Dot ranks \(b\) first. Cosine ranks \(a\) first.

Pearson correlation of two vectors equals cosine of their **centered**
versions. That identity is tested. It is not the default index metric.
The default does not center.

## Hybrid fusion

Lexical scores (Jaccard) and cosine scores do not share a scale. Reciprocal
rank fusion with \(k=60\) (Cormack, Clarke, Buettcher 2009) adds
\(1/(k+\mathrm{rank})\) across arms. Weighted min-max fusion is offered
as a contrast; it is identified only after calibration.

## FAISS

`FaissIndex` wraps exact `IndexFlatIP` after the same L2 normalisation
used by `NumpyExactIndex`. CI installs the `faiss` extra and runs
`tests/test_faiss_parity.py`. That check is ranking and score parity on
deterministic fixtures. It is not a claim that FAISS is a vector
database, and it does not evaluate approximate indexes (IVF, HNSW),
which would add a recall failure this lab does not currently measure.

## pgvector

`PgVectorIndex` is not connected. The SQL sketch in
`src/raglab/pgvector.py` shows `vector_cosine_ops` and a metadata filter.
No server is started. The sketch is not a tuned production schema.
