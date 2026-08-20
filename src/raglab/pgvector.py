"""pgvector backend as an interface and a SQL sketch, not a live service.

Problem
    Production RAG often stores embeddings in Postgres. This laboratory
    must document that interface without requiring a database in CI.
Assumptions
    No server is started. ``add`` and ``search`` raise
    ``NotImplementedError``. The SQL in ``PGVECTOR_SQL_SKETCH`` is a
    sketch for reviewers, not a migration that this package runs.
Why this method
    An empty stub that pretended to search would hide the bound. A
    hard interface plus documented SQL makes the bound visible.
Alternative
    Testcontainers Postgres. That would make CI depend on Docker and
    would not change the NumPy exact-search results this lab reports.
What can go wrong
    Copying the sketch into production without IVF/HNSW recall tests,
    index maintenance, or a filter on metadata.
Independent check
    A unit test asserts that constructing and calling the backend raises.
Can conclude
    The laboratory does not silently depend on Postgres.
Cannot conclude
    Query plans, recall of ``<=>`` cosine distance, or operational cost.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raglab.index import MetadataFilter
from raglab.types import Chunk, Hit

PGVECTOR_SQL_SKETCH = """
-- Sketch only. This repository does not start Postgres and does not
-- run these statements. Cosine distance in pgvector is 1 - cosine
-- similarity when vectors are stored as vector(dim).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE raglab_chunk (
    chunk_id    text PRIMARY KEY,
    doc_id      text NOT NULL,
    body        text NOT NULL,
    embedding   vector(256) NOT NULL,
    metadata    jsonb NOT NULL DEFAULT '{}'::jsonb
);

-- Exact search analogue of NumpyExactIndex(metric='cosine') after
-- L2-normalising the stored vectors:
--   1 - (embedding <=> query)  = cosine similarity for unit vectors.
CREATE INDEX raglab_chunk_embedding_ivfflat
    ON raglab_chunk
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 4);

-- Example k-NN with metadata filter. lists=4 is meaningless at this
-- corpus size; it is here to show the operator class, not a tuned index.
--
-- SELECT chunk_id, doc_id, body, 1 - (embedding <=> %(query)s::vector) AS score
-- FROM raglab_chunk
-- WHERE metadata->>'assay' = 'HTA-7'
-- ORDER BY embedding <=> %(query)s::vector
-- LIMIT %(k)s;
""".strip()


class PgVectorIndex:
    """Documented interface. Not connected to a database."""

    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn

    def add(self, vectors: NDArray[np.float64], chunks: Sequence[Chunk]) -> None:
        raise NotImplementedError(
            "PgVectorIndex is an interface only. See raglab.pgvector.PGVECTOR_SQL_SKETCH "
            "and docs/vector_search.md. CI uses NumpyExactIndex."
        )

    def search(
        self,
        query: NDArray[np.float64],
        k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[Hit]:
        raise NotImplementedError(
            "PgVectorIndex is an interface only. No database is started in this laboratory."
        )
