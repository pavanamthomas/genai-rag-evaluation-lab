"""Wire documents → chunk → embed → index → retrieve → generate → evaluate.

Problem
    Stage-wise metrics only diagnose a system if the stages are the same
    objects the experiments actually run.
Assumptions
    Default embedder is hashing; default index is exact cosine; default
    generator is extractive. No HTTP. FAISS and OpenAI are opt-in.
Why this method
    One pipeline class with explicit knobs (k, budget, fusion, chunk
    size) makes the A–F experiments a configuration change, not a fork.
Alternative
    A graph framework. That would hide the data flow this lab exists to
    inspect.
What can go wrong
    Encoding the query with a different embedder than the documents.
    Applying a metadata filter only after fusion. Silently catching
    import errors and falling back in ways a test cannot see.
Independent check
    Tests run a three-document fixture and check provenance ids on the
    answer.
Can conclude
    A fully traced ``RAGResult`` for each question.
Cannot conclude
    Production latency or quality under a commercial model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from raglab.chunk import chunk_documents
from raglab.context import construct_context
from raglab.embed import Embedder, HashingEmbedder
from raglab.evaluate import answer_scores, retrieval_scores
from raglab.generate import Generator, MockGenerator
from raglab.index import Index, MetadataFilter, NumpyExactIndex
from raglab.rerank import rerank_lexical
from raglab.retrieve import hybrid_search, lexical_search, vector_search
from raglab.types import Chunk, Document, Question, RAGResult


@dataclass
class PipelineConfig:
    chunk_size: int = 240
    overlap: int = 40
    chunk_unit: str = "char"
    k: int = 5
    retriever: str = "hybrid"
    fusion: str = "rrf"
    rrf_k: int = 60
    vector_weight: float = 0.5
    rerank: bool = False
    token_budget: int = 220
    context_order: str = "retrieval"
    citation_format: str = "bracket"
    metric: str = "cosine"
    metadata_filter: MetadataFilter | None = None


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        index: Index | None = None,
        generator: Generator | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.index = index or NumpyExactIndex(metric=(config.metric if config else "cosine"))
        self.generator = generator or MockGenerator()
        self.config = config or PipelineConfig()
        self.chunks: list[Chunk] = []
        self._indexed = False

    def index_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        self.chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            overlap=self.config.overlap,
            unit=self.config.chunk_unit,
        )
        if not self.chunks:
            raise ValueError("no chunks produced from documents")
        vectors = self.embedder.encode([c.text for c in self.chunks])
        self.index.add(vectors, self.chunks)
        self._indexed = True
        return self.chunks

    def encode_query(self, question: str) -> NDArray[np.float64]:
        return self.embedder.encode([question])[0]

    def retrieve(self, question: str):
        if not self._indexed:
            raise ValueError("index_documents must be called first")
        cfg = self.config
        filt = cfg.metadata_filter
        query_vec = self.encode_query(question)
        if cfg.retriever == "vector":
            hits = vector_search(self.index, query_vec, k=cfg.k, metadata_filter=filt)
        elif cfg.retriever == "lexical":
            hits = lexical_search(self.chunks, question, k=cfg.k, metadata_filter=filt)
        elif cfg.retriever == "hybrid":
            hits = hybrid_search(
                self.index,
                self.chunks,
                question,
                query_vec,
                k=cfg.k,
                metadata_filter=filt,
                fusion=cfg.fusion,
                rrf_k=cfg.rrf_k,
                vector_weight=cfg.vector_weight,
            )
        else:
            raise ValueError("retriever must be 'vector', 'lexical', or 'hybrid'")
        if cfg.rerank:
            hits = rerank_lexical(question, hits, k=cfg.k)
        return hits

    def answer_question(self, question: Question) -> RAGResult:
        hits = self.retrieve(question.question)
        context = construct_context(
            hits,
            token_budget=self.config.token_budget,
            order=self.config.context_order,
            citation_format=self.config.citation_format,
        )
        answer = self.generator.generate(question.question, context)
        retrieval = retrieval_scores(hits, question, k=self.config.k)
        answers = answer_scores(question, hits, context, answer)
        return RAGResult(
            question=question,
            hits=tuple(hits),
            context=context,
            answer=answer,
            retrieval=retrieval,
            answers=answers,
        )

    def run(self, questions: Sequence[Question]) -> list[RAGResult]:
        return [self.answer_question(q) for q in questions]
