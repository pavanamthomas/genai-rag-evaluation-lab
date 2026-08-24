"""RAG evaluation laboratory: separate retrieval failures from generation failures.

This package is not a chatbot. It indexes a synthetic Helion assay
corpus with transparent NumPy retrieval, answers extractively, and
reports retrieval metrics and answer-level scores as distinct objects.

Nothing here is an evaluation of a commercial model. Exact FAISS
``IndexFlatIP`` is compared with NumPy in CI. Optional OpenAI classes
and pgvector remain unused there.
"""

from raglab.chunk import chunk_documents, chunk_text
from raglab.diagnose import FailureTrace, trace_result
from raglab.embed import HashingEmbedder, IdentityEmbedder
from raglab.evaluate import (
    answer_scores,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    retrieval_scores,
)
from raglab.generate import AbstainingGenerator, MockGenerator, PromptedTemplateGenerator
from raglab.index import NumpyExactIndex
from raglab.pipeline import PipelineConfig, RAGPipeline
from raglab.retrieve import hybrid_search, lexical_search, vector_search

__version__ = "0.1.0"

__all__ = [
    "AbstainingGenerator",
    "FailureTrace",
    "HashingEmbedder",
    "IdentityEmbedder",
    "MockGenerator",
    "NumpyExactIndex",
    "PipelineConfig",
    "PromptedTemplateGenerator",
    "RAGPipeline",
    "answer_scores",
    "chunk_documents",
    "chunk_text",
    "hybrid_search",
    "lexical_search",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "retrieval_scores",
    "trace_result",
    "vector_search",
]
