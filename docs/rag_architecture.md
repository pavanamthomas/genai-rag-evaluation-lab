# RAG architecture in this laboratory

The estimand is not “a good chatbot.” It is a traced path from a question
to an answer in which each stage can fail on its own.

```text
documents → parse → chunk → embed → index → retrieve
        → optional rerank → context construct → generate → evaluate
```

## Objects

| Stage | Object | Default implementation |
| --- | --- | --- |
| Parse | `Document` | Markdown + simple front matter |
| Chunk | `Chunk` | Fixed windows, character or token, with overlap |
| Embed | `ndarray (n, dim)` | `HashingEmbedder` (deterministic, no network) |
| Index | nearest neighbours | `NumpyExactIndex` cosine (L2 then inner product) |
| Retrieve | `Hit` list | vector, lexical Jaccard, or RRF hybrid |
| Rerank | reordered `Hit` list | query-token coverage on the shortlist |
| Context | `ContextPack` | token budget on passages; citation slots |
| Generate | `GeneratedAnswer` | extractive `MockGenerator`; may abstain |
| Evaluate | `RetrievalScores` + `AnswerScores` | never collapsed to one number |

Optional backends (`FaissIndex`, `PgVectorIndex`, `OpenAIEmbedder`,
`OpenAIGenerator`) exist as interfaces. CI does not import FAISS, does
not start Postgres, and does not call OpenAI.

## What is identified

Given a frozen corpus, a frozen embedder, and a frozen generator policy,
we can say which documents entered the index, which neighbours were
returned, which neighbours survived the budget, and whether the answer
string was supported by that packed context.

## What is not identified

Human semantic similarity. Latency of a service. Behaviour of a paid
LLM. Quality of an approximate index. Anything about real laboratory
medicine.

The pipeline class is `raglab.pipeline.RAGPipeline`. A wrong answer is
walked backward in `raglab.diagnose.trace_result`.
