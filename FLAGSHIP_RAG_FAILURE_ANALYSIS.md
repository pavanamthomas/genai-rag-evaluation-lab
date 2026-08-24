# Flagship RAG failure analysis

This note traces **one incomplete answer** backward until the earliest
named stage. Numbers below were produced by `python scripts/run_all.py`
on the synthetic Helion corpus with hashing embeddings. They are also
written to `outputs/tables/flagship_trace.json`. They are not a
commercial-model evaluation.

The trace names the stage where trust first breaks: retrieval, packing, or
generation. Ranking scores are kept separate from answer flags.

## The question

`q-incubation`: *What temperature and duration are used for Helion incubation?*

- Gold document: `incubation` (HTA-7: 37°C for 45 minutes).
- Adversarial near-duplicate: `discontinued-v1-incubation` (HTA-4: 25°C
  for 90 minutes), written to repeat the question phrasing.
- Generator: extractive `MockGenerator`. Prompt policy fixed.
- Flagship arm: **vector cosine**, top-5, no metadata filter.

## 1. Answer string

The generator returned `ABSTAIN: conflicting measurements in context.`

Correctness against the gold string `37 C for 45 minutes` is 0.
Faithfulness is 1: an abstention makes no unsupported assertion.
The system did **not** hallucinate 25°C. It also did **not** report 37°C.

Under this laboratory's scoring rule, an answerable item whose gold
document reached the packed context, but which still abstains, is a
**generation failure**. A reviewer can reasonably argue that abstaining
on 25°C versus 37°C is what the system policy asked for. Both readings
are recorded. They are not collapsed into one quality score.

## 2. Packed context

`context_doc_ids` included `discontinued-v1-incubation` (twice, two
chunks) and `incubation`. The gold span was **not** dropped by the token
budget. This is not a context-construction failure.

## 3. Retrieved neighbours (cosine on hashing vectors)

| Rank | Document | Score (inner product after L2) |
| ---: | --- | ---: |
| 1 | `discontinued-v1-incubation` | 0.869 |
| 2 | `discontinued-v1-incubation` | 0.605 |
| 3 | `incubation` (gold) | 0.408 |
| 4 | `helion-overview` | 0.262 |
| 5 | `reagents` | 0.232 |

The discontinued page outranks HTA-7 because the hashing trick rewards
shared n-grams, and the distractor was written as a near-paraphrase of
the query. Gold is still in the top-5, so `retrieval_failure` is false
and Recall@k = 1. MRR = 0.500 (gold first appears at unique-document
rank 2). nDCG@k = 0.631. Precision@k = 0.200.

## 4. Chunking and indexing

Default windows are 240 characters with overlap 40. Both notes survive
as short chunks. The ranking error is a similarity artefact, not a
split-span artefact. This write-up uses the default NumPy exact-cosine
index. FAISS `IndexFlatIP` is a separate CI parity path
(`tests/test_faiss_parity.py`); it is not the retriever here. There is
no approximate FAISS index and no pgvector server in this trace.

## Earliest failure

Rule (see `docs/failure_taxonomy.md`):

1. Gold missing from the retrieved set → **retrieval**.
2. Gold retrieved then dropped by packing → **context**.
3. Gold packed, answer still wrong, unfaithful, or an abstention → **generation**.
4. Else **none**.

On this arm the label is **generation**: gold was packed, the extractive
policy refused to choose between 25°C and 37°C.

The ranking that *created* the conflict is visible in the table above.
It is not labelled `retrieval_failure` because gold was retrieved.

## Companion arms (experiment D)

- **Lexical only:** Recall@k = 0. The generator copies 25°C from the
  distractor. Faithfulness is high, correctness is not 1.
  `retrieval_failure=true`, `generation_failure=false`. That is the
  textbook “faithful wrong answer.”
- **Vector + `version==v2` filter:** gold at rank 1, MRR = 1, nDCG = 1,
  correctness = 1. The correction is metadata, not a cleverer prompt.

## What this identifies

That a near-duplicate wrong passage can dominate hashing cosine; that
faithfulness is not correctness; and that conflict-aware abstention,
when gold is also present, is scored here as a generation-stage event
while the ranking defect remains in the retrieval metrics.

## What this does not identify

How a trained dense retriever or a cross-encoder would rank the two
notes. Whether a human would call HTA-4 “similar.” Anything clinical.

Reproduce: `python scripts/run_all.py`. If the JSON and this narrative
diverge, the code and the JSON win.
