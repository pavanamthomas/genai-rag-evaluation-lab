# Data policy

This repository is a RAG evaluation laboratory. It does not ship observational
clinical data, vendor inserts, or scraped web pages.

## What is used

The document collection under `data/corpus/documents/` is a **synthetic**
Helion titer assay (HTA-7). I wrote the files for this repository. They
are released as CC0. Provenance is recorded in `data/corpus/README.md`.

Questions and gold passage ids live in `data/corpus/questions.jsonl`.
Labels are mine. They are not adjudicated by a second annotator.

Embeddings on the default path are hashing vectors. Randomness, where it
exists, uses `numpy.random.Generator` with default seed `2026`.

## What is not claimed

Helion concentrations, times, and pH values are fixtures. They are not a
protocol anyone should run. Retrieval metrics describe ranking under the
hashing embedder and the stated index metric. They are not estimates of
how a commercial embedding model would rank a real corpus.

## Regeneration

Figures and tables under `outputs/` are disposable. They are written by
`python scripts/run_all.py` and are ignored by git except for `.gitkeep`
placeholders. A clean clone plus the commands in the README regenerates them.

## Secrets

`.env` is gitignored. `.env.example` contains empty placeholders only.
CI does not read an API key. Optional OpenAI classes raise if the key is
empty, before any network call.

## Third-party code

The default path depends on NumPy, pandas, matplotlib, and pytest under
their licences. CI installs the FAISS extra and imports it in the parity
tests. The OpenAI client remains optional and is not imported by tests.
This repository does not copy textbook prose or copyrighted assay inserts
into `docs/` or `data/`.
