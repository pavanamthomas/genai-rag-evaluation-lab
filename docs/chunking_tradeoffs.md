# Chunking trade-offs

The estimand in experiment C is how **window size** and **overlap**
change Recall@k, Precision@k, and whether the gold span still fits the
context budget after packing.

## Geometry

For character windows, `chunk_size` is a maximum span. Overlap must
satisfy `0 <= overlap < chunk_size`. Consecutive windows share `overlap`
characters on a space-free string; on ordinary prose the end may snap to
whitespace so a word is not split.

Smaller windows raise the chance that a fact is isolated, and also raise
the chance that a fact is split so that neither neighbour is sufficient.
Larger windows raise Precision risk: a retrieved window carries more
unrelated sentences into the generator.

Overlap is not free. It duplicates tokens in the index and can duplicate
them again in the packed context if two overlapping chunks are both
retrieved.

## What the tests lock

- Invalid overlap raises.
- Token windows of size 8 with overlap 2 share the last two tokens of
  the previous window.
- Decreasing size increases chunk count on a fixed string.

## What experiment C does not identify

An optimal size for a web-scale corpus. The hashing embedder’s sensitivity
to window length is not the sensitivity of a transformer embedder.
Whitespace token counts are not a model tokenizer.
