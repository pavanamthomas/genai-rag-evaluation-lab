# Retrieval metrics

Gold labels in this laboratory are document ids. A retrieved chunk is
relevant if its `doc_id` (or `passage_id`) is in `gold_passage_ids`.

Let \(R_k\) be the retrieved ids at cutoff \(k\), and \(G\) the gold set.

- **Precision@k** = \(|R_k \cap G| / k\). Empty \(G\) scores 0, not 1.
- **Recall@k** = \(|R_k \cap G| / |G|\) when \(G\) is non-empty, else 0.
- **MRR** = \(1 / \mathrm{rank}\) of the first gold id, else 0.
- **nDCG@k** uses binary gains. DCG is \(\sum_i \mathrm{rel}_i / \log_2(i+1)\)
  with 1-based ranks. IDCG places every gold id first.

These four numbers are reported separately. They answer different
questions: Precision@k penalises extra neighbours, Recall@k penalises
missed gold, MRR cares only about the first gold hit, nDCG grades the
full prefix.

## Assumptions

Binary relevance. No graded judgements. Ties in exact cosine are broken
by `argpartition` then a score sort; they are not a modelled object.

## Independent check

`tests/test_metrics.py` pins a three-document ranking where gold sits
second: P@1 = 0, P@2 = 0.5, MRR = 0.5, nDCG equals DCG/IDCG with
\(\mathrm{rel}=(0,1,0)\).

## What cannot be concluded

That nDCG here equals nDCG under a production embedder. That a higher
mean nDCG on Helion implies a better assistant.
