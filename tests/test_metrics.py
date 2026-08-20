"""Precision@k, Recall@k, MRR, nDCG on tiny labelled rankings."""

from __future__ import annotations

import math

import pytest

from raglab.evaluate import dcg_at_k, mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k


def test_perfect_ranking() -> None:
    retrieved = ["g", "d", "x"]
    gold = ["g"]
    assert precision_at_k(retrieved, gold, 1) == 1.0
    assert precision_at_k(retrieved, gold, 3) == pytest.approx(1.0 / 3.0)
    assert recall_at_k(retrieved, gold, 1) == 1.0
    assert mean_reciprocal_rank(retrieved, gold) == 1.0
    assert ndcg_at_k(retrieved, gold, 3) == 1.0


def test_gold_in_second_place() -> None:
    retrieved = ["d", "g", "x"]
    gold = ["g"]
    assert precision_at_k(retrieved, gold, 1) == 0.0
    assert precision_at_k(retrieved, gold, 2) == 0.5
    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert recall_at_k(retrieved, gold, 2) == 1.0
    assert mean_reciprocal_rank(retrieved, gold) == 0.5
    expected_dcg = 1.0 / math.log2(3)
    expected_idcg = 1.0 / math.log2(2)
    assert ndcg_at_k(retrieved, gold, 3) == pytest.approx(expected_dcg / expected_idcg)


def test_no_gold_in_ranking() -> None:
    retrieved = ["d", "x"]
    gold = ["g"]
    assert precision_at_k(retrieved, gold, 2) == 0.0
    assert recall_at_k(retrieved, gold, 2) == 0.0
    assert mean_reciprocal_rank(retrieved, gold) == 0.0
    assert ndcg_at_k(retrieved, gold, 2) == 0.0


def test_empty_gold_is_zero_not_one() -> None:
    assert precision_at_k(["a"], [], 1) == 0.0
    assert recall_at_k(["a"], [], 1) == 0.0
    assert mean_reciprocal_rank(["a"], []) == 0.0


def test_dcg_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError):
        dcg_at_k([1.0], 0)
