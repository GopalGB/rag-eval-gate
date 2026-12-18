"""Hand-computed checks for the ranking metrics and the ranking tie rule."""

import math

import numpy as np
import pytest

from evalgate.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k
from evalgate.ranking import id_rank_of, top_k_indices


def test_ndcg_two_binary_hits_matches_hand_computation():
    # Hits at ranks 2 and 4. Ideal ranks them 1 and 2.
    ranking = ["a", "b", "c", "d"]
    qrels = {"b": 1, "d": 1}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)


def test_ndcg_graded_gain_is_linear_in_qrel_score():
    # y (gain 1) at rank 1, x (gain 2) at rank 3.
    ranking = ["y", "z", "x"]
    qrels = {"x": 2, "y": 1}
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)


def test_ideal_ranking_uses_all_qrels_not_only_retrieved_ones():
    # Only x is retrieved, but the ideal list at k=2 holds x and y.
    qrels = {"x": 1, "y": 1, "z": 1}
    expected = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["x"], qrels, 2) == pytest.approx(expected)


def test_ndcg_is_zero_when_no_relevant_document_is_retrieved():
    assert ndcg_at_k(["a"], {"x": 1}, 10) == 0.0


def test_ndcg_cutoff_ignores_hits_beyond_k():
    ranking = [f"d{i}" for i in range(11)] + ["x"]
    assert ndcg_at_k(ranking, {"x": 1}, 10) == 0.0


def test_recall_at_k_is_fraction_of_all_relevant_documents():
    ranking = ["a", "b", "c", "d"]
    qrels = {"b": 1, "d": 1, "e": 1}
    assert recall_at_k(ranking, qrels, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, qrels, 4) == pytest.approx(2 / 3)


def test_mrr_is_reciprocal_rank_of_first_hit_within_cutoff():
    assert mrr_at_k(["a", "b", "c"], {"c": 1}, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["a", "b", "c"], {"z": 1}, 10) == 0.0
    ranking = [f"d{i}" for i in range(10)] + ["x"]
    assert mrr_at_k(ranking, {"x": 1}, 10) == 0.0


def test_evaluate_run_averages_over_qrels_queries_only():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    # q2 is absent from the run, so it scores zero. q3 has no qrels, so it is ignored.
    run = {"q1": ["a"], "q3": ["b"]}
    out = evaluate_run(run, qrels)
    assert set(out) == {"ndcg_at_10", "recall_at_10", "recall_at_50", "mrr_at_10"}
    assert out["ndcg_at_10"] == pytest.approx(0.5)
    assert out["recall_at_10"] == pytest.approx(0.5)
    assert out["mrr_at_10"] == pytest.approx(0.5)


def test_top_k_breaks_score_ties_by_doc_id_ascending():
    doc_ids = ["c", "a", "b"]
    scores = np.array([1.0, 1.0, 2.0])
    order = top_k_indices(scores, id_rank_of(doc_ids), 3)
    assert [doc_ids[i] for i in order] == ["b", "a", "c"]
