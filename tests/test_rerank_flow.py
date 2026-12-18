"""Drives the rerank tuning and test path with a fake scorer (the ONNX model is not needed)."""

import numpy as np
import pytest

from evalgate import runner
from evalgate.dataset import Dataset
from evalgate.retrieval import BM25Index


class FakeCrossEncoder:
    """Scores a passage by how many query words it contains."""

    def score(self, query, passages, batch_size=32):
        words = set(query.lower().split())
        return np.array([float(len(words & set(p.lower().split()))) for p in passages])


def _tiny_dataset() -> Dataset:
    return Dataset(
        doc_ids=["d1", "d2", "d3", "d4"],
        titles=["", "", "", ""],
        texts=["alpha beta", "alpha gamma", "delta", "beta gamma delta"],
        queries={"q1": "alpha beta", "q2": "delta", "q3": "gamma"},
        qrels_train={"q1": {"d1": 1.0}, "q2": {"d3": 1.0}},
        qrels_test={"q3": {"d2": 1.0, "d4": 1.0}},
        counts={},
    )


def test_tune_alpha_returns_a_grid_value_and_records_every_point():
    ds = _tiny_dataset()
    texts = runner.doc_texts(ds, "title_text")
    index = BM25Index(ds.doc_ids, texts, stem=False, k1=1.5, b=0.75)
    pick, grid = runner.tune_alpha(
        index, ds, FakeCrossEncoder(), texts, candidates=4, alpha_grid=[0.0, 0.5, 1.0], seed=13, sample_size=2
    )
    assert pick["alpha"] in {0.0, 0.5, 1.0}
    assert [point["alpha"] for point in grid] == [0.0, 0.5, 1.0]


def test_rerank_at_alpha_one_follows_cross_encoder_order():
    # With alpha=1 the fake cross-encoder ranks d2 and d4 (both relevant) first, so nDCG@10 is 1.0.
    ds = _tiny_dataset()
    texts = runner.doc_texts(ds, "title_text")
    index = BM25Index(ds.doc_ids, texts, stem=False, k1=1.5, b=0.75)
    metrics, latencies = runner.run_rerank_test(index, ds, FakeCrossEncoder(), texts, candidates=4, alpha=1.0)
    assert metrics["ndcg_at_10"] == pytest.approx(1.0)
    assert set(metrics) == {"ndcg_at_10", "recall_at_10", "recall_at_50", "mrr_at_10"}
    assert len(latencies) == 1
