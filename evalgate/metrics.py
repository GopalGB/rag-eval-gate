"""Pure ranking metrics.

Gain convention: linear in the qrel score (the trec_eval / BEIR convention),
so a qrel of 2 counts twice as much as a qrel of 1. Discount is 1/log2(rank+1),
rank starting at 1. The ideal DCG is built from ALL judged documents for the
query, not only the ones the system retrieved.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    gains = [float(qrels.get(doc_id, 0.0)) for doc_id in ranking[:k]]
    ideal = sorted((float(v) for v in qrels.values()), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return _dcg(gains) / idcg


def recall_at_k(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    relevant = {d for d, score in qrels.items() if score > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranking[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr_at_k(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def evaluate_run(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    """Mean metrics over the queries that have qrels.

    A query with qrels but no run entry scores zero. A run entry with no qrels is ignored.
    """
    if not qrels:
        raise ValueError("qrels is empty; nothing to evaluate")
    totals = {
        "ndcg_at_10": 0.0,
        "recall_at_10": 0.0,
        "recall_at_50": 0.0,
        "mrr_at_10": 0.0,
    }
    for qid, judged in qrels.items():
        ranking = list(run.get(qid, []))
        totals["ndcg_at_10"] += ndcg_at_k(ranking, judged, 10)
        totals["recall_at_10"] += recall_at_k(ranking, judged, 10)
        totals["recall_at_50"] += recall_at_k(ranking, judged, 50)
        totals["mrr_at_10"] += mrr_at_k(ranking, judged, 10)
    n = len(qrels)
    return {name: value / n for name, value in totals.items()}
