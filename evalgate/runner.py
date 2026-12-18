"""Experiment logic: tuning on TRAIN qrels only, then one timed pass over TEST qrels."""

from __future__ import annotations

import random
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from evalgate.dataset import Dataset
from evalgate.fusion import blend
from evalgate.metrics import evaluate_run
from evalgate.ranking import top_k_indices
from evalgate.reranker import CrossEncoder
from evalgate.retrieval import BM25Index

RETRIEVE_DEPTH = 100
WARMUP_QUERIES = 5
MEMORY_FLOOR_PERCENT = 20.0


def doc_texts(dataset: Dataset, field: str) -> list[str]:
    if field == "title_text":
        return [f"{t} {x}" for t, x in zip(dataset.titles, dataset.texts)]
    if field == "title":
        return list(dataset.titles)
    raise ValueError(f"unknown text field: {field}")


def build_index(
    dataset: Dataset, spec: dict[str, Any], k1: float, b: float
) -> BM25Index:
    return BM25Index(
        dataset.doc_ids,
        doc_texts(dataset, spec["text"]),
        stem=bool(spec["stem"]),
        k1=k1,
        b=b,
    )


def free_memory_percent() -> float | None:
    """System-wide free memory from macOS memory_pressure. None when unavailable."""
    try:
        out = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"free percentage:\s*(\d+(?:\.\d+)?)%", out)
    return float(match.group(1)) if match else None


def _timed(
    qids: Sequence[str], fn: Callable[[str], list[str]]
) -> tuple[dict[str, list[str]], list[float]]:
    """Run fn per query. Latency is wall-clock per query; the first queries are warm-up."""
    for qid in qids[:WARMUP_QUERIES]:
        fn(qid)
    run: dict[str, list[str]] = {}
    latencies: list[float] = []
    for qid in qids:
        start = time.perf_counter()
        run[qid] = fn(qid)
        latencies.append((time.perf_counter() - start) * 1000.0)
    return run, latencies


def latency_summary(latencies: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(arr.mean()),
    }


def _test_qids(dataset: Dataset) -> list[str]:
    return sorted(dataset.qrels_test)


def _train_qids(dataset: Dataset) -> list[str]:
    return sorted(dataset.qrels_train)


def _check_queries(dataset: Dataset, qids: Sequence[str]) -> None:
    missing = [q for q in qids if q not in dataset.queries]
    if missing:
        raise ValueError(f"{len(missing)} judged queries have no query text")


def tune_bm25(
    index: BM25Index,
    dataset: Dataset,
    k1_grid: Sequence[float],
    b_grid: Sequence[float],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Grid over k1 and b on TRAIN qrels. Ties keep the earlier grid point."""
    qids = _train_qids(dataset)
    _check_queries(dataset, qids)
    qrels = {q: dataset.qrels_train[q] for q in qids}
    grid: list[dict[str, Any]] = []
    best: dict[str, float] | None = None
    for k1 in k1_grid:
        for b in b_grid:
            index.set_params(k1, b)
            run = {
                q: [
                    index.doc_ids[i]
                    for i in index.top_k(dataset.queries[q], RETRIEVE_DEPTH)
                ]
                for q in qids
            }
            metrics = evaluate_run(run, qrels)
            grid.append({"k1": k1, "b": b, "train": metrics})
            if best is None or metrics["ndcg_at_10"] > best["ndcg_at_10"]:
                best = {"k1": k1, "b": b, **metrics}
    assert best is not None
    return {"k1": best["k1"], "b": best["b"]}, grid


def run_bm25_test(
    index: BM25Index, dataset: Dataset
) -> tuple[dict[str, float], list[float]]:
    qids = _test_qids(dataset)
    _check_queries(dataset, qids)

    def query(qid: str) -> list[str]:
        idx = index.top_k(dataset.queries[qid], RETRIEVE_DEPTH)
        return [index.doc_ids[i] for i in idx]

    run, latencies = _timed(qids, query)
    qrels = {q: dataset.qrels_test[q] for q in qids}
    return evaluate_run(run, qrels), latencies


def tune_alpha(
    index: BM25Index,
    dataset: Dataset,
    ce: CrossEncoder,
    texts: Sequence[str],
    candidates: int,
    alpha_grid: Sequence[float],
    seed: int,
    sample_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pick alpha on a seeded random sample of TRAIN queries. Ties keep the earlier alpha."""
    train = _train_qids(dataset)
    sample = random.Random(seed).sample(train, min(sample_size, len(train)))
    _check_queries(dataset, sample)
    cache = []
    for qid in sample:
        query = dataset.queries[qid]
        all_scores = index.scores(query)
        idx = top_k_indices(all_scores, index.id_rank, candidates)
        ce_scores = ce.score(query, [texts[i] for i in idx])
        cache.append((qid, idx, all_scores[idx], ce_scores))
    qrels = {q: dataset.qrels_train[q] for q in sample}
    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for alpha in alpha_grid:
        run: dict[str, list[str]] = {}
        for qid, idx, bm25_scores, ce_scores in cache:
            fused = blend(ce_scores, bm25_scores, alpha)
            order = top_k_indices(fused, index.id_rank[idx], len(idx))
            run[qid] = [index.doc_ids[idx[j]] for j in order]
        metrics = evaluate_run(run, qrels)
        grid.append({"alpha": alpha, "train_sample": metrics})
        if best is None or metrics["ndcg_at_10"] > best["ndcg_at_10"]:
            best = {"alpha": alpha, **metrics}
    assert best is not None
    return {"alpha": best["alpha"]}, grid


def run_rerank_test(
    index: BM25Index,
    dataset: Dataset,
    ce: CrossEncoder,
    texts: Sequence[str],
    candidates: int,
    alpha: float,
) -> tuple[dict[str, float], list[float]]:
    qids = _test_qids(dataset)
    _check_queries(dataset, qids)

    def query(qid: str) -> list[str]:
        q = dataset.queries[qid]
        all_scores = index.scores(q)
        idx = top_k_indices(all_scores, index.id_rank, candidates)
        ce_scores = ce.score(q, [texts[i] for i in idx])
        fused = blend(ce_scores, all_scores[idx], alpha)
        order = top_k_indices(fused, index.id_rank[idx], len(idx))
        return [index.doc_ids[idx[j]] for j in order]

    run, latencies = _timed(qids, query)
    qrels = {q: dataset.qrels_test[q] for q in qids}
    return evaluate_run(run, qrels), latencies


def metrics_block(
    metrics: dict[str, float], latencies: Sequence[float], queries: int
) -> dict[str, Any]:
    return {
        "status": "ok",
        "metrics": {k: float(v) for k, v in metrics.items()},
        "latency_ms": latency_summary(latencies),
        "queries": queries,
        "cost_usd": 0.0,
    }
