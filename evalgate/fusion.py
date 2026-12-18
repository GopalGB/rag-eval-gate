"""Score fusion for the reranker: per-query z-score, then a linear blend."""

from __future__ import annotations

import numpy as np


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    std = values.std()
    if std == 0.0:
        return np.zeros_like(values)
    return (values - values.mean()) / std


def blend(ce_scores: np.ndarray, bm25_scores: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * z(cross-encoder) + (1 - alpha) * z(bm25), over one query's candidates."""
    return alpha * zscore(ce_scores) + (1.0 - alpha) * zscore(bm25_scores)
