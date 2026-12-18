"""Deterministic top-k selection: higher score first, ties broken by doc id ascending."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def id_rank_of(doc_ids: Sequence[str]) -> np.ndarray:
    """Position of each doc id in ascending string order, used as the tie-break key."""
    order = sorted(range(len(doc_ids)), key=lambda i: doc_ids[i])
    rank = np.empty(len(doc_ids), dtype=np.int64)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(len(doc_ids), dtype=np.int64)
    return rank


def top_k_indices(scores: np.ndarray, id_rank: np.ndarray, k: int) -> np.ndarray:
    order = np.lexsort((id_rank, -scores))
    return order[:k]
