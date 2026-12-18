"""BM25 retrieval over SciFact documents (rank_bm25 BM25Okapi)."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

from evalgate.ranking import id_rank_of, top_k_indices

_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = PorterStemmer()
_stem_cache: dict[str, str] = {}


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Lowercase, then split on runs of ASCII letters and digits."""
    tokens = _TOKEN.findall(text.lower())
    if not stem:
        return tokens
    out = []
    for token in tokens:
        stemmed = _stem_cache.get(token)
        if stemmed is None:
            stemmed = _stemmer.stem(token)
            _stem_cache[token] = stemmed
        out.append(stemmed)
    return out


class BM25Index:
    """One tokenised corpus. k1 and b can be changed per grid point without a rebuild."""

    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        *,
        stem: bool,
        k1: float,
        b: float,
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.stem = stem
        self.id_rank = id_rank_of(self.doc_ids)
        self.bm25 = BM25Okapi([tokenize(t, stem) for t in doc_texts], k1=k1, b=b)

    def set_params(self, k1: float, b: float) -> None:
        self.bm25.k1 = k1
        self.bm25.b = b

    def scores(self, query_text: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query_text, self.stem))

    def top_k(self, query_text: str, k: int) -> np.ndarray:
        """Indices of the k best documents, ties broken by doc id."""
        return top_k_indices(self.scores(query_text), self.id_rank, k)
