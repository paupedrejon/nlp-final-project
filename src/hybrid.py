"""
Minimal hybrid retriever: fuse BM25 + dense scores.

hybrid_score = alpha * bm25_norm + (1 - alpha) * dense_norm

alpha is fixed at 0.5 for now (no tuning).
Each score vector is min-max normalized to [0, 1] independently.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.bm25 import BM25Retriever
from src.dense import DenseRetriever

DEFAULT_ALPHA = 0.5


def min_max_normalize(scores: Sequence[float]) -> np.ndarray:
    """Scale scores to [0, 1]. If all equal, return zeros."""
    arr = np.asarray(scores, dtype=np.float64)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridRetriever:
    """
    Reuses existing BM25 and dense retrievers.

    For each query we get full-corpus scores from both, normalize them,
    then combine with a fixed alpha.
    """

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        alpha: float = DEFAULT_ALPHA,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.bm25 = bm25
        self.dense = dense
        self.alpha = alpha
        # assume both retrievers share the same corpus order / ids
        self.doc_ids = bm25.doc_ids

    def fuse_rankings(
        self,
        bm25_ranked: list[tuple[int, float]],
        dense_ranked: list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        """
        Fuse two full ranked lists of (doc_id, score) into one hybrid ranking.
        Useful when BM25/dense were already computed for the same claim.
        """
        bm25_scores = {doc_id: score for doc_id, score in bm25_ranked}
        dense_scores = {doc_id: score for doc_id, score in dense_ranked}

        # keep a stable document order (corpus order from BM25)
        ordered_ids = self.doc_ids
        bm25_vec = [bm25_scores[doc_id] for doc_id in ordered_ids]
        dense_vec = [dense_scores[doc_id] for doc_id in ordered_ids]

        bm25_norm = min_max_normalize(bm25_vec)
        dense_norm = min_max_normalize(dense_vec)

        hybrid = self.alpha * bm25_norm + (1.0 - self.alpha) * dense_norm

        ranked = sorted(
            zip(ordered_ids, hybrid.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked

    def retrieve(
        self,
        claim: str,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Rank all documents with the hybrid score."""
        bm25_ranked = self.bm25.retrieve(claim, top_k=None)
        dense_ranked = self.dense.retrieve(claim, top_k=None)
        ranked = self.fuse_rankings(bm25_ranked, dense_ranked)
        if top_k is not None:
            return ranked[:top_k]
        return ranked
