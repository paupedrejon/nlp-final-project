"""
Simple retrieval metrics for SciFact.

All metrics expect, for each claim:
- ranked_doc_ids: list of document IDs, best first (rank 1 = index 0)
- gold_doc_ids: set/list of relevant document IDs
"""

from __future__ import annotations

from statistics import mean, median
from typing import Iterable, Sequence


def first_relevant_rank(
    ranked_doc_ids: Sequence[int],
    gold_doc_ids: Iterable[int],
) -> int | None:
    """
    1-based rank of the first gold document in the ranked list.
    Returns None if no gold document appears.
    """
    gold = set(gold_doc_ids)
    for i, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in gold:
            return i
    return None


def recall_at_k(
    ranked_doc_ids: Sequence[int],
    gold_doc_ids: Iterable[int],
    k: int,
) -> float:
    """
    Legacy Hit@k for one claim: 1.0 if any gold doc is in the top-k, else 0.0.
    (Legacy function implementing Hit@K; retained for compatibility.)
    """
    gold = set(gold_doc_ids)
    if not gold:
        return 0.0
    top_k = set(ranked_doc_ids[:k])
    return 1.0 if gold & top_k else 0.0


def reciprocal_rank(
    ranked_doc_ids: Sequence[int],
    gold_doc_ids: Iterable[int],
) -> float:
    """1 / rank of the first relevant document, or 0.0 if none found."""
    rank = first_relevant_rank(ranked_doc_ids, gold_doc_ids)
    if rank is None:
        return 0.0
    return 1.0 / rank


def mean_recall_at_k(
    ranked_lists: Sequence[Sequence[int]],
    gold_lists: Sequence[Iterable[int]],
    k: int,
) -> float:
    """Legacy mean Hit@k over many claims."""
    scores = [
        recall_at_k(ranked, gold, k)
        for ranked, gold in zip(ranked_lists, gold_lists)
    ]
    return mean(scores) if scores else 0.0


def mean_reciprocal_rank(
    ranked_lists: Sequence[Sequence[int]],
    gold_lists: Sequence[Iterable[int]],
) -> float:
    """MRR over many claims."""
    scores = [
        reciprocal_rank(ranked, gold)
        for ranked, gold in zip(ranked_lists, gold_lists)
    ]
    return mean(scores) if scores else 0.0


def summarize_ranks(ranks: Sequence[int]) -> dict[str, float]:
    """Average and median of first-relevant ranks (1-based)."""
    if not ranks:
        return {"avg_rank": 0.0, "median_rank": 0.0}
    return {
        "avg_rank": float(mean(ranks)),
        "median_rank": float(median(ranks)),
    }


def hit_at_k(ranked_doc_ids, gold_doc_ids, k):
    """1 if at least one relevant document is retrieved."""
    return recall_at_k(ranked_doc_ids, gold_doc_ids, k)


def mean_hit_at_k(ranked_lists, gold_lists, k):
    """Mean Hit@K across queries."""
    return mean_recall_at_k(ranked_lists, gold_lists, k)


def document_recall_at_k(ranked_doc_ids, gold_doc_ids, k):
    """Fraction of all relevant documents retrieved in the top K."""
    gold = set(gold_doc_ids)
    if not gold:
        return 0.0
    return len(gold.intersection(ranked_doc_ids[:k])) / len(gold)


def mean_document_recall_at_k(ranked_lists, gold_lists, k):
    """Macro-average document Recall@K across queries."""
    scores = [
        document_recall_at_k(ranked, gold, k)
        for ranked, gold in zip(ranked_lists, gold_lists)
    ]
    return mean(scores) if scores else 0.0
