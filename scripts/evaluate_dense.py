"""
Evaluate dense retrieval (MiniLM) on SciFact training claims with evidence.

Same claim subset and metrics as scripts/evaluate_bm25.py.
Writes per-claim results to outputs/dense_train_results.csv.

Usage:
    python scripts/evaluate_dense.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_claims, load_corpus
from src.dense import DenseRetriever
from src.evaluation import (
    first_relevant_rank,
    mean_recall_at_k,
    mean_reciprocal_rank,
    summarize_ranks,
)

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "dense_train_results.csv"


def gold_doc_ids_from_claim(claim: dict) -> list[int]:
    """Gold evidence document IDs = keys of the evidence dictionary."""
    evidence = claim.get("evidence") or {}
    return [int(doc_id) for doc_id in evidence.keys()]


def main() -> None:
    print("Loading SciFact...")
    corpus = load_corpus()
    claims = load_claims("train")

    # Same subset as BM25: only claims with non-empty evidence
    eval_claims = [c for c in claims if c.get("evidence")]
    print(f"Corpus documents: {len(corpus)}")
    print(f"Training claims:  {len(claims)}")
    print(f"With evidence:    {len(eval_claims)}")

    print("\nBuilding dense retriever (encodes / loads cache)...")
    retriever = DenseRetriever(corpus)

    ranked_lists: list[list[int]] = []
    gold_lists: list[list[int]] = []
    best_ranks: list[int] = []
    rows: list[dict] = []

    print("Retrieving for each claim...")
    for i, claim in enumerate(eval_claims, start=1):
        claim_text = claim["claim"]
        gold_ids = gold_doc_ids_from_claim(claim)

        ranked = retriever.retrieve(claim_text, top_k=None)
        ranked_ids = [doc_id for doc_id, _score in ranked]

        best_rank = first_relevant_rank(ranked_ids, gold_ids)
        if best_rank is None:
            best_rank = len(ranked_ids)

        top1_doc_id, top1_score = ranked[0]

        ranked_lists.append(ranked_ids)
        gold_lists.append(gold_ids)
        best_ranks.append(best_rank)

        rows.append(
            {
                "claim_id": claim["id"],
                "claim": claim_text,
                "gold_doc_ids": " ".join(str(d) for d in gold_ids),
                "best_gold_rank": best_rank,
                "top1_doc_id": top1_doc_id,
                "top1_score": f"{top1_score:.6f}",
            }
        )

        if i % 50 == 0 or i == len(eval_claims):
            print(f"  {i}/{len(eval_claims)}")

    recall1 = mean_recall_at_k(ranked_lists, gold_lists, k=1)
    recall5 = mean_recall_at_k(ranked_lists, gold_lists, k=5)
    recall10 = mean_recall_at_k(ranked_lists, gold_lists, k=10)
    mrr = mean_reciprocal_rank(ranked_lists, gold_lists)
    rank_stats = summarize_ranks(best_ranks)

    print("\n" + "=" * 60)
    print("Dense evaluation (train claims with evidence)")
    print("Model: sentence-transformers/all-MiniLM-L6-v2")
    print("=" * 60)
    print(f"Evaluated claims:              {len(eval_claims)}")
    print(f"Recall@1:                      {recall1:.4f}")
    print(f"Recall@5:                      {recall5:.4f}")
    print(f"Recall@10:                     {recall10:.4f}")
    print(f"MRR:                           {mrr:.4f}")
    print(f"Avg rank (first relevant):     {rank_stats['avg_rank']:.2f}")
    print(f"Median rank (first relevant):  {rank_stats['median_rank']:.2f}")
    print("=" * 60)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "claim_id",
        "claim",
        "gold_doc_ids",
        "best_gold_rank",
        "top1_doc_id",
        "top1_score",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved per-claim results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
