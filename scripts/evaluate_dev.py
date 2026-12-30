"""
Evaluate BM25, Dense and Hybrid on SciFact development claims with evidence.

Prints a small comparison table and writes one CSV per retriever under outputs/.

Usage:
    python scripts/evaluate_dev.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Retriever
from src.data import load_claims, load_corpus
from src.dense import DenseRetriever
from src.evaluation import (
    first_relevant_rank,
    mean_hit_at_k,
    mean_document_recall_at_k,
    mean_reciprocal_rank,
    summarize_ranks,
)
from src.hybrid import HybridRetriever

OUTPUT_DIR = PROJECT_ROOT / "outputs"


def gold_doc_ids_from_claim(claim: dict) -> list[int]:
    evidence = claim.get("evidence") or {}
    return [int(doc_id) for doc_id in evidence.keys()]


def eval_rankings(
    name: str,
    ranked_lists: list[list[int]],
    gold_lists: list[list[int]],
    best_ranks: list[int],
) -> dict:
    """Compute the usual metrics for one retriever."""
    rank_stats = summarize_ranks(best_ranks)
    return {
        "name": name,
        "n": len(ranked_lists),
        "hit@1": mean_hit_at_k(ranked_lists, gold_lists, k=1),
        "recall@1": mean_document_recall_at_k(ranked_lists, gold_lists, k=1),
        "hit@5": mean_hit_at_k(ranked_lists, gold_lists, k=5),
        "recall@5": mean_document_recall_at_k(ranked_lists, gold_lists, k=5),
        "hit@10": mean_hit_at_k(ranked_lists, gold_lists, k=10),
        "recall@10": mean_document_recall_at_k(ranked_lists, gold_lists, k=10),
        "mrr": mean_reciprocal_rank(ranked_lists, gold_lists),
        "avg_rank": rank_stats["avg_rank"],
        "median_rank": rank_stats["median_rank"],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "claim_id",
        "claim",
        "gold_doc_ids",
        "best_gold_rank",
        "top1_doc_id",
        "top1_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def main() -> None:
    print("Loading SciFact...")
    corpus = load_corpus()
    claims = load_claims("dev")
    eval_claims = [c for c in claims if c.get("evidence")]

    print(f"Corpus documents: {len(corpus)}")
    print(f"Dev claims:       {len(claims)}")
    print(f"With evidence:    {len(eval_claims)}")

    print("\nBuilding retrievers...")
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus)
    hybrid = HybridRetriever(bm25, dense, alpha=0.5)

    # accumulate per-retriever results
    store = {
        "bm25": {"ranked": [], "gold": [], "ranks": [], "rows": []},
        "dense": {"ranked": [], "gold": [], "ranks": [], "rows": []},
        "hybrid": {"ranked": [], "gold": [], "ranks": [], "rows": []},
    }

    print("\nRetrieving on dev claims...")
    for i, claim in enumerate(eval_claims, start=1):
        claim_text = claim["claim"]
        gold_ids = gold_doc_ids_from_claim(claim)

        # score BM25 + dense once, then fuse (no double dense encode)
        bm25_ranked = bm25.retrieve(claim_text, top_k=None)
        dense_ranked = dense.retrieve(claim_text, top_k=None)
        hybrid_ranked = hybrid.fuse_rankings(bm25_ranked, dense_ranked)

        for key, ranked in (
            ("bm25", bm25_ranked),
            ("dense", dense_ranked),
            ("hybrid", hybrid_ranked),
        ):
            ranked_ids = [doc_id for doc_id, _ in ranked]
            best_rank = first_relevant_rank(ranked_ids, gold_ids)
            if best_rank is None:
                best_rank = len(ranked_ids)

            top1_doc_id, top1_score = ranked[0]

            store[key]["ranked"].append(ranked_ids)
            store[key]["gold"].append(gold_ids)
            store[key]["ranks"].append(best_rank)
            store[key]["rows"].append(
                {
                    "claim_id": claim["id"],
                    "claim": claim_text,
                    "gold_doc_ids": " ".join(str(d) for d in gold_ids),
                    "best_gold_rank": best_rank,
                    "top1_doc_id": top1_doc_id,
                    "top1_score": f"{top1_score:.6f}",
                }
            )

        if i % 25 == 0 or i == len(eval_claims):
            print(f"  {i}/{len(eval_claims)}")

    metrics = [
        eval_rankings(
            name.upper(),
            store[name]["ranked"],
            store[name]["gold"],
            store[name]["ranks"],
        )
        for name in ("bm25", "dense", "hybrid")
    ]

    print("\n" + "=" * 78)
    print(f"SciFact DEV comparison  (n={len(eval_claims)} claims with evidence)")
    print("Hybrid: alpha=0.5  (min-max normalized BM25 + dense)")
    print("=" * 78)
    columns = [
        "hit@1", "hit@5", "hit@10",
        "recall@1", "recall@5", "recall@10",
        "mrr", "avg_rank", "median_rank"
    ]

    print(f"{'Retriever':<10} " + " ".join(
        f"{col:>11}" for col in columns
    ))
    print("-" * 120)

    for m in metrics:
        print(f"{m['name']:<10} " + " ".join(
            f"{m[col]:11.4f}" for col in columns
        ))

    summary_path = OUTPUT_DIR / "retrieval_dev_metrics.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    print(f"Saved: {summary_path}")

    write_csv(OUTPUT_DIR / "bm25_dev_results.csv", store["bm25"]["rows"])
    write_csv(OUTPUT_DIR / "dense_dev_results.csv", store["dense"]["rows"])
    write_csv(OUTPUT_DIR / "hybrid_dev_results.csv", store["hybrid"]["rows"])


if __name__ == "__main__":
    main()
