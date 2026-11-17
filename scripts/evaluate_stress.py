"""
Paraphrase stress-test for BM25, Dense and Hybrid.

Reads data/stress_claims.csv (paraphrased_claim must be filled) and compares
retrieval on original vs paraphrased text using the same SciFact gold docs.

Usage:
    python scripts/evaluate_stress.py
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
from src.evaluation import mean_recall_at_k, mean_reciprocal_rank
from src.hybrid import HybridRetriever

STRESS_CSV = PROJECT_ROOT / "data" / "stress_claims.csv"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "stress_test_results.csv"
RETRIEVERS = ("bm25", "dense", "hybrid")


def load_stress_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run: python scripts/export_stress_claims.py"
        )

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"{path} is empty.")

    missing = [
        r.get("claim_id", "?")
        for r in rows
        if not (r.get("paraphrased_claim") or "").strip()
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} row(s) still have empty paraphrased_claim "
            f"(e.g. claim_id={missing[0]}). Fill the CSV first."
        )
    return rows


def gold_map_from_dev() -> dict[int, list[int]]:
    """claim_id -> gold evidence doc ids (from SciFact dev)."""
    out: dict[int, list[int]] = {}
    for claim in load_claims("dev"):
        evidence = claim.get("evidence") or {}
        if not evidence:
            continue
        out[int(claim["id"])] = [int(doc_id) for doc_id in evidence.keys()]
    return out


def metrics_for(
    ranked_lists: list[list[int]],
    gold_lists: list[list[int]],
) -> dict[str, float]:
    return {
        "recall@1": mean_recall_at_k(ranked_lists, gold_lists, k=1),
        "recall@5": mean_recall_at_k(ranked_lists, gold_lists, k=5),
        "recall@10": mean_recall_at_k(ranked_lists, gold_lists, k=10),
        "mrr": mean_reciprocal_rank(ranked_lists, gold_lists),
    }


def print_table(title: str, metrics: dict[str, dict[str, float]]) -> None:
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)
    print(f"{'Retriever':<10}  {'R@1':>7}  {'R@5':>7}  {'R@10':>7}  {'MRR':>7}")
    print("-" * 62)
    for name in RETRIEVERS:
        m = metrics[name]
        print(
            f"{name.upper():<10}  "
            f"{m['recall@1']:7.4f}  "
            f"{m['recall@5']:7.4f}  "
            f"{m['recall@10']:7.4f}  "
            f"{m['mrr']:7.4f}"
        )
    print("=" * 62)


def print_drop(
    original: dict[str, dict[str, float]],
    paraphrased: dict[str, dict[str, float]],
) -> None:
    print("\n" + "=" * 62)
    print("Drop (paraphrased - original)  [negative = worse on paraphrase]")
    print("=" * 62)
    print(f"{'Retriever':<10}  {'R@1':>7}  {'R@5':>7}  {'R@10':>7}  {'MRR':>7}")
    print("-" * 62)
    for name in RETRIEVERS:
        o, p = original[name], paraphrased[name]
        print(
            f"{name.upper():<10}  "
            f"{p['recall@1'] - o['recall@1']:+7.4f}  "
            f"{p['recall@5'] - o['recall@5']:+7.4f}  "
            f"{p['recall@10'] - o['recall@10']:+7.4f}  "
            f"{p['mrr'] - o['mrr']:+7.4f}"
        )
    print("=" * 62)


def main() -> None:
    stress_rows = load_stress_rows(STRESS_CSV)
    gold_by_id = gold_map_from_dev()

    # Attach gold ids; fail early if a claim is missing from SciFact
    items = []
    for row in stress_rows:
        claim_id = int(row["claim_id"])
        if claim_id not in gold_by_id:
            raise KeyError(
                f"claim_id {claim_id} not found in SciFact dev evidence claims."
            )
        items.append(
            {
                "claim_id": claim_id,
                "original_claim": row["original_claim"].strip(),
                "paraphrased_claim": row["paraphrased_claim"].strip(),
                "gold_ids": gold_by_id[claim_id],
            }
        )

    print(f"Loaded {len(items)} stress claims from {STRESS_CSV}")

    print("\nBuilding retrievers...")
    corpus = load_corpus()
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus)
    hybrid = HybridRetriever(bm25, dense, alpha=0.5)

    # ranked lists per (version, retriever)
    ranked: dict[str, dict[str, list[list[int]]]] = {
        "original": {r: [] for r in RETRIEVERS},
        "paraphrased": {r: [] for r in RETRIEVERS},
    }
    gold_lists: list[list[int]] = []
    detail_rows: list[dict] = []

    print("Retrieving...")
    for i, item in enumerate(items, start=1):
        gold_ids = item["gold_ids"]
        gold_lists.append(gold_ids)

        for version in ("original", "paraphrased"):
            query = item[f"{version}_claim"]
            bm25_ranked = bm25.retrieve(query, top_k=None)
            dense_ranked = dense.retrieve(query, top_k=None)
            hybrid_ranked = hybrid.fuse_rankings(bm25_ranked, dense_ranked)

            for name, ranking in (
                ("bm25", bm25_ranked),
                ("dense", dense_ranked),
                ("hybrid", hybrid_ranked),
            ):
                ranked_ids = [doc_id for doc_id, _ in ranking]
                ranked[version][name].append(ranked_ids)

                top1_doc_id, top1_score = ranking[0]
                detail_rows.append(
                    {
                        "claim_id": item["claim_id"],
                        "version": version,
                        "query": query,
                        "retriever": name,
                        "gold_doc_ids": " ".join(str(d) for d in gold_ids),
                        "top1_doc_id": top1_doc_id,
                        "top1_score": f"{top1_score:.6f}",
                        "hit@1": int(any(g in ranked_ids[:1] for g in gold_ids)),
                        "hit@5": int(any(g in ranked_ids[:5] for g in gold_ids)),
                        "hit@10": int(any(g in ranked_ids[:10] for g in gold_ids)),
                    }
                )

        if i % 25 == 0 or i == len(items):
            print(f"  {i}/{len(items)}")

    original_metrics = {
        name: metrics_for(ranked["original"][name], gold_lists) for name in RETRIEVERS
    }
    paraphrase_metrics = {
        name: metrics_for(ranked["paraphrased"][name], gold_lists)
        for name in RETRIEVERS
    }

    print_table("ORIGINAL claims", original_metrics)
    print_table("PARAPHRASED claims", paraphrase_metrics)
    print_drop(original_metrics, paraphrase_metrics)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "claim_id",
        "version",
        "query",
        "retriever",
        "gold_doc_ids",
        "top1_doc_id",
        "top1_score",
        "hit@1",
        "hit@5",
        "hit@10",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detail_rows)

    print(f"\nSaved detailed results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
