"""
First BM25 smoke test on SciFact.

Loads the corpus, takes training claim id 2, retrieves over all documents
and prints the top 10 + the rank of the gold evidence document.

Usage:
    python scripts/test_bm25.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Retriever
from src.data import load_claims, load_corpus


CLAIM_ID = 2
TOP_K = 10


def main() -> None:
    claims = load_claims("train")
    corpus = load_corpus()

    claim = next((c for c in claims if c["id"] == CLAIM_ID), None)
    if claim is None:
        print(f"Claim id {CLAIM_ID} not found in training set.")
        return

    # Gold evidence doc ids are the keys of the evidence dict
    gold_ids = [int(doc_id) for doc_id in (claim.get("evidence") or {})]
    if not gold_ids:
        print(f"Claim {CLAIM_ID} has no gold evidence documents.")
        return

    print(f"Corpus size: {len(corpus)} documents")
    print(f"Building BM25 index...")
    retriever = BM25Retriever(corpus)

    claim_text = claim["claim"]
    print("\n" + "=" * 60)
    print(f"Claim id: {claim['id']}")
    print(f"Claim:    {claim_text}")
    print(f"Gold evidence document ID(s): {gold_ids}")
    print("=" * 60)

    # Rank all docs once so we can report top-k and gold rank cheaply
    all_ranked = retriever.retrieve(claim_text, top_k=None)
    top = all_ranked[:TOP_K]

    # doc_id -> title for printing
    titles = {doc["doc_id"]: doc.get("title", "") for doc in corpus}

    print(f"\nTop {TOP_K} retrieved documents:")
    print(f"{'rank':>4}  {'doc_id':>10}  {'score':>10}  title")
    print("-" * 80)
    for rank, (doc_id, score) in enumerate(top, start=1):
        title = titles.get(doc_id, "")
        print(f"{rank:4d}  {doc_id:10d}  {score:10.4f}  {title}")

    # Rank of each gold document (even if outside top 10)
    print("\nGold document rank(s):")
    rank_by_id = {doc_id: i for i, (doc_id, _) in enumerate(all_ranked, start=1)}
    score_by_id = {doc_id: score for doc_id, score in all_ranked}

    for gold_id in gold_ids:
        rank = rank_by_id.get(gold_id)
        if rank is None:
            print(f"  doc {gold_id}: NOT FOUND in corpus")
        else:
            score = score_by_id[gold_id]
            in_top = "yes" if rank <= TOP_K else "no (outside top 10)"
            print(f"  doc {gold_id}: rank {rank} / {len(corpus)}  "
                  f"(score={score:.4f}, in top {TOP_K}: {in_top})")


if __name__ == "__main__":
    main()
