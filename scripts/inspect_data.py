"""
Quick look at the SciFact data format.

Finds the first training claim with non-empty evidence and prints
the claim, its evidence object, and the related corpus abstract(s).

Usage:
    python scripts/inspect_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow importing from src/ when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_claims, load_corpus


def main() -> None:
    claims = load_claims("train")
    print(f"Loaded {len(claims)} training claims.")

    # First claim that actually has evidence annotations
    claim = None
    for c in claims:
        if c.get("evidence"):
            claim = c
            break

    if claim is None:
        print("No training claim with non-empty evidence found.")
        return

    evidence = claim["evidence"]

    print("\n" + "=" * 60)
    print("CLAIM WITH EVIDENCE")
    print("=" * 60)
    print(f"claim id:        {claim.get('id')}")
    print(f"claim text:      {claim.get('claim')}")
    print(f"cited_doc_ids:   {claim.get('cited_doc_ids')}")
    print("\nfull evidence object (as stored in SciFact):")
    print(json.dumps(evidence, indent=2))

    corpus = load_corpus()
    docs_by_id = {doc["doc_id"]: doc for doc in corpus}
    print(f"\nLoaded {len(corpus)} corpus documents.")

    print("\n" + "=" * 60)
    print("EVIDENCE DOCUMENTS FROM CORPUS")
    print("=" * 60)

    for doc_id_str, annotations in evidence.items():
        try:
            doc_id = int(doc_id_str)
        except (TypeError, ValueError):
            print(f"\n[!] Could not parse document id: {doc_id_str!r}")
            continue

        # Collect all sentence indices marked as evidence for this doc
        evidence_indices = set()
        labels = []
        for ann in annotations:
            labels.append(ann.get("label"))
            for idx in ann.get("sentences") or []:
                evidence_indices.add(idx)

        print(f"\n--- Document {doc_id} ---")
        print(f"evidence label(s): {labels}")
        print(f"evidence sentence indices: {sorted(evidence_indices)}")

        doc = docs_by_id.get(doc_id)
        if doc is None:
            print("[!] Document not found in corpus.")
            continue

        print(f"title: {doc.get('title')}")
        abstract = doc.get("abstract") or []
        print(f"abstract ({len(abstract)} sentences):")
        for i, sentence in enumerate(abstract):
            marker = "  <-- EVIDENCE" if i in evidence_indices else ""
            print(f"  [{i}] {sentence}{marker}")


if __name__ == "__main__":
    main()
