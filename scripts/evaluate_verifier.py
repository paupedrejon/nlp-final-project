"""
Evaluate the pretrained NLI verifier on SciFact DEV gold evidence.

Uses only gold evidence sentences (no retrieval). Each evidence annotation
is one example: SUPPORT or CONTRADICT.

Usage:
    python scripts/evaluate_verifier.py
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_claims, load_corpus
from src.verifier import NLIVerifier

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "verifier_dev_results.csv"
LABELS_BINARY = ["SUPPORT", "CONTRADICT"]


def build_examples(claims: list[dict], corpus: list[dict]) -> list[dict]:
    """
    Build one example per non-empty evidence annotation on DEV.

    premise  = gold evidence sentences concatenated (original order)
    hypothesis = claim text
    gold_label = SUPPORT or CONTRADICT
    """
    docs_by_id = {doc["doc_id"]: doc for doc in corpus}
    examples: list[dict] = []

    for claim in claims:
        evidence = claim.get("evidence") or {}
        if not evidence:
            continue

        claim_text = claim["claim"]
        claim_id = claim["id"]

        for doc_id_str, annotations in evidence.items():
            doc_id = int(doc_id_str)
            doc = docs_by_id.get(doc_id)
            if doc is None:
                print(f"[!] missing doc {doc_id} for claim {claim_id}")
                continue

            abstract = doc.get("abstract") or []

            for ann in annotations:
                gold_label = ann.get("label")
                sent_ids = ann.get("sentences") or []
                if gold_label not in LABELS_BINARY:
                    continue

                # keep original sentence order as stored in the annotation
                evidence_sents = []
                for idx in sent_ids:
                    if 0 <= idx < len(abstract):
                        evidence_sents.append(abstract[idx])

                if not evidence_sents:
                    continue

                examples.append(
                    {
                        "claim_id": claim_id,
                        "doc_id": doc_id,
                        "claim": claim_text,
                        "evidence_text": " ".join(evidence_sents),
                        "gold_label": gold_label,
                    }
                )

    return examples


def f1_for_label(golds: list[str], preds: list[str], label: str) -> float:
    tp = fp = fn = 0
    for g, p in zip(golds, preds):
        if p == label and g == label:
            tp += 1
        elif p == label and g != label:
            fp += 1
        elif p != label and g == label:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def confusion_matrix(golds: list[str], preds: list[str]) -> dict[str, Counter]:
    """Rows = gold (SUPPORT/CONTRADICT), cols include NEUTRAL predictions."""
    matrix: dict[str, Counter] = {lab: Counter() for lab in LABELS_BINARY}
    for g, p in zip(golds, preds):
        matrix[g][p] += 1
    return matrix


def print_confusion(matrix: dict[str, Counter]) -> None:
    pred_labels = ["SUPPORT", "CONTRADICT", "NEUTRAL"]
    print("\nConfusion matrix (rows=gold, cols=predicted):")
    print(f"{'':12} " + " ".join(f"{p:>12}" for p in pred_labels))
    for gold in LABELS_BINARY:
        cells = [matrix[gold][p] for p in pred_labels]
        print(f"{gold:12} " + " ".join(f"{n:12d}" for n in cells))


def main() -> None:
    print("Loading SciFact DEV...")
    corpus = load_corpus()
    claims = load_claims("dev")
    examples = build_examples(claims, corpus)

    print(f"DEV claims:              {len(claims)}")
    print(f"Verification examples:   {len(examples)}")

    gold_dist = Counter(ex["gold_label"] for ex in examples)
    print("Label distribution (gold):")
    for lab in LABELS_BINARY:
        print(f"  {lab}: {gold_dist[lab]}")

    verifier = NLIVerifier()

    pairs = [(ex["evidence_text"], ex["claim"]) for ex in examples]
    print("\nRunning NLI predictions...")
    preds = verifier.predict_many(pairs)

    golds = [ex["gold_label"] for ex in examples]
    correct_flags = [int(g == p) for g, p in zip(golds, preds)]

    accuracy = sum(correct_flags) / len(examples) if examples else 0.0
    f1_support = f1_for_label(golds, preds, "SUPPORT")
    f1_contradict = f1_for_label(golds, preds, "CONTRADICT")
    macro_f1 = (f1_support + f1_contradict) / 2.0

    pred_dist = Counter(preds)
    n_neutral = pred_dist.get("NEUTRAL", 0)
    matrix = confusion_matrix(golds, preds)

    print("\n" + "=" * 60)
    print("Verifier evaluation (DEV, gold evidence only)")
    print("Model: cross-encoder/nli-deberta-v3-small")
    print("=" * 60)
    print(f"Examples:              {len(examples)}")
    print(f"Gold SUPPORT:          {gold_dist['SUPPORT']}")
    print(f"Gold CONTRADICT:       {gold_dist['CONTRADICT']}")
    print(f"Accuracy:              {accuracy:.4f}")
    print(f"F1 SUPPORT:            {f1_support:.4f}")
    print(f"F1 CONTRADICT:         {f1_contradict:.4f}")
    print(f"Macro-F1 (S+C):        {macro_f1:.4f}")
    print(f"NEUTRAL predictions:   {n_neutral}")
    print_confusion(matrix)
    print("=" * 60)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "claim_id",
                "doc_id",
                "claim",
                "evidence_text",
                "gold_label",
                "predicted_label",
                "correct",
            ],
        )
        writer.writeheader()
        for ex, pred, correct in zip(examples, preds, correct_flags):
            writer.writerow(
                {
                    "claim_id": ex["claim_id"],
                    "doc_id": ex["doc_id"],
                    "claim": ex["claim"],
                    "evidence_text": ex["evidence_text"],
                    "gold_label": ex["gold_label"],
                    "predicted_label": pred,
                    "correct": correct,
                }
            )

    print(f"\nSaved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
