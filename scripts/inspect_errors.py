"""Inspect representative retrieval and verification errors."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_corpus


def read_csv(name):
    with (ROOT / "outputs" / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


corpus = {str(d["doc_id"]): d["title"] for d in load_corpus()}
stress = read_csv("stress_test_results.csv")
verifier = read_csv("verifier_comparison.csv")

groups = {}

for row in stress:
    if row["version"] == "paraphrased":
        groups.setdefault(int(row["claim_id"]), {})[
            row["retriever"]
        ] = row

originals = {
    int(r["claim_id"]): r["query"]
    for r in stress if r["version"] == "original"
}


def hit(group, name):
    return int(group[name]["hit@5"])


conditions = {
    "BM25 miss, Dense hit":
        lambda g: not hit(g, "bm25") and hit(g, "dense"),

    "Dense miss, BM25 hit":
        lambda g: not hit(g, "dense") and hit(g, "bm25"),

    "Hybrid miss":
        lambda g: not hit(g, "hybrid"),
}

for category, condition in conditions.items():
    print("\n" + "=" * 70)
    print(category)

    selected = [
        (cid, g) for cid, g in sorted(groups.items())
        if condition(g)
    ][:2]

    for cid, g in selected:
        row = g["bm25"]

        print(f"\nClaim {cid}")
        print("Original:", originals[cid])
        print("Paraphrase:", row["query"])

        for doc_id in row["gold_doc_ids"].split():
            print("Gold title:", corpus.get(doc_id, doc_id))

        for model in ("bm25", "dense", "hybrid"):
            r = g[model]
            print(
                model, "Hit@5:", r["hit@5"],
                "| Top1:", corpus.get(r["top1_doc_id"])
            )


print("\n" + "=" * 70)
print("VERIFICATION ERRORS: BASE BINARY")

base = sorted(
    [r for r in verifier if r["model"].endswith("-base")],
    key=lambda r: int(r["claim_id"])
)

for gold in ("SUPPORT", "CONTRADICT"):
    candidates = [
        r for r in base
        if r["gold_label"] == gold
        and r["binary_prediction"] != gold
    ]

    for r in candidates[:1]:
        print("\nClaim:", r["claim"])
        print("Evidence:", r["evidence_text"])
        print("Gold:", r["gold_label"])
        print("Normal prediction:", r["normal_prediction"])
        print("Binary prediction:", r["binary_prediction"])


print("\nNEUTRAL PREDICTION RECOVERED BY BINARY MODE")

recovered = [
    r for r in base
    if r["normal_prediction"] == "NEUTRAL"
    and r["binary_prediction"] == r["gold_label"]
]

for r in recovered[:1]:
    print("\nClaim:", r["claim"])
    print("Evidence:", r["evidence_text"])
    print("Gold:", r["gold_label"])
    print("Binary prediction:", r["binary_prediction"])
