"""Compare pretrained NLI models on SciFact DEV gold evidence."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_corpus, load_claims
from src.verifier import NLIVerifier
from scripts.evaluate_verifier import build_examples, f1_for_label

MODELS = [
    "cross-encoder/nli-deberta-v3-small",
    "cross-encoder/nli-deberta-v3-base",
]

LABEL_MAP = {
    "entailment": "SUPPORT",
    "contradiction": "CONTRADICT",
    "neutral": "NEUTRAL",
}


def evaluate(name, golds, predictions):
    accuracy = sum(
        g == p for g, p in zip(golds, predictions)
    ) / len(golds)

    f1_s = f1_for_label(golds, predictions, "SUPPORT")
    f1_c = f1_for_label(golds, predictions, "CONTRADICT")
    macro_f1 = (f1_s + f1_c) / 2

    print(
        f"{name:<25} {accuracy:>8.4f} "
        f"{macro_f1:>8.4f} "
        f"{predictions.count('NEUTRAL'):>8}"
    )


def main():
    examples = build_examples(load_claims("dev"), load_corpus())
    golds = [ex["gold_label"] for ex in examples]
    pairs = [(ex["evidence_text"], ex["claim"]) for ex in examples]

    print(f"Evaluation examples: {len(examples)}")
    results = [("Always SUPPORT", ["SUPPORT"] * len(examples))]
    detail = []

    for model_name in MODELS:
        verifier = NLIVerifier(model_name)

        mapping = {
            int(i): LABEL_MAP[label.lower()]
            for i, label in verifier.model.model.config.id2label.items()
        }

        binary_indices = [
            i for i in mapping if mapping[i] != "NEUTRAL"
        ]

        scores = verifier.model.predict(
            pairs, batch_size=8, show_progress_bar=True
        )

        assert len(scores) == len(examples)

        normal = []
        binary = []

        for ex, row in zip(examples, scores):
            normal_pred = mapping[int(row.argmax())]
            binary_pred = mapping[
                max(binary_indices, key=lambda i: row[i])
            ]

            normal.append(normal_pred)
            binary.append(binary_pred)

            detail.append({
                **ex,
                "model": model_name,
                "normal_prediction": normal_pred,
                "binary_prediction": binary_pred,
            })

        short_name = model_name.split("-")[-1]
        results.append((short_name + " normal", normal))
        results.append((short_name + " binary", binary))

        del verifier

    print("\nVERIFIER COMPARISON")
    print("-" * 60)
    print(f"{'Method':<25} {'Accuracy':>8} {'Macro-F1':>8} {'Neutral':>8}")
    print("-" * 60)

    for name, predictions in results:
        evaluate(name, golds, predictions)

    output = ROOT / "outputs" / "verifier_comparison.csv"
    output.parent.mkdir(exist_ok=True, parents=True)

    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
