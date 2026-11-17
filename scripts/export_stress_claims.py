"""
Export the first 100 SciFact dev claims (with evidence) for the paraphrase stress test.

Does NOT generate paraphrases. The paraphrased_claim column is left empty so we
can fill it manually later.

Usage:
    python scripts/export_stress_claims.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_claims

N_CLAIMS = 100
OUTPUT_CSV = PROJECT_ROOT / "data" / "stress_claims.csv"


def main() -> None:
    claims = load_claims("dev")
    with_evidence = [c for c in claims if c.get("evidence")]

    # Deterministic: keep file order, take the first N
    selected = with_evidence[:N_CLAIMS]

    if len(selected) < N_CLAIMS:
        print(
            f"Warning: only found {len(selected)} claims with evidence "
            f"(wanted {N_CLAIMS})."
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["claim_id", "original_claim", "paraphrased_claim"]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for claim in selected:
            writer.writerow(
                {
                    "claim_id": claim["id"],
                    "original_claim": claim["claim"],
                    "paraphrased_claim": "",
                }
            )

    print(f"Wrote {len(selected)} claims to {OUTPUT_CSV}")
    print("Fill the paraphrased_claim column before running evaluate_stress.py")


if __name__ == "__main__":
    main()
