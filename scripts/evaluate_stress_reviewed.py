"""Re-run the same stress test using the post-hoc reviewed paraphrases."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import evaluate_stress as experiment


def main():
    experiment.STRESS_CSV = ROOT / "data" / "stress_claims_reviewed.csv"
    experiment.OUTPUT_CSV = ROOT / "outputs" / "stress_test_reviewed_results.csv"
    experiment.main()


if __name__ == "__main__":
    main()
