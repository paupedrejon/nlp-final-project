"""
Final experimental analysis for the SciFact project.

Reads existing result CSVs only (no model re-runs), prints error analyses,
writes three figures and outputs/final_metrics.json.

Usage:
    python scripts/final_analysis.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "outputs"
FIG = OUT / "figures"

RETRIEVERS = ["bm25", "dense", "hybrid"]
LABELS = ["SUPPORT", "CONTRADICT", "NEUTRAL"]
GOLD_LABELS = ["SUPPORT", "CONTRADICT"]
PRED_LABELS = ["SUPPORT", "CONTRADICT", "NEUTRAL"]


# ---------------------------------------------------------------------------
# Metrics from existing CSVs
# ---------------------------------------------------------------------------

def retrieval_metrics_from_dev(csv_path: Path) -> dict[str, float]:
    """Compute R@1/5/10 and MRR from best_gold_rank column."""
    df = pd.read_csv(csv_path)
    ranks = df["best_gold_rank"].astype(float)
    return {
        "recall@1": float((ranks <= 1).mean()),
        "recall@5": float((ranks <= 5).mean()),
        "recall@10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "n": int(len(df)),
    }


def stress_r5_by_retriever(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Recall@5 for original / paraphrased, per retriever."""
    out: dict[str, dict[str, float]] = {}
    for retriever in RETRIEVERS:
        sub = df[df["retriever"] == retriever]
        out[retriever] = {}
        for version in ("original", "paraphrased"):
            hits = sub.loc[sub["version"] == version, "hit@5"]
            out[retriever][version] = float(hits.mean())
    return out


# ---------------------------------------------------------------------------
# 1) Retrieval error analysis (stress, Recall@5)
# ---------------------------------------------------------------------------

def hit_transitions(df: pd.DataFrame, retriever: str) -> dict[str, list[int]]:
    """
    Compare original vs paraphrased hit@5 for one retriever.
    Returns claim_id lists for hit->hit, hit->miss, miss->hit, miss->miss.
    """
    sub = df[df["retriever"] == retriever]
    orig = sub[sub["version"] == "original"].set_index("claim_id")["hit@5"]
    para = sub[sub["version"] == "paraphrased"].set_index("claim_id")["hit@5"]
    common = orig.index.intersection(para.index)

    buckets = {
        "hit_hit": [],
        "hit_miss": [],
        "miss_hit": [],
        "miss_miss": [],
    }
    for cid in sorted(common):
        o, p = int(orig.loc[cid]), int(para.loc[cid])
        if o == 1 and p == 1:
            buckets["hit_hit"].append(int(cid))
        elif o == 1 and p == 0:
            buckets["hit_miss"].append(int(cid))
        elif o == 0 and p == 1:
            buckets["miss_hit"].append(int(cid))
        else:
            buckets["miss_miss"].append(int(cid))
    return buckets


def paraphrased_complementarity(df: pd.DataFrame) -> dict[str, list[int]]:
    """Complementary / hybrid-rescue cases on paraphrased claims at @5."""
    para = df[df["version"] == "paraphrased"]
    piv = para.pivot_table(index="claim_id", columns="retriever", values="hit@5")

    bm25_miss_dense_hit = []
    dense_miss_bm25_hit = []
    both_miss_hybrid_hit = []

    for cid, row in piv.iterrows():
        b, d, h = int(row["bm25"]), int(row["dense"]), int(row["hybrid"])
        if b == 0 and d == 1:
            bm25_miss_dense_hit.append(int(cid))
        if d == 0 and b == 1:
            dense_miss_bm25_hit.append(int(cid))
        if b == 0 and d == 0 and h == 1:
            both_miss_hybrid_hit.append(int(cid))

    return {
        "bm25_miss_dense_hit": sorted(bm25_miss_dense_hit),
        "dense_miss_bm25_hit": sorted(dense_miss_bm25_hit),
        "both_miss_hybrid_hit": sorted(both_miss_hybrid_hit),
    }


def few_ids(ids: list[int], n: int = 5) -> str:
    if not ids:
        return "(none)"
    shown = ", ".join(str(x) for x in ids[:n])
    if len(ids) > n:
        shown += f", ... (+{len(ids) - n} more)"
    return shown


# ---------------------------------------------------------------------------
# 2) Verification error analysis
# ---------------------------------------------------------------------------

def verifier_confusion(df: pd.DataFrame) -> dict:
    matrix = pd.crosstab(
        df["gold_label"],
        df["predicted_label"],
        rownames=["gold"],
        colnames=["pred"],
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)

    def cell(g: str, p: str) -> int:
        return int(matrix.loc[g, p]) if g in matrix.index and p in matrix.columns else 0

    return {
        "matrix": {g: {p: cell(g, p) for p in LABELS} for g in LABELS},
        "support_to_neutral": cell("SUPPORT", "NEUTRAL"),
        "contradict_to_neutral": cell("CONTRADICT", "NEUTRAL"),
        "support_to_contradict": cell("SUPPORT", "CONTRADICT"),
        "contradict_to_support": cell("CONTRADICT", "SUPPORT"),
        "n": int(len(df)),
        "accuracy": float(df["correct"].mean()) if "correct" in df.columns else None,
    }


# ---------------------------------------------------------------------------
# 3) Figures
# ---------------------------------------------------------------------------

def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def fig1_dev_retrieval(dev_metrics: dict[str, dict[str, float]], path: Path) -> None:
    metrics = ["recall@1", "recall@5", "recall@10", "mrr"]
    labels = ["Recall@1", "Recall@5", "Recall@10", "MRR"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, retriever in enumerate(RETRIEVERS):
        vals = [dev_metrics[retriever][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=retriever.upper())
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("SciFact DEV — retrieval performance")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig2_paraphrase(r5: dict[str, dict[str, float]], path: Path) -> None:
    x = np.arange(len(RETRIEVERS))
    width = 0.35
    orig = [r5[r]["original"] for r in RETRIEVERS]
    para = [r5[r]["paraphrased"] for r in RETRIEVERS]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    b1 = ax.bar(x - width / 2, orig, width, label="Original")
    b2 = ax.bar(x + width / 2, para, width, label="Paraphrased")

    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([r.upper() for r in RETRIEVERS])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall@5")
    ax.set_title("Paraphrase robustness (stress test, n=100)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig3_confusion(conf: dict, path: Path) -> None:
    # 2x3: gold has no NEUTRAL class in SciFact evidence annotations
    mat = np.array(
        [[conf["matrix"][g][p] for p in PRED_LABELS] for g in GOLD_LABELS],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(PRED_LABELS)))
    ax.set_yticks(range(len(GOLD_LABELS)))
    ax.set_xticklabels(PRED_LABELS)
    ax.set_yticklabels(GOLD_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title("Verifier confusion matrix (DEV)")

    thresh = mat.max() / 2 if mat.max() > 0 else 0
    for i in range(len(GOLD_LABELS)):
        for j in range(len(PRED_LABELS)):
            ax.text(
                j,
                i,
                str(int(mat[i, j])),
                ha="center",
                va="center",
                color="white" if mat[i, j] > thresh else "black",
                fontsize=12,
            )

    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    setup_style()
    FIG.mkdir(parents=True, exist_ok=True)

    bm25_dev = OUT / "bm25_dev_results.csv"
    dense_dev = OUT / "dense_dev_results.csv"
    hybrid_dev = OUT / "hybrid_dev_results.csv"
    stress_path = OUT / "stress_test_results.csv"
    verifier_path = OUT / "verifier_dev_results.csv"

    for p in (bm25_dev, dense_dev, hybrid_dev, stress_path, verifier_path):
        if not p.is_file():
            print(f"Missing required file: {p}", file=sys.stderr)
            raise SystemExit(1)

    # --- aggregate metrics ---
    dev_metrics = {
        "bm25": retrieval_metrics_from_dev(bm25_dev),
        "dense": retrieval_metrics_from_dev(dense_dev),
        "hybrid": retrieval_metrics_from_dev(hybrid_dev),
    }

    stress = pd.read_csv(stress_path)
    r5 = stress_r5_by_retriever(stress)

    verifier = pd.read_csv(verifier_path)
    conf = verifier_confusion(verifier)

    transitions = {r: hit_transitions(stress, r) for r in RETRIEVERS}
    complementarity = paraphrased_complementarity(stress)

    # ========================= PRINT =========================
    print("=" * 72)
    print("FINAL ANALYSIS (existing result files only)")
    print("=" * 72)

    print("\n--- Dev retrieval metrics ---")
    print(f"{'Retriever':<10} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'MRR':>7} {'n':>5}")
    for r in RETRIEVERS:
        m = dev_metrics[r]
        print(
            f"{r.upper():<10} {m['recall@1']:7.4f} {m['recall@5']:7.4f} "
            f"{m['recall@10']:7.4f} {m['mrr']:7.4f} {m['n']:5d}"
        )

    print("\n--- Stress Recall@5 ---")
    print(f"{'Retriever':<10} {'Original':>10} {'Paraphrased':>12} {'Drop':>8}")
    for r in RETRIEVERS:
        o, p = r5[r]["original"], r5[r]["paraphrased"]
        print(f"{r.upper():<10} {o:10.4f} {p:12.4f} {p - o:+8.4f}")

    print("\n" + "=" * 72)
    print("1) RETRIEVAL ERROR ANALYSIS (stress, Recall@5)")
    print("=" * 72)

    for r in RETRIEVERS:
        t = transitions[r]
        print(f"\n[{r.upper()}]")
        print(f"  hit  -> hit : {len(t['hit_hit']):3d}   e.g. {few_ids(t['hit_hit'])}")
        print(f"  hit  -> miss: {len(t['hit_miss']):3d}   e.g. {few_ids(t['hit_miss'])}")
        print(f"  miss -> hit : {len(t['miss_hit']):3d}   e.g. {few_ids(t['miss_hit'])}")
        print(f"  miss -> miss: {len(t['miss_miss']):3d}   e.g. {few_ids(t['miss_miss'])}")

    print("\n[Paraphrased complementarity @5]")
    c = complementarity
    print(
        f"  BM25 miss, Dense hit : {len(c['bm25_miss_dense_hit']):3d}   "
        f"e.g. {few_ids(c['bm25_miss_dense_hit'])}"
    )
    print(
        f"  Dense miss, BM25 hit : {len(c['dense_miss_bm25_hit']):3d}   "
        f"e.g. {few_ids(c['dense_miss_bm25_hit'])}"
    )
    print(
        f"  Both miss, Hybrid hit: {len(c['both_miss_hybrid_hit']):3d}   "
        f"e.g. {few_ids(c['both_miss_hybrid_hit'])}"
    )

    print("\n" + "=" * 72)
    print("2) VERIFICATION ERROR ANALYSIS")
    print("=" * 72)
    print(f"n examples: {conf['n']}")
    if conf["accuracy"] is not None:
        print(f"accuracy:  {conf['accuracy']:.4f}")
    print("\nConfusion matrix (rows=gold, cols=predicted):")
    header = f"{'':12}" + "".join(f"{p:>12}" for p in LABELS)
    print(header)
    for g in LABELS:
        row = f"{g:12}" + "".join(f"{conf['matrix'][g][p]:12d}" for p in LABELS)
        print(row)

    print("\nKey confusions:")
    print(f"  SUPPORT    -> NEUTRAL   : {conf['support_to_neutral']}")
    print(f"  CONTRADICT -> NEUTRAL   : {conf['contradict_to_neutral']}")
    print(f"  SUPPORT    -> CONTRADICT: {conf['support_to_contradict']}")
    print(f"  CONTRADICT -> SUPPORT   : {conf['contradict_to_support']}")

    # ========================= FIGURES =========================
    p1 = FIG / "01_dev_retrieval.png"
    p2 = FIG / "02_paraphrase_robustness.png"
    p3 = FIG / "03_verifier_confusion.png"

    fig1_dev_retrieval(dev_metrics, p1)
    fig2_paraphrase(r5, p2)
    fig3_confusion(conf, p3)

    print("\n" + "=" * 72)
    print("3) FIGURES")
    print("=" * 72)
    print(f"  {p1}")
    print(f"  {p2}")
    print(f"  {p3}")

    # ========================= JSON =========================
    summary = {
        "dev_retrieval": dev_metrics,
        "stress_recall@5": r5,
        "stress_transitions_r@5": {
            r: {k: {"count": len(v), "claim_ids": v} for k, v in transitions[r].items()}
            for r in RETRIEVERS
        },
        "paraphrased_complementarity_r@5": {
            k: {"count": len(v), "claim_ids": v} for k, v in complementarity.items()
        },
        "verifier": conf,
        "figures": [
            str(p1.relative_to(PROJECT_ROOT)),
            str(p2.relative_to(PROJECT_ROOT)),
            str(p3.relative_to(PROJECT_ROOT)),
        ],
    }

    json_path = OUT / "final_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary: {json_path}")


if __name__ == "__main__":
    main()
