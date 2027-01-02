"""Generate report figures from the recorded aggregate experiment metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "paper" / "report_metrics.json").read_text(encoding="utf-8"))
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#263442", "axes.edgecolor": "#7e8d9c",
    "xtick.color": "#263442", "ytick.color": "#263442", "pdf.fonttype": 42,
})
colors = {"BM25": "#526779", "Dense": "#166f91", "Hybrid": "#13836c"}

def finish(fig, filename):
    fig.savefig(OUT / filename, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)

names = list(data["dev"])
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(4.3, 2.45), layout="constrained")
h = [data["dev"][n]["hit"][1] for n in names]
r = [data["dev"][n]["recall"][1] for n in names]
for b in (
    ax.bar(x - .18, h, .34, color="#166f91", label="Hit@5"),
    ax.bar(x + .18, r, .34, color="#a6c8c0", label="Recall@5")
):
    ax.bar_label(b, labels=[f"{v:.2f}" for v in b.datavalues], fontsize=8, padding=2)
ax.set_xticks(x, names)
ax.set_ylim(0, 1.15)
ax.set_yticks([0,.25,.5,.75,1])
ax.set_ylabel("Score")
ax.grid(axis="y", alpha=.18)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
finish(fig, "dev_retrieval.pdf")

fig, ax = plt.subplots(figsize=(4.35, 2.65), layout="constrained")
xx = np.arange(3)
for name in names:
    yy = data["stress"][name]["hit5"]
    ax.plot(xx, yy, marker="o", markersize=5, linewidth=1.9, label=name, color=colors[name])
    for i, v in enumerate(yy):
        offset = 6 if name != "BM25" else -11
        ax.annotate(f"{v:.2f}", (i,v), xytext=(0,offset), textcoords="offset points",
                    ha="center", fontsize=8, color=colors[name])
ax.set_xticks(xx, ["Original", "Initial\nparaphrase", "Reviewed\nparaphrase"])
ax.set_xlim(-.15, 2.15)
ax.set_ylim(.79, 1.025)
ax.set_yticks([.8,.85,.9,.95,1])
ax.set_ylabel("Hit@5")
ax.grid(axis="y", alpha=.22)
ax.legend(frameon=False, loc="lower center", ncol=3, fontsize=8)
finish(fig, "stress_comparison.pdf")

fig, ax = plt.subplots(figsize=(4.35, 3.12), layout="constrained")
names = list(data["verification"])
y = np.arange(len(names))
acc = [data["verification"][n]["accuracy"] for n in names]
f1 = [data["verification"][n]["macro_f1"] for n in names]
for b in (
    ax.barh(y - .18,acc,.33,label="Accuracy",color="#166f91"),
    ax.barh(y + .18,f1,.33,label="Macro-F1",color="#97bcb4")
):
    ax.bar_label(b, labels=[f"{v:.2f}" for v in b.datavalues], fontsize=8, padding=3)
ax.set_yticks(y, names)
ax.invert_yaxis()
ax.set_xlim(0,1.08)
ax.set_xticks([0,.25,.5,.75,1])
ax.set_xlabel("Score")
ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=2, fontsize=8)
finish(fig, "verifier_comparison.pdf")
print(f"Report figures written to {OUT}")
