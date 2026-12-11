"""One picture of every model family: the usual way vs the language model, three draws each, clean and shifted test images."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "zoo.png"
zoo = [json.loads(f.read_text()) for f in sorted((ROOT / "zoo").glob("*.json"))]
lin = json.loads((ROOT / "zoo_linear.json").read_text())  # from the cached linear runs
GD, AG, INK, INK3, GRID = "#c7851a", "#0e8a6e", "#18202b", "#7b8696", "#e3e9f0"

FAM = [("linear", "Linear weights\n(usual way: gradient descent)"), ("proto", "Kernel machine, SVM-like\n(usual way: SVM solver)"),
       ("cbm", "Concept network\n(usual way: gradient descent)"),
       ("cbm_plan", "Concept network + planner"), ("cbm_plancheck", "Concept network + planner\n+ concept check")]


def pairs(fam, task, metric):
    out = []
    for s in (0, 1, 2):
        if fam == "linear":
            r, i = lin[f"{task}:{s}"], 0 if metric == "test" else 1
            out.append((r["gd"][i], r["agent"][i], r["first"][i]))
            continue
        r = next((z for z in zoo if z["kind"] == fam and z["task"] == task and z["seed"] == s), None)
        if r:
            base = r["baselines"]["svm_rbf" if fam == "proto" else "cnn_gd"][metric]
            out.append((base, r["agent"]["final"][metric], r["agent"]["first"][metric]))
    return out


plt.rcParams.update({"font.family": "sans-serif", "font.size": 10.5, "axes.edgecolor": "#b9c4d1"})
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), sharex=True)
for ci, (metric, mt) in enumerate((("test", "Test images as they are"), ("shift", "Test images moved one pixel"))):
    for ri, (task, tt) in enumerate((("digits", "Digits 3, 5, 8"), ("letters", "Letters a, b, c, d"))):
        ax = axes[ri, ci]
        for fi, (fam, label) in enumerate(FAM):
            ps = pairs(fam, task, metric)
            for di, (u, a, f1) in enumerate(ps):
                y = fi + (di - 1) * 0.2
                ax.plot([u, a], [y, y], color="#c8d2de", lw=2.5, zorder=1)
                ax.scatter([u], [y], s=46, color=GD, zorder=3)
                ax.scatter([f1], [y], s=40, facecolor="white", edgecolor=AG, lw=1.6, zorder=2)
                ax.scatter([a], [y], s=46, color=AG, zorder=4)
            if not ps:
                ax.text(0.505, fi, "not measured", va="center", color=INK3, fontsize=9)
        ax.set_yticks(range(len(FAM)))
        ax.set_yticklabels([l for _, l in FAM] if ci == 0 else [], fontsize=9.5, color=INK)
        ax.set_ylim(len(FAM) - 0.45, -0.55)
        ax.set_xlim(0.35, 1.0)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{tt}: {mt.lower()}", loc="left", fontsize=11, color=INK, fontweight="bold")
axes[1, 0].set_xlabel("fraction of test images right", color=INK3)
axes[1, 1].set_xlabel("fraction right, averaged over four one-pixel shifts", color=INK3)
h = [plt.Line2D([], [], marker="o", ls="", color=GD, label="the usual way"),
     plt.Line2D([], [], marker="o", ls="", mfc="white", mec=AG, label="language model, first reply"),
     plt.Line2D([], [], marker="o", ls="", color=AG, label="language model, handed in")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0))
fig.text(0.01, 0.005, "Three examples per class. Each line is one random draw of training images; three draws per model.", color=INK3, fontsize=9)
plt.tight_layout(rect=(0, 0.02, 1, 0.95))
plt.savefig(OUT, dpi=170)
print("wrote", OUT)
