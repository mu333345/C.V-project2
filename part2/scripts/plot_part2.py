"""Plots for the Part 2 report: image/pixel AUROC versus number of references.

    python scripts/plot_part2.py --summary results/part2_summary/summary.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def series(summary, key, objects):
    shots = sorted({int(k.split("-shot")[0]) for k in summary})
    per_cat = {o: [] for o in objects}
    mean, std = [], []
    for s in shots:
        seeds = [v for k, v in summary.items() if int(k.split("-shot")[0]) == s]
        for o in objects:
            vals = [sd[key][o] for sd in seeds]
            per_cat[o].append(float(np.mean(vals)))
        per_seed = [float(np.mean([sd[key][o] for o in objects])) for sd in seeds]
        mean.append(float(np.mean(per_seed)))
        std.append(float(np.std(per_seed)))
    return shots, per_cat, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/part2_summary/summary.json")
    ap.add_argument("--out", default="results/part2_summary/fig_auroc_vs_shots.png")
    args = ap.parse_args()

    with open(args.summary) as f:
        summary = json.load(f)
    objects = [o for o in CATEGORIES if any(o in v["image_auroc"] for v in summary.values())]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in zip(axes, ["image_auroc", "pixel_auroc"],
                              ["Image-level AUROC", "Pixel-level AUROC"]):
        shots, per_cat, mean, std = series(summary, key, objects)
        for o in objects:
            ax.plot(shots, per_cat[o], marker="o", lw=1.2, alpha=0.6, label=o)
        mean = np.array(mean)
        std = np.array(std)
        ax.errorbar(shots, mean, yerr=std, marker="s", color="black", lw=2.2,
                    capsize=4, label="mean over categories")
        ax.set_xlabel("number of normal references (shots)")
        ax.set_ylabel("AUROC (%)")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(shots)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle("AnomalyDINO (DINOv2 ViT-S/14, 448 px) on six VisA categories; "
                 "mean ± std over seeds 0,1,2", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=180)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
