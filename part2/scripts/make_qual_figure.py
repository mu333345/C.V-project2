"""Qualitative figure for Part 2: input, ground-truth mask, predicted anomaly heatmap.

Builds a 6x3 grid (one row per VisA category) from the stored patch-distance maps of a single
configuration, e.g. the 8-shot seed 0 run:

    python scripts/make_qual_figure.py --shot 8 --seed 0 --out results/part2_summary/fig_qualitative.png
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def pick_example(maps_dir, data_root, obj):
    bad_dir = os.path.join(data_root, obj, "test", "bad")
    best = None
    for name in sorted(os.listdir(bad_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        npy = os.path.join(maps_dir, "bad", stem + ".npy")
        gt_path = os.path.join(data_root, obj, "ground_truth", "bad", stem + ".png")
        if not (os.path.exists(npy) and os.path.exists(gt_path)):
            continue
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        frac = float((gt > 0).mean())
        # prefer clearly visible defects (0.5%-8% of the image) for a readable figure
        score = abs(np.log(max(frac, 1e-6)) - np.log(0.02))
        if best is None or score < best[0]:
            best = (score, stem, name, gt_path, npy)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_VisA/dinov2_vits14_448")
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--shot", default="8")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--out", default="results/part2_summary/fig_qualitative.png")
    args = ap.parse_args()

    maps_root = os.path.join(args.results, f"{args.shot}-shot_preprocess=agnostic",
                             "anomaly_maps", f"seed={args.seed}")
    fig, axes = plt.subplots(len(CATEGORIES), 3, figsize=(9, 2.6 * len(CATEGORIES)))
    for row, obj in enumerate(CATEGORIES):
        ex = pick_example(os.path.join(maps_root, obj, "test"), args.data_root, obj)
        if ex is None:
            continue
        _, stem, name, gt_path, npy = ex
        img = cv2.cvtColor(cv2.imread(os.path.join(args.data_root, obj, "test", "bad", name),
                                      cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        grid = np.load(npy)
        heat = cv2.resize(grid, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-9)

        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(obj, fontsize=9)
        axes[row, 1].imshow(gt, cmap="gray")
        axes[row, 2].imshow(img)
        axes[row, 2].imshow(heat, cmap="jet", alpha=0.45)
        for c in range(3):
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])
        if row == 0:
            for c, t in enumerate(["input", "ground truth", "predicted heatmap"]):
                axes[row, c].set_title(t, fontsize=9)

    fig.suptitle(f"AnomalyDINO, {args.shot}-shot (seed {args.seed}), DINOv2 ViT-S/14 @448: "
                 "one representative defect per category", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
