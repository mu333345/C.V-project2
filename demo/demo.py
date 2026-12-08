#!/usr/bin/env python3
"""Interactive demo: one product image in, score + OK/NG + heatmap out.

    python demo.py --image /path/to/094.JPG --category candle
    python demo.py --image ... --category candle --gt .../000.png --out outputs/

The score, the bank and the upsampling are the ones used in the report: frozen
DINOv2 ViT-S/14 at 448 px, 1-NN over the 8-shot/seed-0 references with the PCA
background mask on the query, image score = mean of the top 1 % of the masked
patch-distance map, heatmap upsampled with the official dists2map (sigma = 4).

The OK/NG threshold comes from the 20 calibration images of that category
(splits/calib_indices.json, 95th percentile) and is never derived from a test
image -- see calib_scores.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from demo_lib import CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank, heatmap_overlay, load_model

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--category", choices=CATEGORIES, required=True)
    ap.add_argument("--gt", type=Path, default=None, help="optional ground-truth mask")
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    th = json.loads(args.thresholds.read_text())[args.category]
    bank = CategoryBank(load_model(), args.category, args.data_root, args.splits,
                        args.shot, args.seed)
    res = bank.score(args.image)
    blend, _ = heatmap_overlay(res)

    ok = res["score"] < th["threshold"]
    print(f"category    : {args.category}")
    print(f"image score : {res['score']:.4f}")
    print(f"threshold   : {th['threshold']:.4f}   (95th pct of {th['n_images']} calibration images)")
    print(f"decision    : {'OK' if ok else 'NG'}")

    # three panels: input | heatmap | ground truth (if given)
    panels = [("input", cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR))]
    panels.append(("anomaly heatmap", cv2.cvtColor(blend, cv2.COLOR_RGB2BGR)))
    if args.gt and args.gt.exists():
        gt = cv2.imread(str(args.gt), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize((gt > 0).astype(np.uint8) * 255,
                        (res["image"].shape[1], res["image"].shape[0]),
                        interpolation=cv2.INTER_NEAREST)
        panels.append(("ground truth", cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)))

    args.out.mkdir(parents=True, exist_ok=True)
    out_png = args.out / f"{args.category}_{args.image.stem}_{'OK' if ok else 'NG'}.png"

    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.4))
    for ax, (title, img) in zip(np.atleast_1d(axes), panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{args.category}  score {res['score']:.3f}  threshold {th['threshold']:.3f}  "
                 f"-> {'OK' if ok else 'NG'}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"heatmap     : {out_png}")


if __name__ == "__main__":
    main()
