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

The output PNG carries the score, the threshold and the decision in its header,
so the stills shipped in `anomaly_demo.zip` are self-explanatory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from demo_lib import (CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank,
                      annotate_still, load_model)

HERE = Path(__file__).resolve().parent
THRESHOLD_SHOT = 8   # thresholds.json was calibrated with the 8-shot/seed-0 bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--category", choices=CATEGORIES, required=True)
    ap.add_argument("--gt", type=Path, default=None, help="optional ground-truth mask")
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--shot", type=int, default=THRESHOLD_SHOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda / cpu; default: cuda if available")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    if not args.image.exists():
        raise SystemExit(f"image not found: {args.image}")
    if args.shot != THRESHOLD_SHOT:
        print(f"warning: thresholds.json was calibrated for {THRESHOLD_SHOT} shots; "
              f"the bank uses {args.shot}, so the OK/NG comparison is not calibrated.")

    th = json.loads(args.thresholds.read_text())[args.category]
    bank = CategoryBank(load_model(args.device), args.category, args.data_root, args.splits,
                        args.shot, args.seed)
    res = bank.score(args.image)

    ok = res["score"] < th["threshold"]
    print(f"category    : {args.category}")
    print(f"image score : {res['score']:.4f}")
    print(f"threshold   : {th['threshold']:.4f}   (95th pct of {th['n_images']} calibration images)")
    print(f"decision    : {'OK' if ok else 'NG'}")

    gt = None
    if args.gt and args.gt.exists():
        gt = cv2.imread(str(args.gt), cv2.IMREAD_GRAYSCALE)

    still = annotate_still(res, gt=gt, threshold=th["threshold"],
                           label=f"{args.category}  {args.image.name}")
    args.out.mkdir(parents=True, exist_ok=True)
    out_png = args.out / f"{args.category}_{args.image.stem}_{'OK' if ok else 'NG'}.png"
    cv2.imwrite(str(out_png), still)
    print(f"heatmap     : {out_png}")


if __name__ == "__main__":
    main()
