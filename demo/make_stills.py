#!/usr/bin/env python3
"""Regenerate the four annotated stills that ship with the demo (and go into anomaly_demo.zip).

The four cases are the ones the video uses -- one of each outcome, two of them errors:

    chewinggum/053  true positive      cashew/075   missed defect
    cashew/012      true negative      pipe_fryum/400  false alarm

Each still is input | heatmap | ground truth, with score, threshold and the OK/NG
decision drawn in the header (see `demo_lib.annotate_still`).

    python make_stills.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from demo_lib import (CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank,
                      annotate_still, load_model)

HERE = Path(__file__).resolve().parent

CASES = [
    ("chewinggum", "bad", "053.JPG"),
    ("cashew", "bad", "075.JPG"),
    ("cashew", "good", "012.JPG"),
    ("pipe_fryum", "good", "400.JPG"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    thr = json.loads(args.thresholds.read_text())
    model = load_model(args.device)
    banks = {}
    args.out.mkdir(parents=True, exist_ok=True)

    for cat, split, name in CASES:
        if cat not in CATEGORIES:
            raise SystemExit(f"unknown category {cat}")
        img = args.data_root / cat / "test" / split / name
        if not img.exists():
            raise SystemExit(f"image not found: {img}")
        bank = banks.setdefault(cat, CategoryBank(model, cat, args.data_root, args.splits,
                                                  args.shot, args.seed))
        res = bank.score(img)
        t = thr[cat]["threshold"]
        ok = res["score"] < t

        gt = None
        if split == "bad":
            gt_path = args.data_root / cat / "ground_truth" / split / (Path(name).stem + ".png")
            if gt_path.exists():
                gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)

        still = annotate_still(res, gt=gt, threshold=t, label=f"{cat}  {split}/{name}")
        out = args.out / f"{cat}_{Path(name).stem}_{'OK' if ok else 'NG'}.png"
        cv2.imwrite(str(out), still)
        print(f"{cat}/{split}/{name}: score {res['score']:.4f} thr {t:.4f} "
              f"-> {'OK' if ok else 'NG'}  {out.name}")


if __name__ == "__main__":
    main()
