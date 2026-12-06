#!/usr/bin/env python3
"""How common are small / low-contrast defects in the real VisA test set?

This is an *analysis*, not a design step: the test ground truth is used here to
judge whether the failure mode measured on synthetic probes is worth caring
about. Nothing in the method (operator, hyper-parameters, thresholds) is chosen
from these numbers, and the report says so.

Two quantities per anomalous test image:
  area     number of 32x35 grid cells covered by the GT mask (coverage >= 0.2)
  contrast ratio of local detail inside the mask to outside, where local detail
           is |gray - medianBlur(gray, one patch)| and the ratio uses medians

The synthetic probe P2 sits at area 1-3 cells and ratio ~1.0-1.3.

    python scripts/defect_prevalence.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def stats_for(cat):
    img_dir, gt_dir = ROOT / cat / "test" / "bad", ROOT / cat / "ground_truth" / "bad"
    rows = []
    for name in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        gt_p = gt_dir / f"{stem}.png"
        img = cv2.imread(str(img_dir / name), cv2.IMREAD_GRAYSCALE)
        if img is None or not gt_p.exists():
            continue
        gt = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE)
        if gt is None or (gt > 0).sum() == 0:
            rows.append({"area": 0, "ratio": None})
            continue
        gt = (gt > 0).astype(np.uint8)
        h, w = img.shape
        small = cv2.resize(gt.astype(np.float32), (int(round(32 * w / h)), 32),
                           interpolation=cv2.INTER_AREA)
        area = int((small >= 0.2).sum())
        m = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        k = max(3, int(min(h, w) / 32) | 1)
        diff = np.abs(img.astype(np.float32) - cv2.medianBlur(img, k).astype(np.float32))
        inside = float(np.median(diff[m])) if m.sum() > 10 else np.nan
        outside = float(np.median(diff[~m])) if (~m).sum() > 10 else np.nan
        rows.append({"area": area, "ratio": inside / max(outside, 1e-6)
                     if np.isfinite(outside) else None})
    return rows


def main():
    out, allrows = {}, []
    for cat in CATS:
        rows = stats_for(cat)
        good = [r for r in rows if r["area"] > 0 and r["ratio"] is not None]
        areas = np.array([r["area"] for r in good])
        ratios = np.array([r["ratio"] for r in good])
        out[cat] = {
            "n_bad": len(rows),
            "n_empty_gt": sum(1 for r in rows if r["area"] == 0),
            "frac_area_le3": float((areas <= 3).mean()),
            "frac_ratio_lt1.5": float((ratios < 1.5).mean()),
            "frac_both": float(np.mean((areas <= 3) & (ratios < 1.5))),
            "area_median": float(np.median(areas)),
            "ratio_median": float(np.median(ratios))}
        allrows += [(cat, float(r["area"]), float(r["ratio"])) for r in good]
        v = out[cat]
        print(f"{cat:<12} n={v['n_bad']:>4} emptyGT={v['n_empty_gt']:>3} "
              f"area<=3={v['frac_area_le3']:.2f} ratio<1.5={v['frac_ratio_lt1.5']:.2f} "
              f"both={v['frac_both']:.2f} | med area={v['area_median']:.0f} "
              f"med ratio={v['ratio_median']:.1f}", flush=True)

    a = np.array([r[1] for r in allrows])
    ra = np.array([r[2] for r in allrows])
    out["overall"] = {"n": len(allrows), "frac_area_le3": float((a <= 3).mean()),
                      "frac_ratio_lt1.5": float((ra < 1.5).mean()),
                      "frac_both": float(np.mean((a <= 3) & (ra < 1.5)))}
    print(f"\noverall n={out['overall']['n']} area<=3={out['overall']['frac_area_le3']:.2f} "
          f"ratio<1.5={out['overall']['frac_ratio_lt1.5']:.2f} "
          f"both={out['overall']['frac_both']:.2f}")
    p = Path("results/part2_summary/defect_prevalence.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"written to {p}")


if __name__ == "__main__":
    main()
