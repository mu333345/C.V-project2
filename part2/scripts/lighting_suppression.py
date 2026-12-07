#!/usr/bin/env python3
"""Part 3 — lighting-aware suppression of AnomalyDINO patch distances.

Failure mode being targeted (measured on our six VisA categories):
  within an image the defect is 4-7x more distant than the background p90, but
  *normal* images contain bright/shaded patches whose distance is comparable to
  a real defect (corr(distance, HSV-V) = 0.73 for candle).  The image score
  therefore overlaps between the two classes, and no aggregation statistic fixes
  it (max is worse than top-1 %, see AnomalyDINO's own Table 10).

This script applies the mechanism of the physics-guided specular filtering from
IET Image Processing 2026 (highlight mask from the brightness channel, projected
to the patch grid, feature responses suppressed) **at inference time only**:

    d' = d * (1 - beta)   where the patch was flagged by the lighting prior
    d' = d                otherwise

beta = 0 reproduces Part 2 exactly (the A1 equivalence check).

Everything runs on the patch-distance maps already stored by the Part 2 run, so
the whole grid costs seconds instead of hours.

    python scripts/lighting_suppression.py --beta 0                      # A1
    python scripts/lighting_suppression.py --mode both --p 95 --beta 1   # P3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def load_split(maps_dir: Path, cat: str, split: str):
    """[(stem, distance map)] for one split of one category."""
    out = []
    for f in sorted((maps_dir / cat / "test" / split).glob("*.npy")):
        out.append((f.stem, np.load(f).astype(np.float32)))
    return out


def lighting_prior(img_path: Path, grid: tuple[int, int], mode: str,
                   sigma_frac: float = 0.03) -> np.ndarray:
    """Per-patch lighting deviation (positive = brighter or darker than its surround)."""
    if mode == "none":
        return np.zeros(grid, dtype=np.float32)

    img = cv2.imread(str(img_path))
    if img is None:
        return np.zeros(grid, dtype=np.float32)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)

    sigma = max(3.0, sigma_frac * max(img.shape[:2]))
    surround = cv2.GaussianBlur(v, (0, 0), sigma)
    hi = np.clip(v - surround, 0, None)      # brighter than its neighbourhood
    sh = np.clip(surround - v, 0, None)      # darker  than its neighbourhood
    dev = {"high": hi, "shadow": sh, "both": np.maximum(hi, sh)}[mode]

    # project to the patch grid (mean over the cell, like the official masking code)
    return cv2.resize(dev, (grid[1], grid[0]), interpolation=cv2.INTER_AREA)


def make_img_path(data_root: Path, cat: str, split: str, stem: str) -> Path:
    for ext in (".JPG", ".jpg", ".png"):
        p = data_root / cat / "test" / split / f"{stem}{ext}"
        if p.exists():
            return p
    return data_root / cat / "test" / split / f"{stem}.JPG"


def apply_suppression(d: np.ndarray, prior: np.ndarray, p: float,
                      beta: float) -> tuple[np.ndarray, float]:
    """Multiply the distance of the most lighting-deviant patches by (1-beta)."""
    if beta <= 0:
        return d, 0.0
    tau = float(np.percentile(prior, p))
    flag = prior > tau
    out = d.copy()
    out[flag] *= (1.0 - beta)
    return out, float(flag.mean())


def topk_mean(m: np.ndarray, pct: float = 1.0) -> float:
    k = max(1, int(round(m.size * pct / 100.0)))
    return float(np.partition(m.ravel(), -k)[-k:].mean())


def run(maps_dir: Path, data_root: Path, mode: str, p: float, beta: float,
        cats=CATEGORIES) -> dict:
    res = {}
    for cat in cats:
        good = load_split(maps_dir, cat, "good")
        bad = load_split(maps_dir, cat, "bad")
        scores, labels = [], []
        for split, recs, lab in (("good", good, 0), ("bad", bad, 1)):
            for stem, d in recs:
                prior = lighting_prior(make_img_path(data_root, cat, split, stem),
                                       d.shape, mode)
                d2, _ = apply_suppression(d, prior, p, beta)
                scores.append(topk_mean(d2))
                labels.append(lab)
        res[cat] = float(roc_auc_score(labels, scores))
    res["MEAN"] = float(np.mean([res[c] for c in cats]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--mode", choices=["none", "high", "shadow", "both"], default="both")
    ap.add_argument("--p", type=float, default=95.0, help="percentile of the prior kept")
    ap.add_argument("--beta", type=float, default=1.0, help="0 = Part 2 exactly")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run(args.maps_root, args.data_root, args.mode, args.p, args.beta)
    tag = f"mode={args.mode} p={args.p} beta={args.beta}"
    print(f"{tag:<34}" + "".join(f"{c[:9]:>10}" for c in CATEGORIES) + f"{'MEAN':>9}")
    print(f"{'':<34}" + "".join(f"{res[c]:>10.4f}" for c in CATEGORIES) + f"{res['MEAN']:>9.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**{"config": vars(args) | {"maps_root": str(args.maps_root),
                                                                   "data_root": str(args.data_root)}},
                                        "image_auroc": res}, indent=2, default=str))


if __name__ == "__main__":
    main()
