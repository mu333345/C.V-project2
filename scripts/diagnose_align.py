#!/usr/bin/env python3
"""Second diagnostic: can preprocessing close the train->test domain gap?

Finding from diagnose_scores.py:
  * high-pass filtering does not change the image-level AUROC (~0.55)
  * using *test* normal images as references raises it to 0.78
  => the bottleneck is the domain gap (pose, illumination) between the normal
     training references and the test images, not the scoring rule.

This script checks whether two legitimate preprocessing steps recover part of
that gap: ECC alignment (currently silently failing) and histogram matching.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.exposure import match_histograms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_template.run import topk_mean  # noqa: E402
from src.common import eval as metrics  # noqa: E402
from src.common.visa import load_rgb, resize_to, test_items, to_gray, SIZE  # noqa: E402

HOME = Path.home() / "aiaa3201"
DATA = HOME / "data" / "VisA_pytorch" / "1cls"
SPLITS = HOME / "p2repo" / "splits"


def ecc_warp(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> np.ndarray:
    ref_g = to_gray(ref_rgb).astype(np.float32)
    test_g = to_gray(test_rgb).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        _, warp = cv2.findTransformECC(test_g, ref_g, warp, cv2.MOTION_EUCLIDEAN,
                                       criteria, None, 5)
    except Exception as exc:                      # noqa: BLE001
        print("  ECC failed:", type(exc).__name__, str(exc)[:120])
        return ref_rgb
    h, w = ref_rgb.shape[:2]
    return cv2.warpAffine(ref_rgb, warp, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    cat = sys.argv[1] if len(sys.argv) > 1 else "candle"
    shot = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    names = json.loads((SPLITS / f"refs_shot{shot}_seed{seed}.json").read_text())[cat]
    refs = [resize_to(load_rgb(DATA / cat / "train" / "good" / n), SIZE) for n in names]
    items = test_items(DATA, cat, SIZE)
    labels = [l for _, _, l, _ in items]
    masks = [m for _, _, _, m in items]

    # --- is ECC working at all? ------------------------------------------
    print("ECC smoke test on two images:")
    warped = ecc_warp(refs[0], items[0][1])
    print("  changed pixels:", int(np.any(warped != refs[0], axis=-1).sum()), "/", warped.shape[0] ** 2)

    variants = {}

    print("\ncomputing maps: plain (min over refs) ...", flush=True)
    maps = []
    for _, img, _, _ in items:
        d = np.abs(to_gray(img)[None] - np.stack([to_gray(r) for r in refs]))
        maps.append(cv2.GaussianBlur(d.min(0), (0, 0), 3))
    variants["plain_min"] = maps

    print("computing maps: mean over refs ...", flush=True)
    maps = []
    for _, img, _, _ in items:
        d = np.abs(to_gray(img)[None] - np.stack([to_gray(r) for r in refs]))
        maps.append(cv2.GaussianBlur(d.mean(0), (0, 0), 3))
    variants["plain_mean"] = maps

    print("computing maps: histogram-matched test image ...", flush=True)
    maps = []
    for _, img, _, _ in items:
        d = np.abs(np.stack([to_gray(match_histograms(img, r, channel_axis=-1)) for r in refs])
                   - np.stack([to_gray(r) for r in refs]))
        maps.append(cv2.GaussianBlur(d.min(0), (0, 0), 3))
    variants["histmatch_min"] = maps

    print("computing maps: ECC-aligned refs ...", flush=True)
    maps = []
    for _, img, _, _ in items:
        d = np.abs(to_gray(img)[None] - np.stack([to_gray(ecc_warp(r, img)) for r in refs]))
        maps.append(cv2.GaussianBlur(d.min(0), (0, 0), 3))
    variants["ecc_min"] = maps

    print("\n  variant            rule      image AUROC   pixel AUROC")
    for name, maps in variants.items():
        px = metrics.pixel_auroc(maps, masks)
        for rule in ("max", "top0.01", "top0.1"):
            if rule == "max":
                scores = [float(m.max()) for m in maps]
            else:
                pct = 0.01 if rule == "top0.01" else 0.1
                scores = [topk_mean(m, pct) for m in maps]
            print(f"  {name:<18} {rule:<9} {metrics.image_auroc(scores, labels):.4f}"
                  f"        {px:.4f}" if rule == "max" else
                  f"  {name:<18} {rule:<9} {metrics.image_auroc(scores, labels):.4f}")


if __name__ == "__main__":
    main()
