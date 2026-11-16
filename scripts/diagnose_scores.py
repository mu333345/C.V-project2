#!/usr/bin/env python3
"""Diagnose why the image-level score of the template baseline is near chance.

The difference maps already localise defects reasonably well (pixel AUROC ~0.83)
but the image score -- the mean of the top-k% pixels of the whole map -- does
not separate normal from anomalous images.  Hypothesis: global misalignment and
illumination differences produce large low-frequency responses that dominate
every image.  A high-pass filter on the map should suppress them.

This script computes the maps once and then re-scores them with several
post-processing / aggregation variants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_template.run import anomaly_map, topk_mean  # noqa: E402
from src.common import eval as metrics  # noqa: E402
from src.common.visa import test_items  # noqa: E402
from src.common.visa import load_rgb, resize_to, SIZE  # noqa: E402

HOME = Path.home() / "aiaa3201"
DATA = HOME / "data" / "VisA_pytorch" / "1cls"
SPLITS = HOME / "p2repo" / "splits"

CAT = sys.argv[1] if len(sys.argv) > 1 else "candle"
SHOT = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def highpass(m: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return m
    return np.clip(m - cv2.GaussianBlur(m, (0, 0), sigma), 0.0, None)


def main() -> None:
    refs_names = json.loads((SPLITS / f"refs_shot{SHOT}_seed{SEED}.json").read_text())[CAT]
    refs = [resize_to(load_rgb(DATA / CAT / "train" / "good" / n), SIZE) for n in refs_names]
    items = test_items(DATA, CAT, SIZE)
    labels = [l for _, _, l, _ in items]
    masks = [m for _, _, _, m in items]

    cfg = {"metric": "abs_gray", "agg": "min", "align": "none", "blur_sigma": 3.0, "morph": 0}
    print(f"{CAT} shot={SHOT} seed={SEED}: computing {len(items)} maps ...", flush=True)
    maps = [anomaly_map(img, refs, cfg) for _, img, _, _ in items]

    print("\n  hp_sigma  topk%   image AUROC   mean(good)  mean(bad)")
    for hp in (0, 8, 16, 32, 64):
        hp_maps = [highpass(m, hp) for m in maps]
        for pct in (0.1, 1.0):
            scores = [topk_mean(m, pct) for m in hp_maps]
            auc = metrics.image_auroc(scores, labels)
            g = np.mean([s for s, l in zip(scores, labels) if l == 0])
            b = np.mean([s for s, l in zip(scores, labels) if l == 1])
            print(f"  {hp:>8}  {pct:>5}   {auc:.4f}        {g:.4f}      {b:.4f}")

    print("\n  pixel AUROC by high-pass:")
    for hp in (0, 8, 16, 32):
        print(f"    hp={hp:<4} {metrics.pixel_auroc([highpass(m, hp) for m in maps], masks):.4f}")

    # diagnostic: what if the reference came from the *test* normals?
    # (tells us whether the train->test domain gap is the bottleneck)
    test_good = [img for _, img, l, _ in items if l == 0][:SHOT]
    maps_tr = [anomaly_map(img, test_good, cfg) for _, img, _, _ in items]
    scores = [topk_mean(highpass(m, 16), 0.1) for m in maps_tr]
    print(f"\n  [diagnostic] test-normal references, hp=16, topk=0.1 -> "
          f"image AUROC {metrics.image_auroc(scores, labels):.4f}")


if __name__ == "__main__":
    main()
