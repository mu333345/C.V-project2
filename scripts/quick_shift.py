#!/usr/bin/env python3
"""Cheap check: does translation-only alignment (phase correlation) help?

ECC with a euclidean model diverged on this data (it moved 93% of the pixels),
so this tests the much cheaper and more stable translation-only variant.

Usage: quick_shift.py [category] [shot] [seed] [n_per_class]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import eval as metrics  # noqa: E402
from src.common.visa import load_rgb, resize_to, test_items, to_gray, SIZE  # noqa: E402

HOME = Path.home() / "aiaa3201"
DATA = HOME / "data" / "VisA_pytorch" / "1cls"
SPLITS = HOME / "p2repo" / "splits"


def shift_ref(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> np.ndarray:
    """Translate the reference so that it best matches the test image."""
    ref_g = to_gray(ref_rgb)
    test_g = to_gray(test_rgb)
    win = cv2.createHanningWindow((ref_g.shape[1], ref_g.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ref_g.astype(np.float32), test_g.astype(np.float32), win)
    m = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
    h, w = ref_rgb.shape[:2]
    return cv2.warpAffine(ref_rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    cat = sys.argv[1] if len(sys.argv) > 1 else "candle"
    shot = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    names = json.loads((SPLITS / f"refs_shot{shot}_seed{seed}.json").read_text())[cat]
    refs = [resize_to(load_rgb(DATA / cat / "train" / "good" / x), SIZE) for x in names]
    items = test_items(DATA, cat, SIZE)
    subset = [i for i in items if i[2] == 0][:n] + [i for i in items if i[2] == 1][:n]
    labels = [i[2] for i in subset]
    masks = [i[3] for i in subset]
    ref_gray = np.stack([to_gray(r) for r in refs])

    for mode in ("no-align", "shift"):
        maps = []
        for _, img, _, _ in subset:
            if mode == "no-align":
                aligned = ref_gray
            else:
                aligned = np.stack([to_gray(shift_ref(r, img)) for r in refs])
            d = np.abs(to_gray(img)[None] - aligned)
            maps.append(cv2.GaussianBlur(d.min(0), (0, 0), 3))
        px = metrics.pixel_auroc(maps, masks)
        sc = [float(m.max()) for m in maps]
        print(f"{cat} shot={shot} seed={seed} n={len(subset)} [{mode:<8}] "
              f"imageAUROC={metrics.image_auroc(sc, labels):.4f} pixelAUROC={px:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
