#!/usr/bin/env python3
"""Cheap A/B check: does histogram matching recover the domain gap?

Runs on a balanced subset so it finishes quickly on a loaded shared server.
Usage: quick_check.py [category] [shot] [seed] [n_per_class]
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


def main() -> None:
    cat = sys.argv[1] if len(sys.argv) > 1 else "candle"
    shot = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n_per_class = int(sys.argv[4]) if len(sys.argv) > 4 else 50

    names = json.loads((SPLITS / f"refs_shot{shot}_seed{seed}.json").read_text())[cat]
    refs = [resize_to(load_rgb(DATA / cat / "train" / "good" / n), SIZE) for n in names]
    items = test_items(DATA, cat, SIZE)
    good = [i for i in items if i[2] == 0][:n_per_class]
    bad = [i for i in items if i[2] == 1][:n_per_class]
    subset = good + bad
    labels = [i[2] for i in subset]
    masks = [i[3] for i in subset]
    ref_gray = np.stack([to_gray(r) for r in refs])

    print(f"{cat} shot={shot} seed={seed} n={len(subset)}", flush=True)
    for mode in ("plain", "histmatch"):
        print(f"[{mode}] computing maps ...", flush=True)
        maps = []
        for _, img, _, _ in subset:
            if mode == "plain":
                d = np.abs(to_gray(img)[None] - ref_gray)
            else:
                matched = np.stack([to_gray(match_histograms(img, r, channel_axis=-1))
                                    for r in refs])
                d = np.abs(matched - ref_gray)
            maps.append(cv2.GaussianBlur(d.min(0), (0, 0), 3))
        px = metrics.pixel_auroc(maps, masks)
        for rule, fn in (("max", lambda m: float(m.max())),
                         ("top0.1%", lambda m: topk_mean(m, 0.1)),
                         ("top1%", lambda m: topk_mean(m, 1.0))):
            scores = [fn(m) for m in maps]
            auc = metrics.image_auroc(scores, labels)
            print(f"  {mode:<10} {rule:<8} imageAUROC={auc:.4f}  pixelAUROC={px:.4f}", flush=True)


if __name__ == "__main__":
    main()
