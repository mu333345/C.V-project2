#!/usr/bin/env python3
"""OK/NG thresholds from the reserved calibration images.

The assignment reserves the first 20 sorted normal training images of each
category for calibration and requires their 95th percentile to be the threshold.
Those images never enter a memory bank or a reference selection, and no test image
takes part in this file. The bank used to score them is the frozen 8-shot/seed-0
bank, i.e. the one the demo uses at inference.

    python calib_scores.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from demo_lib import CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank, load_model

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--out", type=Path, default=HERE / "thresholds.json")
    args = ap.parse_args()

    calib = json.loads((args.splits / "calib_indices.json").read_text())
    model = load_model()
    out = {}
    for cat in CATEGORIES:
        names = calib[cat]
        bank = CategoryBank(model, cat, args.data_root, args.splits, args.shot, args.seed)
        scores = []
        for name in names:
            p = args.data_root / cat / "train" / "good" / name
            scores.append(bank.score(p)["score"])
        thr = float(np.percentile(scores, args.percentile))
        out[cat] = {"threshold": thr, "percentile": args.percentile,
                    "n_images": len(scores), "scores": scores,
                    "source": "splits/calib_indices.json (first 20 sorted normal training images)"}
        print(f"{cat:<12} n={len(scores):<3} median={np.median(scores):.4f} "
              f"p{args.percentile:.0f}={thr:.4f}  max={max(scores):.4f}", flush=True)
        # write after every category: this box is shared and slow, jobs get killed
        args.out.write_text(json.dumps(out, indent=2))

    args.out.write_text(json.dumps(out, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
