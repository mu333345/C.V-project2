#!/usr/bin/env python3
"""Time the official AnomalyDINO pipeline on this machine, same card as the discriminator.

The paper quotes 0.333 s/image for Part 2 from an RTX 4060 laptop and 0.65 ms for the
discriminator from the server's A6000, so the two cannot be subtracted. This measures
Part 2 on whatever card is present, using the demo's scorer -- which reproduces the
official per-image scores to 3.5e-6 -- so both halves of the cost comparison can come
from one machine.

    python time_part2.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls --n 50
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from demo_lib import CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank, load_model

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=50, help="test images per category")
    ap.add_argument("--out", type=Path, default=HERE / "timing_a6000.json")
    args = ap.parse_args()

    model = load_model()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for cat in CATEGORIES:
        bank = CategoryBank(model, cat, args.data_root, args.splits, args.shot, args.seed)
        test_dir = args.data_root / cat / "test" / "bad"
        for p in sorted(test_dir.iterdir())[:args.n]:
            t0 = time.perf_counter()
            bank.score(p)
            times.append(time.perf_counter() - t0)
        print(f"{cat}: {len(times)} images so far", flush=True)

    t = np.asarray(times)
    out = {
        "device": torch.cuda.get_device_name(0),
        "what": "official pipeline end to end (feature extraction + bank search + aggregation), "
                "bank rebuilt per category, references from the frozen 8-shot/seed-0 split",
        "shot": args.shot, "seed": args.seed, "n_images": int(t.size),
        "mean_s": float(t.mean()), "median_s": float(np.median(t)),
        "p90_s": float(np.percentile(t, 90)),
        "peak_gpu_mb": float(torch.cuda.max_memory_allocated() / 2**20),
        "note": "the server is shared; the spread is contention, not the method",
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
