#!/usr/bin/env python3
"""How noisy are the head's positive labels?

synth_head.py trains on cells inside a 3x3 dilation of the synthetic mask. A blob
of 1-4 cells becomes 9-20 cells, so most "positive" patches may be clean. This
replays the exact generation path and counts, per family, the fraction of
selected positives that actually overlap the injected region (no dilation).

    python scripts/head_label_noise.py [--categories candle,capsules]
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_head import M_PER_REF, TRAIN_FAMILIES, list_images, make_variant, mask_to_grid  # noqa: E402
from synth_probe import foreground_mask, load_dino  # noqa: E402

DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")
N_CALIB = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default="candle,capsules,cashew,chewinggum,fryum,pipe_fryum")
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    model = load_dino()

    out = {}
    for cat in args.categories.split(","):
        names = list_images(DATA / cat / "train" / "good")
        pool = names[N_CALIB:]
        refs = pool[args.seed * args.shot:(args.seed + 1) * args.shot]
        others = [n for n in pool if n not in refs][:3]
        pool_imgs = [cv2.imread(str(DATA / cat / "train" / "good" / n)) for n in others]
        rng = np.random.default_rng(zlib.crc32(f"{cat}|{args.shot}|{args.seed}".encode()))

        per_kind = {k: [0, 0] for k in set(TRAIN_FAMILIES)}   # [true cells, selected cells]
        for name in refs:
            bgr = cv2.imread(str(DATA / cat / "train" / "good" / name))
            m0 = foreground_mask(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            for j in range(M_PER_REF):
                kind = TRAIN_FAMILIES[j % len(TRAIN_FAMILIES)]
                _, m_v = make_variant(bgr, rng, m0, kind, pool_imgs)
                grid = m0.shape
                dil = binary_dilation(mask_to_grid(m_v, grid), np.ones((3, 3), bool))
                core = mask_to_grid(m_v, grid)
                sel = dil.ravel() & m0.ravel()
                true = core.ravel() & m0.ravel()
                per_kind[kind][0] += int((sel & true).sum())
                per_kind[kind][1] += int(sel.sum())
        out[cat] = {k: {"precision": (v[0] / v[1] if v[1] else float("nan")),
                        "selected": v[1]} for k, v in per_kind.items()}
        tot_true = sum(v[0] for v in per_kind.values())
        tot_sel = sum(v[1] for v in per_kind.values())
        print(f"{cat:<12} " + "  ".join(
            f"{k}={out[cat][k]['precision']:.2f}" for k in sorted(per_kind))
            + f"  | overall {tot_true / max(tot_sel, 1):.2f}", flush=True)

    out["macro"] = {k: float(np.mean([out[c][k]["precision"] for c in out if k in out[c]]))
                    for k in set(TRAIN_FAMILIES)}
    print("\nMACRO precision " + "  ".join(f"{k}={out['macro'][k]:.2f}" for k in sorted(out["macro"])))
    Path("results/part2_summary/head_label_noise.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/head_label_noise.json")


if __name__ == "__main__":
    main()
