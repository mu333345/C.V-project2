#!/usr/bin/env python3
"""Qualitative figure for Part 3: official map vs head map on two real test cases.

Case A (candle): an image the official score detects and the head misses.
Case B (cashew): an image the head scores high but localises badly — the failure
that the image/pixel rank reversal (§5) is about.

    python scripts/make_part3_cases.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "AnomalyDINO" / "src"))
from utils import dists2map  # noqa: E402

DATA = Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))  # overridden by --data-root
OFF = Path("results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic/anomaly_maps/seed=0")
HEAD = Path("results_VisA/head_maps/seed=0")
OUT = Path("../report/assets/part3_cases.png")


def topk_mean(m, pct=1.0):
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def topk_mask(d, pct=1.0):
    d = np.asarray(d, dtype=np.float64)
    k = max(1, int(round(d.size * pct / 100.0)))
    m = np.zeros(d.size, np.uint8)
    m[np.argpartition(d.ravel(), -k)[-k:]] = 1
    return m.reshape(d.shape)


def hit(d, gt, shape):
    g = cv2.resize((gt > 0).astype(np.float32), (d.shape[1], d.shape[0]),
                   interpolation=cv2.INTER_AREA) >= 0.2
    sel = topk_mask(d).astype(bool)
    return float((sel & g).sum()) / max(float(sel.sum()), 1.0)


def collect(cat):
    rows = []
    for f in sorted((OFF / cat / "test" / "bad").glob("*.npy")):
        img = cv2.imread(str(DATA / cat / "test" / "bad" / (f.stem + ".JPG")))
        gt = cv2.imread(str(DATA / cat / "ground_truth" / "bad" / (f.stem + ".png")),
                        cv2.IMREAD_GRAYSCALE)
        hf = HEAD / cat / "test" / "bad" / (f.stem + ".npy")
        if img is None or gt is None or not hf.exists():
            continue
        do, dh = np.load(f), np.load(hf)
        rows.append({"stem": f.stem, "img": img, "gt": gt,
                     "off": do, "head": dh,
                     "s_off": topk_mean(do), "s_head": topk_mean(np.nan_to_num(dh, neginf=0.0)),
                     "hit_off": hit(do, gt, img.shape), "hit_head": hit(dh, gt, img.shape)})
    return rows


def pick_candle(rows):
    """official lands its slots on the defect, the head does not."""
    cand = sorted(rows, key=lambda r: (r["hit_off"] - r["hit_head"], r["s_off"] - r["s_head"]),
                  reverse=True)[:3]
    for r in cand:
        print(f"  [candle cand] {r['stem']}: off {r['s_off']:.2f}/{r['hit_off']:.2f} "
              f"head {r['s_head']:.2f}/{r['hit_head']:.2f}", flush=True)
    return cand[0]


def pick_cashew(rows):
    """same criterion: official localises, the head does not."""
    cand = sorted(rows, key=lambda r: (r["hit_off"] - r["hit_head"], r["s_head"]),
                  reverse=True)[:3]
    for r in cand:
        print(f"  [cashew cand] {r['stem']}: off {r['s_off']:.2f}/{r['hit_off']:.2f} "
              f"head {r['s_head']:.2f}/{r['hit_head']:.2f}", flush=True)
    return cand[0]


def main():
    global DATA, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    DATA, OUT = args.data_root, args.out
    picks = [("candle", collect("candle")), ("cashew", collect("cashew"))]
    picks[0] = (picks[0][0], pick_candle(picks[0][1]))
    picks[1] = (picks[1][0], pick_cashew(picks[1][1]))

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for row, (cat, r) in enumerate(picks):
        img, gt = r["img"], r["gt"]
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gtr = cv2.resize((gt > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        panels = [
            (rgb, None, "input"),
            (gtr, "gray", "ground truth"),
            (dists2map(r["off"], img.shape), "jet",
             f"official: {r['s_off']:.3f}\n{100 * r['hit_off']:.0f}% of top-1 % on defect"),
            (dists2map(np.where(np.isfinite(r["head"]), r["head"],
                                np.nanmin(np.where(np.isfinite(r["head"]), r["head"], np.nan))),
                       img.shape), "jet",
             f"head: {r['s_head']:.3f}\n{100 * r['hit_head']:.0f}% of top-1 % on defect"),
        ]
        for col, (data, cmap, title) in enumerate(panels):
            ax = axes[row][col]
            if cmap is None:
                ax.imshow(data)
            elif col == 1:
                ax.imshow(data, cmap=cmap)
            else:
                ax.imshow(rgb)
                z = (data - data.min()) / (data.max() - data.min() + 1e-9)
                ax.imshow(z, cmap=cmap, alpha=0.45)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xticks([]), ax.set_yticks([])
        axes[row][0].set_ylabel(f"{cat} / {r['stem']}", fontsize=10)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print(f"figure -> {OUT}")
    for cat, r in picks:
        print(f"{cat} {r['stem']}: official {r['s_off']:.3f} (hit {r['hit_off']:.2f}) "
              f"| head {r['s_head']:.3f} (hit {r['hit_head']:.2f})")


if __name__ == "__main__":
    main()
