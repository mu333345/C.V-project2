#!/usr/bin/env python3
"""G4: does the probe have a usable difficulty scale? (plan section 6)

Same blob geometry and hue as P2, alpha swept through 0.30 / 0.50 / 0.70, with the
ends already measured (0.18 -> 0.503, 0.90 -> 0.748). If any setting puts the
official score between 0.70 and 0.85, the probe can separate two methods; if the
curve jumps straight from chance to ceiling, it cannot.

    python scripts/alpha_scan.py build
    # run launch.py on /data/disk1/scratch/ztan932/probe_alpha with --tag probealpha
    python scripts/alpha_scan.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_probe import CATS, foreground_mask, load_dino, pick_center, probe_blob, topk_mean, topk_mask  # noqa: E402
from synth_head import list_images  # noqa: E402

ALPHAS = (0.30, 0.50, 0.70)
START, N_PROBE, N_NORMAL = 200, 50, 150
ROOT = Path("/data/disk1/scratch/ztan932/probe_alpha")
DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")
MAPS = Path("results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probealpha/anomaly_maps")


def build(cats, seed=0):
    model = load_dino()
    rng = np.random.default_rng(seed)
    for cat in cats:
        src = DATA / cat / "train" / "good"
        names = list_images(src)
        root = ROOT / "1cls" / cat
        (root / "train").mkdir(parents=True, exist_ok=True)
        for sub in ("test/good", "test/bad", "ground_truth/bad"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        link = root / "train" / "good"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(src.resolve(), link)
        for n in names[START:START + N_NORMAL]:
            dst = root / "test" / "good" / n
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink((src / n).resolve(), dst)
        for i in range(N_PROBE):
            bgr = cv2.imread(str(src / names[START + i]))
            m = foreground_mask(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            h, w = bgr.shape[:2]
            for a in ALPHAS:
                cx, cy, cell = pick_center(rng, m, h, w)
                o, mk = probe_blob(bgr, rng, cx, cy, cell, alpha=a)
                stem = f"P2_alpha{int(a * 100):03d}_{i:03d}"
                cv2.imwrite(str(root / "test" / "bad" / f"{stem}.JPG"), o,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(root / "ground_truth" / "bad" / f"{stem}.png"), mk)
        print(f"{cat}: {N_PROBE}x{len(ALPHAS)} probes", flush=True)


def analyze(cats, seed=0):
    from sklearn.metrics import roc_auc_score
    out = {}
    for cat in cats:
        base = MAPS / f"seed={seed}" / cat / "test"
        good = [topk_mean(np.load(f)) for f in sorted((base / "good").glob("*.npy"))]
        row = {}
        for a in ALPHAS:
            files = sorted((base / "bad").glob(f"P2_alpha{int(a * 100):03d}_*.npy"))
            sc, hit = [], []
            for f in files:
                d = np.load(f)
                sc.append(topk_mean(d))
                m = cv2.imread(str(ROOT / "1cls" / cat / "ground_truth" / "bad" / (f.stem + ".png")),
                               cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                gt = cv2.resize((m > 0).astype(np.float32), (d.shape[1], d.shape[0]),
                                interpolation=cv2.INTER_AREA) >= 0.2
                sel = topk_mask(d).astype(bool)
                hit.append(float((sel & gt).sum()) / float(sel.sum()))
            row[f"{a:.2f}"] = {"auroc": float(roc_auc_score([1] * len(sc) + [0] * len(good),
                                                            sc + good)),
                               "hit": float(np.mean(hit)) if hit else float("nan"),
                               "n": len(sc)}
        out[cat] = row
        print(f"{cat:<12}" + "  ".join(f"alpha {k}: AUROC {v['auroc']:.3f} hit {v['hit']:.3f}"
                                       for k, v in row.items()), flush=True)

    print(f"\n{'alpha':>7}{'official AUROC':>17}{'hit@top-1%':>13}")
    macro = {}
    for a in ALPHAS:
        k = f"{a:.2f}"
        auc = float(np.mean([out[c][k]["auroc"] for c in cats]))
        hit = float(np.mean([out[c][k]["hit"] for c in cats]))
        macro[k] = {"auroc": auc, "hit": hit}
        print(f"{k:>7}{auc:>17.3f}{hit:>13.3f}")
    band = [k for k, v in macro.items() if 0.70 <= v["auroc"] <= 0.85]
    print(f"\npoints inside the 0.70-0.85 band: {band if band else 'NONE'}")
    print("=> probe HAS a usable scale" if band else
          "=> no intermediate difficulty; this probe cannot compare two methods")
    out["macro"] = macro
    out["usable_band"] = band
    Path("results/part2_summary/alpha_scan.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/alpha_scan.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "analyze"])
    ap.add_argument("--categories", default=",".join(CATS))
    args = ap.parse_args()
    cats = [c for c in args.categories.split(",") if c]
    build(cats) if args.mode == "build" else analyze(cats)


if __name__ == "__main__":
    main()
