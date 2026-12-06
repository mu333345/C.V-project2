#!/usr/bin/env python3
"""P2b amplitude control (plan section 1.9).

Same geometry, colour shift, placement and source images as P2, only alpha goes
from 0.18 to 0.90. If this is detected, the blind spot is about amplitude, not
about colour.

    python scripts/probe_amp_control.py build
    # then run launch.py on /data/disk1/scratch/ztan932/probe_hi/1cls with --tag probehi
    python scripts/probe_amp_control.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_probe import CATS, foreground_mask, load_dino, pick_center, probe_blob, topk_mean  # noqa: E402
from synth_head import list_images  # noqa: E402

START, N_PROBE, N_NORMAL = 200, 50, 150
ALPHA = 0.90
ROOT = Path("/data/disk1/scratch/ztan932/probe_hi")
DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")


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
            cx, cy, cell = pick_center(rng, m, h, w)
            o, mk = probe_blob(bgr, rng, cx, cy, cell, alpha=ALPHA)
            stem = f"P2b_{i:03d}"
            cv2.imwrite(str(root / "test" / "bad" / f"{stem}.JPG"), o, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(root / "ground_truth" / "bad" / f"{stem}.png"), mk)
        print(f"{cat}: {N_PROBE} P2b probes (alpha {ALPHA})", flush=True)


def analyze(cats, maps_root, seed=0):
    from sklearn.metrics import roc_auc_score
    from synth_head import feats, mask_to_grid
    model = load_dino()
    out = {}
    for cat in cats:
        base = maps_root / f"seed={seed}" / cat / "test"
        good = [topk_mean(np.load(f)) for f in sorted((base / "good").glob("*.npy"))]
        sc = [topk_mean(np.load(f)) for f in sorted((base / "bad").glob("*.npy"))]
        auc = float(roc_auc_score([1] * len(sc) + [0] * len(good), sc + good))
        shifts = []
        names = list_images(DATA / cat / "train" / "good")
        for f in sorted((base / "bad").glob("*.npy"))[:10]:
            i = int(f.stem.split("_")[1])
            clean = cv2.imread(str(DATA / cat / "train" / "good" / names[START + i]))
            inj = cv2.imread(str(ROOT / "1cls" / cat / "test" / "bad" / f"{f.stem}.JPG"))
            mk = cv2.imread(str(ROOT / "1cls" / cat / "ground_truth" / "bad" / f"{f.stem}.png"),
                            cv2.IMREAD_GRAYSCALE)
            tc, mc = feats(model, cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
            ti, mi = feats(model, cv2.cvtColor(inj, cv2.COLOR_BGR2RGB))
            sel = mask_to_grid(mk, mi.shape).ravel() & mi.ravel()
            if sel.sum() == 0:
                continue
            a, b = tc[sel].copy(), ti[sel].copy()
            a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
            b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
            shifts.append(float(np.mean(1 - (a * b).sum(1))))
        out[cat] = {"auroc": auc, "feature_shift": float(np.mean(shifts)) if shifts else float("nan")}
        print(f"{cat:<12} AUROC={auc:.3f}  feature_shift={out[cat]['feature_shift']:.3f}", flush=True)

    m_auc = float(np.mean([v["auroc"] for v in out.values()]))
    m_shift = float(np.nanmean([v["feature_shift"] for v in out.values()]))
    if m_auc >= 0.90 and m_shift >= 0.30:
        verdict = "AMPLITUDE explains it -> withdraw the colour-blindness claim"
    elif m_auc <= 0.65 or m_shift <= 0.10:
        verdict = "COLOUR CHANNEL explains it -> original reading stands"
    else:
        verdict = "MIXED -> both contribute"
    print(f"\nMACRO AUROC {m_auc:.3f}   feature shift {m_shift:.3f}\n{verdict}")
    out["macro"] = {"auroc": m_auc, "feature_shift": m_shift, "verdict": verdict}
    p = Path("results/part2_summary/probe_amp_control.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"written to {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "analyze"])
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--maps-root", type=Path,
                    default=Path("results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probehi/anomaly_maps"))
    args = ap.parse_args()
    cats = [c for c in args.categories.split(",") if c]
    if args.mode == "build":
        build(cats)
    else:
        analyze(cats, args.maps_root)


if __name__ == "__main__":
    main()
