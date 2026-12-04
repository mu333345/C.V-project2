"""Pixel-level metrics for Part 2 from the saved patch-distance maps.

The official `eval_segmentation` writes full-resolution float64 TIFFs for every test image and
computes AUPRO + pixel AUROC + pixel F1 per category: ~2 min and ~8 GB RAM per category on this
machine. Here the same quantities are computed in float32 from the saved patch maps:

  * patch map (32×32) -> bilinear upsample + Gaussian σ=4  (official `src.post_eval.dists2map`);
  * ground truth `ground_truth/bad/<stem>.png`, all-zero masks for `test/good`;
  * pixel AUROC over all test images of a category (normal images included, as required);
  * AUPRO with the official 0.30 FPR limit (optional: `--aupro`, uses the official `compute_pro`).

    python scripts/eval_pixel.py --results results_VisA/dinov2_vits14_448
    python scripts/eval_pixel.py --shots 8 --aupro
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "third_party", "AnomalyDINO"))
from src.post_eval import compute_pro, dists2map, trapezoid  # noqa: E402

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def load_category(obj, seed, data_root, maps_root, shot):
    maps_dir = os.path.join(maps_root, f"{shot}-shot_preprocess=agnostic", "anomaly_maps",
                            f"seed={seed}", obj, "test")
    preds, gts = [], []
    for split in ["bad", "good"]:
        img_dir = os.path.join(data_root, obj, "test", split)
        if not os.path.isdir(img_dir):
            continue
        for name in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            npy = os.path.join(maps_dir, split, stem + ".npy")
            if not os.path.exists(npy):
                continue
            img = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(os.path.join(img_dir, name))
            full = dists2map(np.load(npy).astype(np.float32), img.shape).astype(np.float32)
            if split == "good":
                gt = np.zeros(full.shape, dtype=np.uint8)
            else:
                gt = cv2.imread(os.path.join(data_root, obj, "ground_truth", split, stem + ".png"),
                                cv2.IMREAD_GRAYSCALE)
                if gt is None:
                    raise FileNotFoundError(stem)
                if gt.shape != full.shape:
                    gt = cv2.resize(gt, (full.shape[1], full.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                gt = (gt > 0).astype(np.uint8)
            preds.append(full)
            gts.append(gt)
    return preds, gts


def fast_auroc(scores, labels, nbins=1 << 20):
    """Histogram AUROC (equivalent to roc_auc_score up to 1/2^20 score quantisation)."""
    mn, mx = float(scores.min()), float(scores.max())
    if mx <= mn:
        return 0.5
    idx = ((scores - mn) * ((nbins - 1) / (mx - mn))).astype(np.int32)
    pos = labels > 0
    pos_hist = np.bincount(idx[pos], minlength=nbins)
    neg_hist = np.bincount(idx[~pos], minlength=nbins)
    cum_neg = np.cumsum(neg_hist) - neg_hist
    auc = float((pos_hist * (cum_neg + 0.5 * neg_hist)).sum())
    return auc / (pos_hist.sum() * neg_hist.sum())


def evaluate(obj, seed, data_root, maps_root, shot, want_aupro):
    t0 = time.time()
    preds, gts = load_category(obj, seed, data_root, maps_root, shot)
    if not preds:
        return None
    pr = np.concatenate([p.ravel() for p in preds])
    gt = np.concatenate([g.ravel() for g in gts])
    auroc = float(fast_auroc(pr, gt) * 100)
    aupro = float("nan")
    if want_aupro:
        fprs, pros = compute_pro(preds, [g.astype(np.float64) for g in gts])
        aupro = float(trapezoid(fprs, pros, x_max=0.30) / 0.30 * 100)
    return auroc, aupro, len(preds), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_VisA/dinov2_vits14_448")
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--aupro", action="store_true", help="also compute AUPRO (slower)")
    args = ap.parse_args()

    for shot in args.shots:
        for seed in args.seeds:
            mpath = os.path.join(args.results, f"{shot}-shot_preprocess=agnostic",
                                 f"metrics_seed={seed}.json")
            if not os.path.exists(mpath):
                continue
            with open(mpath) as f:
                metrics = json.load(f)
            changed = False
            for obj in CATEGORIES:
                if not isinstance(metrics.get(obj), dict):
                    continue
                res = evaluate(obj, seed, args.data_root, args.results, shot, args.aupro)
                if res is None:
                    continue
                auroc, aupro, n, dt = res
                metrics[obj]["seg_AUROC"] = auroc / 100
                if args.aupro:
                    metrics[obj]["seg_AUPRO"] = aupro / 100
                print(f"{shot}-shot seed={seed} {obj:12s} px_auroc={auroc:6.2f} "
                      f"aupro={aupro:6.2f} n={n:3d} ({dt:.1f}s)", flush=True)
                changed = True
            if changed:
                present = [o for o in CATEGORIES if isinstance(metrics.get(o), dict)]
                metrics["mean_segmentation_au_roc"] = float(
                    np.mean([metrics[o]["seg_AUROC"] for o in present]))
                if args.aupro:
                    metrics["mean_au_pro"] = float(
                        np.mean([metrics[o]["seg_AUPRO"] for o in present]))
                with open(mpath, "w") as f:
                    json.dump(metrics, f, indent=4)


if __name__ == "__main__":
    main()
