"""Pixel/image AUROC computed with the *course-wide* evaluation module.

The shared repo (`src/common/eval.py`) is the single source of truth for Part 1/2/3
comparisons: pixel AUROC is pooled at the native mask resolution, capped at
`ANOM_MAX_EVAL_SIDE` (1024 px). `scripts/eval_pixel.py` uses the official
AnomalyDINO convention (bilinear upsample + Gaussian σ=4 to the full image size),
which is nearly the same but not identical.

This script imports the shared module, re-evaluates the saved patch-distance maps
with it, and writes `metrics_shared_seed=*.json` next to the official metrics so
the two can be compared directly.

    python scripts/eval_shared.py --shared-repo ../_workrepo --shots 1 2 4 8
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "third_party", "AnomalyDINO"))
from src.post_eval import dists2map, mean_top1p  # noqa: E402

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results_VisA", "dinov2_vits14_448"))
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data", "VisA_pytorch", "1cls"))
    ap.add_argument("--shared-repo", required=True,
                    help="path to the course repo (contains src/common/eval.py)")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    # load the shared module by path: the vendored AnomalyDINO code also ships a package
    # named `src`, so a plain import would resolve to the wrong one.
    import importlib.util

    shared_path = os.path.join(os.path.abspath(args.shared_repo), "src", "common", "eval.py")
    if not os.path.exists(shared_path):
        raise SystemExit(f"shared eval module not found: {shared_path}")
    spec = importlib.util.spec_from_file_location("shared_eval", shared_path)
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)

    for shot in args.shots:
        for seed in args.seeds:
            maps_dir = os.path.join(args.results, f"{shot}-shot_preprocess=agnostic",
                                    "anomaly_maps", f"seed={seed}")
            if not os.path.isdir(maps_dir):
                continue
            out = {"shot": shot, "seed": seed, "objects": {}}
            clf, px = [], []
            for cat in CATS:
                scores, labels, maps, masks = [], [], [], []
                for split in ("good", "bad"):
                    img_dir = os.path.join(args.data_root, cat, "test", split)
                    if not os.path.isdir(img_dir):
                        continue
                    for name in sorted(os.listdir(img_dir)):
                        stem, ext = os.path.splitext(name)
                        if ext.lower() not in (".jpg", ".jpeg", ".png"):
                            continue
                        npy = os.path.join(maps_dir, cat, "test", split, stem + ".npy")
                        if not os.path.exists(npy):
                            continue
                        img = cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_GRAYSCALE)
                        grid = np.load(npy)
                        # NB: mean_top1p uses len() to size the top-1% tail, so the array must
                        # be flat (a 2D grid would make len() == rows and fall back to max).
                        scores.append(mean_top1p(np.asarray(grid, np.float64).ravel()))
                        labels.append(0 if split == "good" else 1)
                        maps.append(dists2map(np.asarray(grid, np.float32), img.shape))
                        if split == "good":
                            masks.append(np.zeros(img.shape, np.uint8))
                        else:
                            gt = cv2.imread(os.path.join(args.data_root, cat, "ground_truth",
                                                         split, stem + ".png"),
                                            cv2.IMREAD_GRAYSCALE)
                            masks.append((gt > 0).astype(np.uint8))
                ia = shared.image_auroc(scores, labels) * 100
                pa = shared.pixel_auroc(maps, masks) * 100
                out["objects"][cat] = {"image_auroc": ia, "pixel_auroc": pa, "n_images": len(labels)}
                clf.append(ia)
                px.append(pa)
                print(f"{shot}-shot seed={seed} {cat:12s} image={ia:6.2f} pixel={pa:6.2f} "
                      f"(n={len(labels)})", flush=True)
            out["mean_image_auroc"] = float(np.mean(clf))
            out["mean_pixel_auroc"] = float(np.mean(px))
            p = os.path.join(args.results, f"{shot}-shot_preprocess=agnostic",
                             f"metrics_shared_seed={seed}.json")
            with open(p, "w") as f:
                json.dump(out, f, indent=2)
            print(f"  -> {p}", flush=True)


if __name__ == "__main__":
    main()
