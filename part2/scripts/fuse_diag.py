#!/usr/bin/env python3
"""Isolate where the fused P2 = 1.000 came from.

Recomputes several fusion variants on two categories and reports P2 AUROC for each:
  D            semantic map alone                          (= official)
  C            colour cue alone
  max(D/aD, C/aC)   the pre-registered fusion
  max(D/aD, C)      colour cue without its constant
  max(D,   C/aC)    semantic map without its constant
  D/aD + C/aC       sum instead of max
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_fusion import colour_grid, topk_mean  # noqa: E402
from synth_head import list_images  # noqa: E402

SHADOW = Path("/data/disk1/scratch/ztan932/probe")
MAPS = Path("results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probe/anomaly_maps")
DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")
SHOT, SEED = 8, 0


def main():
    from synth_probe import load_dino
    model = load_dino()

    def pca_mask(bgr):
        with torch.inference_mode():
            t, grid = model.prepare_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            tok = model.extract_features(t)
            m = model.compute_background_mask(tok, grid, threshold=10, masking_type=True)
        return np.asarray(m).reshape(grid)

    for cat in ("candle", "capsules"):
        train_dir = DATA / cat / "train" / "good"
        names = list_images(train_dir)
        refs = names[20 + SEED * SHOT:20 + (SEED + 1) * SHOT]   # skip the 20 calibration images
        ref_v = []
        for n in refs:
            bgr = cv2.imread(str(train_dir / n))
            m = pca_mask(bgr)
            ref_v.append(colour_grid(bgr, m.shape)[m.ravel()])
        tree = cKDTree(np.concatenate(ref_v))

        base = MAPS / f"seed={SEED}" / cat / "test"

        def maps(img_path, npy_path):
            d = np.load(npy_path)
            bgr = cv2.imread(str(img_path))
            v = colour_grid(bgr, d.shape)
            c, _ = tree.query(v, k=1)
            return d.ravel(), c, d.shape

        def scores_of(paths, imgdir):
            rows = []
            for p in paths:
                img = imgdir / (p.stem + ".JPG")
                if not img.exists():
                    img = imgdir / (p.stem + ".jpg")
                rows.append(maps(img, p))
            return rows

        good = scores_of(sorted((base / "good").glob("*.npy")), SHADOW / "1cls" / cat / "test" / "good")
        fam = scores_of(sorted((base / "bad").glob("P2_blob_*.npy")),
                        SHADOW / "1cls" / cat / "test" / "bad")
        a_d = float(np.percentile(np.concatenate([g[0][g[0] > 0] for g in good]), 95))
        a_c = float(np.percentile(np.concatenate([g[1][g[0] > 0] for g in good]), 95))

        def img_score(rows, fn):
            out = []
            for d, c, shape in rows:
                f = fn(d, c).reshape(shape)
                out.append(topk_mean(f))
            return out

        variants = {
            "D": lambda d, c: d,
            "C": lambda d, c: c,
            "max(D/aD,C/aC)": lambda d, c: np.maximum(d / a_d, c / a_c),
            "max(D/aD,C)": lambda d, c: np.maximum(d / a_d, c),
            "max(D,C/aC)": lambda d, c: np.maximum(d, c / a_c),
            "D/aD + C/aC": lambda d, c: d / a_d + c / a_c,
        }
        print(f"\n{cat}  a_D={a_d:.3f}  a_C={a_c:.4f}")
        for name, fn in variants.items():
            sg = img_score(good, fn)
            sf = img_score(fam, fn)
            auc = roc_auc_score([1] * len(sf) + [0] * len(sg), sf + sg)
            print(f"  {name:<16} P2 AUROC = {auc:.3f}   (probe mean {np.mean(sf):.4f}, "
                  f"normal mean {np.mean(sg):.4f})")


if __name__ == "__main__":
    main()
