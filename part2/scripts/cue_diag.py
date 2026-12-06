#!/usr/bin/env python3
"""What does the colour cue actually score on the probes, under each masking choice?

The fused run reported P2 0.503 -> 1.000, but a later check that used every cell
(background included) put the colour cue alone near chance. This script separates
the two choices so the number reported in the paper is not an artefact of masking:

  A  reference vectors on the PCA foreground, query masked to the semantic map's
     foreground (this is what the pre-registration describes)
  B  every cell on both sides (what the illumination check used)
  C  reference foreground, query all cells

    python scripts/cue_diag.py
"""
from __future__ import annotations

import json
import os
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

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
FAMS = ["P1_scratch", "P2_blob", "P3_texture", "P4_strong"]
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

    out = {}
    for cat in CATS:
        train_dir = DATA / cat / "train" / "good"
        names = list_images(train_dir)
        refs = names[20 + SEED * SHOT:20 + (SEED + 1) * SHOT]   # skip the 20 calibration images
        ref_fg, ref_all = [], []
        for n in refs:
            bgr = cv2.imread(str(train_dir / n))
            m = pca_mask(bgr)
            v = colour_grid(bgr, m.shape)
            ref_fg.append(v[m.ravel()])
            ref_all.append(v)
        tree_fg = cKDTree(np.concatenate(ref_fg))
        tree_all = cKDTree(np.concatenate(ref_all))

        base = MAPS / f"seed={SEED}" / cat / "test"

        def score(img_path, npy_path):
            d = np.load(npy_path)
            bgr = cv2.imread(str(img_path))
            v = colour_grid(bgr, d.shape)
            fg = d.ravel() > 0
            res = {}
            for tag, tree, use_fg in (("A", tree_fg, True), ("B", tree_all, False),
                                      ("C", tree_fg, False)):
                dist, _ = tree.query(v, k=1)
                m = np.zeros(len(dist))
                if use_fg:
                    m[fg] = dist[fg]
                else:
                    m = dist
                res[tag] = topk_mean(m.reshape(d.shape))
            return res

        good = [score(SHADOW / "1cls" / cat / "test" / "good" / (p.stem + ".JPG"), p)
                for p in sorted((base / "good").glob("*.npy"))]
        if len(good) < 10:   # fall back to the original extension
            good = [score(SHADOW / "1cls" / cat / "test" / "good" / (p.stem + ".jpg"), p)
                    for p in sorted((base / "good").glob("*.npy"))]
        good = {t: [g[t] for g in good] for t in "ABC"}

        res = {fam: {} for fam in FAMS}
        for fam in FAMS:
            fam_scores = {t: [] for t in "ABC"}
            for p in sorted((base / "bad").glob(f"{fam}_*.npy")):
                s = score(SHADOW / "1cls" / cat / "test" / "bad" / (p.stem + ".JPG"), p)
                for t in "ABC":
                    fam_scores[t].append(s[t])
            for t in "ABC":
                res[fam][t] = float(roc_auc_score([1] * len(fam_scores[t]) + [0] * len(good[t]),
                                                  fam_scores[t] + good[t]))
        out[cat] = res
        print(f"{cat:<12}" + "  ".join(
            f"{f}: A={res[f]['A']:.3f} B={res[f]['B']:.3f} C={res[f]['C']:.3f}" for f in FAMS),
            flush=True)

    print("\nMACRO  " + "  ".join(
        f"{f}: A={np.mean([out[c][f]['A'] for c in CATS]):.3f} "
        f"B={np.mean([out[c][f]['B'] for c in CATS]):.3f} "
        f"C={np.mean([out[c][f]['C'] for c in CATS]):.3f}" for f in FAMS))
    Path("results/part2_summary/cue_diag.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/cue_diag.json")


if __name__ == "__main__":
    main()
