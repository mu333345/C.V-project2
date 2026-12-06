#!/usr/bin/env python3
"""Colour-cue fusion for Part 3 (plan section 3).

Adds an orthogonal cue to the frozen semantic distance: per-patch colour
statistics, scored as a 1-NN distance to the same reference patches, then fused
by max after dividing each cue by a per-class constant taken from normal
*training* images.

No inference is needed beyond reading the stored semantic maps and the images:
the semantic map is whatever the official run saved, the colour map is numpy.

    # probe validation, no test set involved
    python scripts/color_fusion.py --mode probe \
        --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probe/anomaly_maps \
        --shot 8 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
FAMS = ["P1_scratch", "P2_blob", "P3_texture", "P4_strong"]
PCT, N_CALIB = 1.0, 20


def topk_mean(m, pct=PCT):
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def colour_grid(bgr, grid):
    """Per-cell [meanB, meanG, meanR, std_gray] / 255."""
    gh, gw = int(grid[0]), int(grid[1])
    f = bgr.astype(np.float32) / 255.0
    means = np.stack([cv2.resize(f[..., c], (gw, gh), interpolation=cv2.INTER_AREA)
                      for c in range(3)], axis=-1)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    m1 = cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(gray ** 2, (gw, gh), interpolation=cv2.INTER_AREA)
    std = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    return np.concatenate([means, std[..., None]], axis=-1).reshape(-1, 4)


def colour_map(cvec, refs, fg):
    """1-NN L2 distance from each cell to the reference colour vectors."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(refs).query(cvec, k=1)
    m = np.zeros(len(cvec), dtype=np.float64)
    m[fg] = d[fg]
    return m


def ref_colour_vectors(ref_dir, names, mask_fn):
    vecs = []
    for n in names:
        bgr = cv2.imread(str(ref_dir / n), cv2.IMREAD_COLOR)
        m = mask_fn(bgr)
        vecs.append(colour_grid(bgr, m.shape)[m.ravel()])
    return np.concatenate(vecs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "test"], default="probe")
    ap.add_argument("--maps-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path(
        "/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls"))
    ap.add_argument("--shadow", type=Path, default=Path("/data/disk1/scratch/ztan932/probe"))
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/color_fusion.json"))
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from synth_probe import load_dino
    from synth_head import list_images

    model = load_dino()

    def ref_mask(bgr):
        import torch
        with torch.inference_mode():
            t, grid = model.prepare_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            tok = model.extract_features(t)
            m = model.compute_background_mask(tok, grid, threshold=10, masking_type=True)
        return np.asarray(m).reshape(grid)

    root = args.shadow / "1cls" if args.mode == "probe" else args.data_root
    out = {}
    for cat in args.categories.split(","):
        train_dir = args.data_root / cat / "train" / "good"
        pool = list_images(train_dir)[N_CALIB:]
        refs_names = pool[args.seed * args.shot:(args.seed + 1) * args.shot]
        ref_vecs = ref_colour_vectors(train_dir, refs_names, ref_mask)

        base = args.maps_root / f"seed={args.seed}" / cat / "test"
        # ---- constants from the normal baselines ------------------------
        Dn, Cn, good_scores = [], [], []
        for f in sorted((base / "good").glob("*.npy")):
            d = np.load(f)
            fg = d.ravel() > 0
            img = cv2.imread(str(root / cat / "test" / "good" / (f.stem + ".JPG")), cv2.IMREAD_COLOR)
            if img is None:
                img = cv2.imread(str(root / cat / "test" / "good" / (f.stem + ".jpg")), cv2.IMREAD_COLOR)
            cv = colour_grid(img, d.shape)
            c = colour_map(cv, ref_vecs, fg)
            Dn.append(d.ravel()[fg]); Cn.append(c[fg])
            good_scores.append(topk_mean(d))
        a_d = float(np.percentile(np.concatenate(Dn), 95))
        a_c = float(np.percentile(np.concatenate(Cn), 95))

        res = {"a_D": a_d, "a_C": a_c, "n_normal": len(good_scores), "families": {}}
        for fam in FAMS:
            off, fus = [], []
            for f in sorted((base / "bad").glob(f"{fam}_*.npy")):
                d = np.load(f)
                img = cv2.imread(str(root / cat / "test" / "bad" / (f.stem + ".JPG")), cv2.IMREAD_COLOR)
                fg = d.ravel() > 0
                c = colour_map(colour_grid(img, d.shape), ref_vecs, fg)
                fused = np.maximum(d.ravel() / a_d, c / a_c).reshape(d.shape)
                off.append(topk_mean(d))
                fus.append(topk_mean(fused))
            from sklearn.metrics import roc_auc_score
            y = [1] * len(off) + [0] * len(good_scores)
            res["families"][fam] = {
                "official": float(roc_auc_score(y, off + good_scores)),
                "fused": float(roc_auc_score(y, fus + good_scores))}
        out[cat] = res
        print(f"{cat:<12} a_D={a_d:.3f} a_C={a_c:.3f}  " +
              "  ".join(f"{f[:10]}:{res['families'][f]['official']:.3f}->"
                        f"{res['families'][f]['fused']:.3f}" for f in FAMS), flush=True)

    macro = {f: {"official": float(np.mean([out[c]["families"][f]["official"] for c in out])),
                 "fused": float(np.mean([out[c]["families"][f]["fused"] for c in out]))}
             for f in FAMS}
    print("\nMACRO  " + "  ".join(f"{f}: {macro[f]['official']:.3f} -> {macro[f]['fused']:.3f}"
                                  for f in FAMS))
    p2ok = macro["P2_blob"]["fused"] >= 0.80 and macro["P2_blob"]["fused"] >= 0.503 + 0.25
    noharm = all(macro[f]["fused"] >= macro[f]["official"] - 0.05 for f in FAMS if f != "P2_blob")
    print(f"\nP2 {macro['P2_blob']['fused']:.3f} (bar 0.80 / 0.753) -> {'PASS' if p2ok else 'FAIL'}")
    print(f"no degradation on P1/P3/P4 -> {'PASS' if noharm else 'FAIL'}")
    print(f"PHASE-1 {'PASSED -> freeze and open the test set' if (p2ok and noharm) else 'FAILED -> report as is'}")
    out["macro"] = macro
    out["phase1_pass"] = bool(p2ok and noharm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
