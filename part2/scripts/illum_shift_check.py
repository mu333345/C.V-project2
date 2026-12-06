#!/usr/bin/env python3
"""Illumination-shift calibration for the colour cue (plan section 3.5).

Training data only. Unused normal training images are split into a reference
group, a calibration group and a query group; the reference and calibration side
get a warm cast and the query side a cool one, so that false positives caused by
illumination can be counted. The same script re-scores the probes with the
normalisation applied, to check that fixing the false positives does not destroy
the sensitivity that made the cue interesting.

    python scripts/illum_shift_check.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_fusion import colour_grid, topk_mean  # noqa: E402
from synth_head import list_images  # noqa: E402

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
FAMS = ["P1_scratch", "P2_blob", "P3_texture", "P4_strong"]
OFFICIAL = {"P1_scratch": 0.983, "P2_blob": 0.503, "P3_texture": 1.000, "P4_strong": 0.994}

CAST_A = np.array([0.85, 1.00, 1.15], np.float32)   # BGR: warm
CAST_B = np.array([1.15, 1.00, 0.85], np.float32)   # BGR: cool
BRIGHT_A, BRIGHT_B = 1.00, 0.95


def apply_cast(img, scale, bright):
    out = img.astype(np.float32) * scale * bright
    return np.clip(out, 0, 255).astype(np.uint8)


def prep(img, mode):
    if mode == "none":
        return img
    if mode == "gw":
        f = img.astype(np.float32)
        means = f.reshape(-1, 3).mean(0)
        target = float(means.mean())
        return np.clip(f * (target / np.maximum(means, 1e-6)), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in (1, 2):
        ch = lab[..., c]
        lab[..., c] = (ch - ch.mean()) / (ch.std() + 1e-6) * 20.0 + 128.0
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def vecs_of(img, mode, grid_shape):
    return colour_grid(prep(img, mode), grid_shape)


def score_against(img, mode, grid_shape, tree):
    v = vecs_of(img, mode, grid_shape)
    d, _ = tree.query(v, k=1)
    return topk_mean(d.reshape(grid_shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(
        "/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls"))
    ap.add_argument("--shadow", type=Path, default=Path("/data/disk1/scratch/ztan932/probe"))
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/illum_shift.json"))
    args = ap.parse_args()

    out = {}
    for cat in CATS:
        train_dir = args.data_root / cat / "train" / "good"
        names = list_images(train_dir)
        A_ref, A_cal, B = names[200:300], names[300:350], names[350:500]
        refs8 = names[20:20 + args.shot]
        grid = None
        res = {}
        for mode in ("none", "gw", "lab"):
            bgr_ref = [cv2.imread(str(train_dir / n)) for n in A_ref]
            if grid is None:
                h, w = bgr_ref[0].shape[:2]
                grid = (32, int(round(32 * w / h)))
            ref_v = np.concatenate([vecs_of(apply_cast(img, CAST_A, BRIGHT_A), mode, grid)
                                    for img in bgr_ref])
            tree = cKDTree(ref_v)
            cal = np.array([score_against(apply_cast(cv2.imread(str(train_dir / n)), CAST_A, BRIGHT_A),
                                          mode, grid, tree) for n in A_cal])
            tau = float(np.percentile(cal, 95))
            fpr = {}
            for cond, scale, bright in (("same", CAST_A, BRIGHT_A), ("shift", CAST_B, BRIGHT_B)):
                sc = np.array([score_against(apply_cast(cv2.imread(str(train_dir / n)), scale, bright),
                                             mode, grid, tree) for n in B])
                fpr[cond] = float((sc > tau).mean())
            res[mode] = {"tau": tau, "fpr_same": fpr["same"], "fpr_shift": fpr["shift"]}

        # probe sensitivity, same normalisation, no cast
        ref_bgr = [cv2.imread(str(train_dir / n)) for n in refs8]
        for mode in ("none", "gw", "lab"):
            rv = np.concatenate([vecs_of(img, mode, grid) for img in ref_bgr])
            tree = cKDTree(rv)
            good = [score_against(cv2.imread(str(args.shadow / "1cls" / cat / "test" / "good" / n)),
                                  mode, grid, tree)
                    for n in sorted(os.listdir(args.shadow / "1cls" / cat / "test" / "good"))]
            aucs = {}
            for fam in FAMS:
                sc = [score_against(cv2.imread(str(args.shadow / "1cls" / cat / "test" / "bad" / f)),
                                    mode, grid, tree)
                      for f in sorted(os.listdir(args.shadow / "1cls" / cat / "test" / "bad"))
                      if f.startswith(fam)]
                from sklearn.metrics import roc_auc_score
                aucs[fam] = float(roc_auc_score([1] * len(sc) + [0] * len(good), sc + good))
            res[mode]["probe"] = aucs
        out[cat] = res
        print(f"{cat:<12}" + "  ".join(
            f"{m}: FPR same={res[m]['fpr_same']:.2f} shift={res[m]['fpr_shift']:.2f} "
            f"P2={res[m]['probe']['P2_blob']:.3f}" for m in ("none", "gw", "lab")), flush=True)

    print(f"\n{'mode':<6}{'FPR same':>10}{'FPR shift':>11}{'P1':>8}{'P2':>8}{'P3':>8}{'P4':>8}")
    macro = {}
    for mode in ("none", "gw", "lab"):
        f_same = float(np.mean([out[c][mode]["fpr_same"] for c in CATS]))
        f_shift = float(np.mean([out[c][mode]["fpr_shift"] for c in CATS]))
        pr = {f: float(np.mean([out[c][mode]["probe"][f] for c in CATS])) for f in FAMS}
        macro[mode] = {"fpr_same": f_same, "fpr_shift": f_shift, "probe": pr}
        print(f"{mode:<6}{f_same:>10.3f}{f_shift:>11.3f}" + "".join(f"{pr[f]:>8.3f}" for f in FAMS))

    gw = macro["gw"]
    ok = (gw["fpr_shift"] < 0.10 and gw["probe"]["P2_blob"] > 0.75
          and all(gw["probe"][f] >= OFFICIAL[f] - 0.05 for f in FAMS if f != "P2_blob"))
    print(f"\nCRITERIA (gw): FPR_shift<0.10 {gw['fpr_shift']:.3f} | P2>0.75 {gw['probe']['P2_blob']:.3f} "
          f"| no-harm {'ok' if all(gw['probe'][f] >= OFFICIAL[f] - 0.05 for f in FAMS if f != 'P2_blob') else 'FAIL'}")
    print(f"COLOUR CUE {'USABLE -> freeze and open the test set' if ok else 'NOT USABLE -> report as is'}")
    out["macro"] = macro
    out["criteria_pass"] = bool(ok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
