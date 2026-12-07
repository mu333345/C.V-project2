#!/usr/bin/env python3
"""Score an arbitrary shadow probe set with a freshly trained head.

Compact version of synth_head's probe path, used to get the head's numbers at
alpha = 0.90 where the full script stalled under GPU contention.

    python scripts/head_score_set.py --shadow /data/disk1/scratch/ztan932/probe_a090 \
        --categories candle --out /tmp/x.json --dump /tmp/x_scores.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_head import M_PER_REF, TRAIN_FAMILIES, feats, list_images, make_variant, mask_to_grid  # noqa: E402
from synth_head import train_head  # noqa: E402
from synth_probe import load_dino, topk_mean  # noqa: E402

DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
N_CALIB, SHOT, SEED = 20, 8, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow", type=Path, required=True)
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump", type=Path, default=None)
    args = ap.parse_args()
    model = load_dino()
    results, dumped = {}, {}

    for cat in args.categories.split(","):
        t0 = time.time()
        train_dir = DATA / cat / "train" / "good"
        pool = list_images(train_dir)[N_CALIB:]
        refs = pool[SEED * SHOT:(SEED + 1) * SHOT]
        others = [n for n in pool if n not in refs][:3]
        rng = np.random.default_rng(zlib.crc32(f"{cat}|{SHOT}|{SEED}".encode()))
        pos, neg = [], []
        for name in refs:
            bgr = cv2.imread(str(train_dir / name))
            tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            neg.append(tok[gm.ravel()])
            for j in range(M_PER_REF):
                kind = TRAIN_FAMILIES[j % len(TRAIN_FAMILIES)]
                rgb_v, m_v = make_variant(bgr, rng, gm, kind,
                                          [cv2.imread(str(train_dir / n)) for n in others])
                tok_v, gv = feats(model, rgb_v)
                grow = binary_dilation(mask_to_grid(m_v, gv.shape), np.ones((3, 3), bool))
                sel = grow.ravel() & gv.ravel()
                if sel.sum():
                    pos.append(tok_v[sel])
        head = train_head(np.concatenate(pos), np.concatenate(neg), seed=SEED)
        print(f"{cat}: trained in {time.time() - t0:.0f}s", flush=True)

        names, fams, scores = [], [], []
        root = args.shadow / "1cls" / cat / "test"
        for split in ("good", "bad"):
            for name in list_images(root / split):
                bgr = cv2.imread(str(root / split / name))
                tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                with torch.inference_mode():
                    lg = head(torch.from_numpy(tok).to("cuda")).cpu().numpy()
                m = np.full_like(lg, -np.inf)
                m[gm.ravel()] = lg[gm.ravel()]
                scores.append(topk_mean(m.reshape(gm.shape)))
                names.append(name)
                fams.append("normal" if split == "good" else "_".join(name.split("_")[:2]))
        fam = np.array(fams)
        sc = np.array(scores)
        norm = sc[fam == "normal"]
        for f in sorted(set(fam) - {"normal"}):
            auc = float(roc_auc_score(np.r_[np.ones((fam == f).sum()), np.zeros(len(norm))],
                                      np.r_[sc[fam == f], norm]))
            results[f"{cat}|{f}"] = auc
            print(f"  {cat} {f}: {auc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        dumped[cat] = {"names": names, "fam": fams, "scores": [float(s) for s in scores]}

    macro = {}
    for f in sorted({k.split("|")[1] for k in results}):
        v = [results[k] for k in results if k.endswith("|" + f)]
        macro[f] = float(np.mean(v))
    print("\nMACRO " + "  ".join(f"{k}={v:.3f}" for k, v in macro.items()))
    results["macro"] = macro
    args.out.write_text(json.dumps(results, indent=2))
    if args.dump:
        args.dump.write_text(json.dumps(dumped))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
