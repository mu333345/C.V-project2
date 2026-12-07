#!/usr/bin/env python3
"""G1: did the head learn its own synthetic task? (plan section 6)

Patch-level held-out evaluation. For each category the head is trained exactly as
in synth_head.py (same references, same families, same MLP), then scored on fresh
synthetic samples built from *other* normal images, with the exact mask as the
patch-level ground truth. Positives are cells inside the mask, negatives are
foreground cells well outside it (dilated mask excluded), so boundary cells do
not blur the answer.

    python scripts/head_patch_eval.py
"""
from __future__ import annotations

import argparse
import json
import sys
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
from synth_probe import foreground_mask, load_dino  # noqa: E402

DATA = Path("/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls")
N_CALIB, SHOT, SEED = 20, 8, 0
HELD_START, HELD_N = 400, 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default="candle,capsules,cashew,chewinggum,fryum,pipe_fryum")
    args = ap.parse_args()
    model = load_dino()

    out = {}
    for cat in args.categories.split(","):
        train_dir = DATA / cat / "train" / "good"
        names = list_images(train_dir)
        pool = names[N_CALIB:]
        refs = pool[SEED * SHOT:(SEED + 1) * SHOT]
        others = [n for n in pool if n not in refs][:3]

        # ---- train (identical to synth_head.py) --------------------------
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

        # ---- held-out synthetic samples ---------------------------------
        rng2 = np.random.default_rng(zlib.crc32(f"{cat}|held".encode()))
        ys, ss = [], []
        for i in range(HELD_N):
            bgr = cv2.imread(str(train_dir / names[HELD_START + i]))
            gm = foreground_mask(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            for j in range(4):
                kind = TRAIN_FAMILIES[j % len(TRAIN_FAMILIES)]
                rgb_v, m_v = make_variant(bgr, rng2, gm, kind,
                                          [cv2.imread(str(train_dir / n)) for n in others])
                tok_v, gv = feats(model, rgb_v)
                core = mask_to_grid(m_v, gv.shape)
                far = ~binary_dilation(core, np.ones((5, 5), bool))
                with torch.inference_mode():
                    lg = head(torch.from_numpy(tok_v).to("cuda")).cpu().numpy()
                p = core.ravel() & gv.ravel()
                n_ = far.ravel() & gv.ravel()
                ys.append(np.concatenate([np.ones(p.sum()), np.zeros(n_.sum())]))
                ss.append(np.concatenate([lg[p], lg[n_]]))
        y = np.concatenate(ys)
        s = np.concatenate(ss)
        auc = float(roc_auc_score(y, s))
        acc = float(((s > 0) == (y > 0.5)).mean())
        out[cat] = {"patch_auc": auc, "patch_acc": acc, "n_pos": int((y == 1).sum()),
                    "n_neg": int((y == 0).sum())}
        print(f"{cat:<12} patch AUC {auc:.3f}  acc {acc:.3f}  "
              f"({out[cat]['n_pos']} pos / {out[cat]['n_neg']} neg)", flush=True)

    m_auc = float(np.mean([v["patch_auc"] for v in out.values()]))
    m_acc = float(np.mean([v["patch_acc"] for v in out.values()]))
    if m_auc >= 0.75:
        verdict = "LEARNED the synthetic task -> the tie with 1-NN is not a training failure"
    elif m_auc <= 0.60:
        verdict = "DID NOT LEARN -> restate as 'the head failed to learn the synthetic task'"
    else:
        verdict = "PARTIAL learning -> write the number, do not generalise"
    print(f"\nmacro patch AUC {m_auc:.3f}  acc {m_acc:.3f}\n{verdict}")
    out["macro"] = {"patch_auc": m_auc, "patch_acc": m_acc, "verdict": verdict}
    Path("results/part2_summary/head_patch_eval.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/head_patch_eval.json")


if __name__ == "__main__":
    main()
