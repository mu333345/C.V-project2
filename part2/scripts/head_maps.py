#!/usr/bin/env python3
"""Save the head's per-patch maps on the real test set, then compute pixel AUROC.

Two modes:
  maps    train the head for one (shot, seed) per category and save the 32x35
          logit map of every test image to results_VisA/head_maps/seed=<k>/...
  pixel   upsample those maps exactly as the official pipeline does (dists2map,
          sigma = 4) and compute pixel AUROC per category, including normal
          images whose masks are all-zero, which is the protocol in section 6.2.

    python scripts/head_maps.py maps
    python scripts/head_maps.py pixel
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_head import M_PER_REF, TRAIN_FAMILIES, feats, list_images, make_variant, mask_to_grid  # noqa: E402
from synth_head import train_head  # noqa: E402
from synth_probe import load_dino  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

DATA = Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))  # overridden by --data-root
OUT = Path("results_VisA/head_maps")
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
N_CALIB, SHOT, SEED = 20, 8, 0   # SHOT is overridden by --shot


def build_and_save(cats):
    model = load_dino()
    for cat in cats:
        train_dir = DATA / cat / "train" / "good"
        names = list_images(train_dir)
        pool = names[N_CALIB:]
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

        for split in ("good", "bad"):
            d = DATA / cat / "test" / split
            outdir = OUT / f"seed={SEED}" / cat / "test" / split
            outdir.mkdir(parents=True, exist_ok=True)
            for name in list_images(d):
                bgr = cv2.imread(str(d / name))
                tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                with torch.inference_mode():
                    lg = head(torch.from_numpy(tok).to("cuda")).cpu().numpy()
                m = np.full_like(lg, -np.inf)
                fg = gm.ravel()
                m[fg] = lg[fg]
                np.save(outdir / (Path(name).stem + ".npy"),
                        m.reshape(gm.shape).astype(np.float32))
        print(f"{cat}: maps written", flush=True)


def pixel_auroc(cats):
    """Use the project's own evaluator so the two parts share one implementation."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, where src/ lives
    from src.common.eval import pixel_auroc as official_pixel_auroc  # noqa: E402
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "AnomalyDINO" / "src"))
    from utils import dists2map  # noqa: E402

    out = {}
    for cat in cats:
        maps, masks = [], []
        for split in ("good", "bad"):
            for f in sorted((OUT / f"seed={SEED}" / cat / "test" / split).glob("*.npy")):
                d = np.load(f)
                img = cv2.imread(str(DATA / cat / "test" / split / (f.stem + ".JPG")))
                if img is None:
                    img = cv2.imread(str(DATA / cat / "test" / split / (f.stem + ".jpg")))
                maps.append(dists2map(np.nan_to_num(d, neginf=0.0), img.shape))
                if split == "bad":
                    gt = cv2.imread(str(DATA / cat / "ground_truth" / "bad" / (f.stem + ".png")),
                                    cv2.IMREAD_GRAYSCALE)
                    masks.append(cv2.resize((gt > 0).astype(np.uint8), (img.shape[1], img.shape[0]),
                                            interpolation=cv2.INTER_NEAREST))
                else:
                    masks.append(np.zeros(img.shape[:2], np.uint8))
        out[cat] = float(official_pixel_auroc(maps, masks, size=None))
        print(f"{cat:<12} pixel AUROC {out[cat]:.4f}", flush=True)
    out["macro"] = float(np.mean([v for k, v in out.items() if k != "macro"]))
    print("MACRO pixel AUROC %.4f" % out["macro"])
    dest = Path(f"results/part2_summary/head_pixel_auroc_shot{SHOT}_seed{SEED}.json")
    dest.write_text(json.dumps(out, indent=2))
    if SHOT == 8 and SEED == 0:
        Path("results/part2_summary/head_pixel_auroc.json").write_text(json.dumps(out, indent=2))
    print(f"written to {dest}")


def main():
    global DATA, SHOT, OUT, SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["maps", "pixel"])
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--shot", type=int, default=SHOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-root", type=Path, default=None)
    args = ap.parse_args()
    DATA, SHOT, SEED = args.data_root, args.shot, args.seed
    if args.out_root:
        OUT = args.out_root
    cats = [c for c in args.categories.split(",") if c]
    build_and_save(cats) if args.mode == "maps" else pixel_auroc(cats)


if __name__ == "__main__":
    main()
