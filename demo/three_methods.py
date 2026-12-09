#!/usr/bin/env python3
"""One image, three methods, heatmaps side by side.

Part 1 (template difference), Part 2 (official AnomalyDINO) and Part 3 (the
discriminator) scored on the same image from the same 8 references. The three maps
live on different scales, so each is normalised to its own range - what is being
compared is where each method puts its response, not how tall it is.

    python three_methods.py --image .../053.JPG --category chewinggum --out triptych.png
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

from demo_lib import (CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, REPO, CategoryBank,
                      heatmap_overlay, load_model, top1p_mean)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "part2" / "scripts"))
from demo_lib import dists2map                      # noqa: E402
from synth_head import (M_PER_REF, TRAIN_FAMILIES, feats, list_images,  # noqa: E402
                        make_variant, mask_to_grid, train_head)
from synth_probe import load_dino                   # noqa: E402
from src.baseline_template.run import anomaly_map   # noqa: E402

TEMPLATE_CFG = {"metric": "abs_gray", "agg": "min", "align": "shift",
                "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0}
N_CALIB = 20


def _jet(up: np.ndarray, rgb: np.ndarray):
    up = (up - up.min()) / (up.max() - up.min() + 1e-9)
    heat = cv2.cvtColor(cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)
    return (0.55 * rgb + 0.45 * heat).astype(np.uint8)


def template_map(category, image_path, data_root, splits, shot=8, seed=0):
    refs = json.loads((Path(splits) / f"refs_shot{shot}_seed{seed}.json").read_text())[category]
    refs_bgr = [cv2.imread(str(Path(data_root) / category / "train" / "good" / n)) for n in refs]
    test = cv2.imread(str(image_path))
    m = anomaly_map(test, refs_bgr, TEMPLATE_CFG)
    return {"rgb": cv2.cvtColor(test, cv2.COLOR_BGR2RGB), "map": m,
            "score": float(m.max()), "name": "Part 1  template difference", "score_label": "max residual"}


def head_map(category, image_path, data_root, splits, shot=8, seed=0):
    """Train the discriminator for this (category, shot, seed) and score one image."""
    model = load_dino()
    train_dir = Path(data_root) / category / "train" / "good"
    names = list_images(train_dir)
    pool = names[N_CALIB:]
    refs = pool[seed * shot:(seed + 1) * shot]
    others = [n for n in pool if n not in refs][:3]
    rng = np.random.default_rng(zlib.crc32(f"{category}|{shot}|{seed}".encode()))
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
    head = train_head(np.concatenate(pos), np.concatenate(neg), seed=seed)

    bgr = cv2.imread(str(image_path))
    tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with torch.inference_mode():
        lg = head(torch.from_numpy(tok).to("cuda" if torch.cuda.is_available() else "cpu")).cpu().numpy()
    m = np.full_like(lg, -np.inf)
    m[gm.ravel()] = lg[gm.ravel()]
    m = m.reshape(gm.shape)
    return {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "map": m,
            "score": float(top1p_mean(m)), "name": "Part 3  discriminator",
            "score_label": "top-1 % logit"}


def official_map(model, category, image_path, data_root, splits, shot=8, seed=0):
    bank = CategoryBank(model, category, data_root, splits, shot, seed)
    res = bank.score(image_path)
    return {"rgb": res["image"], "map": res["map"], "score": res["score"],
            "name": "Part 2  official AnomalyDINO", "score_label": "top-1 % distance"}


def build(category, image_path, data_root=DEFAULT_DATA, splits=DEFAULT_SPLITS):
    model = load_model()
    p2 = official_map(model, category, image_path, data_root, splits)
    p1 = template_map(category, image_path, data_root, splits)
    p3 = head_map(category, image_path, data_root, splits)
    for d in (p1, p2, p3):
        shape = d["rgb"].shape[:2]
        m = np.asarray(d["map"], dtype=np.float64)
        if m.shape != shape:
            # The head's background is -inf (0 for the official distance). -inf survives
            # the resize and the gaussian, and the min-max normalisation then turns the
            # whole panel into NaN, which renders as a single flat colour. Replace it with
            # the smallest finite value first, as the paper's figure script does.
            finite = np.isfinite(m)
            m = np.where(finite, m, m[finite].min() if finite.any() else 0.0)
            up = dists2map(m, (shape[0], shape[1], 3))
        else:
            up = m
        d["overlay"] = _jet(np.asarray(up, dtype=np.float64), d["rgb"])
    return [p1, p2, p3]


def triptych(methods, gt_path=None, width=1280):
    """input | GT | the three heatmaps, as one wide strip."""
    rgb = methods[0]["rgb"]
    panels = [rgb]
    if gt_path and Path(gt_path).exists():
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        gt = ((gt > 0).astype(np.uint8)) * 255
        panels.append(cv2.cvtColor(cv2.resize(gt, (rgb.shape[1], rgb.shape[0]),
                                              interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR))
    panels += [m["overlay"] for m in methods]
    h = 360
    rows = [cv2.resize(cv2.cvtColor(p, cv2.COLOR_RGB2BGR), (int(p.shape[1] * h / p.shape[0]), h))
            for p in panels]
    return np.hstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--category", choices=CATEGORIES, required=True)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--gt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("triptych.png"))
    args = ap.parse_args()

    methods = build(args.category, args.image, args.data_root, args.splits)
    for m in methods:
        print(f"{m['name']:<32} {m['score_label']:<16} {m['score']:.4f}")
    cv2.imwrite(str(args.out), triptych(methods, args.gt))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
