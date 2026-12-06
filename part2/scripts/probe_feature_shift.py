#!/usr/bin/env python3
"""How far does each probe family move the frozen DINOv2 patch feature?

Part 3 mechanism check. The probes showed that soft colour blobs (P2) score at
chance under the official nearest-neighbour metric, and a discriminative head
trained on the same kind of blobs barely helps. If the injected patch is not
moved in feature space, then neither metric can see it, and the blind spot is a
property of the frozen backbone rather than of the aggregation.

For every probe image we compare the patch feature at the injected cells with the
same cell in the clean source image (cosine distance), and report the mean:

    P2 (soft blob)  small  -> the perturbation is nearly invisible to DINOv2
    P3 (texture)    large  -> the feature moves a lot

    python scripts/probe_feature_shift.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_probe import CATS, FAMILIES, START, load_dino  # noqa: E402
from synth_head import feats, list_images, mask_to_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(
        "/data/disk1/home/ztan932/aiaa3201/data/VisA_pytorch/1cls"))
    ap.add_argument("--probe", type=Path, default=Path("/data/disk1/scratch/ztan932/probe"))
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--out", type=Path,
                    default=Path("results/part2_summary/probe_feature_shift.json"))
    args = ap.parse_args()

    model = load_dino()
    res = {}
    for cat in args.categories.split(","):
        train_dir = args.data_root / cat / "train" / "good"
        names = list_images(train_dir)
        res[cat] = {}
        for fam in FAMILIES:
            vals = []
            for i in range(0, 50, max(1, 50 // args.per_family)):
                stem = f"{fam}_{i:03d}"
                inj = cv2.imread(str(args.probe / "1cls" / cat / "test" / "bad" / f"{stem}.JPG"))
                if inj is None:
                    continue
                mask = cv2.imread(str(args.probe / "1cls" / cat / "ground_truth" / "bad" /
                                      f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
                clean = cv2.imread(str(train_dir / names[START + i]))
                tc, mc = feats(model, cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
                ti, mi = feats(model, cv2.cvtColor(inj, cv2.COLOR_BGR2RGB))
                if tc.shape != ti.shape:
                    continue
                sel = mask_to_grid(mask, mi.shape).ravel() & mi.ravel()
                if sel.sum() == 0:
                    continue
                a, b = tc[sel], ti[sel]
                a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
                b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
                vals.append(float(np.mean(1 - (a * b).sum(1))))
            res[cat][fam] = float(np.mean(vals)) if vals else float("nan")
        print(f"{cat:<12}" + "".join(f"{f[:10]}={res[cat][f]:.3f}  " for f in FAMILIES), flush=True)

    macro = {f: float(np.nanmean([res[c][f] for c in res])) for f in FAMILIES}
    print("\nMACRO feature shift (1-cos at injected cells): " +
          "  ".join(f"{f}={macro[f]:.4f}" for f in FAMILIES))
    res["macro"] = macro
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
