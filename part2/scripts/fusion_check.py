#!/usr/bin/env python3
"""Is "replace kNN with the head" the wrong integration, or is the feature blind?

Five rules, fixed before the run, on 8 references, seeds 0/1/2, six categories:

  1 knn        the official score alone
  2 head       the discriminator alone (what Part 3 does)
  3 mix        alpha * rank(knn) + (1-alpha) * rank(head), alpha chosen on the 20
               calibration images of each category and nowhere else
  4 gate       use the head only where the official score falls inside the central
               90 % of its own calibration distribution, i.e. where kNN is unsure
  5 oracle     per image max of the two ranks -- not deployable, an upper bound on
               what any per-image selection between the two could achieve

Ranks are within-category percentile ranks over the evaluation images; that is
transductive but label-free, and it is applied identically to every rule.

The calibration set holds 20 normal images and no anomalous ones, so accuracy cannot
select alpha there. The rule used is the conservative one that the set does support:
take the alpha whose fused scores have the lowest 95th percentile on the calibration
images, i.e. the one that earns the lowest threshold at a fixed 5 % false-alarm rate.
The head is retrained per (category, seed) with the same code and seed as the maps, so
its calibration scores are the ones that head produces.

    python scripts/fusion_check.py --csv <complete measurements_seed0.csv> --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_head import M_PER_REF, TRAIN_FAMILIES, feats, list_images, make_variant, mask_to_grid, train_head  # noqa: E402
from synth_probe import load_dino  # noqa: E402

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOT = 8
N_CALIB = 20
ALPHAS = np.round(np.arange(0, 1.0001, 0.1), 2)
DATA = Path.home() / "aiaa3201" / "data" / "VisA_pytorch" / "1cls"


def top1p(d):
    v = np.asarray(d, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    v = np.sort(v)[::-1]
    return float(v[:max(1, int(round(len(v) * 0.01)))].mean())


def train_and_score(model, cat, seed, calib_names):
    """Train the head exactly as head_maps.py does, then score calib and test images."""
    train_dir = DATA / cat / "train" / "good"
    names = list_images(train_dir)
    pool = names[N_CALIB:]
    refs = pool[seed * SHOT:(seed + 1) * SHOT]
    others = [n for n in pool if n not in refs][:3]
    rng = np.random.default_rng(zlib.crc32(f"{cat}|{SHOT}|{seed}".encode()))
    pos, neg = [], []
    others_bgr = [cv2.imread(str(train_dir / n)) for n in others]
    for name in refs:
        bgr = cv2.imread(str(train_dir / name))
        tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        neg.append(tok[gm.ravel()])
        for j in range(M_PER_REF):
            kind = TRAIN_FAMILIES[j % len(TRAIN_FAMILIES)]
            rgb_v, m_v = make_variant(bgr, rng, gm, kind, others_bgr)
            tok_v, gv = feats(model, rgb_v)
            grow = binary_dilation(mask_to_grid(m_v, gv.shape), np.ones((3, 3), bool))
            sel = grow.ravel() & gv.ravel()
            if sel.sum():
                pos.append(tok_v[sel])
    head = train_head(np.concatenate(pos), np.concatenate(neg), seed=seed)

    def score_path(path):
        bgr = cv2.imread(str(path))
        tok, gm = feats(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            lg = head(torch.from_numpy(tok).to("cuda")).cpu().numpy()
        m = np.full_like(lg, -np.inf)
        m[gm.ravel()] = lg[gm.ravel()]
        return top1p(m.reshape(gm.shape))

    calib = [score_path(train_dir / n) for n in calib_names]
    return np.array(calib)


def map_dir(seed):
    """Where head_maps.py wrote this seed's logit maps."""
    base = Path("results_VisA")
    for cand in (base / "head_maps", base / f"head_maps_seed{seed}"):
        d = cand / f"seed={seed}"
        if d.exists():
            return d
    raise SystemExit(f"no cached maps for seed {seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--data-root", type=Path, default=DATA)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    calib = json.loads((Path(__file__).resolve().parents[2] / "splits" / "calib_indices.json").read_text())
    model = load_dino()

    out = {"config": "8-shot", "rules": ["knn", "head", "mix", "gate", "oracle"],
           "alpha_rule": "lowest 95th percentile of the fused calibration scores",
           "per_seed": {}}
    for seed in args.seeds:
        table = {r: {} for r in out["rules"]}
        alphas = {}
        for cat in CATS:
            items = []
            for r in rows:
                if r["Object"] != cat or not r["Sample"].startswith(("good/", "bad/")):
                    continue
                split, name = r["Sample"].split("/")
                items.append((args.data_root / cat / "test" / split / name,
                              0 if split == "good" else 1, float(r["Anomaly_Score"])))
            if not items:
                continue
            # official score on the calibration images comes from the stored thresholds file
            oc = np.array(json.load(open(Path(__file__).resolve().parents[2] / "demo" / "thresholds.json"))[cat]["scores"])
            hc = train_and_score(model, cat, seed, calib[cat])
            htest = np.array([top1p(np.load(map_dir(seed) / cat / "test" / (p.parent.name) /
                                             (p.stem + ".npy"))) for p, _, _ in items])
            y = np.array([l for _, l, _ in items])
            off = np.array([s for _, _, s in items])
            ro, rh = rankdata(off) / len(off), rankdata(htest) / len(htest)
            rco, rch = rankdata(oc) / len(oc), rankdata(hc) / len(hc)
            # alpha from calibration only
            p95 = {a: np.percentile(a * rco + (1 - a) * rch, 95) for a in ALPHAS}
            a_star = min(p95, key=p95.get)
            alphas[cat] = float(a_star)
            lo, hi = np.percentile(rco, 5), np.percentile(rco, 95)
            gate = np.where((ro >= lo) & (ro <= hi), rh, ro)
            table["knn"][cat] = roc_auc_score(y, off)
            table["head"][cat] = roc_auc_score(y, htest)
            table["mix"][cat] = roc_auc_score(y, a_star * ro + (1 - a_star) * rh)
            table["gate"][cat] = roc_auc_score(y, gate)
            table["oracle"][cat] = roc_auc_score(y, np.maximum(ro, rh))
            print(f"  seed{seed} {cat:<11} knn {table['knn'][cat]:.4f} head {table['head'][cat]:.4f} "
                  f"mix {table['mix'][cat]:.4f} (a={a_star:.1f}) gate {table['gate'][cat]:.4f} "
                  f"oracle {table['oracle'][cat]:.4f}", flush=True)
        out["per_seed"][str(seed)] = {"per_category": table, "alpha": alphas,
                                      "macro": {r: float(np.mean([table[r][c] for c in CATS])) for r in out["rules"]}}
        print(f"seed{seed} macro:", {r: round(out["per_seed"][str(seed)]["macro"][r], 4) for r in out["rules"]}, flush=True)

    out["macro_mean"] = {r: float(np.mean([out["per_seed"][str(s)]["macro"][r] for s in args.seeds]))
                         for r in out["rules"]}
    out["macro_std"] = {r: float(np.std([out["per_seed"][str(s)]["macro"][r] for s in args.seeds], ddof=1))
                        if len(args.seeds) > 1 else 0.0 for r in out["rules"]}
    Path("results/part2_summary/fusion_check.json").write_text(json.dumps(out, indent=2))
    print("FINAL", {r: f"{out['macro_mean'][r]:.4f}" for r in out["rules"]})


if __name__ == "__main__":
    main()
