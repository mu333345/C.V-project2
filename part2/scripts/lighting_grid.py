#!/usr/bin/env python3
"""Sweep the lighting-suppression hyper-parameters once per image load.

Loads the stored patch-distance maps and the test images a single time, caches
the lighting priori for each mode, and then evaluates the whole (mode, p, beta)
grid in memory.

    python scripts/lighting_grid.py --maps-root <...> --data-root <...> --out grid.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lighting_suppression import CATEGORIES, lighting_prior, load_split, make_img_path, topk_mean  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/lighting_grid.json"))
    args = ap.parse_args()

    # ---- load once -------------------------------------------------------
    data = {}
    for cat in CATEGORIES:
        for split, lab in (("good", 0), ("bad", 1)):
            for stem, d in load_split(args.maps_root, cat, split):
                img = make_img_path(args.data_root, cat, split, stem)
                data[(cat, split, stem)] = {
                    "d": d, "label": lab,
                    "prior": {m: lighting_prior(img, d.shape, m)
                              for m in ("high", "shadow", "both")},
                }

    def evaluate(mode: str, p: float, beta: float) -> dict:
        res = {}
        for cat in CATEGORIES:
            scores, labels = [], []
            for (c, split, stem), rec in data.items():
                if c != cat:
                    continue
                d = rec["d"]
                if mode == "none" or beta <= 0:
                    d2 = d
                else:
                    prior = rec["prior"][mode]
                    tau = float(np.percentile(prior, p))
                    d2 = d * np.where(prior > tau, 1.0 - beta, 1.0)
                scores.append(topk_mean(d2))
                labels.append(rec["label"])
            res[cat] = float(roc_auc_score(labels, scores))
        res["MEAN"] = float(np.mean([res[c] for c in CATEGORIES]))
        return res

    rows = []
    # baseline
    rows.append(("none", 0.0, 0.0, evaluate("none", 0, 0)))
    for mode in ("high", "shadow", "both"):
        for p in (90.0, 95.0, 99.0):
            for beta in (0.5, 1.0):
                rows.append((mode, p, beta, evaluate(mode, p, beta)))

    print(f"{'mode':<8}{'p':>6}{'beta':>6}" + "".join(f"{c[:9]:>10}" for c in CATEGORIES) + f"{'MEAN':>9}")
    for mode, p, beta, r in rows:
        print(f"{mode:<8}{p:>6.0f}{beta:>6.1f}" + "".join(f"{r[c]:>10.4f}" for c in CATEGORIES)
              + f"{r['MEAN']:>9.4f}")

    base = rows[0][3]["MEAN"]
    best = max(rows, key=lambda t: t[3]["MEAN"])
    print(f"\nbaseline MEAN = {base:.4f}   best = {best[3]['MEAN']:.4f} "
          f"({best[0]}, p={best[1]:.0f}, beta={best[2]:.1f})  delta = {best[3]['MEAN'] - base:+.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        [{"mode": m, "p": p, "beta": b, "image_auroc": r} for m, p, b, r in rows], indent=2))


if __name__ == "__main__":
    main()
