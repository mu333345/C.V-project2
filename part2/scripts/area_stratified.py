#!/usr/bin/env python3
"""Defect-area stratified comparison of the official score vs the support score.

Pre-registered in report/part3_plan.md section 10.6. Question: does the effect of
spatial-support scoring grow with defect size?

    area      patch cells covered by the ground truth (coverage >= 0.2 on the
              grid of the stored map); images with empty GT are excluded and counted
    strata    four quartiles of the area distribution, computed once over all
              anomalous images of all categories pooled
    AUROC     per (category, stratum): positives = the category's anomalous images
              in that stratum (needs >= 5, else skipped and reported),
              negatives = all of the category's normal images
    delta_s   macro (equal weight over the categories available in stratum s)
              of AUROC_support - AUROC_official, averaged over seeds first
    primary   delta(Q4) - delta(Q1) > 0 with a stratified paired bootstrap CI
    monotone  Spearman rho of delta_s against the stratum's median area

Bootstrap resamples anomalous images within each (category, stratum) cell and
normal images within each category, feeding the same resample to both scorers.

    python scripts/area_stratified.py --maps-root <.../anomaly_maps> \
        --gt-root ~/aiaa3201/data/VisA_pytorch/1cls --shot 8 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DEV = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
PCT, POOL, MIN_POS, NQ = 1.0, 3, 5, 4
COVER = 0.2


def topk_mean(d: np.ndarray, pct: float = PCT) -> float:
    flat = np.sort(np.asarray(d, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def area_cells(gt_path: Path, shape) -> int:
    """Number of grid cells whose GT coverage is at least COVER."""
    if not gt_path.exists():
        return -1
    m = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return -1
    m = (m > 0).astype(np.float32)
    g = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return int((g >= COVER).sum())


def collect(maps_root: Path, gt_root: Path, seed: int, cat: str):
    good, bad = [], []
    for split in ("good", "bad"):
        for f in sorted((maps_root / f"seed={seed}" / cat / "test" / split).glob("*.npy")):
            d = np.load(f).astype(np.float32)
            rec = {"stem": f.stem,
                   "qD": topk_mean(d),
                   "qS": topk_mean(uniform_filter(d, size=POOL, mode="nearest"))}
            if split == "bad":
                rec["area"] = area_cells(gt_root / cat / "ground_truth" / "bad" / f"{f.stem}.png",
                                         d.shape)
                bad.append(rec)
            else:
                good.append(rec)
    return good, bad


def cmp_matrix(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    d = pos[:, None] - neg[None, :]
    return (d > 0).astype(np.float64) + 0.5 * (d == 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True)
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--categories", default=",".join(DEV))
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/area_stratified.json"))
    args = ap.parse_args()
    cats = [c for c in args.categories.split(",") if c]

    # ---- load --------------------------------------------------------
    data, n_empty = {}, 0
    for cat in cats:
        gs, bs = {}, {}
        for seed in args.seeds:
            g, b = collect(args.maps_root, args.gt_root, seed, cat)
            gs[seed], bs[seed] = g, b
        empty = sum(1 for r in bs[args.seeds[0]] if r["area"] <= 0)
        n_empty += empty
        data[cat] = {"goods": gs, "bads": bs, "n_empty": empty}

    # ---- strata over the pooled area distribution ---------------------
    pooled = [r["area"] for cat in cats for r in data[cat]["bads"][args.seeds[0]]
              if r["area"] > 0]
    edges = np.quantile(pooled, np.linspace(0, 1, NQ + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    def stratum(area):
        if area <= 0:
            return None
        return int(np.clip(np.searchsorted(edges, area, side="right") - 1, 0, NQ - 1))

    for cat in cats:
        for seed in args.seeds:
            for r in data[cat]["bads"][seed]:
                r["s"] = stratum(r["area"])

    # ---- cell matrices ------------------------------------------------
    cells = {}   # (cat, s) -> dict with C_D/C_S per seed and sizes
    for cat in cats:
        good = data[cat]["goods"][args.seeds[0]]
        for s in range(NQ):
            pos = [i for i, r in enumerate(data[cat]["bads"][args.seeds[0]])
                   if r["s"] == s]
            if len(pos) < MIN_POS:
                cells[(cat, s)] = {"n_pos": len(pos), "skip": True}
                continue
            CD, CS = [], []
            for seed in args.seeds:
                b = data[cat]["bads"][seed]
                g = data[cat]["goods"][seed]
                CD.append(cmp_matrix(np.array([b[i]["qD"] for i in pos]),
                                     np.array([r["qD"] for r in g])))
                CS.append(cmp_matrix(np.array([b[i]["qS"] for i in pos]),
                                     np.array([r["qS"] for r in g])))
            cells[(cat, s)] = {"n_pos": len(pos), "n_neg": len(good), "skip": False,
                               "CD": CD, "CS": CS}

    # ---- point estimates ---------------------------------------------
    def macro_delta(wp_d, wn_d, bdim):
        """-> (NQ, bdim) macro-averaged deltas, one column per bootstrap draw."""
        out = np.zeros((NQ, bdim))
        for s in range(NQ):
            per_cat = []
            for cat in cats:
                cell = cells[(cat, s)]
                if cell["skip"]:
                    continue
                wp, wn = wp_d[(cat, s)], wn_d[cat]
                denom = wp.sum(1) * wn.sum(1)
                aD = np.mean([((wp @ C) * wn).sum(1) / denom for C in cell["CD"]], axis=0)
                aS = np.mean([((wp @ C) * wn).sum(1) / denom for C in cell["CS"]], axis=0)
                per_cat.append(aS - aD)
            out[s] = np.mean(per_cat, axis=0) if per_cat else np.nan
        return out

    unit_wp = {k: np.ones((1, v["n_pos"])) for k, v in cells.items() if not v["skip"]}
    unit_wn = {cat: np.ones((1, data[cat]["goods"][args.seeds[0]].__len__())) for cat in cats}
    delta_s = macro_delta(unit_wp, unit_wn, 1)[:, 0]
    area_med = [float(np.median([r["area"] for cat in cats
                                 for r in data[cat]["bads"][args.seeds[0]]
                                 if r["s"] == s])) if any(
                    r["s"] == s for cat in cats for r in data[cat]["bads"][args.seeds[0]])
                else float("nan") for s in range(NQ)]

    # ---- bootstrap ----------------------------------------------------
    rng = np.random.default_rng(args.rng)
    B = args.B
    wp, wn = {}, {}
    for cat in cats:
        n_neg = data[cat]["goods"][args.seeds[0]].__len__()
        wn[cat] = rng.multinomial(n_neg, np.full(n_neg, 1.0 / n_neg), size=B).astype(np.float64)
        for s in range(NQ):
            cell = cells[(cat, s)]
            if not cell["skip"]:
                n = cell["n_pos"]
                wp[(cat, s)] = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
    draws = macro_delta(wp, wn, B)
    big_small = draws[NQ - 1] - draws[0]
    lo, hi = np.percentile(big_small, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min(float(np.mean(big_small <= 0)), float(np.mean(big_small >= 0))))
    rho, rho_p = spearmanr(area_med, delta_s) if np.isfinite(area_med).all() else (np.nan, np.nan)

    # ---- report -------------------------------------------------------
    print(f"{args.shot}-shot  seeds={args.seeds}  empty-GT images excluded: {n_empty}\n")
    print(f"{'stratum':<9}{'area_med':>9}{'n_pos':>7}{'n_cats':>7}{'Δ':>9}{'95% CI':>20}")
    for s in range(NQ):
        n_pos = sum(cells[(c, s)]["n_pos"] for c in cats)
        n_cat = sum(1 for c in cats if not cells[(c, s)]["skip"])
        l, h = np.percentile(draws[s], [2.5, 97.5])
        print(f"Q{s + 1:<8}{area_med[s]:>9.1f}{n_pos:>7}{n_cat:>7}{delta_s[s]:>+9.4f}"
              f"   [{l:+.4f}, {h:+.4f}]")
    print(f"\nΔQ4 − ΔQ1 = {delta_s[NQ - 1] - delta_s[0]:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"   p = {p_two:.4f}")
    print(f"Spearman(area, Δ) = {rho:+.3f}  (p={rho_p:.3f})   ->  "
          f"{'SUPPORTED' if (delta_s[NQ - 1] - delta_s[0] > 0 and lo > 0) else 'NOT SUPPORTED'}")

    # per-class deltas, to show whether any category carries the area trend
    per_class = {}
    for cat in cats:
        row = {}
        for s in range(NQ):
            cell = cells[(cat, s)]
            if cell["skip"]:
                row[f"Q{s + 1}"] = None
                continue
            wp1 = np.ones((1, cell["n_pos"]))
            wn1 = np.ones((1, cell["n_neg"]))
            den = wp1.sum(1) * wn1.sum(1)
            aD = np.mean([((wp1 @ C) * wn1).sum(1) / den for C in cell["CD"]])
            aS = np.mean([((wp1 @ C) * wn1).sum(1) / den for C in cell["CS"]])
            row[f"Q{s + 1}"] = float(aS - aD)
        per_class[cat] = row
    print("\nΔ by category and stratum:")
    print(f"{'category':<12}" + "".join(f"{'Q' + str(s + 1):>9}" for s in range(NQ)))
    for cat, row in per_class.items():
        print(f"{cat:<12}" + "".join(
            (f"{row['Q' + str(s + 1)]:>+9.4f}" if row['Q' + str(s + 1)] is not None else f"{'-':>9}")
            for s in range(NQ)))

    print("\nclass composition per stratum:")
    for s in range(NQ):
        comp = {c: cells[(c, s)]["n_pos"] for c in cats if cells[(c, s)]["n_pos"]}
        print(f"  Q{s + 1}: " + ", ".join(f"{k}={v}" for k, v in comp.items()))
    skipped = [f"{c}/Q{s + 1}" for (c, s) in cells if cells[(c, s)]["skip"]]
    if skipped:
        print("  skipped (<%d positives): %s" % (MIN_POS, ", ".join(skipped)))

    out = {"shot": args.shot, "seeds": args.seeds, "categories": cats,
           "n_empty_gt": n_empty, "strata_edges": [float(e) for e in edges[1:-1]],
           "area_median_per_stratum": area_med,
           "delta_per_stratum": delta_s.tolist(),
           "delta_ci": [np.percentile(draws[s], [2.5, 97.5]).tolist() for s in range(NQ)],
           "q4_minus_q1": float(delta_s[NQ - 1] - delta_s[0]),
           "q4_minus_q1_ci": [float(lo), float(hi)], "p_two_sided": p_two,
           "spearman": [float(rho), float(rho_p)],
           "composition": {f"Q{s + 1}": {c: cells[(c, s)]["n_pos"] for c in cats
                                         if cells[(c, s)]["n_pos"]} for s in range(NQ)},
           "per_class_per_stratum": per_class,
           "skipped": skipped}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
