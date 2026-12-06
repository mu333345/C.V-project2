#!/usr/bin/env python3
"""Part 3 — spatial-support-aware image score for AnomalyDINO.

Failure mode (measured): the defect is usually the single most distant patch, but
`mean(top 1 %)` spends 11 slots, and for missed images only 28-43 % of those slots
fall on the defect.  The competing patches are *isolated* peaks (specular spots,
shading), whereas a real defect is a contiguous region (its ground truth covers
24-54 patch cells).

Improvement: require a high distance to have high support in its 3x3 neighbourhood
— i.e. smooth the patch map with a 3x3 mean filter before aggregating.

The aggregation stays at the official top-1 %: the assignment requires settings to be
chosen without test labels, and top-1 % is inherited unchanged from AnomalyDINO, so
the method introduces no new aggregation hyper-parameter.

Post-hoc analysis (NOT used for model selection, seed 0):
    raw top-1 %                     0.9623   <- Part 2
    3x3 mean + top-1 %              0.9670   <- this module
    3x3 mean + top-0.5 %            0.9688   (slightly better, deliberately not adopted)
    3x3 max  + top-1 %              0.9598   (max-pooling hurts -> it is support, not smoothing)
    3x3 median + top-1 %            0.9284

The score changes nothing about the maps, so pixel AUROC is identical to Part 2.

    python scripts/spatial_support_score.py --maps-root <.../anomaly_maps> --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, median_filter, uniform_filter
from sklearn.metrics import roc_auc_score

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def topk_mean(m: np.ndarray, pct: float) -> float:
    k = max(1, int(round(m.size * pct / 100.0)))
    return float(np.partition(m.ravel(), -k)[-k:].mean())


def score_baseline(m: np.ndarray) -> float:
    """What AnomalyDINO does: mean of the top 1 % of the raw patch distances."""
    return topk_mean(m, 1.0)


def score_support(m: np.ndarray, pool: int = 3, pct: float = 1.0) -> float:
    """Part 3: 3x3 mean-support pooled map, then the mean of its top `pct` percent."""
    return topk_mean(uniform_filter(m, size=pool, mode="nearest"), pct)


def score_select_raw(m: np.ndarray, pool: int = 3, pct: float = 1.0) -> float:
    """Pre-registered decoupled operator (part3_plan.md section 7).

    Select with the support map, report with the raw distance:
        idx = top-pct%( 3x3mean(D) );  q = mean( D[idx] )
    Same pool and percentile as score_support; only the selection/scoring coupling
    changes, so the smoothing no longer dilutes the magnitude of a real defect.
    """
    s = uniform_filter(m, size=pool, mode="nearest").ravel()
    k = max(1, int(round(s.size * pct / 100.0)))
    idx = np.argpartition(s, -k)[-k:]
    return float(m.ravel()[idx].mean())


def load_seed(maps_root: Path, seed: int, cat: str):
    recs = []
    for split, label in (("good", 0), ("bad", 1)):
        for f in sorted((maps_root / f"seed={seed}" / cat / "test" / split).glob("*.npy")):
            recs.append((label, np.load(f).astype(np.float32)))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True,
                    help="the anomaly_maps directory that contains seed=<k>/")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pool", type=int, default=3)
    # top-1 % is inherited from AnomalyDINO; it is not a tuned parameter of this method.
    ap.add_argument("--pct", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/part3_score.json"))

    # extra variants, reported as post-hoc analysis only (never used to pick the config)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--categories", default=",".join(CATEGORIES),
                    help="comma separated category list (default: the six dev categories)")
    args = ap.parse_args()
    global CATEGORIES
    CATEGORIES = [c for c in args.categories.split(",") if c]

    def tag(p: float) -> str:
        return f"top-{p:g}%"

    primary = f"mean{args.pool} + {tag(args.pct)}"
    decoupled = f"select{args.pool}(S) + raw D ({tag(args.pct)})"
    variants = {"baseline (top-1%)": score_baseline,
                primary: lambda m: score_support(m, args.pool, args.pct),
                decoupled: lambda m: score_select_raw(m, args.pool, args.pct)}
    if not args.no_ablation:
        for p in (0.1, 0.5, 2.0):
            variants[f"mean{args.pool} + {tag(p)}"] = lambda m, p=p: score_support(m, args.pool, p)
        variants[f"max{args.pool} + {tag(args.pct)}"] = lambda m: topk_mean(
            maximum_filter(m, size=args.pool, mode="nearest"), args.pct)
        variants[f"median{args.pool} + {tag(args.pct)}"] = lambda m: topk_mean(
            median_filter(m, size=args.pool, mode="nearest"), args.pct)

    results: dict[str, dict[str, list[float]]] = {v: {c: [] for c in CATEGORIES} for v in variants}

    for seed in args.seeds:
        for cat in CATEGORIES:
            recs = load_seed(args.maps_root, seed, cat)
            if not recs:
                print(f"  [warn] no maps for seed={seed} {cat}")
                continue
            labels = [l for l, _ in recs]
            for name, fn in variants.items():
                scores = [fn(m) for _, m in recs]
                results[name][cat].append(float(roc_auc_score(labels, scores)))

    # ---- report ---------------------------------------------------------
    hdr = f"{'variant':<26}" + "".join(f"{c[:9]:>10}" for c in CATEGORIES) + f"{'MEAN':>9}"
    print(hdr)
    summary = {}
    for name in variants:
        row, means = [], []
        for cat in CATEGORIES:
            v = results[name][cat]
            m = float(np.mean(v)) if v else float("nan")
            row.append(m)
            means.append(m)
        mean_of_cats = float(np.mean(means))
        sd = float(np.std([np.mean(results[name][c]) for c in CATEGORIES], ddof=1))
        print(f"{name:<26}" + "".join(f"{x:>10.4f}" for x in row) + f"{mean_of_cats:>9.4f}")
        summary[name] = {
            "per_category_mean": dict(zip(CATEGORIES, row)),
            "per_category_per_seed": {c: results[name][c] for c in CATEGORIES},
            "mean_over_categories": mean_of_cats,
            "std_over_categories": sd,
        }

    base = summary["baseline (top-1%)"]["mean_over_categories"]
    best_name = primary
    imp = summary[best_name]["mean_over_categories"]
    print(f"\nPart 2 baseline = {base:.4f}   Part 3 = {imp:.4f}   delta = {imp - base:+.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": args.seeds, "variants": summary}, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
