#!/usr/bin/env python3
"""Paired bootstrap for the Part 3 gain (spatial-support score vs top-1% baseline).

Why this exists
---------------
Part 3 reports 0.9659 -> 0.9713, i.e. +0.0054 over 3 seeds.  The +/- there is the
spread over seeds (n=3), which cannot support a significance claim: with three
paired seeds the smallest achievable two-sided p-value is 0.25.  So the test is
done at the *image* level instead.

Test design
-----------
For every category the test images are resampled with replacement (paired: the
same resample is scored by both variants and by all seeds), the image AUROC of
both variants is recomputed, and delta = AUROC_support - AUROC_baseline is
recorded.  The overall statistic is the mean of the six per-category deltas,
i.e. exactly the quantity reported in part3_results.md.

Reported:
  * per-category delta with a 95% percentile CI and P(delta <= 0)
  * overall delta CI + two-sided bootstrap p-value
  * leave-one-category-out (drop candle, the only category with a large gain)
  * the same per seed

AUROC is computed exactly for weighted samples via the pairwise comparison
matrix C (C[i,j] = 1 if pos_i > neg_j, 0.5 on ties):
    AUROC = w_pos^T C w_neg / (W_pos * W_neg)
so a whole bootstrap is two matrix products instead of B x sklearn calls.

    python scripts/bootstrap_part3.py \
        --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic/anomaly_maps \
        --seeds 0 1 2 --B 10000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


# ---------------------------------------------------------------- scoring --
def topk_mean(m: np.ndarray, pct: float) -> float:
    k = max(1, int(round(m.size * pct / 100.0)))
    return float(np.partition(m.ravel(), -k)[-k:].mean())


def score_baseline(m: np.ndarray) -> float:
    return topk_mean(m, 1.0)


def score_support(m: np.ndarray, pool: int = 3, pct: float = 1.0) -> float:
    return topk_mean(uniform_filter(m, size=pool, mode="nearest"), pct)


def score_select_raw(m: np.ndarray, pool: int = 3, pct: float = 1.0) -> float:
    """Select with the support map, report with the raw distance (plan section 7)."""
    s = uniform_filter(m, size=pool, mode="nearest").ravel()
    k = max(1, int(round(s.size * pct / 100.0)))
    return float(m.ravel()[np.argpartition(s, -k)[-k:]].mean())


OPERATORS = {"support": score_support, "select_raw": score_select_raw}


def load_category(maps_root: Path, seed: int, cat: str, pct: float = 1.0,
                  operator: str = "support"):
    fn = OPERATORS[operator]
    labels, base, supp = [], [], []
    for split, label in (("good", 0), ("bad", 1)):
        for f in sorted((maps_root / f"seed={seed}" / cat / "test" / split).glob("*.npy")):
            m = np.load(f).astype(np.float32)
            labels.append(label)
            base.append(score_baseline(m))
            supp.append(fn(m, pct=pct))
    return (np.asarray(labels, dtype=np.int8),
            np.asarray(base, dtype=np.float64),
            np.asarray(supp, dtype=np.float64))


# ------------------------------------------------------------- fast AUROC --
def comparison_matrix(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """C[i, j] = 1 if pos_i > neg_j, 0.5 on exact ties, else 0."""
    d = pos[:, None] - neg[None, :]
    return (d > 0).astype(np.float64) + 0.5 * (d == 0)


def auroc_from_weights(C: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> np.ndarray:
    """Vectorised weighted AUROC. wp: (B, np), wn: (B, nn) -> (B,)."""
    num = ((wp @ C) * wn).sum(axis=1)
    den = wp.sum(axis=1) * wn.sum(axis=1)
    return num / den


def ci(draws: np.ndarray):
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def two_sided_p(draws: np.ndarray) -> float:
    """Percentile bootstrap two-sided p against delta = 0."""
    le = float(np.mean(draws <= 0.0))
    ge = float(np.mean(draws >= 0.0))
    return min(1.0, 2.0 * min(le, ge))


def fmt_p(p: float) -> str:
    return f"{p:.4f}" if p >= 1e-4 else "<1e-4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True,
                    help="directory containing seed=<k>/")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--pct", type=float, default=1.0,
                    help="aggregation percentile of the support score (inherited: 1)")
    ap.add_argument("--operator", choices=sorted(OPERATORS), default="support",
                    help="support: q = mean(S[idx]); select_raw: q = mean(D[idx]) (plan 7)")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=Path("results/part2_summary/part3_bootstrap.json"))
    ap.add_argument("--categories", default=",".join(CATEGORIES),
                    help="comma separated category list (default: the six dev categories)")
    args = ap.parse_args()
    global CATEGORIES
    CATEGORIES = [c for c in args.categories.split(",") if c]

    # ---- load -----------------------------------------------------------
    data: dict[str, dict] = {}
    for cat in CATEGORIES:
        ys, bs, ss = [], [], []
        for seed in args.seeds:
            y, b, s = load_category(args.maps_root, seed, cat, pct=args.pct,
                                    operator=args.operator)
            if len(y) == 0:
                raise SystemExit(f"no maps for seed={seed} {cat}")
            if ys and not np.array_equal(ys[0], y):
                raise SystemExit(f"label order differs between seeds for {cat}")
            ys.append(y), bs.append(b), ss.append(s)
        y = ys[0]
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        data[cat] = {
            "y": y, "base": np.stack(bs), "supp": np.stack(ss),
            "pos": pos, "neg": neg, "n_pos": len(pos), "n_neg": len(neg),
            "C_base": [comparison_matrix(b[pos], b[neg]) for b in bs],
            "C_supp": [comparison_matrix(s[pos], s[neg]) for s in ss],
        }

    # ---- observed (unweighted AUROC on the full category) ---------------
    obs_cat = {}
    for cat, d in data.items():
        ones_p = np.ones((1, d["n_pos"]))
        ones_n = np.ones((1, d["n_neg"]))
        b_mean = float(np.mean([auroc_from_weights(C, ones_p, ones_n)[0] for C in d["C_base"]]))
        s_mean = float(np.mean([auroc_from_weights(C, ones_p, ones_n)[0] for C in d["C_supp"]]))
        obs_cat[cat] = {"base": b_mean, "supp": s_mean, "delta": s_mean - b_mean}
    obs_overall = float(np.mean([v["delta"] for v in obs_cat.values()]))

    # ---- bootstrap ------------------------------------------------------
    rng = np.random.default_rng(args.rng)
    B, S = args.B, len(args.seeds)
    base_draws = {c: np.empty((S, B)) for c in CATEGORIES}
    supp_draws = {c: np.empty((S, B)) for c in CATEGORIES}

    for cat, d in data.items():
        n = len(d["y"])
        # multinomial resampling == B independent index draws with replacement
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
        wp, wn = W[:, d["pos"]], W[:, d["neg"]]
        for s in range(S):
            base_draws[cat][s] = auroc_from_weights(d["C_base"][s], wp, wn)
            supp_draws[cat][s] = auroc_from_weights(d["C_supp"][s], wp, wn)
        print(f"  resampled {cat}", flush=True)

    per_cat_draws = {c: supp_draws[c].mean(0) - base_draws[c].mean(0) for c in CATEGORIES}
    overall_draws = np.mean(np.stack([per_cat_draws[c] for c in CATEGORIES]), axis=0)
    seed_draws = {j: np.mean(np.stack([supp_draws[c][j] - base_draws[c][j]
                                       for c in CATEGORIES]), axis=0)
                  for j in range(S)}

    # ---- report ---------------------------------------------------------
    print(f"\nseeds={args.seeds}  B={B}\n")
    print(f"{'category':<12}{'n(ok/ng)':>10}{'base':>9}{'support':>9}{'delta':>9}"
          f"{'95% CI':>22}{'P(d<=0)':>9}")
    for cat, v in obs_cat.items():
        d = data[cat]
        lo, hi = ci(per_cat_draws[cat])
        print(f"{cat:<12}{d['n_neg']:>4}/{d['n_pos']:<5}{v['base']:>9.4f}{v['supp']:>9.4f}"
              f"{v['delta']:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]"
              f"{float(np.mean(per_cat_draws[cat] <= 0)):>9.4f}")

    lo, hi = ci(overall_draws)
    p = two_sided_p(overall_draws)
    print(f"\nOVERALL delta = {obs_overall:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"   p = {fmt_p(p)}   P(delta>0) = {float(np.mean(overall_draws > 0)):.4f}")

    print("\nleave-one-category-out (overall delta without that category):")
    loo = {}
    for cat in CATEGORIES:
        keep = [c for c in CATEGORIES if c != cat]
        obs = float(np.mean([obs_cat[c]["delta"] for c in keep]))
        draws = np.mean(np.stack([per_cat_draws[c] for c in keep]), axis=0)
        l, h = ci(draws)
        loo[cat] = {"delta": obs, "ci": [l, h], "p": two_sided_p(draws)}
        print(f"  drop {cat:<12} delta = {obs:+.4f}   95% CI [{l:+.4f}, {h:+.4f}]"
              f"   p = {fmt_p(loo[cat]['p'])}")

    print("\nper seed (bootstrap over images of that seed only):")
    seed_out = {}
    for j, seed in enumerate(args.seeds):
        obs = float(np.mean([
            float(auroc_from_weights(data[c]["C_supp"][j],
                                     np.ones((1, data[c]["n_pos"])),
                                     np.ones((1, data[c]["n_neg"])))[0])
            - float(auroc_from_weights(data[c]["C_base"][j],
                                       np.ones((1, data[c]["n_pos"])),
                                       np.ones((1, data[c]["n_neg"])))[0])
            for c in CATEGORIES]))
        l, h = ci(seed_draws[j])
        seed_out[seed] = {"delta": obs, "ci": [l, h], "p": two_sided_p(seed_draws[j])}
        print(f"  seed {seed}  delta = {obs:+.4f}   95% CI [{l:+.4f}, {h:+.4f}]"
              f"   p = {fmt_p(seed_out[seed]['p'])}")

    out = {
        "seeds": args.seeds, "B": B, "rng": args.rng,
        "observed": {"per_category": obs_cat, "overall": obs_overall},
        "bootstrap": {
            "overall": {"ci95": [lo, hi], "p_two_sided": p,
                        "p_delta_positive": float(np.mean(overall_draws > 0))},
            "per_category": {c: {"ci95": list(ci(per_cat_draws[c])),
                                 "p_delta_le_0": float(np.mean(per_cat_draws[c] <= 0))}
                             for c in CATEGORIES},
            "leave_one_category_out": loo,
            "per_seed": {str(k): v for k, v in seed_out.items()},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
