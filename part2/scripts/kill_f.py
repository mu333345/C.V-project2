#!/usr/bin/env python3
"""Kill test for candidate F (calibration + selective prediction).

Pre-registered in report/part3_plan.md section 9. Question: does the support
statistic - useless as a ranking signal (candidate C, net effect zero) - carry
information about *which predictions are wrong*?

Setup (8-shot, seed 0, existing maps, no inference):

  detector        official AnomalyDINO, q_D = mean(top-1% of the raw map)
  tau_c, IQR_c    95th percentile / IQR of the *normal test* scores of class c
                  (analysis only; the formal experiment must use the calibration split)
  FN label        anomalous image with q_D < tau_c
  uncertainty     U1 = -|q_D - tau_c| / IQR_c          (trivial baseline)
                  U2 = 1 - mean(top-1% S)/mean(top-1% D)  (support ratio, PRIMARY)
                  U3 = |q_D - q_S| / q_D                (scorer disagreement, secondary)

  AUC per class over the anomalous images; decision on the macro mean.

Pre-registered criterion: GO iff macro AUC(U2) >= 0.65 AND AUC(U2) >= AUC(U1) + 0.05.

    python scripts/kill_f.py --shot 8 --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.metrics import roc_auc_score

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
PCT, POOL = 1.0, 3


def topk_mean(d: np.ndarray, pct: float = PCT) -> float:
    flat = np.sort(np.asarray(d, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def collect(maps_root: Path, seed: int, cat: str):
    rows = []
    for split, label in (("good", 0), ("bad", 1)):
        for f in sorted((maps_root / f"seed={seed}" / cat / "test" / split).glob("*.npy")):
            d = np.load(f).astype(np.float32)
            s = uniform_filter(d, size=POOL, mode="nearest")
            rows.append({"split": split, "label": label, "name": f.stem,
                         "qD": topk_mean(d), "qS": topk_mean(s)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", type=Path, required=True)
    ap.add_argument("--shot", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/kill_f.json"))
    args = ap.parse_args()

    per_cat, pooled = {}, {"y": [], "u1": [], "u2": [], "u3": []}
    for cat in CATEGORIES:
        rows = collect(args.maps_root, args.seed, cat)
        good = np.array([r["qD"] for r in rows if r["label"] == 0])
        bad = [r for r in rows if r["label"] == 1]
        tau = float(np.percentile(good, 95))
        q75, q25 = np.percentile(good, 75), np.percentile(good, 25)
        iqr = float(max(q75 - q25, 1e-9))

        y = np.array([1 if r["qD"] < tau else 0 for r in bad])
        u1 = np.array([-abs(r["qD"] - tau) / iqr for r in bad])
        u2 = np.array([1.0 - r["qS"] / max(r["qD"], 1e-9) for r in bad])
        u3 = np.array([abs(r["qD"] - r["qS"]) / max(r["qD"], 1e-9) for r in bad])

        entry = {"tau": tau, "iqr": iqr, "n_bad": len(bad), "n_fn": int(y.sum()),
                 "auc": {}}
        if 0 < y.sum() < len(y):
            for name, u in (("U1", u1), ("U2", u2), ("U3", u3)):
                entry["auc"][name] = float(roc_auc_score(y, u))
        else:
            for name in ("U1", "U2", "U3"):
                entry["auc"][name] = float("nan")
        per_cat[cat] = entry

        pooled["y"].append(y)
        pooled["u1"].append(u1)
        pooled["u2"].append(u2)
        pooled["u3"].append(u3)

    print(f"8-shot seed {args.seed}  (FN = q_D below the p95 of the normal test scores)\n")
    print(f"{'category':<12}{'n_bad':>7}{'n_FN':>6}{'AUC U1':>9}{'AUC U2':>9}{'AUC U3':>9}")
    for cat, e in per_cat.items():
        a = e["auc"]
        print(f"{cat:<12}{e['n_bad']:>7}{e['n_fn']:>6}"
              f"{a['U1']:>9.3f}{a['U2']:>9.3f}{a['U3']:>9.3f}")

    def macro(key):
        vals = [e["auc"][key] for e in per_cat.values() if not np.isnan(e["auc"][key])]
        return float(np.mean(vals)), len(vals)

    m1, n1 = macro("U1")
    m2, n2 = macro("U2")
    m3, n3 = macro("U3")
    print(f"\n{'MACRO':<12}{'':>7}{'':>6}{m1:>9.3f}{m2:>9.3f}{m3:>9.3f}   "
          f"(classes with both FN and detected: U1={n1}, U2={n2}, U3={n3})")

    # pooled AUC (all anomalous images, per-class normalised signals)
    y = np.concatenate(pooled["y"])
    p_auc = {}
    for name in ("u1", "u2", "u3"):
        u = np.concatenate(pooled[name])
        p_auc[name.upper()] = float(roc_auc_score(y, u)) if 0 < y.sum() < len(y) else float("nan")
    print(f"pooled        AUC U1={p_auc['U1']:.3f}  U2={p_auc['U2']:.3f}  U3={p_auc['U3']:.3f}")

    go = (m2 >= 0.65) and (m2 >= m1 + 0.05)
    print(f"\nDECISION (pre-registered): macro AUC(U2)={m2:.3f} vs bar 0.65, "
          f"vs U1+0.05={m1 + 0.05:.3f}  ->  {'GO' if go else 'STOP'}")

    out = {"shot": args.shot, "seed": args.seed,
           "protocol": "tau/IQR from normal *test* scores (analysis only)",
           "per_category": per_cat,
           "macro": {"U1": m1, "U2": m2, "U3": m3},
           "pooled": p_auc,
           "criterion": {"bar": 0.65, "margin_over_U1": 0.05, "decision": "GO" if go else "STOP"}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
