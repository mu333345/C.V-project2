#!/usr/bin/env python3
"""Cross-shot table for Part 3: official top-1% vs spatial-support score.

The assignment (PDF 6.2, "Few-Shot Stability") asks for the mean and standard
deviation over seeds 0/1/2 at *every* shot count, comparing the official and the
improved method under identical reference selections.  This script merges the
per-shot Part 3 score files into that table.

Inputs (written by spatial_support_score.py, one per shot):
    results/part2_summary/part3_score_{shot}shot.json      (shot = 1, 2, 4, 8)

Outputs:
    results/part2_summary/part3_shot_sweep.json
    a markdown table on stdout

    python scripts/compare_shots_part3.py --shots 1 2 4 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
BASE = "baseline (top-1%)"
SUPP = "mean3 + top-1%"


def per_seed_overall(variant: dict) -> np.ndarray:
    """Mean over the six categories, for each seed -> (n_seeds,)."""
    per_cat = variant["per_category_per_seed"]
    return np.mean([per_cat[c] for c in CATEGORIES], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--variant", default=SUPP,
                    help="name of the improved variant inside the score json")
    ap.add_argument("--summary-dir", type=Path, default=Path("results/part2_summary"))
    ap.add_argument("--out", type=Path,
                    default=Path("results/part2_summary/part3_shot_sweep.json"))
    ap.add_argument("--categories", default=",".join(CATEGORIES),
                    help="comma separated category list (default: the six dev categories)")
    args = ap.parse_args()
    global CATEGORIES
    CATEGORIES = [c for c in args.categories.split(",") if c]

    table = {}
    for shot in args.shots:
        p = args.summary_dir / f"part3_score_{shot}shot.json"
        if not p.exists():
            print(f"[skip] {p} missing")
            continue
        d = json.loads(p.read_text())
        b, s = d["variants"][BASE], d["variants"][args.variant]
        tb, ts = per_seed_overall(b), per_seed_overall(s)
        table[shot] = {
            "seeds": d["seeds"],
            "official": {"mean": float(tb.mean()), "std": float(tb.std(ddof=1)),
                         "per_seed": tb.tolist()},
            "improved": {"mean": float(ts.mean()), "std": float(ts.std(ddof=1)),
                         "per_seed": ts.tolist()},
            "delta": float(ts.mean() - tb.mean()),
            "per_category": {
                c: {"official": float(np.mean(b["per_category_per_seed"][c])),
                    "improved": float(np.mean(s["per_category_per_seed"][c]))}
                for c in CATEGORIES},
        }

    # ---- markdown -------------------------------------------------------
    print(f"| shots | official AnomalyDINO | improved ({args.variant}) | Δ |")
    print("|---|---|---|---|")
    for shot, v in table.items():
        print(f"| {shot} | {v['official']['mean']:.4f} ± {v['official']['std']:.4f} "
              f"| {v['improved']['mean']:.4f} ± {v['improved']['std']:.4f} "
              f"| {v['delta']:+.4f} |")

    print("\nper-category Δ:")
    print("| shots | " + " | ".join(CATEGORIES) + " |")
    print("|---|" + "---|" * len(CATEGORIES))
    for shot, v in table.items():
        cells = [f"{v['per_category'][c]['improved'] - v['per_category'][c]['official']:+.4f}"
                 for c in CATEGORIES]
        print(f"| {shot} | " + " | ".join(cells) + " |")

    # stability of the delta across seeds (sign consistency)
    print("\nΔ per seed:")
    for shot, v in table.items():
        deltas = np.array(v["improved"]["per_seed"]) - np.array(v["official"]["per_seed"])
        print(f"  {shot}-shot: " + " ".join(f"{d:+.4f}" for d in deltas))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
