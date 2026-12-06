#!/usr/bin/env python3
"""Final Part 3 table: the head against the official AnomalyDINO on the real test set.

Both sides are reported the way the rest of the report reports them: the six-class
mean per seed, then mean +- std over seeds 0/1/2. summary.json stores AUROC as a
percentage, the head run stores fractions, so the official numbers are divided by
100 before anything is compared.

    python scripts/head_final_table.py
"""
import json
import sys

import numpy as np

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = [1, 2, 4, 8]
SEEDS = (0, 1, 2)


def official_by_seed(path="results/part2_summary/summary.json"):
    """per shot -> six-class mean for each seed, in [0, 1]."""
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for shot in SHOTS:
        vals = []
        for s in SEEDS:
            row = d[f"{shot}-shot_seed{s}"]["image_auroc"]
            vals.append(np.mean([row[c] for c in CATS]) / 100.0)
        out[shot] = np.array(vals)
    return out


def official_per_class(path="results/part2_summary/summary.json", shot=8):
    d = json.load(open(path, encoding="utf-8"))
    return {c: np.mean([d[f"{shot}-shot_seed{s}"]["image_auroc"][c] for s in SEEDS]) / 100.0
            for c in CATS}


def head_by_seed(res, shot):
    vals = []
    for s in SEEDS:
        v = [res[f"{c}|{shot}|{s}"] for c in CATS if f"{c}|{shot}|{s}" in res]
        if v:
            vals.append(float(np.mean(v)))
    return np.array(vals)


def main(path="results/part2_summary/synth_head_final.json"):
    d = json.load(open(path, encoding="utf-8"))
    res = d["results"]
    off = official_by_seed()

    print(f"{'shots':>6}  {'official (6-class mean over seeds)':>36}  {'head (same)':>24}  {'delta':>9}")
    for shot in SHOTS:
        v = head_by_seed(res, shot)
        o = off[shot]
        if v.size == 0:
            continue
        note = "" if v.size == 3 else f"  (only {v.size} seed(s))"
        print(f"{shot:>6}  {o.mean():>12.4f} ± {o.std(ddof=1) if o.size > 1 else 0:.4f}"
              f"{'':>18}  {v.mean():>12.4f} ± {v.std(ddof=1) if v.size > 1 else 0:.4f}"
              f"  {v.mean() - o.mean():>+9.4f}{note}")

    print("\nper class at 8-shot (mean over seeds):")
    offc = official_per_class()
    print(f"  {'class':<12}{'official':>10}{'head':>10}{'delta':>9}")
    for c in CATS:
        v = [res[f"{c}|8|{s}"] for s in SEEDS if f"{c}|8|{s}" in res]
        if v:
            print(f"  {c:<12}{offc[c]:>10.4f}{np.mean(v):>10.4f}{np.mean(v) - offc[c]:>+9.4f}")

    if "efficiency" in d:
        print(f"\nefficiency: {d['efficiency']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
