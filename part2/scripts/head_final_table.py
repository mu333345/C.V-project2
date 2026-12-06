#!/usr/bin/env python3
"""Final Part 3 table: the head against the official AnomalyDINO on the real test set.

Reads results/part2_summary/synth_head_final.json (per class x shot x seed AUROC)
and the official numbers from results/part2_summary/summary.json, then prints the
per-shot table the report needs: mean +- std over the 18 (class, seed) values,
and the delta against the official method.

    python scripts/head_final_table.py
"""
import json
import sys

import numpy as np

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = [1, 2, 4, 8]


def official(summary_path="results/part2_summary/summary.json"):
    d = json.load(open(summary_path, encoding="utf-8"))
    out = {}
    for shot in SHOTS:
        vals = []
        for seed in (0, 1, 2):
            row = d[f"{shot}-shot_seed{seed}"]["image_auroc"]
            vals.append(np.mean([row[c] for c in CATS]))
        out[shot] = np.array(vals)
    return out


def main(path="results/part2_summary/synth_head_final.json"):
    d = json.load(open(path, encoding="utf-8"))
    res = d["results"]
    off = official()
    print(f"{'shots':>6}{'official':>18}{'head':>18}{'delta':>10}")
    for shot in SHOTS:
        v = np.array([res[f"{c}|{shot}|{s}"] for c in CATS for s in (0, 1, 2)
                      if f"{c}|{shot}|{s}" in res])
        if v.size == 0:
            continue
        o = off[shot]
        print(f"{shot:>6}{o.mean():>12.4f}±{o.std(ddof=1):<5.3f}"
              f"{v.mean():>12.4f}±{v.std(ddof=1):<5.3f}{v.mean() - o.mean():>+10.4f}")
    print("\nper class at 8-shot:")
    for c in CATS:
        v = [res[f"{c}|8|{s}"] for s in (0, 1, 2) if f"{c}|8|{s}" in res]
        if v:
            print(f"  {c:<12} head {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    if "efficiency" in d:
        print(f"\nefficiency: {d['efficiency']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
