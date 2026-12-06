#!/usr/bin/env python3
"""Paired image-level bootstrap: head vs official, per category.

The head's two positive deltas (+0.65 cashew, +0.63 pipe_fryum points) are below
the official seed spread, so they need a paired test like the one Part 3 v1 ran.
Head scores come from head_scores_paired.json; official scores are recomputed from
the stored maps with the same top-1% aggregation, so both sides see the same grid.

    python scripts/paired_bootstrap_head.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PCT, B = 1.0, 10000
MAPS = "results_VisA/dinov2_vits14_448/{shot}-shot_preprocess=agnostic/anomaly_maps"


def topk_mean(m, pct=PCT):
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def cmp_matrix(pos, neg):
    d = pos[:, None] - neg[None, :]
    return (d > 0).astype(np.float64) + 0.5 * (d == 0)


def auroc_w(C, wp, wn):
    return ((wp @ C) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def main(path="results/part2_summary/head_scores_paired.json"):
    from sklearn.metrics import roc_auc_score
    data = json.load(open(path))
    print(f"{'category':<12}{'official':>10}{'head':>9}{'delta':>9}"
          f"{'95% CI':>23}{'p':>8}")
    out = {}
    for cat in sorted({k.split("|")[0] for k in data}):
        keys = sorted(k for k in data if k.startswith(cat + "|"))
        rng = np.random.default_rng(0)
        draws = []
        off_all, head_all = [], []
        for key in keys:
            _, shot, seed = key.split("|")
            rec = data[key]
            base = Path(MAPS.format(shot=shot)) / f"seed={seed}" / cat / "test"
            off = {}
            for split in ("good", "bad"):   # keyed by split too: good/000 and bad/000 collide
                for f in sorted((base / split).glob("*.npy")):
                    off[(split, f.stem)] = topk_mean(np.load(f))
            names = [n.rsplit(".", 1)[0] for n in rec["names"]]
            y = np.array(rec["labels"])
            h = np.array(rec["scores"])
            o = np.array([off[("bad" if l == 1 else "good", n)] for n, l in zip(names, y)])
            pos, neg = y == 1, y == 0
            C_o = cmp_matrix(o[pos], o[neg])
            C_h = cmp_matrix(h[pos], h[neg])
            n, np_, nn = len(y), pos.sum(), neg.sum()
            W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
            wp, wn = W[:, pos], W[:, neg]
            draws.append(auroc_w(C_h, wp, wn) - auroc_w(C_o, wp, wn))
            off_all.append(float(roc_auc_score(y, o)))
            head_all.append(float(roc_auc_score(y, h)))
        d = np.mean(np.stack(draws), axis=0)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        mo, mh = float(np.mean(off_all)), float(np.mean(head_all))
        out[cat] = {"official": mo, "head": mh, "delta": mh - mo,
                    "ci": [float(lo), float(hi)], "p": float(p)}
        print(f"{cat:<12}{mo:>10.4f}{mh:>9.4f}{mh - mo:>+9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]{p:>8.4f}")
    Path("results/part2_summary/paired_bootstrap_head.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/paired_bootstrap_head.json")


if __name__ == "__main__":
    main()
