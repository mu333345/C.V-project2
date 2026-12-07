#!/usr/bin/env python3
"""Paired bootstrap of head vs official on the alpha probes (G4 follow-up).

At alpha 0.70 the official score sits at 0.710 - the first setting where two
methods can actually be told apart - and the head macro reads 0.733. This tests
that difference instead of quoting it.

    python scripts/alpha_paired_bootstrap.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

B, PCT = 10000, 1.0
MAPS = "results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probealpha/anomaly_maps"


def topk_mean(m, pct=PCT):
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def cmp_matrix(pos, neg):
    d = pos[:, None] - neg[None, :]
    return (d > 0).astype(np.float64) + 0.5 * (d == 0)


def auroc_w(C, wp, wn):
    return ((wp @ C) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def main(path="results/part2_summary/head_alpha_scores.json"):
    data = json.load(open(path))
    cats = sorted({k.split("|")[1] for k in data})
    fams = sorted({f for k in data for f in set(data[k]["fam"])} - {"normal"})
    rng = np.random.default_rng(0)
    out = {}
    print(f"{'family':<14}{'official':>10}{'head':>9}{'delta':>9}{'95% CI':>23}{'p':>8}")
    for fam_name in fams:
        draws, offs, heads = [], [], []
        for cat in cats:
            key = next(k for k in data if k.startswith(f"probe|{cat}|"))
            rec = data[key]
            names = [n.rsplit(".", 1)[0] for n in rec["names"]]
            fam = np.array(rec["fam"])
            h = np.array(rec["scores"])
            off = {}
            for split in ("good", "bad"):
                for f in sorted((Path(MAPS.format()) / "seed=0" / cat / "test" / split).glob("*.npy")):
                    off[(split, f.stem)] = topk_mean(np.load(f))
            o = np.array([off[("good" if f == "normal" else "bad", n)]
                          for n, f in zip(names, fam)])
            pos, neg = fam == fam_name, fam == "normal"
            y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
            hs = np.r_[h[pos], h[neg]]
            os_ = np.r_[o[pos], o[neg]]
            offs.append(float(roc_auc_score(y, os_)))
            heads.append(float(roc_auc_score(y, hs)))
            Cp, Cn = cmp_matrix(hs[:pos.sum()], hs[pos.sum():]), cmp_matrix(os_[:pos.sum()], os_[pos.sum():])
            n = len(y)
            W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
            wp, wn = W[:, :pos.sum()], W[:, pos.sum():]
            draws.append(auroc_w(Cp, wp, wn) - auroc_w(Cn, wp, wn))
        d = np.mean(np.stack(draws), axis=0)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        mo, mh = float(np.mean(offs)), float(np.mean(heads))
        out[fam_name] = {"official": mo, "head": mh, "delta": mh - mo,
                         "ci": [float(lo), float(hi)], "p": float(p)}
        print(f"{fam_name:<14}{mo:>10.4f}{mh:>9.4f}{mh - mo:>+9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]{p:>8.4f}")
    Path("results/part2_summary/alpha_paired_bootstrap.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/alpha_paired_bootstrap.json")


if __name__ == "__main__":
    main()
