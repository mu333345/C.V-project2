#!/usr/bin/env python3
"""Paired bootstrap at alpha = 0.90, the second comparable operating point."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

B, PCT = 10000, 1.0
MAPS = Path("results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probehi/anomaly_maps/seed=0")
SHADOW_GOOD = Path("/data/disk1/scratch/ztan932/probe_hi/1cls")


def topk_mean(m, pct=PCT):
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def cmp_matrix(pos, neg):
    d = pos[:, None] - neg[None, :]
    return (d > 0).astype(np.float64) + 0.5 * (d == 0)


def auroc_w(C, wp, wn):
    return ((wp @ C) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def main():
    dumps = {}
    for p in ("/tmp/a090_candle_scores.json", "/tmp/a090_rest_scores.json"):
        dumps.update(json.load(open(p)))
    rng = np.random.default_rng(0)
    draws, offs, heads = [], [], []
    per_cat = {}
    for cat in sorted(dumps):
        rec = dumps[cat]
        good_o = {f.stem: topk_mean(np.load(f))
                  for f in sorted((MAPS / cat / "test" / "good").glob("*.npy"))}
        bad_o = {f.stem.split("_")[1]: topk_mean(np.load(f))
                 for f in sorted((MAPS / cat / "test" / "bad").glob("P2b_*.npy"))}
        o = np.array([good_o[n.rsplit(".", 1)[0]] if f == "normal"
                      else bad_o[n.rsplit(".", 1)[0].split("_")[-1]]
                      for n, f in zip(rec["names"], rec["fam"])])
        h = np.array(rec["scores"])
        fam = np.array(rec["fam"])
        pos, neg = fam != "normal", fam == "normal"
        y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
        hs, os_ = np.r_[h[pos], h[neg]], np.r_[o[pos], o[neg]]
        ao, ah = float(roc_auc_score(y, os_)), float(roc_auc_score(y, hs))
        per_cat[cat] = (ao, ah)
        print(f"{cat:<12} official {ao:.4f}  head {ah:.4f}  Δ {ah - ao:+.4f}", flush=True)
        offs.append(ao)
        heads.append(ah)
        np_, nn = pos.sum(), neg.sum()
        C_h, C_o = cmp_matrix(hs[:np_], hs[np_:]), cmp_matrix(os_[:np_], os_[np_:])
        W = rng.multinomial(len(y), np.full(len(y), 1.0 / len(y)), size=B).astype(np.float64)
        wp, wn = W[:, :np_], W[:, np_:]
        draws.append(auroc_w(C_h, wp, wn) - auroc_w(C_o, wp, wn))
    d = np.mean(np.stack(draws), axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    mo, mh = float(np.mean(offs)), float(np.mean(heads))
    print(f"\nMACRO official {mo:.4f}  head {mh:.4f}  Δ {mh - mo:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
    out = {"per_class": {k: {"official": v[0], "head": v[1]} for k, v in per_cat.items()},
           "macro": {"official": mo, "head": mh, "delta": mh - mo,
                     "ci": [float(lo), float(hi)], "p": float(p)}}
    Path("results/part2_summary/a090_paired_bootstrap.json").write_text(json.dumps(out, indent=2))
    print("written to results/part2_summary/a090_paired_bootstrap.json")


if __name__ == "__main__":
    main()
