#!/usr/bin/env python3
"""Where do the Part 2 errors come from -- representation or scoring?

Two candidate explanations for a missed defect:

  (R) representation: the defect patches are *not* among the most distant patches,
      i.e. DINOv2 does not separate them from normal appearance;
  (S) scoring: the defect patches *are* distant, but the image score
      (mean of the top 1 %) gets dominated by other, non-defect patches.

For every anomalous test image this script measures

  * `best_gt_pct`  -- the percentile rank of the *most distant* GT patch
                     (100 = the single most distant patch of the image);
  * `hit@k`        -- of the top-k patches (k = 1 % of the grid, the patches the
                     official score actually averages) how many lie inside GT;
  * `recall@k`     -- of the GT patches, how many are in the top-k.

and then compares the images that are detected (score >= threshold) with the ones
that are missed, plus the image AUROC under alternative aggregation statistics
(max / top-0.1 % / top-0.5 % / top-1 % / peak-minus-median).

    python scripts/analyze_part2_errors.py \
        --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic/anomaly_maps/seed=0 \
        --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
        --out results/part2_summary/error_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "third_party" / "AnomalyDINO"))

from src.post_eval import mean_top1p  # noqa: E402
from src.utils import list_images  # noqa: E402

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def gt_to_grid(mask: np.ndarray, grid_hw: tuple[int, int], dilate: int = 1) -> np.ndarray:
    """Does each patch cell contain any ground-truth pixel? (max-pool the mask)."""
    h, w = grid_hw
    small = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 1e-6
    if dilate > 0:      # allow ±dilate patches: the patch grid is coarse
        small = cv2.dilate(small.astype(np.uint8), np.ones((2 * dilate + 1,) * 2, np.uint8)) > 0
    return small


def stats_for_map(d: np.ndarray, gt: np.ndarray) -> dict:
    """Rank statistics of one anomalous image."""
    flat = d.ravel()
    n = flat.size
    k = max(1, int(round(n * 0.01)))
    order = np.argsort(-flat)
    topk = order[:k]

    gt_flat = gt.ravel()
    gt_idx = np.where(gt_flat)[0]
    if gt_idx.size == 0:
        return {}

    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    best_rank = int(ranks[gt_idx].min())
    best_pct = 100.0 * (1.0 - best_rank / max(n - 1, 1))

    hit = float(np.isin(topk, gt_idx).mean())          # precision of the top-k
    rec = float(np.isin(gt_idx, topk).mean())          # recall of the top-k
    return {"best_gt_pct": best_pct, "hit_at_k": hit, "recall_at_k": rec,
            "k": k, "n_gt_patches": int(gt_idx.size), "n_patches": n}


def auc_under(rows: list[dict], fn) -> float:
    scores = [fn(r["map"]) for r in rows]
    labels = [r["label"] for r in rows]
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def topk_mean(m: np.ndarray, pct: float) -> float:
    k = max(1, int(round(m.size * pct / 100.0)))
    return float(np.partition(m.ravel(), -k)[-k:].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/error_analysis.json"))
    ap.add_argument("--dilate", type=int, default=1)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    args = ap.parse_args()

    report = {}
    for cat in args.categories:
        rows = []
        for split, label in (("bad", 1), ("good", 0)):
            mdir = args.maps_root / cat / "test" / split
            if not mdir.is_dir():
                continue
            for stem in sorted(p.stem for p in mdir.glob("*.npy")):
                d = np.load(mdir / f"{stem}.npy").astype(np.float32)
                entry = {"stem": stem, "label": label, "map": d,
                         "score": float(mean_top1p(d))}
                if label == 1:
                    mask = cv2.imread(str(args.data_root / cat / "ground_truth" / "bad"
                                          / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 0).astype(np.uint8)
                    entry.update(stats_for_map(d, gt_to_grid(mask, d.shape, args.dilate)))
                rows.append(entry)

        good_scores = [r["score"] for r in rows if r["label"] == 0]
        thr = float(np.percentile(good_scores, 95))
        anom = [r for r in rows if r["label"] == 1 and "best_gt_pct" in r]
        detected = [r for r in anom if r["score"] >= thr]
        missed = [r for r in anom if r["score"] < thr]

        def agg(group, key):
            v = [r[key] for r in group if key in r]
            return (float(np.mean(v)), float(np.median(v))) if v else (float("nan"),) * 2

        alt = {
            "max": auc_under(rows, lambda m: float(m.max())),
            "top0.1%": auc_under(rows, lambda m: topk_mean(m, 0.1)),
            "top0.5%": auc_under(rows, lambda m: topk_mean(m, 0.5)),
            "top1% (official)": auc_under(rows, lambda m: topk_mean(m, 1.0)),
            "top2%": auc_under(rows, lambda m: topk_mean(m, 2.0)),
            "peak-median": auc_under(rows, lambda m: float(m.max()) - float(np.median(m))),
            "peak-p90": auc_under(rows, lambda m: float(m.max()) - float(np.percentile(m, 90))),
        }

        report[cat] = {
            "threshold_p95_normal": thr,
            "n_anomaly": len(anom), "n_detected": len(detected), "n_missed": len(missed),
            "detected": {k: agg(detected, k) for k in ("best_gt_pct", "hit_at_k", "recall_at_k")},
            "missed": {k: agg(missed, k) for k in ("best_gt_pct", "hit_at_k", "recall_at_k")},
            "auroc_by_aggregation": alt,
        }

        d_bp = report[cat]["detected"]["best_gt_pct"][1]
        m_bp = report[cat]["missed"]["best_gt_pct"][1]
        d_hit = report[cat]["detected"]["hit_at_k"][0]
        m_hit = report[cat]["missed"]["hit_at_k"][0]
        print(f"{cat:<12} detected n={len(detected):3d} median best_gt_pct={d_bp:5.1f} "
              f"hit@1%={d_hit:.3f} | missed n={len(missed):3d} median best_gt_pct={m_bp:5.1f} "
              f"hit@1%={m_hit:.3f} | thr={thr:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    print("\n=== image AUROC by aggregation statistic ===")
    stats = list(report[args.categories[0]]["auroc_by_aggregation"])
    print(f"{'category':<12}" + "".join(f"{s:>16}" for s in stats))
    for cat in args.categories:
        print(f"{cat:<12}" + "".join(f"{report[cat]['auroc_by_aggregation'][s]:>16.4f}" for s in stats))
    print(f"{'MEAN':<12}" + "".join(
        f"{np.mean([report[c]['auroc_by_aggregation'][s] for c in args.categories]):>16.4f}"
        for s in stats))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
