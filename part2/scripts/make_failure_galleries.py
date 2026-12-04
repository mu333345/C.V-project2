#!/usr/bin/env python3
"""Build one failure gallery per VisA category from the saved AnomalyDINO maps.

The teammate's `make_failure_figure.py` puts five cases (one per category) into a
single figure.  This script instead shows the worst cases *within* each category,
so the failure modes can be compared per product.

For every category:
  * score of an image = `mean_top1p` of its 32x32 patch-distance map (official rule);
  * threshold         = 95th percentile of the **normal test** scores -- display
                        only, exactly like the teammate's figure;
  * FN = anomalous images with the lowest score / threshold ratio;
  * FP = normal images with the highest ratio.

    python scripts/make_failure_galleries.py \
        --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic/anomaly_maps/seed=0 \
        --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
        --out results/part2_summary/failure_galleries --n 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "third_party" / "AnomalyDINO"))

from src.post_eval import mean_top1p  # noqa: E402
from src.utils import dists2map, list_images  # noqa: E402

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
W = 420          # panel width
STRIP = 30       # label strip height


def overlay(img_rgb: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """JET heatmap over the image, normalised by the map's own maximum (display only)."""
    h, w = img_rgb.shape[:2]
    heat = cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    u8 = (255 * heat / (heat.max() + 1e-8)).astype(np.uint8)
    jet = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    out = (0.55 * cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) + 0.45 * jet).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def panel(img_rgb, mask, heat, label: str, color=(255, 255, 255)) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    scale = W / w
    nh = max(1, int(round(h * scale)))
    img = cv2.resize(img_rgb, (W, nh))
    m = cv2.resize(mask, (W, nh), interpolation=cv2.INTER_NEAREST)
    m3 = cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    ht = cv2.resize(overlay(img_rgb, heat), (W, nh))
    strip = np.full((STRIP, 3 * W, 3), 28, np.uint8)
    cv2.putText(strip, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return np.vstack([strip, np.hstack([img, m3, ht])])


def run_category(cat: str, maps_root: Path, data_root: Path, n: int, out_dir: Path,
                 mode: str = "failure"):
    recs = []
    for split, label in (("bad", 1), ("good", 0)):
        mdir = maps_root / cat / "test" / split
        if not mdir.is_dir():
            continue
        for stem in sorted(p.stem for p in mdir.glob("*.npy")):
            d = np.load(mdir / f"{stem}.npy")
            recs.append({"split": split, "label": label, "stem": stem,
                         "score": float(mean_top1p(d)), "map": d})

    if not recs:
        print(f"  [{cat}] no maps found under {maps_root}")
        return None

    good_scores = [r["score"] for r in recs if r["label"] == 0]
    thr = float(np.percentile(good_scores, 95)) if good_scores else float("nan")

    for r in recs:
        r["ratio"] = r["score"] / thr if thr > 0 else float("nan")

    anom = [r for r in recs if r["label"] == 1]
    norm = [r for r in recs if r["label"] == 0]
    if mode == "failure":
        # FN: anomalous images the model scored lowest; FP: normals scored highest
        fns = sorted(anom, key=lambda r: r["ratio"])[:n]
        fps = sorted(norm, key=lambda r: -r["ratio"])[:n]
        groups = (("FN", fns), ("FP", fps))
    else:
        # TP: anomalous images the model scored highest; TN: normals scored lowest
        tps = sorted(anom, key=lambda r: -r["ratio"])[:n]
        tns = sorted(norm, key=lambda r: r["ratio"])[:n]
        groups = (("TP", tps), ("TN", tns))

    rows = []
    for kind, group in groups:
        for r in group:
            img_path = data_root / cat / "test" / r["split"] / f"{r['stem']}.JPG"
            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            if r["label"] == 1:
                mask = cv2.imread(str(data_root / cat / "ground_truth" / "bad" / f"{r['stem']}.png"),
                                  cv2.IMREAD_GRAYSCALE)
                mask = (mask > 0).astype(np.uint8)
            else:
                mask = np.zeros(img.shape[:2], np.uint8)

            heat = dists2map(r["map"], img.shape)          # official upsampling + sigma 4
            label = (f"{kind}  {cat}/{r['stem']}  score={r['score']:.3f}  "
                     f"thr={thr:.3f}  ratio={r['ratio']:.2f}")
            color = {"FN": (255, 170, 120), "FP": (120, 200, 255),
                     "TP": (150, 255, 150), "TN": (200, 200, 255)}[kind]
            rows.append(panel(img, mask, heat, label, color))

    title = np.full((44, 3 * W, 3), 18, np.uint8)
    cv2.putText(title, f"{cat.upper()}  |  AnomalyDINO 8-shot seed 0  |  "
                       f"input | ground truth | heatmap  (thr = p95 of normal test scores)",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{cat}_{'failures' if mode == 'failure' else 'successes'}.png"),
                cv2.cvtColor(np.vstack([title] + rows), cv2.COLOR_RGB2BGR))

    missed = sum(1 for r in recs if r["label"] == 1 and r["ratio"] < 1)
    fa = sum(1 for r in recs if r["label"] == 0 and r["ratio"] >= 1)
    n_bad = sum(1 for r in recs if r["label"] == 1)
    n_good = sum(1 for r in recs if r["label"] == 0)
    summary = {"category": cat, "mode": mode, "n_anomaly": n_bad, "n_normal": n_good,
               "threshold_p95_normal": thr,
               "missed_defects": missed, "false_alarms": fa,
               "recall": 1 - missed / n_bad if n_bad else None,
               "fp_rate": fa / n_good if n_good else None,
               "shown": {k: [f"{r['stem']} ({r['ratio']:.2f})" for r in g]
                         for k, g in groups}}
    print(f"  [{cat}] {mode}: 漏检 {missed}/{n_bad}, 误报 {fa}/{n_good}, thr={thr:.3f}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/failure_galleries"))
    ap.add_argument("--n", type=int, default=5, help="cases per type (FN / FP)")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--mode", choices=["failure", "success"], default="failure")
    args = ap.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for cat in args.categories:
        s = run_category(cat, args.maps_root, args.data_root, args.n, out_dir, args.mode)
        if s:
            summary.append(s)

    (out_dir / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["| category | missed / anomalies | false alarms / normals | threshold |",
             "|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['category']} | {s['missed_defects']} / {s['n_anomaly']} | "
                     f"{s['false_alarms']} / {s['n_normal']} | {s['threshold_p95_normal']:.3f} |")
    (out_dir / "README.md").write_text(
        "# Per-category failure galleries (AnomalyDINO, 8-shot, seed 0)\n\n"
        + "\n".join(lines) +
        "\n\nThreshold = 95th percentile of the normal test scores, **display only** "
        "(the demo threshold must come from the reserved calibration images).\n"
        "FN = lowest score/threshold ratio among anomalous images, "
        "FP = highest among normal images.\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
