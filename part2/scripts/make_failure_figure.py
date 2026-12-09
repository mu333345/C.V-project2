"""Five representative difficult test cases for the Part 2 report.

Uses the stored patch-distance maps of one configuration (default: 8-shot seed 0), scores every
test image with the official aggregation (mean of the top 1 % patch distances) and picks the
hardest cases around a per-category threshold (95th percentile of the *normal* test scores, used
only for display — the real demo threshold must come from the reserved calibration images):

  * false negatives: anomalous images whose score stays below the threshold;
  * false positives: normal images whose score exceeds it.

    python scripts/make_failure_figure.py --shot 8 --seed 0 --thresholds ../../demo/thresholds.json

With --thresholds the per-category threshold is read from the reserved calibration
images (95th percentile, demo/thresholds.json) instead of the normal test scores,
so the figure uses the same operating point as the demo and no test image takes
part in setting it.
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def mean_top1p(d):
    flat = np.sort(np.asarray(d, dtype=np.float64).ravel())[::-1]
    k = max(1, int(len(flat) * 0.01))
    return float(flat[:k].mean())


def collect(maps_root, data_root, calib_thr=None):
    rows = []
    for c in CATS:
        cat_rows = []
        for split in ("good", "bad"):
            img_dir = os.path.join(data_root, c, "test", split)
            for name in sorted(os.listdir(img_dir)):
                stem, ext = os.path.splitext(name)
                if ext.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                npy = os.path.join(maps_root, c, "test", split, stem + ".npy")
                if not os.path.exists(npy):
                    continue
                cat_rows.append({"cat": c, "split": split, "stem": stem, "name": name,
                                 "img": os.path.join(img_dir, name),
                                 "gt": (None if split == "good" else
                                        os.path.join(data_root, c, "ground_truth", split, stem + ".png")),
                                 "score": mean_top1p(np.load(npy))})
        normal = np.array([r["score"] for r in cat_rows if r["split"] == "good"])
        thr = calib_thr[c] if calib_thr else float(np.percentile(normal, 95))
        for r in cat_rows:
            r["threshold"] = thr
            r["thr_src"] = "calibration" if calib_thr else "test-normal"
            r["fn"] = r["split"] == "bad" and r["score"] < thr
            r["fp"] = r["split"] == "good" and r["score"] >= thr
        rows.extend(cat_rows)
    return rows


def pick_five(rows):
    """Three hardest false negatives and two worst false alarms, from distinct categories."""
    by_cat = {c: [r for r in rows if r["cat"] == c] for c in CATS}
    worst_fn, worst_fp = {}, {}
    for c, rs in by_cat.items():
        fns = [r for r in rs if r["fn"]]
        fps = [r for r in rs if r["fp"]]
        if fns:
            worst_fn[c] = min(fns, key=lambda r: r["score"] / r["threshold"])
        if fps:
            worst_fp[c] = max(fps, key=lambda r: r["score"] / r["threshold"])

    fn_order = sorted(worst_fn.values(), key=lambda r: r["score"] / r["threshold"])
    picked = fn_order[:3]
    used = {r["cat"] for r in picked}
    fp_order = sorted([r for c, r in worst_fp.items() if c not in used],
                      key=lambda r: -r["score"] / r["threshold"])
    picked += fp_order[:2]
    for r in sorted(worst_fp.values(), key=lambda r: -r["score"] / r["threshold"]):
        if len(picked) >= 5:
            break
        if r["cat"] not in {p["cat"] for p in picked}:
            picked.append(r)
    return picked[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_VisA/dinov2_vits14_448")
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--shot", default="8")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--out", default="results/part2_summary/fig_failures.png")
    ap.add_argument("--json", default="results/part2_summary/failures.json")
    ap.add_argument("--thresholds", default=None, help="per-category thresholds json; omit to use the normal test scores")
    args = ap.parse_args()

    maps_root = os.path.join(args.results, f"{args.shot}-shot_preprocess=agnostic",
                             "anomaly_maps", f"seed={args.seed}")
    calib = json.load(open(args.thresholds)) if args.thresholds else None
    calib_thr = {c: float(v["threshold"]) for c, v in calib.items()} if calib else None
    rows = collect(maps_root, args.data_root, calib_thr)
    picked = pick_five(rows)

    fig, axes = plt.subplots(len(picked), 4, figsize=(11, 2.7 * len(picked)))
    for ax_row, r in zip(axes, picked):
        img = cv2.cvtColor(cv2.imread(r["img"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        grid = np.load(os.path.join(maps_root, r["cat"], "test", r["split"], r["stem"] + ".npy"))
        heat = cv2.resize(grid, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-9)
        if r["gt"]:
            gt = cv2.imread(r["gt"], cv2.IMREAD_GRAYSCALE)
        else:
            gt = np.zeros(img.shape[:2], dtype=np.uint8)
        ax_row[0].imshow(img)
        ax_row[0].set_ylabel(f'{r["cat"]}\n{r["split"]}', fontsize=9)
        ax_row[1].imshow(gt, cmap="gray")
        ax_row[2].imshow(img)
        ax_row[2].imshow(heat, cmap="jet", alpha=0.45)

        # fourth column: the same overlay, cropped to the region that matters and
        # magnified. For a miss that is the annotated defect; for a false alarm,
        # where there is nothing annotated, the hottest cell of the map.
        h, w = img.shape[:2]
        if r["split"] == "bad" and r["gt"] and (gt > 0).any():
            ys, xs = np.nonzero(gt > 0)
            cy, cx = int(np.median(ys)), int(np.median(xs))
        else:
            cy, cx = np.unravel_index(int(np.argmax(heat)), heat.shape)
        side = max(64, int(0.26 * min(h, w)))
        y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
        zoom_img = img[y0:y0 + side, x0:x0 + side]
        zoom_heat = heat[y0:y0 + side, x0:x0 + side]
        ax_row[3].imshow(zoom_img)
        ax_row[3].imshow(zoom_heat, cmap="jet", alpha=0.45)
        if r["split"] == "bad" and r["gt"] and (gt > 0).any():
            # mark where the annotated defect sits, so the reader can judge the map
            # against the target rather than against the crop
            zy, zx = cy - y0, cx - x0
            ax_row[3].add_patch(plt.Circle((zx, zy), side * 0.16, fill=False,
                                           edgecolor="white", linewidth=1.2, linestyle="--"))
        ax_row[3].set_title("zoom" + (" (dashed: annotated defect)" if r["split"] == "bad" else
                                      " (centred on the hottest cell)"), fontsize=6.5, loc="left")
        kind = "FN (missed defect)" if r["fn"] else "FP (false alarm)"
        ax_row[0].set_title(f'{kind}: score {r["score"]:.3f} vs threshold {r["threshold"]:.3f}',
                            fontsize=8, loc="left")
        for k in range(4):
            ax_row[k].set_xticks([])
            ax_row[k].set_yticks([])
    NL = chr(10)
    src = ("(threshold: 95th percentile of the 20 reserved calibration images, "
           "splits/calib_indices.json)" if calib_thr else
           "(threshold: 95th percentile of the normal test scores, display only)")
    fig.suptitle(f"Five difficult cases, AnomalyDINO {args.shot}-shot seed {args.seed}; "
                 "columns: input | ground truth | heatmap | zoom on the defect region" + NL
                 + "FN = missed defect, FP = false alarm " + src,
                 fontsize=8.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=170)

    summary = {"cases": [{k: r[k] for k in ("cat", "split", "name", "score", "threshold")}
                         for r in picked],
               "counts": {c: {"fn": sum(1 for r in rows if r["cat"] == c and r["fn"]),
                              "fp": sum(1 for r in rows if r["cat"] == c and r["fp"]),
                              "bad": sum(1 for r in rows if r["cat"] == c and r["split"] == "bad"),
                              "good": sum(1 for r in rows if r["cat"] == c and r["split"] == "good")}
                          for c in CATS}}
    with open(args.json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
