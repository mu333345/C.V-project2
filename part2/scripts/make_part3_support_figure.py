"""Qualitative evidence for the Part 3 spatial-support score.

Two outputs from the stored patch-distance maps (no new inference):

1. A four-panel figure per case, showing what the score actually does:
       original + D heatmap  |  original + S = 3x3 mean(D)  |  D top-1% selection  |  S top-1% selection
   Red cells are the patches the aggregation actually averages; the green outline is the
   ground-truth defect. Cases are picked automatically:
       * candle   : false negatives under the official score that the support score catches
                    (ranked by score gain) -- the slots move from isolated specular peaks
                    onto the defect;
       * chewinggum: the cases that lose the most under the support score (ranked by drop,
                    flips first) -- an isolated real defect gets diluted by its surroundings.

2. Before/after FN and FP counts per category.

Operating point (display only): the 95th percentile of the *normal test* scores of each
method separately, so that both methods run at the same 5 % false-alarm rate and the FN
counts are comparable. This mirrors make_failure_figure.py; the threshold used by the demo
must come from the reserved calibration images instead.

    python scripts/make_part3_support_figure.py --shot 8 --seed 0
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
PCT = 1.0
POOL = 3


def topk_mean(d, pct=PCT):
    flat = np.sort(np.asarray(d, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def score_select_raw(d, pct=PCT):
    """Select with the support map, report the raw distance (plan section 7)."""
    s = uniform_filter(d, size=POOL, mode="nearest").ravel()
    k = max(1, int(round(s.size * pct / 100.0)))
    return float(np.asarray(d).ravel()[np.argpartition(s, -k)[-k:]].mean())


def topk_mask(d, pct=PCT):
    d = np.asarray(d, dtype=np.float64)
    k = max(1, int(round(d.size * pct / 100.0)))
    m = np.zeros(d.size, dtype=np.uint8)
    m[np.argpartition(d.ravel(), -k)[-k:]] = 1
    return m.reshape(d.shape)


def collect(maps_root, data_root, score_fn):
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
                d = np.load(npy)
                cat_rows.append({
                    "cat": c, "split": split, "stem": stem,
                    "img": os.path.join(img_dir, name),
                    "npy": npy,
                    "gt": (None if split == "good" else
                           os.path.join(data_root, c, "ground_truth", split, stem + ".png")),
                    "score_base": topk_mean(d),
                    "score_supp": score_fn(d),
                })
        for key, thr_key in (("score_base", "thr_base"), ("score_supp", "thr_supp")):
            thr = float(np.percentile([r[key] for r in cat_rows if r["split"] == "good"], 95))
            for r in cat_rows:
                r[thr_key] = thr
                r["fn_" + thr_key.split("_")[1]] = r["split"] == "bad" and r[key] < thr
                r["fp_" + thr_key.split("_")[1]] = r["split"] == "good" and r[key] >= thr
        rows.extend(cat_rows)
    return rows


def hit_fraction(grid, gt_path):
    """Fraction of the top-1% cells that land on the ground-truth defect."""
    if not gt_path or not os.path.exists(gt_path):
        return float("nan")
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    # VisA masks are stored as 0/1 (not 0/255), so test against 0, not 127
    gt = (gt > 0).astype(np.float32)
    gh, gw = np.asarray(grid).shape
    gt_grid = cv2.resize(gt, (gw, gh), interpolation=cv2.INTER_AREA) > 0.2
    m = topk_mask(grid).astype(bool)
    return float((m & gt_grid).sum()) / float(m.sum())


def pick_cases(rows):
    """Five cases spanning five categories, ranked by how far the selection moves onto the defect.

    2 candle (missed by the official score, caught by the support score)
    1 moderate gainer (capsules or cashew)
    2 cases that lose (chewinggum, fryum or pipe_fryum)
    """
    for r in rows:
        if r["split"] == "bad":
            d = np.load(r["npy"])
            s = uniform_filter(d, size=POOL, mode="nearest")
            r["hit_d"], r["hit_s"] = hit_fraction(d, r["gt"]), hit_fraction(s, r["gt"])
        else:
            r["hit_d"] = r["hit_s"] = float("nan")

    bad = [r for r in rows if r["split"] == "bad"]
    gain = lambda r: r["hit_s"] - r["hit_d"]

    candle = [r for r in bad if r["cat"] == "candle"]
    caught = [r for r in candle if r["fn_base"] and not r["fn_supp"]]
    picked = sorted(caught or candle, key=gain, reverse=True)[:2]

    mid = [r for r in bad if r["cat"] in ("capsules", "cashew")]
    picked += sorted(mid, key=gain, reverse=True)[:1]

    losers = sorted([r for r in bad if r["cat"] in ("chewinggum", "fryum", "pipe_fryum")],
                    key=gain)
    seen, extra = {r["cat"] for r in picked}, []
    for r in losers:                     # prefer category diversity among the losers
        if r["cat"] not in seen:
            extra.append(r)
            seen.add(r["cat"])
        if len(extra) == 2:
            break
    if len(extra) < 2:                   # fall back to any remaining loser
        for r in losers:
            if r not in extra:
                extra.append(r)
            if len(extra) == 2:
                break
    return picked + extra[:2]


def gt_edge(gt_path, shape):
    if not gt_path or not os.path.exists(gt_path):
        return None
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not gt.any():
        return None
    er = cv2.erode(gt.astype(np.uint8), np.ones((9, 9), np.uint8))
    return (gt.astype(np.uint8) - er).astype(bool)


def show_panels(ax_row, r):
    img = cv2.cvtColor(cv2.imread(r["img"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    d = np.load(r["npy"])
    s = uniform_filter(d, size=POOL, mode="nearest")
    edge = gt_edge(r["gt"], (h, w))

    def heat(ax, grid, title):
        z = cv2.resize(np.asarray(grid, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ax.imshow(img)
        ax.imshow(z, cmap="jet", alpha=0.45)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xticks([]), ax.set_yticks([])

    def sel(ax, grid, title):
        m = cv2.resize(topk_mask(grid), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        show = img.copy()
        show[m] = (0.55 * show[m] + 0.45 * np.array([255, 60, 60])).astype(np.uint8)
        ax.imshow(show)
        if edge is not None:
            ov = np.zeros((h, w, 4))
            ov[edge] = (0.1, 0.9, 0.2, 1.0)
            ax.imshow(ov)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xticks([]), ax.set_yticks([])

    def verdict(score, thr):
        return "NG" if score >= thr else "OK (missed)"

    # column 1: input
    ax_row[0].imshow(img)
    ax_row[0].set_title("input", fontsize=8, loc="left")
    ax_row[0].set_xticks([]), ax_row[0].set_yticks([])

    # column 2: ground-truth mask
    if r["gt"] and os.path.exists(r["gt"]):
        gt_img = cv2.imread(r["gt"], cv2.IMREAD_GRAYSCALE)
        gt_img = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_NEAREST)
        ax_row[1].imshow((gt_img > 0).astype(np.uint8), cmap="gray")
    else:
        ax_row[1].imshow(np.zeros((h, w)), cmap="gray")
    ax_row[1].set_title("ground truth", fontsize=8, loc="left")
    ax_row[1].set_xticks([]), ax_row[1].set_yticks([])

    reported = "D" if r.get("op") == "select_raw" else "S"
    heat(ax_row[2], d, f"D: {r['score_base']:.3f} / thr {r['thr_base']:.3f} "
                      f"({verdict(r['score_base'], r['thr_base'])})")
    heat(ax_row[3], s, "S = 3x3 mean(D)")
    sel(ax_row[4], d, f"D top-1%\n{r['hit_d'] * 100:.0f}% of cells on the defect")
    sel(ax_row[5], s, f"{reported} top-1% (select on S): {r['score_supp']:.3f} / "
                      f"thr {r['thr_supp']:.3f} ({verdict(r['score_supp'], r['thr_supp'])})\n"
                      f"{r['hit_s'] * 100:.0f}% of cells on the defect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_VisA/dinov2_vits14_448")
    ap.add_argument("--data-root", default=os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))
    ap.add_argument("--shot", default="8")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--out", default="results/part2_summary/part3_support_cases.png")
    ap.add_argument("--json", default="results/part2_summary/part3_counts.json")
    ap.add_argument("--operator", choices=["support", "select_raw"], default="support",
                    help="support: report mean(S[idx]); select_raw: report mean(D[idx])")
    args = ap.parse_args()

    maps_root = os.path.join(args.results, f"{args.shot}-shot_preprocess=agnostic",
                             "anomaly_maps", f"seed={args.seed}")
    score_fn = (score_select_raw if args.operator == "select_raw"
                else (lambda d: topk_mean(uniform_filter(d, size=POOL, mode="nearest"))))
    rows = collect(maps_root, args.data_root, score_fn)

    # ---- FN / FP counts -------------------------------------------------
    counts = {}
    for c in CATS:
        rs = [r for r in rows if r["cat"] == c]
        counts[c] = {
            "n_bad": sum(r["split"] == "bad" for r in rs),
            "n_good": sum(r["split"] == "good" for r in rs),
            "official": {"fn": sum(bool(r["fn_base"]) for r in rs),
                         "fp": sum(bool(r["fp_base"]) for r in rs),
                         "threshold": rs[0]["thr_base"]},
            "part3": {"fn": sum(bool(r["fn_supp"]) for r in rs),
                      "fp": sum(bool(r["fp_supp"]) for r in rs),
                      "threshold": rs[0]["thr_supp"]},
        }
    print(f"{'category':<12}{'FN off':>7}{'FN p3':>7}{'dFN':>6}{'FP off':>8}{'FP p3':>7}{'dFP':>6}")
    for c, v in counts.items():
        a, b = v["official"], v["part3"]
        print(f"{c:<12}{a['fn']:>7}{b['fn']:>7}{b['fn'] - a['fn']:>+6}"
              f"{a['fp']:>8}{b['fp']:>7}{b['fp'] - a['fp']:>+6}")
    tot_a = sum(v["official"]["fn"] for v in counts.values())
    tot_b = sum(v["part3"]["fn"] for v in counts.values())
    print(f"{'TOTAL':<12}{tot_a:>7}{tot_b:>7}{tot_b - tot_a:>+6}")

    # ---- figure ---------------------------------------------------------
    picked = pick_cases(rows)
    for r in picked:
        r["op"] = args.operator
    fig, axes = plt.subplots(len(picked), 6, figsize=(19, 3.5 * len(picked)))
    for ax_row, r in zip(np.atleast_2d(axes), picked):
        show_panels(ax_row, r)
        ax_row[0].set_ylabel(f"{r['cat']} / {r['split']} / {r['stem']}", fontsize=8)
    fig.suptitle("Spatial-support score: D -> S -> top-1% selection "
                 f"({args.shot}-shot, seed {args.seed})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.2)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"figure -> {args.out}")

    out = {"shot": args.shot, "seed": args.seed, "operator": args.operator,
           "protocol": "per-method threshold = p95 of normal test scores (display only; "
                       "the demo threshold must come from the calibration images)",
           "counts": counts,
           "cases": [{k: r[k] for k in ("cat", "split", "stem", "score_base", "score_supp",
                                        "hit_d", "hit_s")}
                     for r in picked]}
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"counts -> {args.json}")


if __name__ == "__main__":
    main()
