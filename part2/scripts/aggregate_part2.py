"""Aggregate AnomalyDINO (Part 2) results into the tables required by the assignment.

Reads `results_VisA/dinov2_vits14_448/<shot>-shot_preprocess=agnostic/metrics_seed=<s>.json`
as written by the official evaluation code and produces:

  * per-category image AUROC / pixel AUROC for every shot (mean over seeds, +/- std);
  * the unweighted mean over the six categories;
  * efficiency numbers (inference time per image, peak GPU memory) when available.

    python scripts/aggregate_part2.py --results results_VisA/dinov2_vits14_448 \
        --out results/part2_summary --shots 1 2 4 8
"""
import argparse
import glob
import json
import os

import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def load_metrics(results_root, shots, preprocess="agnostic", known_objects=None):
    table = {}
    objects = known_objects
    for shot in shots:
        for seed in range(100):
            d = os.path.join(results_root, f"{shot}-shot_preprocess={preprocess}")
            path = os.path.join(d, f"metrics_seed={seed}.json")
            if not os.path.exists(path):
                if seed > 0:
                    break
                continue
            with open(path) as f:
                m = json.load(f)
            if objects is None:
                objects = [k for k in CATEGORIES if isinstance(m.get(k), dict)]
            per_obj = {o: m.get(o) for o in objects}
            missing = [o for o in objects if per_obj[o] is None]
            if missing:
                print(f"  warning: {path} missing {missing}")
                continue
            table[(shot, seed)] = {
                "image_auroc": {o: per_obj[o]["classification_AUROC"] * 100 for o in objects},
                "pixel_auroc": {o: per_obj[o].get("seg_AUROC", float("nan")) * 100 for o in objects},
                "aupro": {o: per_obj[o].get("seg_AUPRO", float("nan")) * 100 for o in objects},
                "image_ap": {o: per_obj[o]["classification_AP"] * 100 for o in objects},
            }
    return table, objects
        # end seeds
    return table


def agg(table, shot, key, objects=None):
    objects = objects or CATEGORIES
    seeds = [s for (sh, s) in table if sh == shot]
    if not seeds:
        return None
    per_cat = {}
    for o in objects:
        vals = np.array([table[(shot, s)][key][o] for s in seeds], dtype=float)
        per_cat[o] = (float(np.nanmean(vals)), float(np.nanstd(vals)))
    # mean over categories per seed, then mean/std over seeds (few-shot stability)
    per_seed_mean = [np.nanmean([table[(shot, s)][key][o] for o in objects]) for s in seeds]
    return per_cat, float(np.mean(per_seed_mean)), float(np.std(per_seed_mean))


def write_markdown(table, shots, out_dir, objects=None):
    objects = objects or CATEGORIES
    lines = []
    for key, title in [("image_auroc", "Image-level AUROC (%)"),
                       ("pixel_auroc", "Pixel-level AUROC (%)"),
                       ("aupro", "AUPRO@0.30 (%)")]:
        lines.append(f"\n### {title}\n")
        header = "| Category | " + " | ".join(f"{s}-shot" for s in shots) + " |"
        sep = "|---|" + "---|" * len(shots)
        lines += [header, sep]
        for o in objects:
            row = [f"| {o} "]
            for shot in shots:
                a = agg(table, shot, key, objects)
                if a is None:
                    row.append("| - ")
                else:
                    m, sd = a[0].get(o, (float("nan"), 0.0))
                    row.append(f"| {m:.1f} ± {sd:.1f} ")
            lines.append("".join(row) + "|")
        row = ["| **Mean** "]
        for shot in shots:
            a = agg(table, shot, key, objects)
            row.append("| - " if a is None else f"| **{a[1]:.1f} ± {a[2]:.1f}** ")
        lines.append("".join(row) + "|")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def efficiency(results_root, shots, out_dir):
    rows = []
    for shot in shots:
        d = os.path.join(results_root, f"{shot}-shot_preprocess=agnostic")
        times = []
        for seed in range(3):
            p = os.path.join(d, f"measurements_seed={seed}.csv")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                next(f)
                for line in f:
                    parts = line.rstrip("\n").split(",")
                    if len(parts) >= 5:
                        try:
                            times.append(float(parts[4]))
                        except ValueError:
                            pass
        mem = None
        for seed in range(3):
            mp = os.path.join(d, f"memory_seed={seed}.json")
            if os.path.exists(mp):
                with open(mp) as f:
                    m = json.load(f)
                if mem is None or m["peak_allocated_mb"] > mem["peak_allocated_mb"]:
                    mem = m
        if times:
            rows.append({"shot": shot, "n_images": len(times),
                         "mean_inference_s": float(np.mean(times)),
                         "fps": 1.0 / float(np.mean(times)),
                         "peak_gpu_mb": None if mem is None else round(mem["peak_allocated_mb"], 1),
                         "device": None if mem is None else mem["device"]})
    with open(os.path.join(out_dir, "efficiency.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_VisA/dinov2_vits14_448")
    ap.add_argument("--out", default="results/part2_summary")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    table, objects = load_metrics(args.results, args.shots)
    if not table:
        raise SystemExit("no metrics found")
    md = write_markdown(table, args.shots, args.out, objects)
    eff = efficiency(args.results, args.shots, args.out)
    print(md)
    print("\nEfficiency:")
    for r in eff:
        print(r)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({f"{k[0]}-shot_seed{k[1]}": v for k, v in table.items()}, f, indent=2)


if __name__ == "__main__":
    main()
