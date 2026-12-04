"""Audit the Part 2 deliverables against the assignment checklist.

    python scripts/verify_part2.py

Prints one PASS/FAIL line per requirement and exits non-zero if anything fails.
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
DATA = os.path.join(ROOT, "data", "VisA_pytorch", "1cls")
RES = os.path.join(ROOT, "results_VisA", "dinov2_vits14_448")
SUMMARY = os.path.join(ROOT, "results", "part2_summary")
N_CALIB = 20

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def metrics_path(shot, seed):
    return os.path.join(RES, f"{shot}-shot_preprocess=agnostic", f"metrics_seed={seed}.json")


def load_all():
    out = {}
    for shot in SHOTS:
        for seed in SEEDS:
            p = metrics_path(shot, seed)
            if os.path.exists(p):
                with open(p) as f:
                    out[(shot, seed)] = json.load(f)
    return out


def main():
    # ---------- data ----------
    counts = {}
    for c in CATS:
        p = os.path.join(DATA, c)
        counts[c] = {
            "train": len(os.listdir(os.path.join(p, "train", "good"))),
            "test_good": len(os.listdir(os.path.join(p, "test", "good"))),
            "test_bad": len(os.listdir(os.path.join(p, "test", "bad"))),
            "masks": len(os.listdir(os.path.join(p, "ground_truth", "bad"))),
        }
    check("dataset: six VisA categories present with official 1cls counts",
          all(v["train"] > 400 and v["test_bad"] == 100 and v["masks"] == 100
              for v in counts.values()), str(counts))

    # ---------- reference manifest ----------
    man = os.path.join(RES, "references.jsonl")
    entries = {}
    if os.path.exists(man):
        for line in open(man, encoding="utf-8"):
            e = json.loads(line)
            entries[(e["object"], e["shot"], e["seed"])] = e
    expected = {(c, s, k) for c in CATS for s in SHOTS for k in SEEDS}
    check("references: one selection per (category, shot, seed) = 6x4x3",
          set(entries) == expected, f"{len(entries)}/72")

    ok_calib = ok_count = ok_disjoint = ok_seeds = True
    for (c, s, k), e in entries.items():
        calib = e["calibration_reserved"]
        refs = e["references"]
        ok_calib &= len(calib) == N_CALIB and not (set(calib) & set(refs))
        ok_count &= len(refs) == s
        ok_disjoint &= set(refs) <= set(os.listdir(os.path.join(DATA, c, "train", "good")))
    for c in CATS:
        for s in SHOTS:
            used = [set(entries[(c, s, k)]["references"]) for k in SEEDS if (c, s, k) in entries]
            for i in range(len(used)):
                for j in range(i + 1, len(used)):
                    ok_seeds &= not (used[i] & used[j])
    check("references: 20 calibration images reserved and never used as references", ok_calib)
    check("references: exactly `shot` references per entry", ok_count)
    check("references: reference files exist in train/good", ok_disjoint)
    check("references: seeds 0/1/2 use disjoint references", ok_seeds)

    # ---------- metrics ----------
    m = load_all()
    check("metrics: 12 configurations (4 shots x 3 seeds)", len(m) == 12, f"{len(m)}/12")

    keys_img = all(isinstance(v[c], dict) and "classification_AUROC" in v[c]
                   and "classification_AP" in v[c] for v in m.values() for c in CATS)
    keys_seg = all(isinstance(v[c], dict) and "seg_AUROC" in v[c] for v in m.values() for c in CATS)
    check("metrics: per-category image AUROC + AP for every configuration", keys_img)
    check("metrics: per-category pixel AUROC for every configuration", keys_seg)

    range_ok = all(0.5 <= v[c]["classification_AUROC"] <= 1.0
                   for v in m.values() for c in CATS)
    check("metrics: image AUROC in a sane range (0.5-1.0)", range_ok)

    # anomalies maps saved
    maps_dir = os.path.join(RES, "8-shot_preprocess=agnostic", "anomaly_maps", "seed=0", "candle", "test")
    n_maps = sum(len(os.listdir(os.path.join(maps_dir, s))) for s in ("good", "bad")
                 if os.path.isdir(os.path.join(maps_dir, s)))
    n_imgs = counts["candle"]["test_good"] + counts["candle"]["test_bad"]
    check("artefacts: patch-distance maps saved for every test image (candle, 8-shot)",
          n_maps == n_imgs, f"{n_maps}/{n_imgs}")

    # ---------- tables vs metrics ----------
    tables_path = os.path.join(SUMMARY, "tables.md")
    tables = open(tables_path, encoding="utf-8").read() if os.path.exists(tables_path) else ""
    failures = []
    for key, header in [("classification_AUROC", "Image-level AUROC"),
                        ("seg_AUROC", "Pixel-level AUROC")]:
        block = tables.split(f"### {header}")[1].split("###")[0] if f"### {header}" in tables else ""
        for c in CATS:
            row = next((ln for ln in block.splitlines() if ln.startswith(f"| {c} ")), "")
            cells = [x.strip() for x in row.strip("|").split("|")][1:]
            for shot, cell in zip(SHOTS, cells):
                vals = [m[(shot, s)][c][key] * 100 for s in SEEDS if (shot, s) in m]
                want = f"{np.mean(vals):.1f} ± {np.std(vals):.1f}"
                if cell != want:
                    failures.append(f"{header}/{c}/{shot}: table='{cell}' recomputed='{want}'")
    check("tables: every cell equals mean±std recomputed from the raw metrics",
          not failures, "; ".join(failures[:3]))

    # ---------- efficiency ----------
    eff_path = os.path.join(SUMMARY, "efficiency.json")
    eff = json.load(open(eff_path)) if os.path.exists(eff_path) else []
    check("efficiency: one row per shot with time, throughput and peak GPU memory",
          len(eff) == 4 and all({"mean_inference_s", "fps", "peak_gpu_mb", "device"} <= set(r)
                               for r in eff), str([(r["shot"], round(r["mean_inference_s"], 3),
                                                    r["peak_gpu_mb"]) for r in eff]))
    check("efficiency: same device and non-zero peak memory for all rows",
          len({r["device"] for r in eff}) == 1 and all(r["peak_gpu_mb"] > 0 for r in eff))

    # ---------- documentation ----------
    doc = open(os.path.join(ROOT, "PART2_RESULTS.md"), encoding="utf-8").read()
    for token in ["1-shot", "8-shot", "AUPRO", "calibration", "failure", "deviation"]:
        check(f"documentation: mentions '{token}'", token.lower() in doc.lower())

    patched = []
    for rel in ["src/utils.py", "src/detection.py", "src/backbones.py", "src/post_eval.py"]:
        p = os.path.join(ROOT, "third_party", "AnomalyDINO", rel)
        orig = p + ".orig"
        patched.append(os.path.exists(orig) and open(p, encoding="utf-8").read() != open(orig, encoding="utf-8").read())
    check("reproducibility: 4 documented patches applied to the official code", all(patched), str(patched))
    check("reproducibility: DINOv2 hub checkout present",
          os.path.exists(os.path.join(ROOT, "vendor", "dinov2-main", "hubconf.py")))
    check("reproducibility: figures written",
          all(os.path.exists(os.path.join(SUMMARY, f)) for f in
              ["fig_auroc_vs_shots.png", "fig_qualitative.png", "fig_failures.png"]))
    fail_json = os.path.join(SUMMARY, "failures.json")
    check("qualitative: five difficult cases recorded (input/mask/heatmap)",
          os.path.exists(fail_json) and len(json.load(open(fail_json))["cases"]) == 5,
          str(len(json.load(open(fail_json))["cases"])) if os.path.exists(fail_json) else "missing")
    check("documentation: 'Five difficult examples' section present",
          "Five difficult examples" in doc)

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
