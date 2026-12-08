#!/usr/bin/env python3
"""Render demo.mp4 from a handful of cases, with OpenCV rather than a screen recorder.

Cases are chosen from the scores Part 2 already stored, so no extra inference is
needed to find them, and they are chosen to be honest rather than flattering: a
defect the method finds, a defect it misses, a normal image it clears, and a false
alarm if one exists.

    python make_demo_video.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from demo_lib import (CATEGORIES, DEFAULT_DATA, DEFAULT_SPLITS, CategoryBank,
                      heatmap_overlay, load_model)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
W, H, FPS = 1280, 720, 15


def topk_mask(m, pct=1.0):
    m = np.asarray(m, dtype=np.float64)
    k = max(1, int(round(m.size * pct / 100.0)))
    out = np.zeros(m.size, np.uint8)
    out[np.argpartition(m.ravel(), -k)[-k:]] = 1
    return out.reshape(m.shape)


def hit(m, gt_path, shape):
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize((gt > 0).astype(np.float32), shape, interpolation=cv2.INTER_AREA) >= 0.2
    sel = topk_mask(m).astype(bool)
    return float((sel & g).sum()) / max(float(sel.sum()), 1.0)


def pick_cases(data_root: Path, thr: dict):
    """Return 4 (category, split, name) cases picked from the stored Part 2 scores."""
    maps = REPO / "part2" / "results_VisA" / "dinov2_vits14_448" / \
        "8-shot_preprocess=agnostic" / "anomaly_maps" / "seed=0"
    rows = list(csv.DictReader(open(REPO / "part2" / "results_VisA" / "dinov2_vits14_448" /
                                    "8-shot_preprocess=agnostic" / "measurements_seed=0.csv")))
    scored = []
    for r in rows:
        split, name = r["Sample"].split("/")
        cat = r["Object"]
        npy = maps / cat / "test" / split / (Path(name).stem + ".npy")
        if not npy.exists():
            continue
        s = float(r["Anomaly_Score"])
        if split == "bad":
            m = np.load(npy)
            h = hit(m, data_root / cat / "ground_truth" / "bad" / (Path(name).stem + ".png"),
                    (m.shape[1], m.shape[0]))      # cv2.resize takes (width, height)
        else:
            h = float("nan")
        scored.append({"cat": cat, "split": split, "name": name, "score": s,
                       "thr": thr[cat]["threshold"], "hit": h})
    bad = [r for r in scored if r["split"] == "bad"]
    good = [r for r in scored if r["split"] == "good"]
    picked = []
    # 1. a defect it finds and localises well
    picked.append(max([r for r in bad if r["score"] > r["thr"]], key=lambda r: (r["hit"], r["score"])))
    # 2. a defect it misses, preferring candle (the category the report singles out)
    misses = [r for r in bad if r["score"] < r["thr"]]
    candle = [r for r in misses if r["cat"] == "candle"] or misses
    picked.append(min(candle, key=lambda r: r["score"] / r["thr"]))
    # 3. a normal image it clears
    picked.append(min(good, key=lambda r: r["score"] / r["thr"]))
    # 4. a false alarm, if any
    fps = [r for r in good if r["score"] > r["thr"]]
    if fps:
        picked.append(max(fps, key=lambda r: r["score"] / r["thr"]))
    return picked


def text_frame(title, lines, bg=(28, 28, 28)):
    img = np.full((H, W, 3), bg, np.uint8)
    cv2.putText(img, title, (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (60, 300 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    return img


def fit_panel(img, width, height, pad=20):
    """Letterbox an image into a fixed panel."""
    canvas = np.full((height, width, 3), 20, np.uint8)
    h, w = img.shape[:2]
    s = min((height - 2 * pad) / h, (width - 2 * pad) / w)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    y0 = (height - r.shape[0]) // 2
    x0 = (width - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--out", type=Path, default=HERE / "demo.mp4")
    ap.add_argument("--three-methods", action="store_true",
                    help="append a segment scoring one image with all three methods")
    ap.add_argument("--three-case", default="pipe_fryum/bad/045.JPG",
                    help="image for that segment; pipe_fryum is where the head loses most "
                         "pixel AUROC (-33.3), so it is the honest place to show the gap")
    args = ap.parse_args()

    thr = json.loads(args.thresholds.read_text())
    cases = pick_cases(args.data_root, thr)
    print("cases:")
    for c in cases:
        print(f"  {c['cat']}/{c['split']}/{c['name']}  score {c['score']:.4f} "
              f"thr {c['thr']:.4f}  {'NG' if c['score'] >= c['thr'] else 'OK'}")

    model = load_model()
    banks = {}
    rendered = []
    for c in cases:
        bank = banks.setdefault(c["cat"], CategoryBank(model, c["cat"], args.data_root, args.splits))
        res = bank.score(args.data_root / c["cat"] / "test" / c["split"] / c["name"])
        blend, _ = heatmap_overlay(res)
        ok = res["score"] < c["thr"]
        rendered.append({**c, "res": res, "blend": blend, "ok": ok,
                         "label": f"{c['cat']}  {c['split']}/{c['name']}"})

        # three-panel still: input | heatmap | ground truth (blank for a normal image)
        left = cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR)
        mid = cv2.cvtColor(blend, cv2.COLOR_RGB2BGR)
        gt_path = args.data_root / c["cat"] / "ground_truth" / "bad" / (Path(c["name"]).stem + ".png")
        if c["split"] == "bad" and gt_path.exists():
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            # VisA masks are 0/1, not 0/255: scale them or the panel looks empty
            gt = ((gt > 0).astype(np.uint8)) * 255
            right = cv2.cvtColor(cv2.resize(gt, (left.shape[1], left.shape[0]),
                                            interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        else:
            right = np.zeros_like(left)
        still = np.hstack([left, mid, right])
        if still.shape[1] > 1800:
            k = 1800 / still.shape[1]
            still = cv2.resize(still, (int(still.shape[1] * k), int(still.shape[0] * k)),
                               interpolation=cv2.INTER_AREA)
        out_dir = HERE / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{c['cat']}_{Path(c['name']).stem}_{'OK' if ok else 'NG'}.png"), still)

    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def emit(img, seconds):
        for _ in range(int(round(seconds * FPS))):
            writer.write(img)

    emit(text_frame("Few-shot anomaly detection",
                    ["frozen DINOv2 ViT-S/14, 8 references, 1-NN",
                     "OK/NG threshold = 95th pct of the 20 calibration images",
                     "no test image is used to set it"]), 3.0)

    for r in rendered:
        img = np.full((H, W, 3), 18, np.uint8)
        panel = fit_panel(r["res"]["image"][:, :, ::-1], W // 2, H)
        img[:, :W // 2] = panel
        cv2.putText(img, r["label"], (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255), 2, cv2.LINE_AA)
        emit(img, 1.2)

        for a in np.linspace(0, 1, 10):
            frame = img.copy()
            heat = fit_panel(cv2.cvtColor(r["blend"], cv2.COLOR_RGB2BGR), W // 2, H)
            frame[:, W // 2:] = (a * heat + (1 - a) * frame[:, W // 2:]).astype(np.uint8)
            writer.write(frame)

        decision = "OK" if r["ok"] else "NG"
        colour = (90, 200, 90) if r["ok"] else (70, 70, 230)
        for _ in range(int(round(2.0 * FPS))):
            frame = img.copy()
            frame[:, W // 2:] = fit_panel(cv2.cvtColor(r["blend"], cv2.COLOR_RGB2BGR), W // 2, H)
            cv2.putText(frame, f"score {r['res']['score']:.3f}", (W // 2 + 40, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"thr   {r['thr']:.3f}", (W // 2 + 40, 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
            cv2.putText(frame, decision, (W // 2 + 40, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, colour, 4, cv2.LINE_AA)
            writer.write(frame)

    miss = next((r for r in rendered if r["split"] == "bad" and r["ok"]), None)
    fp = next((r for r in rendered if r["split"] == "good" and not r["ok"]), None)
    lines = []
    if miss:
        lines.append(f"a missing defect is in this video: {miss['label']}")
    if fp:
        lines.append(f"and a false alarm: {fp['label']}")
    lines += ["the Part 3 discriminator loses to this baseline",
              "see report/cvpr/main.pdf"]
    if args.three_methods:
        from three_methods import build as build_three

        tcat, tsplit, tname = args.three_case.split("/")
        case = {"cat": tcat, "split": tsplit, "name": tname}
        img_path = args.data_root / tcat / "test" / tsplit / tname
        thr_cat = thr[tcat]["threshold"]
        methods = build_three(tcat, img_path, args.data_root, args.splits)
        panels = [("input", cv2.cvtColor(methods[0]["rgb"], cv2.COLOR_RGB2BGR))]
        gt_path = args.data_root / case["cat"] / "ground_truth" / "bad" / (Path(case["name"]).stem + ".png")
        if gt_path.exists():
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            gt = ((gt > 0).astype(np.uint8)) * 255
            panels.append(("GT", cv2.cvtColor(cv2.resize(gt, (panels[0][1].shape[1], panels[0][1].shape[0]),
                                                         interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)))
        panels += [(m["name"].split("  ")[0], cv2.cvtColor(m["overlay"], cv2.COLOR_RGB2BGR))
                   for m in methods]

        def strip(k, label=True):
            row = [fit_panel(img, 240, 240, pad=0) for _, img in panels[:k]]
            row += [np.full((240, 240, 3), 18, np.uint8)] * (len(panels) - k)
            canvas = np.full((H, W, 3), 18, np.uint8)
            x0 = (W - 5 * 240 - 4 * 8) // 2
            for i, img in enumerate(row):
                x = x0 + i * 248
                canvas[260:500, x:x + 240] = img
                if label:
                    cv2.putText(canvas, panels[i][0] if i < k else "", (x + 4, 245),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "same image, three methods", (x0, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{case['cat']}/{case['name']}  -  each map normalised to its own range",
                        (x0, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
            return canvas

        for k in range(1, len(panels) + 1):
            emit(strip(k), 1.4)
        note = "Part 2 concentrates on the defect; the discriminator's map is broader and spills off the object"
        final = strip(len(panels))
        cv2.putText(final, note, (60, 600), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(final, "pixel AUROC on this category: 0.992 official, 0.659 discriminator",
                    (60, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (170, 170, 170), 2, cv2.LINE_AA)
        emit(final, 4.0)

    emit(text_frame("Limits, stated on purpose", lines), 3.0)
    writer.release()
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
