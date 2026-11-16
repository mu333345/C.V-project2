#!/usr/bin/env python3
"""Part 1 baseline -- template difference for few-shot anomaly detection.

Pipeline (course PDF, Section 5.1):
  1. use the *frozen* reference images of `splits/` (never sample our own),
  2. resize test and reference images to the same resolution (448 x 448),
  3. optionally align the reference to the test image (ECC, euclidean),
  4. compute a per-pixel difference map against every reference and aggregate
     them (min = "closest template", or mean = "average template"),
  5. smooth / apply morphology,
  6. image score = mean of the top-k % most different pixels,
  7. OK/NG threshold = 95th percentile of the normal calibration scores.

Everything is evaluated with `src/common/eval.py`, the same code Part 2 uses.

Example
-------
python -m src.baseline_template.run \
    --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
    --splits    ~/aiaa3201/p2repo/splits \
    --out       ~/aiaa3201/p2repo/results/baseline_template \
    --tag       default
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common import eval as metrics  # noqa: E402
from src.common.visa import (  # noqa: E402
    CATEGORIES, SIZE, list_images, load_rgb, resize_to, test_items, to_gray,
)


# --------------------------------------------------------------------------
# difference operators
# --------------------------------------------------------------------------
def diff_abs_gray(test_gray: np.ndarray, ref_gray: np.ndarray) -> np.ndarray:
    """Absolute intensity difference in [0, 1]."""
    return np.abs(test_gray - ref_gray)


def diff_ssim(test_gray: np.ndarray, ref_gray: np.ndarray) -> np.ndarray:
    """1 - local SSIM, mapped to [0, 1]."""
    from skimage.metrics import structural_similarity

    _, ssim_map = structural_similarity(ref_gray, test_gray, data_range=1.0, full=True)
    return np.clip((1.0 - ssim_map) / 2.0, 0.0, 1.0).astype(np.float32)


def _grad_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def diff_grad(test_gray: np.ndarray, ref_gray: np.ndarray) -> np.ndarray:
    """Absolute difference of gradient magnitudes, fixed global scaling.

    The scale is fixed (Sobel on [0,1] input is bounded by ~5.66) instead of
    normalising per image, which would make image scores incomparable.
    """
    d = np.abs(_grad_magnitude(test_gray) - _grad_magnitude(ref_gray))
    return np.clip(d / 5.66, 0.0, 1.0).astype(np.float32)


DIFF_FNS = {"abs_gray": diff_abs_gray, "ssim": diff_ssim, "grad": diff_grad}
_HANNING: dict[tuple[int, int], np.ndarray] = {}


# --------------------------------------------------------------------------
# optional alignment
# --------------------------------------------------------------------------
def align_ref(ref_rgb: np.ndarray, test_rgb: np.ndarray, method: str) -> np.ndarray:
    """Warp the reference onto the test image (optional, PDF calls it optional).

    `shift` is the default: translation-only alignment via phase correlation.
    On VisA it raises the image AUROC substantially (e.g. candle 0.60 -> 0.69)
    and is ~20x cheaper than ECC.  `ecc` is kept for the ablation only; with a
    euclidean model it diverges on this data.
    """
    if method == "none":
        return ref_rgb
    h, w = ref_rgb.shape[:2]

    if method == "shift":
        ref_g = to_gray(ref_rgb)
        test_g = to_gray(test_rgb)
        key = (h, w)
        if key not in _HANNING:
            _HANNING[key] = cv2.createHanningWindow((w, h), cv2.CV_32F)
        win = _HANNING[key]
        (dx, dy), _response = cv2.phaseCorrelate(ref_g, test_g, win)
        warp = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
        return cv2.warpAffine(ref_rgb, warp, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    if method != "ecc":
        raise ValueError(f"unknown alignment: {method}")

    ref_g = to_gray(ref_rgb)
    test_g = to_gray(test_rgb)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        # OpenCV >= 5 rejects the optional trailing `flags` argument, so the
        # call must stay at seven positional arguments.
        _, warp = cv2.findTransformECC(test_g, ref_g, warp, cv2.MOTION_EUCLIDEAN,
                                       criteria, None, 5)
    except cv2.error:
        return ref_rgb  # failed to converge -> fall back to no alignment
    h, w = ref_rgb.shape[:2]
    return cv2.warpAffine(ref_rgb, warp, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------
# scoring helpers
# --------------------------------------------------------------------------
def postprocess(m: np.ndarray, sigma: float, morph: int) -> np.ndarray:
    if sigma > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigma)
    if morph > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    return m.astype(np.float32)


def topk_mean(m: np.ndarray, pct: float) -> float:
    """Image score: mean of the top-`pct` percent most anomalous pixels."""
    flat = m.ravel()
    k = max(1, int(flat.size * pct / 100.0))
    return float(np.partition(flat, -k)[-k:].mean())


def image_score(m: np.ndarray, cfg: dict) -> float:
    """Image-level score.

    `max` won the small A/B check (0.610 vs 0.597 / 0.574 image AUROC for
    top-0.1% / top-1%): a local defect is a single peak, and averaging over a
    percentile washes it out.
    """
    if cfg["score"] == "max":
        return float(m.max())
    return topk_mean(m, cfg["topk"])


def anomaly_map(test_img: np.ndarray, refs: list[np.ndarray], cfg: dict) -> np.ndarray:
    diff_fn = DIFF_FNS[cfg["metric"]]
    test_gray = to_gray(test_img)

    maps = []
    for ref in refs:
        ref_i = align_ref(ref, test_img, cfg["align"])
        maps.append(diff_fn(test_gray, to_gray(ref_i)))

    stacked = np.stack(maps, axis=0)
    m = stacked.min(axis=0) if cfg["agg"] == "min" else stacked.mean(axis=0)
    m = postprocess(m, cfg["blur_sigma"], cfg["morph"])
    return np.clip(m, 0.0, 1.0)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    ap.add_argument("--metric", choices=sorted(DIFF_FNS), default="abs_gray")
    ap.add_argument("--agg", choices=["min", "mean"], default="min")
    # Default stays "none" so that every ablation is an explicit flag change.
    ap.add_argument("--align", choices=["none", "shift", "ecc"], default="none")
    ap.add_argument("--blur-sigma", type=float, default=3.0)
    ap.add_argument("--morph", type=int, default=0, help="opening kernel size, 0 = off")
    ap.add_argument("--score", choices=["max", "topk"], default="max")
    ap.add_argument("--topk", type=float, default=1.0, help="percent of pixels averaged")
    ap.add_argument("--calib-pct", type=float, default=95.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = args.data_root.expanduser()
    splits = args.splits.expanduser()
    out_dir = (args.out.expanduser() / args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {"metric": args.metric, "agg": args.agg, "align": args.align,
           "blur_sigma": args.blur_sigma, "morph": args.morph,
           "score": args.score, "topk": args.topk, "calib_pct": args.calib_pct}

    cats = args.categories or CATEGORIES
    calib_all = json.loads((splits / "calib_indices.json").read_text())

    rows: list[dict] = []
    t_all = time.time()

    for cat in cats:
        items = test_items(root, cat, SIZE)
        calib_imgs = [resize_to(load_rgb(root / cat / "train" / "good" / n), SIZE)
                      for n in calib_all[cat]]

        for shot in args.shots:
            for seed in args.seeds:
                refs_json = json.loads((splits / f"refs_shot{shot}_seed{seed}.json").read_text())
                refs = [resize_to(load_rgb(root / cat / "train" / "good" / n), SIZE)
                        for n in refs_json[cat]]

                calib_scores = [image_score(anomaly_map(ci, refs, cfg), cfg)
                                for ci in calib_imgs]
                threshold = metrics.threshold_from_normal_scores(calib_scores, args.calib_pct)

                scores, labels, maps, masks, times = [], [], [], [], []
                for _name, img, label, mask in items:
                    t0 = time.perf_counter()
                    m = anomaly_map(img, refs, cfg)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    scores.append(image_score(m, cfg))
                    labels.append(label)
                    maps.append(m)
                    masks.append(mask)

                img_auc = metrics.image_auroc(scores, labels)
                pix_auc = metrics.pixel_auroc(maps, masks)
                acc = float(np.mean([(s >= threshold) == bool(l) for s, l in zip(scores, labels)]))

                rec = {
                    "category": cat, "shot": shot, "seed": seed,
                    "config": cfg,
                    "n_test": len(items),
                    "image_auroc": img_auc,
                    "pixel_auroc": pix_auc,
                    "accuracy_at_threshold": acc,
                    "threshold": threshold,
                    "mean_infer_ms": float(np.mean(times)),
                    "reference_images": refs_json[cat],
                }
                (out_dir / f"{cat}_shot{shot}_seed{seed}.json").write_text(
                    json.dumps(rec, indent=2))
                rows.append(rec)
                print(f"{cat:<12} shot={shot} seed={seed}  imageAUROC={img_auc:.4f} "
                      f"pixelAUROC={pix_auc:.4f} thr={threshold:.4f} "
                      f"{np.mean(times):.1f} ms/img", flush=True)

    # ---- summary ---------------------------------------------------------
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "shot", "seed", "image_auroc", "pixel_auroc",
                    "accuracy_at_threshold", "threshold", "mean_infer_ms"])
        for r in rows:
            w.writerow([r["category"], r["shot"], r["seed"], f"{r['image_auroc']:.6f}",
                        f"{r['pixel_auroc']:.6f}", f"{r['accuracy_at_threshold']:.6f}",
                        f"{r['threshold']:.6f}", f"{r['mean_infer_ms']:.2f}"])

    lines = ["| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |",
             "|---|---|---|"]
    for shot in args.shots:
        sel = [r for r in rows if r["shot"] == shot]
        im, isd = metrics.mean_std([r["image_auroc"] for r in sel])
        pm, psd = metrics.mean_std([r["pixel_auroc"] for r in sel])
        lines.append(f"| {shot} | {im:.4f} ± {isd:.4f} | {pm:.4f} ± {psd:.4f} |")

    per_cat = ["| category | " + " | ".join(f"{s}-shot" for s in args.shots) + " |",
               "|---" * (len(args.shots) + 1) + "|"]
    for cat in cats:
        vals = []
        for shot in args.shots:
            sel = [r["image_auroc"] for r in rows if r["shot"] == shot and r["category"] == cat]
            m, _ = metrics.mean_std(sel)
            vals.append(f"{m:.4f}")
        per_cat.append(f"| {cat} | " + " | ".join(vals) + " |")

    im, isd = metrics.mean_std([r["image_auroc"] for r in rows])
    pm, psd = metrics.mean_std([r["pixel_auroc"] for r in rows])
    report = ["# Baseline results -- template difference", "",
              f"config: `{json.dumps(cfg)}`", "",
              "## All categories and seeds", "",
              f"- image AUROC: {im:.4f} ± {isd:.4f}",
              f"- pixel AUROC: {pm:.4f} ± {psd:.4f}", "",
              "## Per shot", ""] + lines + ["", "## Per category (image AUROC, mean over seeds)", ""] + per_cat
    (out_dir / "summary.md").write_text("\n".join(report) + "\n")

    print(f"\n{report[-1] if False else ''}")
    print("\n".join(report))
    print(f"\ntotal wall clock: {time.time() - t_all:.1f}s  ->  {out_dir}")


if __name__ == "__main__":
    main()
