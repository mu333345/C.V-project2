#!/usr/bin/env python3
"""Synthetic probes for Part 3 failure-mode analysis (plan sections 1 and 1.7).

Defects are injected into *normal training* images (indices >= 200, far from every
reference slice), so the labels are ours and the VisA test set is never touched.

Injection position is restricted to the foreground, using the very same PCA
background mask the official pipeline applies before computing distances
(compute_background_mask(threshold=10, masking_type=True)); a defect on the
background would otherwise have its distance forced to zero and could never be
detected.

  build    write a shadow 1cls dataset: train/good symlinked from the real data,
           test/good = untouched probe baselines, test/bad = four probe families,
           ground_truth/bad = their masks
  analyze  read the anomaly maps produced on that shadow dataset and report, per
           family, image AUROC against the baselines and the fraction of top-1%
           cells that land on the injected region

    python scripts/synth_probe.py build   --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
                                          --out /data/disk1/scratch/ztan932/probe
    python scripts/synth_probe.py analyze --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probe/anomaly_maps \
                                          --shadow /data/disk1/scratch/ztan932/probe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
FAMILIES = ["P1_scratch", "P2_blob", "P3_texture", "P4_strong"]
PCT = 1.0
START, N_PROBE, N_NORMAL = 200, 50, 150


def load_dino(resolution: int = 448):
    src = Path(__file__).resolve().parents[1] / "third_party" / "AnomalyDINO" / "src"
    sys.path.insert(0, str(src))
    from backbones import get_model  # noqa: E402
    return get_model("dinov2_vits14", "cuda", smaller_edge_size=resolution)


def foreground_mask(model, rgb, threshold: int = 10) -> np.ndarray:
    """Same PCA mask the pipeline uses, at map resolution."""
    import torch
    with torch.inference_mode():
        tensor, grid = model.prepare_image(rgb)
        feats = model.extract_features(tensor)
        mask = model.compute_background_mask(feats, grid, threshold=threshold,
                                             masking_type=True)
    return np.asarray(mask).reshape(grid)


def pick_center(rng, mask, h, w):
    """Random map cell whose 3x3 neighbourhood is foreground -> (cx, cy, cell_px)."""
    gh, gw = mask.shape
    core = binary_erosion(mask, np.ones((3, 3), bool))
    if core.sum() == 0:
        core = mask
    if core.sum() == 0:
        core = np.ones_like(mask)
    cells = np.argwhere(core)
    iy, ix = cells[int(rng.integers(len(cells)))]
    return ((ix + 0.5) * w / gw, (iy + 0.5) * h / gh, min(w / gw, h / gh))


def clip_box(cx, cy, half, h, w):
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
    return x0, y0, max(x1, x0 + 2), max(y1, y0 + 2)


def probe_scratch(img, rng, cx, cy, cell):
    h, w = img.shape[:2]
    ang, pts = rng.uniform(0, 2 * np.pi), [(int(cx), int(cy))]
    x, y = cx, cy
    for _ in range(int(rng.integers(2, 5))):
        ang += rng.uniform(-0.8, 0.8)
        step = rng.uniform(4 * cell, 10 * cell) / 3.0
        x = int(np.clip(x + step * np.cos(ang), 0, w - 1))
        y = int(np.clip(y + step * np.sin(ang), 0, h - 1))
        pts.append((x, y))
    th = max(1, int(rng.uniform(0.15, 0.30) * cell))
    base = img[pts[0][1], pts[0][0]].astype(np.float32)
    col = tuple(int(c) for c in np.clip(base * (0.45 if rng.random() < 0.5 else 1.6), 0, 255))
    out, mask = img.copy(), np.zeros((h, w), np.uint8)
    poly = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [poly], False, col, th, cv2.LINE_AA)
    cv2.polylines(mask, [poly], False, 255, th)
    return out, mask


def probe_blob(img, rng, cx, cy, cell, alpha=0.18):
    h, w = img.shape[:2]
    sig = rng.uniform(0.8, 1.4) * cell
    yy, xx = np.ogrid[:h, :w]
    a = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2))).astype(np.float32)
    shift = rng.choice([-1, 1]) * rng.uniform(15, 35)
    col = np.clip(img.astype(np.float32) + shift, 0, 255)
    out = img.astype(np.float32) * (1 - alpha * a[..., None]) + col * (alpha * a[..., None])
    return np.clip(out, 0, 255).astype(np.uint8), ((a > 0.5) * 255).astype(np.uint8)


def probe_texture(img, rng, cx, cy, cell, pool):
    h, w = img.shape[:2]
    half = int(rng.uniform(1.0, 1.5) * cell)
    x0, y0, x1, y1 = clip_box(cx, cy, half, h, w)
    src = cv2.resize(pool[int(rng.integers(len(pool)))], (x1 - x0, y1 - y0))
    canvas = np.zeros_like(img)
    canvas[y0:y1, x0:x1] = src
    alpha = np.zeros((h, w), np.float32)
    alpha[y0:y1, x0:x1] = 1.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, 0.5 * cell))
    out = img.astype(np.float32) * (1 - alpha[..., None]) + canvas * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), ((alpha > 0.5) * 255).astype(np.uint8)


def probe_strong(img, rng, cx, cy, cell):
    h, w = img.shape[:2]
    half = int(rng.uniform(1.0, 1.5) * cell)
    x0, y0, x1, y1 = clip_box(cx, cy, half, h, w)
    out = img.astype(np.float32).copy()
    out[y0:y1, x0:x1] = 0.1 * out[y0:y1, x0:x1] + 0.9 * (0.6 * out[y0:y1, x0:x1])
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = 255
    return np.clip(out, 0, 255).astype(np.uint8), mask


def build(data_root: Path, out: Path, cats, seed: int = 0, random_placement: bool = False):
    rng = np.random.default_rng(seed)
    model = None if random_placement else load_dino()
    for cat in cats:
        src_dir = data_root / cat / "train" / "good"
        names = sorted(n for n in os.listdir(src_dir)
                       if os.path.splitext(n)[1].lower() in (".jpg", ".jpeg", ".png"))
        assert len(names) >= START + N_NORMAL, f"{cat}: only {len(names)} training images"

        root = out / "1cls" / cat
        (root / "train").mkdir(parents=True, exist_ok=True)
        for sub in ("test/good", "test/bad", "ground_truth/bad"):
            (root / sub).mkdir(parents=True, exist_ok=True)

        link = root / "train" / "good"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(src_dir.resolve(), link)

        for n in names[START:START + N_NORMAL]:
            dst = root / "test" / "good" / n
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink((src_dir / n).resolve(), dst)

        pool_names = names[START:START + N_NORMAL + 40]
        n_fg = []
        for i in range(N_PROBE):
            bgr = cv2.imread(str(src_dir / names[START + i]), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            pool = [cv2.imread(str(src_dir / pool_names[(i + j) % len(pool_names)]),
                               cv2.IMREAD_COLOR) for j in (7, 13, 29)]
            mask = None
            if not random_placement:
                mask = foreground_mask(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                n_fg.append(float(mask.mean()))
            for fam in FAMILIES:
                if mask is None:
                    cx, cy, cell = (rng.uniform(0.2 * w, 0.8 * w),
                                    rng.uniform(0.2 * h, 0.8 * h), min(h, w) / 32)
                else:
                    cx, cy, cell = pick_center(rng, mask, h, w)
                if fam == "P1_scratch":
                    o, mk = probe_scratch(bgr, rng, cx, cy, cell)
                elif fam == "P2_blob":
                    o, mk = probe_blob(bgr, rng, cx, cy, cell)
                elif fam == "P3_texture":
                    o, mk = probe_texture(bgr, rng, cx, cy, cell, pool)
                else:
                    o, mk = probe_strong(bgr, rng, cx, cy, cell)
                stem = f"{fam}_{i:03d}"
                cv2.imwrite(str(root / "test" / "bad" / f"{stem}.JPG"), o,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(root / "ground_truth" / "bad" / f"{stem}.png"), mk)
        fg = f", mean foreground {np.mean(n_fg):.2f}" if n_fg else ""
        print(f"{cat}: {N_NORMAL} baselines, {N_PROBE * len(FAMILIES)} probes{fg}")
    print(f"shadow dataset -> {out / '1cls'}")


def topk_mean(d, pct=PCT):
    flat = np.sort(np.asarray(d, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def topk_mask(d, pct=PCT):
    d = np.asarray(d, dtype=np.float64)
    k = max(1, int(round(d.size * pct / 100.0)))
    m = np.zeros(d.size, np.uint8)
    m[np.argpartition(d.ravel(), -k)[-k:]] = 1
    return m.reshape(d.shape)


def analyze(maps_root: Path, shadow: Path, cats, seed: int = 0) -> None:
    from sklearn.metrics import roc_auc_score

    out = {}
    for cat in cats:
        base_dir = maps_root / f"seed={seed}" / cat / "test"
        good = [topk_mean(np.load(f)) for f in sorted((base_dir / "good").glob("*.npy"))]
        fam_scores, fam_hit = {}, {}
        for fam in FAMILIES:
            files = sorted((base_dir / "bad").glob(f"{fam}_*.npy"))
            if not files:
                continue
            scores, hits = [], []
            for f in files:
                d = np.load(f)
                scores.append(topk_mean(d))
                m = cv2.imread(str(shadow / "1cls" / cat / "ground_truth" / "bad" /
                                   (f.stem + ".png")), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                gt = cv2.resize((m > 0).astype(np.float32), (d.shape[1], d.shape[0]),
                                interpolation=cv2.INTER_AREA) >= 0.2
                sel = topk_mask(d).astype(bool)
                hits.append(float((sel & gt).sum()) / float(sel.sum()))
            fam_scores[fam] = float(roc_auc_score([1] * len(scores) + [0] * len(good),
                                                  scores + good))
            fam_hit[fam] = float(np.mean(hits)) if hits else float("nan")
        out[cat] = {"auroc": fam_scores, "hit_top1": fam_hit, "n_normal": len(good)}

    print(f"{'category':<12}" + "".join(f"{f[:10]:>12}" for f in FAMILIES))
    for cat, v in out.items():
        print(f"{cat:<12}" + "".join(f"{v['auroc'].get(f, float('nan')):>12.3f}" for f in FAMILIES))
    macro = {f: float(np.nanmean([v["auroc"].get(f, np.nan) for v in out.values()]))
             for f in FAMILIES}
    print("\nMACRO AUROC: " + "  ".join(f"{f}={macro[f]:.3f}" for f in FAMILIES))
    print("MACRO hit@top-1%: " + "  ".join(
        f"{f}={np.nanmean([v['hit_top1'].get(f, np.nan) for v in out.values()]):.2f}"
        for f in FAMILIES))

    delta = macro["P4_strong"] - macro["P1_scratch"]
    ok = (delta >= 0.15 and macro["P1_scratch"] <= 0.90
          and np.nanmean([v["hit_top1"].get("P4_strong", np.nan) for v in out.values()]) >= 0.5
          and np.nanmean([v["hit_top1"].get("P1_scratch", np.nan) for v in out.values()]) <= 0.2)
    print(f"\nAUROC(P4)-AUROC(P1) = {delta:+.3f}  ->  "
          f"{'FAILURE MODE SUPPORTED' if ok else 'NOT SUPPORTED (report as is)'}")
    out["macro"] = macro
    out["delta_p4_p1"] = delta
    out["supported"] = bool(ok)
    p = maps_root.parent.parent / "probe_result.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"written to {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "analyze"])
    ap.add_argument("--data-root", type=Path,
                    default=Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls")))
    ap.add_argument("--out", type=Path, default=Path("/data/disk1/scratch/ztan932/probe"))
    ap.add_argument("--shadow", type=Path, default=Path("/data/disk1/scratch/ztan932/probe"))
    ap.add_argument("--maps-root", type=Path)
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-placement", action="store_true")
    args = ap.parse_args()
    cats = [c for c in args.categories.split(",") if c]
    if args.mode == "build":
        build(args.data_root, args.out, cats, args.seed, args.random_placement)
    else:
        assert args.maps_root, "--maps-root is required for analyze"
        analyze(args.maps_root, args.shadow, cats, args.seed)


if __name__ == "__main__":
    main()
