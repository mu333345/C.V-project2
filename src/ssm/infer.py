#!/usr/bin/env python3
"""Inference with progressive mask refinement (paper Sec. III-D, Algorithm 1).

Per test image, for every grid size k ∈ {4,8,16,32}:
    1. initialise with the two complementary checkerboard masks -> S0 (dense!)
    2. M <- patches of S0 whose mean error exceeds theta
    3. reconstruct with M, recompute the error map, refine again ... until M converges
    4. score_k = mean error over the pixels still masked; map S_k = last error map

Final: S_final = mean of the four S_k; detection score = mean of the four score_k.

theta comes **only from the 20 normal calibration images** (max patch error),
exactly like the paper's "maximum error in the validation set".

Efficiency notes (this is why inference is vectorised):
  * all 8 initialisation masks go through the network in ONE forward pass
  * the four refinement masks (one per scale) go through in ONE forward per round
  * everything stays on the GPU; only the final (H, W) maps come back to numpy

    python -m src.ssm.infer --categories candle --limit 20 --tag pilot
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ssm.model import CondAE, gms_map, ssim_map  # noqa: E402
from src.ssm.ops import (  # noqa: E402
    GRID_SIZES, init_masks, patch_errors, refine_mask, score_masked,
)

HOME = Path.home() / "aiaa3201"
DEFAULT_DATA = HOME / "data" / "VisA_pytorch" / "1cls"
DEFAULT_SPLITS = HOME / "p2repo" / "splits"
DEFAULT_WEIGHTS = HOME / "weights" / "ssm"
RES = 256


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", type=Path, default=Path("./results/ssm"))
    ap.add_argument("--tag", default="ssm")
    ap.add_argument("--categories", nargs="+", default=["candle", "cashew"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=4)
    ap.add_argument("--image-score", choices=["topk", "masked", "max"], default="topk",
                    help="topk = same rule as the AE baseline (recommended); masked = paper")
    ap.add_argument("--topk-pct", type=float, default=1.0)
    ap.add_argument("--theta-images", type=int, default=0,
                    help="0 = use the 20 calibration images; N = sample N normal training images")
    ap.add_argument("--theta-percentile", type=float, default=100.0,
                    help="100 = paper (max over normals); 99 is more robust")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--mam", action="store_true", help="model was trained with MAM")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# batched, GPU-resident helpers
# ---------------------------------------------------------------------------
def load_model(path: Path, width: int, device: str, use_mam: bool = False) -> CondAE:
    model = CondAE(width=width, use_mam=use_mam).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    # 校准和推理都通过 batch_error 共用这个模型实例
    model_forward_cache["model"] = model
    return model


@torch.inference_mode()
def batch_error(img: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Error maps f(I, Î) (Eq. 12) for a batch of masks.

    img:   (1, 3, H, W) in [0,1]
    masks: (B, 1, H, W) in {0,1}
    returns (B, H, W)
    """
    b = masks.shape[0]
    x = img.expand(b, -1, -1, -1)
    pred = model_forward_cache["model"](x * (1 - masks), masks)["image"]
    comp = x * (1 - masks) + pred * masks                      # Eq. 3

    l2 = ((comp - x) ** 2).mean(dim=1, keepdim=True)
    gms = gms_map(comp, x)
    ssim = ssim_map(comp, x)
    return (l2 + (1.0 - gms) + (1.0 - ssim))[:, 0]


# 一个小技巧：把 model 放进模块级缓存，省得每处都传参
model_forward_cache: dict = {}


def to_masks(items: list[tuple[np.ndarray, int]], device: str) -> tuple[torch.Tensor, list[int]]:
    masks = torch.from_numpy(np.stack([m for m, _ in items])[:, None].astype(np.float32)).to(device)
    return masks, [k for _, k in items]


# ---------------------------------------------------------------------------
# core
# ---------------------------------------------------------------------------
def calibrate_theta(model, calib_imgs: list[np.ndarray], device: str,
                    percentile: float = 100.0) -> tuple[float, dict]:
    """theta from the *normal* calibration images (paper: the maximum patch error).

    Only 20 calibration images are available, so the maximum is a single outlier;
    `percentile` lets you take a more robust quantile instead (100 = paper).
    Returns (theta, summary stats).
    """
    items = init_masks((RES, RES))
    masks_t, ks = to_masks(items, device)
    vals = []
    for img in calib_imgs:
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        errs = batch_error(x, masks_t).cpu().numpy()
        for e, k in zip(errs, ks):
            vals.extend(patch_errors(e, k).ravel().tolist())

    vals = np.asarray(vals, dtype=np.float64)
    stats = {f"p{q}": float(np.percentile(vals, q)) for q in (50, 90, 99, 99.9)}
    stats["max"] = float(vals.max())
    theta = float(np.percentile(vals, percentile))
    return theta, stats


def image_score(score_map: np.ndarray, masked_score: float, cfg_score: str,
                pct: float) -> float:
    """Detector statistic on top of the final map.

    Aligning this with the AE baseline (top-1% mean) matters a lot: on the very
    same map, top-1% gave 0.907 while the paper's masked-mean gave 0.803.
    """
    if cfg_score == "masked":
        return float(masked_score)
    if cfg_score == "max":
        return float(score_map.max())
    k = max(1, int(score_map.size * pct / 100.0))
    return float(np.partition(score_map.ravel(), -k)[-k:].mean())


def predict(model, img_u8, theta: float, device: str, max_iter: int,
            sizes=GRID_SIZES) -> dict:
    model_forward_cache["model"] = model
    x = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)

    # ---- init: 8 masks in one forward -> S0 per scale -------------------
    masks_t, ks = to_masks(init_masks((RES, RES), sizes), device)
    errs = batch_error(x, masks_t).cpu().numpy()               # (8, H, W)
    s0 = {k: np.mean([errs[2 * i], errs[2 * i + 1]], axis=0) for i, k in enumerate(sizes)}

    masks = {k: refine_mask(s0[k], k, theta) for k in sizes}
    score_maps = dict(s0)

    # ---- refinement: one forward per round, all scales batched ----------
    for _ in range(max_iter):
        todo = [k for k in sizes if masks[k].sum() > 0]
        if not todo:
            break
        mt = torch.from_numpy(
            np.stack([masks[k] for k in todo])[:, None].astype(np.float32)).to(device)
        e = batch_error(x, mt).cpu().numpy()
        converged = True
        for i, k in enumerate(todo):
            new_mask = refine_mask(e[i], k, theta)
            if not np.array_equal(new_mask, masks[k]):
                converged = False
            masks[k] = new_mask
            score_maps[k] = e[i]
        if converged:
            break

    scores = [score_masked(score_maps[k], masks[k]) for k in sizes]
    return {
        "map": np.mean([score_maps[k] for k in sizes], axis=0),
        "score": float(np.mean(scores)),
        "masked_ratio": float(np.mean([masks[k].mean() for k in sizes])),
    }


# ---------------------------------------------------------------------------
def load_test_set(root: Path, cat: str, limit: int):
    from src.common.visa import list_images, load_mask, native_size

    items = []
    for label, sub in ((0, "test/good"), (1, "test/bad")):
        folder = root / cat / sub
        names = list_images(folder)
        if limit:
            names = names[:limit]
        for n in names:
            mask = (load_mask(root / cat / "ground_truth" / "bad" / f"{Path(n).stem}.png")
                    if label == 1 else np.zeros(native_size(folder / n), np.uint8))
            items.append((folder / n, label, mask))
    return items


def run_category(cat: str, args) -> dict:
    from src.baseline_ae.run import load_resized
    from src.common import eval as metrics

    root = args.data_root.expanduser()
    calib = json.loads((args.splits.expanduser() / "calib_indices.json").read_text())[cat]
    model = load_model(args.weights.expanduser() / f"{cat}.pth", args.width, args.device, args.mam)

    t0 = time.time()
    calib_imgs = [load_resized([root / cat / "train" / "good" / n], RES)[0] for n in calib]
    theta_imgs = calib_imgs
    if args.theta_images > 0:
        # 用更多的**正常训练图**来估计 theta（仍然只碰正常数据，不碰测试集）
        from src.baseline_ae.run import train_paths
        pool = train_paths(cat, root, calib)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pool), min(args.theta_images, len(pool)), replace=False)
        theta_imgs = load_resized([pool[i] for i in idx], RES)
        theta_imgs = [theta_imgs[i] for i in range(len(theta_imgs))]

    theta, stats = calibrate_theta(model, theta_imgs, args.device, args.theta_percentile)
    print(f"  [{cat}] patch-error on normals: " +
          " ".join(f"{k}={v:.4f}" for k, v in stats.items()), flush=True)
    print(f"  [{cat}] theta(p{args.theta_percentile}) = {theta:.5f}  "
          f"({time.time() - t0:.0f}s)", flush=True)

    items = load_test_set(root, cat, args.limit)
    scores, labels, maps, masks, ratios, times = [], [], [], [], [], []
    for path, label, gt in items:
        img = load_resized([path], RES)[0]
        t1 = time.time()
        out = predict(model, img, theta, args.device, args.max_iter)
        times.append((time.time() - t1) * 1000)
        scores.append(image_score(out["map"], out["score"], args.image_score,
                                  args.topk_pct)); labels.append(label)
        maps.append(out["map"]); masks.append(gt); ratios.append(out["masked_ratio"])

    return {
        "category": cat, "shot": 0, "seed": 0,
        "config": {"model": "ssm", "res": RES, "grid_sizes": list(GRID_SIZES),
                   "image_score": args.image_score, "topk_pct": args.topk_pct,
                   "theta": theta, "max_iter": args.max_iter, "width": args.width,
                   "mam": bool(args.mam)},
        "n_test": len(items),
        "image_auroc": metrics.image_auroc(scores, labels),
        "pixel_auroc": metrics.pixel_auroc(maps, masks),
        "mean_masked_ratio": float(np.mean(ratios)),
        "mean_infer_ms": float(np.mean(times)),
    }


def main() -> None:
    args = parse_args()
    out_dir = args.out.expanduser() / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cat in args.categories:
        rec = run_category(cat, args)
        (out_dir / f"{cat}_shot0_seed0.json").write_text(json.dumps(rec, indent=2))
        rows.append(rec)
        print(f"{cat:<12} imageAUROC={rec['image_auroc']:.4f} "
              f"pixelAUROC={rec['pixel_auroc']:.4f} "
              f"masked={rec['mean_masked_ratio'] * 100:.2f}% "
              f"{rec['mean_infer_ms']:.0f} ms/img", flush=True)

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "shot", "seed", "image_auroc", "pixel_auroc",
                    "mean_masked_ratio", "mean_infer_ms"])
        for r in rows:
            w.writerow([r["category"], r["shot"], r["seed"], f"{r['image_auroc']:.6f}",
                        f"{r['pixel_auroc']:.6f}", f"{r['mean_masked_ratio']:.6f}",
                        f"{r['mean_infer_ms']:.2f}"])

    from src.common import eval as metrics
    im, isd = metrics.mean_std([r["image_auroc"] for r in rows])
    pm, psd = metrics.mean_std([r["pixel_auroc"] for r in rows])
    report = [f"# SSM — {args.tag}", "",
              "| metric | value |", "|---|---|",
              f"| image AUROC | {im:.4f} ± {isd:.4f} |",
              f"| pixel AUROC | {pm:.4f} ± {psd:.4f} |", "",
              "| category | image AUROC | pixel AUROC | masked % | ms/img |", "|---|---|---|---|---|"]
    for r in rows:
        report.append(f"| {r['category']} | {r['image_auroc']:.4f} | {r['pixel_auroc']:.4f} "
                      f"| {r['mean_masked_ratio'] * 100:.2f} | {r['mean_infer_ms']:.0f} |")
    (out_dir / "summary.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
