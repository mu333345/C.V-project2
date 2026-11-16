#!/usr/bin/env python3
"""Optional Part 1 extension -- convolutional autoencoder (course PDF 5.1).

Train one autoencoder per category on the *normal* training images, then use the
reconstruction error as the anomaly map.  Following the brief this is a
separate setting and **not** a few-shot comparison: the network sees every
normal training image of the category except the 20 calibration images, and the
number of training images is reported per category.

    python -m src.baseline_ae.run --mode train --epochs 30
    python -m src.baseline_ae.run --mode eval

Results are written in exactly the same format as the template baseline so that
`scripts/export_assets.py` can consume them.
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
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common import eval as metrics  # noqa: E402
from src.common.visa import CATEGORIES, list_images, load_mask, load_rgb  # noqa: E402

HOME = Path.home() / "aiaa3201"
DEFAULT_DATA = HOME / "data" / "VisA_pytorch" / "1cls"
DEFAULT_SPLITS = HOME / "p2repo" / "splits"
DEFAULT_WEIGHTS = HOME / "aiaa3201" / "weights" / "ae"

RES = 256
SIZE = 448          # evaluation grid used by src/common/eval.py
EVAL_CHUNK = 32


# --------------------------------------------------------------------------
# data helpers
# --------------------------------------------------------------------------
def load_resized(paths: list[Path], res: int) -> np.ndarray:
    out = np.empty((len(paths), res, res, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        out[i] = cv2.resize(load_rgb(p), (res, res), interpolation=cv2.INTER_AREA)
    return out


def to_tensor(batch_u8: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(batch_u8.astype(np.float32) / 255.0)
    return x.permute(0, 3, 1, 2).contiguous().to(device)


def train_paths(cat: str, data_root: Path, calib: list[str]) -> list[Path]:
    folder = data_root / cat / "train" / "good"
    return [folder / n for n in list_images(folder) if n not in set(calib)]


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train_one(cat: str, data_root: Path, weights: Path, calib: list[str],
              epochs: int, batch: int, lr: float, device: str, seed: int) -> dict:
    from src.baseline_ae.model import ConvAE

    torch.manual_seed(seed)
    paths = train_paths(cat, data_root, calib)
    imgs = load_resized(paths, RES)
    model = ConvAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.L1Loss()

    n = len(imgs)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            if len(idx) < 3:          # BatchNorm needs more than one sample
                continue
            x = imgs[idx]
            x = x[:, :, ::-1] if np.random.rand() < 0.5 else x   # random horizontal flip
            xb = to_tensor(np.ascontiguousarray(x), device)
            recon = model(xb)
            loss = loss_fn(recon, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  [{cat}] epoch {epoch:>2}/{epochs}  L1={total / n:.5f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights)
    return {"category": cat, "train_images": n, "epochs": epochs,
            "seconds": round(time.time() - t0, 1), "final_train_l1": round(total / n, 5)}


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def residual_maps(model, imgs_u8: np.ndarray, device: str) -> np.ndarray:
    """Per-image reconstruction error map at RES resolution."""
    model.eval()
    maps = np.empty((len(imgs_u8), RES, RES), dtype=np.float32)
    for start in range(0, len(imgs_u8), EVAL_CHUNK):
        chunk = imgs_u8[start:start + EVAL_CHUNK]
        x = to_tensor(chunk, device)
        err = (model(x) - x).abs().mean(dim=1)
        maps[start:start + EVAL_CHUNK] = err.cpu().numpy()
    return maps


def agent_score(m: np.ndarray, rule: str, pct: float) -> float:
    """Image score from a residual map: global max or mean of the top-k %."""
    if rule == "max":
        return float(m.max())
    flat = m.ravel()
    k = max(1, int(flat.size * pct / 100.0))
    return float(np.partition(flat, -k)[-k:].mean())


def eval_category(cat: str, data_root: Path, weights: Path, calib: list[str],
                  device: str, score_rule: str = "max", score_pct: float = 0.1) -> dict:
    from src.baseline_ae.model import ConvAE

    model = ConvAE().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))

    # test images: label 0 = normal, 1 = anomalous
    test_paths, labels, masks = [], [], []
    for label, sub in ((0, "test/good"), (1, "test/bad")):
        folder = data_root / cat / sub
        for name in list_images(folder):
            test_paths.append(folder / name)
            labels.append(label)
            if label == 1:
                # native resolution; the shared evaluator resizes everything to
                # its 448x448 grid itself
                mask = load_mask(data_root / cat / "ground_truth" / "bad" / f"{Path(name).stem}.png")
            else:
                mask = np.zeros((RES, RES), np.uint8)
            masks.append(mask)

    test_imgs = load_resized(test_paths, RES)
    maps = residual_maps(model, test_imgs, device)
    scores = [agent_score(m, score_rule, score_pct) for m in maps]

    calib_imgs = load_resized([data_root / cat / "train" / "good" / n for n in calib], RES)
    calib_scores = [agent_score(m, score_rule, score_pct)
                    for m in residual_maps(model, calib_imgs, device)]

    threshold = metrics.threshold_from_normal_scores(calib_scores, 95.0)
    acc = float(np.mean([(s >= threshold) == bool(l) for s, l in zip(scores, labels)]))

    return {
        "category": cat, "shot": 0, "seed": 0,
        "config": {"model": "conv_ae", "res": RES, "score": score_rule, "topk": score_pct,
                   "train_images": len(train_paths(cat, data_root, calib))},
        "n_test": len(test_paths),
        "image_auroc": metrics.image_auroc(scores, labels),
        "pixel_auroc": metrics.pixel_auroc(maps, masks),
        "accuracy_at_threshold": acc,
        "threshold": threshold,
        "mean_infer_ms": float("nan"),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", type=Path, default=Path("./results/baseline_ae"))
    ap.add_argument("--tag", default="conv_ae")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", choices=["max", "topk"], default="max")
    ap.add_argument("--topk", type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    calib_all = json.loads((args.splits / "calib_indices.json").read_text())
    print(f"device={args.device}  mode={args.mode}", flush=True)

    if args.mode == "train":
        info = []
        for cat in args.categories:
            info.append(train_one(cat, args.data_root, args.weights / f"{cat}.pth",
                                  calib_all[cat], args.epochs, args.batch, args.lr,
                                  args.device, args.seed))
        args.weights.mkdir(parents=True, exist_ok=True)
        (args.weights / "train_info.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
        return

    out_dir = args.out / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat in args.categories:
        rec = eval_category(cat, args.data_root, args.weights / f"{cat}.pth",
                            calib_all[cat], args.device, args.score, args.topk)
        (out_dir / f"{cat}_shot0_seed0.json").write_text(json.dumps(rec, indent=2))
        rows.append(rec)
        print(f"{cat:<12} imageAUROC={rec['image_auroc']:.4f} "
              f"pixelAUROC={rec['pixel_auroc']:.4f} thr={rec['threshold']:.4f}", flush=True)

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "shot", "seed", "image_auroc", "pixel_auroc",
                    "accuracy_at_threshold", "threshold", "mean_infer_ms"])
        for r in rows:
            w.writerow([r["category"], r["shot"], r["seed"], f"{r['image_auroc']:.6f}",
                        f"{r['pixel_auroc']:.6f}", f"{r['accuracy_at_threshold']:.6f}",
                        f"{r['threshold']:.6f}", r["mean_infer_ms"]])

    im, isd = metrics.mean_std([r["image_auroc"] for r in rows])
    pm, psd = metrics.mean_std([r["pixel_auroc"] for r in rows])
    report = ["# Convolutional autoencoder (optional Part 1 extension)", "",
              f"| metric | value |", "|---|---|",
              f"| image AUROC | {im:.4f} ± {isd:.4f} |",
              f"| pixel AUROC | {pm:.4f} ± {psd:.4f} |", "",
              "| category | image AUROC | pixel AUROC |", "|---|---|---|"]
    for r in rows:
        report.append(f"| {r['category']} | {r['image_auroc']:.4f} | {r['pixel_auroc']:.4f} |")
    (out_dir / "summary.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
