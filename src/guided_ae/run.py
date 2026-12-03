#!/usr/bin/env python3
"""Run the guided reconstruct-and-compare baseline on VisA.

    # quick pilot on one category, 40 test images
    python -m src.guided_ae.run --categories candle --limit 40 --tag pilot

    # full sweep
    python -m src.guided_ae.run --tag guided

    # ablation: stage 1 only (no reconstruction at all)
    python -m src.guided_ae.run --tag s1_only --s1-only

Results are written in the same format as the other methods so that
`scripts/export_assets.py` and the comparison tables keep working.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common import eval as metrics  # noqa: E402
from src.common.visa import CATEGORIES, list_images, load_mask  # noqa: E402
from src.guided_ae import pipeline  # noqa: E402
from src.guided_ae.config import GuidedConfig  # noqa: E402

HOME = Path.home() / "aiaa3201"
DEFAULT_DATA = HOME / "data" / "VisA_pytorch" / "1cls"
DEFAULT_SPLITS = HOME / "p2repo" / "splits"
DEFAULT_WEIGHTS = HOME / "weights" / "ae60"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                    help="directory with <category>.pth trained by src.baseline_ae")
    ap.add_argument("--out", type=Path, default=Path("./results/guided_ae"))
    ap.add_argument("--tag", default="guided")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N test images per class (0 = all)")
    ap.add_argument("--s1-only", action="store_true",
                    help="ablation: skip stage 2, use the patch-similarity map alone")

    # 配置覆盖：不传就用 config.py 里的默认值（也就是你 TODO 填的那些）
    g = ap.add_argument_group("GuidedConfig overrides")
    g.add_argument("--feature-level", type=int)
    g.add_argument("--bank-ratio", type=float)
    g.add_argument("--candidate-pct", type=float)
    g.add_argument("--window-margin", type=float)
    g.add_argument("--fuse-alpha", type=float)
    g.add_argument("--image-score", choices=["max", "topk"])
    g.add_argument("--image-topk", type=float, help="percent of pixels averaged (topk mode)")
    g.add_argument("--device")
    return ap.parse_args()


def build_cfg(args) -> GuidedConfig:
    cfg = GuidedConfig()
    for attr in ("feature_level", "bank_ratio", "candidate_pct",
                 "window_margin", "fuse_alpha", "image_score", "image_topk", "device"):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, attr, val)
    if args.s1_only:
        cfg.fuse_alpha = 1.0
    cfg.validate()
    if cfg.use_crop_ae:
        # 这个开关目前没有实现：run.py / pipeline.py 都还在用整图训练的 ae60。
        # 与其静默忽略，不如直接报错，避免"以为开了其实没开"。
        raise NotImplementedError(
            "use_crop_ae=True 还没有实现：Stage 2 目前固定使用整图训练的 ae60 权重。\n"
            "要么把它改回 False 先跑通，要么先实现裁剪块训练（见 README 的 TODO(10)）。"
        )
    return cfg


def load_test_set(root: Path, cat: str, limit: int):
    """[(path, label, mask)] with masks at native resolution."""
    from src.baseline_ae.run import RES  # 256

    items = []
    for label, sub in ((0, "test/good"), (1, "test/bad")):
        folder = root / cat / sub
        names = list_images(folder)
        if limit:
            names = names[:limit]
        for n in names:
            mask = (load_mask(root / cat / "ground_truth" / "bad" / f"{Path(n).stem}.png")
                    if label == 1 else np.zeros((RES, RES), np.uint8))
            items.append((folder / n, label, mask))
    return items


def run_category(cat: str, args, cfg: GuidedConfig) -> dict:
    from src.baseline_ae.run import RES, load_resized, train_paths

    root = args.data_root.expanduser()
    calib = json.loads((args.splits.expanduser() / "calib_indices.json").read_text())[cat]

    model = pipeline.load_ae(args.weights.expanduser() / f"{cat}.pth", cfg)

    t0 = time.time()
    train_imgs = train_paths(cat, root, calib)
    bank = pipeline.build_bank(model, train_imgs, cfg)
    bank_s = time.time() - t0
    print(f"  [{cat}] bank: {bank.shape[0]} patches x {bank.shape[1]} dim "
          f"({bank_s:.1f}s)", flush=True)

    items = load_test_set(root, cat, args.limit)
    images = load_resized([p for p, _, _ in items], RES)
    
    # 1) 用 20 张校准图跑一遍，只取原始的 s1 / s2（不关心融合结果）
    cal_imgs = load_resized([root/cat/"train"/"good"/n for n in calib], RES)
    cal_outs = [pipeline.predict_one(model, im, bank, cfg) for im in cal_imgs]

    # 2) s1_ref：所有校准图上 S1 的 p99
    s1_ref = float(np.percentile(np.concatenate([o["s1"].ravel() for o in cal_outs]), 99))

    # 3) s2_ref：只统计 S2 的**非零**像素（mask_outside 会让 S2 大量为 0）
    nz = [o["s2"][o["s2"] > 0] for o in cal_outs if (o["s2"] > 0).any()]
    s2_ref = float(np.percentile(np.concatenate(nz), 99)) if nz else 1.0

    refs = (s1_ref, s2_ref)
    print(f"  [{cat}] calib refs: s1_ref={s1_ref:.4f}  s2_ref={s2_ref:.4f}")

    scores, labels, maps, masks, cand_ratios, times = [], [], [], [], [], []
    for (path, label, mask), img in zip(items, images):
        t1 = time.time()
        out = pipeline.predict_one(model, img, bank, cfg, refs)
        times.append((time.time() - t1) * 1000)
        scores.append(out["score"])
        labels.append(label)
        maps.append(out["map"])
        masks.append(mask)
        cand_ratios.append(out["candidate_ratio"])

    return {
        "category": cat,
        "shot": 0, "seed": 0,
        "config": cfg.to_dict(),
        "n_test": len(items),
        "image_auroc": metrics.image_auroc(scores, labels),
        "pixel_auroc": metrics.pixel_auroc(maps, masks),
        "bank_patches": int(bank.shape[0]),
        "mean_candidate_ratio": float(np.mean(cand_ratios)),
        "mean_infer_ms": float(np.mean(times)),
        "scores": scores,
    }


def main() -> None:
    args = parse_args()
    cfg = build_cfg(args)
    out_dir = args.out.expanduser() / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    print(f"config: {json.dumps(cfg.to_dict(), ensure_ascii=False)}", flush=True)

    rows = []
    for cat in args.categories:
        rec = run_category(cat, args, cfg)
        (out_dir / f"{cat}_shot0_seed0.json").write_text(
            json.dumps({k: v for k, v in rec.items() if k != "scores"}, indent=2))
        rows.append(rec)
        print(f"{cat:<12} imageAUROC={rec['image_auroc']:.4f} "
              f"pixelAUROC={rec['pixel_auroc']:.4f} "
              f"cand={rec['mean_candidate_ratio'] * 100:.2f}% "
              f"{rec['mean_infer_ms']:.0f} ms/img", flush=True)

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "shot", "seed", "image_auroc", "pixel_auroc",
                    "bank_patches", "mean_candidate_ratio", "mean_infer_ms"])
        for r in rows:
            w.writerow([r["category"], r["shot"], r["seed"],
                        f"{r['image_auroc']:.6f}", f"{r['pixel_auroc']:.6f}",
                        r["bank_patches"], f"{r['mean_candidate_ratio']:.6f}",
                        f"{r['mean_infer_ms']:.2f}"])

    im, isd = metrics.mean_std([r["image_auroc"] for r in rows])
    pm, psd = metrics.mean_std([r["pixel_auroc"] for r in rows])
    report = [
        f"# Guided AE — {args.tag}", "",
        f"config: `{json.dumps(cfg.to_dict(), ensure_ascii=False)}`", "",
        "| metric | value |", "|---|---|",
        f"| image AUROC | {im:.4f} ± {isd:.4f} |",
        f"| pixel AUROC | {pm:.4f} ± {psd:.4f} |", "",
        "| category | image AUROC | pixel AUROC | candidates | ms/img |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        report.append(f"| {r['category']} | {r['image_auroc']:.4f} | "
                      f"{r['pixel_auroc']:.4f} | {r['mean_candidate_ratio'] * 100:.2f}% | "
                      f"{r['mean_infer_ms']:.0f} |")
    (out_dir / "summary.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
