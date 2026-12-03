#!/usr/bin/env python3
"""把 results/guided_ae/ 下多次运行的 summary.csv 汇总成一张对比表。

用法（在仓库根目录）：
    python scripts/summarize_guided.py
    python scripts/summarize_guided.py --results ~/aiaa3201/p2repo/results
    python scripts/summarize_guided.py --include-ae      # 附带纯 AE 基线行

输出是一段 markdown，可以直接粘进报告。

它只依赖 csv / numpy，不需要 torch —— 本地就能跑（把 --results 指到下载下来的结果目录）。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_summary(path: Path) -> list[dict]:
    """读一个 tag 目录里的 summary.csv。"""
    f = path / "summary.csv"
    if not f.is_file():
        return []
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def mean_std(values: list[float]) -> tuple[float, float]:
    """六类等权平均 + 样本标准差（无偏）。"""
    a = np.asarray([v for v in values if v == v], dtype=float)   # 去掉 nan
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("./results"),
                    help="包含 guided_ae/ 和 baseline_ae/ 的结果根目录")
    ap.add_argument("--pattern", default="alpha_*", help="要汇总的 tag 通配符")
    ap.add_argument("--include-ae", action="store_true",
                    help="额外加一行纯 AE 基线（results/baseline_ae/ae60_top1.0）")
    ap.add_argument("--sort", choices=["name", "alpha", "image"], default="alpha")
    args = ap.parse_args()

    root = args.results.expanduser()
    tag_dirs = sorted((root / "guided_ae").glob(args.pattern))

    rows = []
    for d in tag_dirs:
        recs = read_summary(d)
        if not recs:
            continue
        im, isd = mean_std([float(r["image_auroc"]) for r in recs])
        pm, psd = mean_std([float(r["pixel_auroc"]) for r in recs])
        ms = np.mean([float(r["mean_infer_ms"]) for r in recs]) if "mean_infer_ms" in recs[0] else float("nan")
        cand = np.mean([float(r["mean_candidate_ratio"]) * 100 for r in recs]) if "mean_candidate_ratio" in recs[0] else float("nan")
        label = d.name.replace("alpha_", "α=") if d.name.startswith("alpha_") else d.name
        rows.append({"label": label, "image": im, "image_std": isd,
                     "pixel": pm, "pixel_std": psd, "ms": ms, "cand": cand})

    # TODO(你)：这里可以改成按其它指标排序，或者只保留某个子集
    if args.sort == "alpha":
        rows.sort(key=lambda r: float(r["label"].split("=")[-1]) if "=" in r["label"] else 0)
    elif args.sort == "image":
        rows.sort(key=lambda r: -r["image"])

    baseline = None
    if args.include_ae:
        ae = read_summary(root / "baseline_ae" / "ae60_top1.0")
        if ae:
            im, isd = mean_std([float(r["image_auroc"]) for r in ae])
            pm, psd = mean_std([float(r["pixel_auroc"]) for r in ae])
            baseline = {"label": "pure AE (baseline)", "image": im, "image_std": isd,
                        "pixel": pm, "pixel_std": psd}

    print("| config | image AUROC | pixel AUROC | cand % | ms/img |")
    print("|---|---|---|---|---|")
    if baseline:
        print(f"| {baseline['label']} | {baseline['image']:.4f} ± {baseline['image_std']:.4f} "
              f"| {baseline['pixel']:.4f} ± {baseline['pixel_std']:.4f} | — | — |")
    for r in rows:
        print(f"| {r['label']} | {r['image']:.4f} ± {r['image_std']:.4f} "
              f"| {r['pixel']:.4f} ± {r['pixel_std']:.4f} "
              f"| {r['cand']:.2f} | {r['ms']:.0f} |")

    # 一句自动结论：Stage 2 到底有没有贡献
    if len(rows) >= 2:
        by_label = {r["label"]: r for r in rows}
        a1 = by_label.get("α=1.0")
        a05 = by_label.get("α=0.5")
        if a1 and a05:
            print()
            d_pix = a05["pixel"] - a1["pixel"]
            d_img = a05["image"] - a1["image"]
            verdict = "几乎没有贡献" if abs(d_pix) < 0.005 else "有贡献"
            print(f"α=0.5 相对 α=1.0：pixel {d_pix:+.4f}，image {d_img:+.4f} "
                  f"→ Stage 2 {verdict}")


if __name__ == "__main__":
    main()
