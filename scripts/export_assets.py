#!/usr/bin/env python3
"""Build the part-1 report assets: result tables, curves and failure cases.

  * tables  : per-shot / per-category / ablation markdown tables from summary.csv
  * curves  : image AUROC vs number of references, one line per category
  * cases   : the most confident false positives and false negatives of the
              headline configuration, saved as [test | GT | heatmap] panels

Usage:
  python scripts/export_assets.py --results ./results/baseline_template \
      --assets ./report/assets --tag primary
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_template.run import anomaly_map, image_score  # noqa: E402
from src.common import eval as metrics  # noqa: E402
from src.common.visa import CATEGORIES, SIZE, load_rgb, resize_to, test_items  # noqa: E402

HOME = Path.home() / "aiaa3201"
DATA = HOME / "data" / "VisA_pytorch" / "1cls"
SPLITS = HOME / "p2repo" / "splits"


def read_rows(tag_dir: Path) -> list[dict]:
    path = tag_dir / "summary.csv"
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def table_per_shot(rows: list[dict], shots=(1, 2, 4, 8)) -> str:
    lines = ["| refs | image AUROC | pixel AUROC |", "|---|---|---|"]
    for shot in shots:
        sel = [r for r in rows if int(r["shot"]) == shot]
        if not sel:
            continue
        im, isd = metrics.mean_std([float(r["image_auroc"]) for r in sel])
        pm, psd = metrics.mean_std([float(r["pixel_auroc"]) for r in sel])
        lines.append(f"| {shot} | {im:.4f} ± {isd:.4f} | {pm:.4f} ± {psd:.4f} |")
    return "\n".join(lines)


def table_per_category(rows: list[dict], shots=(1, 2, 4, 8)) -> str:
    head = "| category | " + " | ".join(f"{s}-shot" for s in shots) + " |"
    lines = [head, "|---" * (len(shots) + 1) + "|"]
    for cat in CATEGORIES:
        cells = []
        for shot in shots:
            sel = [float(r["image_auroc"]) for r in rows
                   if int(r["shot"]) == shot and r["category"] == cat]
            m, _ = metrics.mean_std(sel)
            cells.append("—" if m != m else f"{m:.4f}")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_curves(rows_by_tag: dict[str, list[dict]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(rows_by_tag), figsize=(5.2 * len(rows_by_tag), 4),
                             squeeze=False)
    for ax, (tag, rows) in zip(axes[0], rows_by_tag.items()):
        for cat in CATEGORIES:
            xs, ys = [], []
            for shot in (1, 2, 4, 8):
                sel = [float(r["image_auroc"]) for r in rows
                       if int(r["shot"]) == shot and r["category"] == cat]
                if sel:
                    xs.append(shot)
                    ys.append(np.mean(sel))
            ax.plot(xs, ys, marker="o", label=cat, linewidth=1.5)
        ax.set_title(f"image AUROC vs #references ({tag})")
        ax.set_xlabel("# normal references")
        ax.set_ylabel("image AUROC")
        ax.set_xticks([1, 2, 4, 8])
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "image_auroc_vs_refs.png", dpi=160)
    plt.close(fig)


def save_panel(path: Path, img: np.ndarray, mask: np.ndarray, heat: np.ndarray,
               title: str) -> None:
    heat_u8 = (255 * (heat / (heat.max() + 1e-8))).astype(np.uint8)
    heat_rgb = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_rgb, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * img + 0.45 * heat_rgb).astype(np.uint8)
    mask_rgb = np.repeat((mask * 255)[:, :, None], 3, axis=2).astype(np.uint8)
    panel = np.concatenate([img, mask_rgb, overlay], axis=1)
    cv2.putText(panel, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def export_cases(tag: str, results: Path, out_dir: Path, per_category: int = 2) -> list[dict]:
    manifest = []
    for cat in CATEGORIES:
        refs_json = json.loads((SPLITS / "refs_shot8_seed0.json").read_text())
        rec = json.loads((results / tag / f"{cat}_shot8_seed0.json").read_text())
        cfg = rec["config"]
        refs = [resize_to(load_rgb(DATA / cat / "train" / "good" / n), SIZE)
                for n in refs_json[cat]]
        items = test_items(DATA, cat, SIZE)

        scored = []
        for name, img, label, mask in items:
            m = anomaly_map(img, refs, cfg)
            scored.append((image_score(m, cfg), name, img, label, mask, m))

        fps = sorted([s for s in scored if s[3] == 0], key=lambda s: -s[0])[:per_category]
        fns = sorted([s for s in scored if s[3] == 1], key=lambda s: s[0])[:per_category]
        for kind, group in (("FP", fps), ("FN", fns)):
            for i, (score, name, img, label, mask, m) in enumerate(group, 1):
                fname = f"{cat}_{kind}{i}_{Path(name).stem}.png"
                save_panel(out_dir / fname, img, mask, m,
                           f"{cat} {kind}{i} score={score:.3f} label={label}")
                manifest.append({"category": cat, "type": kind, "image": name,
                                 "score": round(score, 4), "file": fname})
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("./results/baseline_template"))
    ap.add_argument("--assets", type=Path, default=Path("./report/assets"))
    ap.add_argument("--tag", default="primary")
    args = ap.parse_args()

    results = args.results.expanduser()
    assets = args.assets.expanduser()
    (assets / "cases").mkdir(parents=True, exist_ok=True)

    tags = [t for t in (args.tag, "noalign") if (results / t / "summary.csv").is_file()]
    rows_by_tag = {t: read_rows(results / t) for t in tags}

    md = ["# Part 1 -- template difference", ""]
    for tag, rows in rows_by_tag.items():
        if not rows:
            continue
        im, isd = metrics.mean_std([float(r["image_auroc"]) for r in rows])
        pm, psd = metrics.mean_std([float(r["pixel_auroc"]) for r in rows])
        md += [f"## {tag}", "", f"- image AUROC {im:.4f} ± {isd:.4f}",
               f"- pixel AUROC {pm:.4f} ± {psd:.4f}", "",
               "### per shot", "", table_per_shot(rows), "",
               "### per category (image AUROC)", "", table_per_category(rows), ""]

    ablations = sorted(p.name for p in results.iterdir()
                       if p.is_dir() and p.name.startswith("ab_") and
                       (p / "summary.csv").is_file())
    if ablations:
        md += ["## Ablations (shots 1 and 8, mean over six categories and seeds)", "",
               "| ablation | image AUROC | pixel AUROC |", "|---|---|---|"]
        base = rows_by_tag.get(args.tag, [])
        base_sel = [r for r in base if int(r["shot"]) in (1, 8)]
        if base_sel:
            im, isd = metrics.mean_std([float(r["image_auroc"]) for r in base_sel])
            pm, psd = metrics.mean_std([float(r["pixel_auroc"]) for r in base_sel])
            md.append(f"| full method | {im:.4f} ± {isd:.4f} | {pm:.4f} ± {psd:.4f} |")
        for ab in ablations:
            rows = [r for r in read_rows(results / ab) if int(r["shot"]) in (1, 8)]
            im, isd = metrics.mean_std([float(r["image_auroc"]) for r in rows])
            pm, psd = metrics.mean_std([float(r["pixel_auroc"]) for r in rows])
            md.append(f"| {ab} | {im:.4f} ± {isd:.4f} | {pm:.4f} ± {psd:.4f} |")
        md.append("")

    (assets / "part1_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    if rows_by_tag:
        plot_curves(rows_by_tag, assets)
        print(f"curve -> {assets / 'image_auroc_vs_refs.png'}")

    manifest = export_cases(args.tag, results, assets / "cases")
    with open(assets / "cases" / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["category", "type", "image", "score", "file"])
        w.writeheader()
        w.writerows(manifest)
    print(f"{len(manifest)} failure-case panels -> {assets / 'cases'}")


if __name__ == "__main__":
    main()
