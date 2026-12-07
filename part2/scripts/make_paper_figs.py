#!/usr/bin/env python3
"""Build the two figures the CVPR paper still needs.

fig2_part1_cases.png : one Part-1 failure case per category (2x3 montage)
fig5_alpha.png       : official vs discriminator AUROC across the alpha sweep,
                       with the pre-registered comparable band shaded
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASES = Path("../report/assets/cases")
FIGDIR = Path("../report/cvpr/fig")
SUMM = Path("results/part2_summary")
CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.8))
    for ax, cat in zip(axes.ravel(), CATS):
        cand = sorted(CASES.glob(f"{cat}_FN*.png"))
        if not cand:
            cand = sorted(CASES.glob(f"{cat}_*.png"))
        img = cv2.imread(str(cand[0]))
        if img is None:
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{cat} ({cand[0].stem.split('_')[-2]})", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_part1_cases.png", dpi=160)
    print("fig2 ->", FIGDIR / "fig2_part1_cases.png")


def fig5():
    a = json.load(open(SUMM / "alpha_scan.json"))
    b = json.load(open(SUMM / "a090_paired_bootstrap.json"))
    h = json.load(open(SUMM / "synth_head_probe.json"))
    ha = json.load(open(SUMM / "head_alpha.json"))

    per = {k: v for k, v in h["results"].items() if k.endswith("|probe")}
    head018 = float(np.mean([v["P2_blob"] for v in per.values()]))
    alpha_head = {}
    for k, v in ha["results"].items():
        if k.endswith("|probe"):
            for fam, auc in v.items():
                alpha_head.setdefault(fam, []).append(auc)
    alpha_head = {f: float(np.mean(v)) for f, v in alpha_head.items()}

    alphas = [0.18, 0.30, 0.50, 0.70, 0.90]
    off = [0.503, a["macro"]["0.30"]["auroc"], a["macro"]["0.50"]["auroc"],
           a["macro"]["0.70"]["auroc"], b["macro"]["official"]]
    head = [head018,
            alpha_head["P2_alpha030"], alpha_head["P2_alpha050"], alpha_head["P2_alpha070"],
            b["macro"]["head"]]

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhspan(0.70, 0.85, color="0.85", zorder=0, label="pre-registered comparable band")
    ax.plot(alphas, off, "o-", color="#1f4e79", label="official ($k$-NN)")
    ax.plot(alphas, head, "s--", color="#c0504d", label="discriminator")
    for x, yo, yh in [(0.70, off[3], head[3]), (0.90, off[4], head[4])]:
        ax.annotate(f"{yh - yo:+.3f}", (x, yh), textcoords="offset points",
                    xytext=(6, 8), fontsize=7)
    ax.annotate("n.s.", (0.70, off[3]), textcoords="offset points", xytext=(6, -12), fontsize=7)
    ax.annotate("n.s.", (0.90, off[4]), textcoords="offset points", xytext=(6, -12), fontsize=7)
    ax.set_xlabel("probe strength alpha (same blob geometry, rising amplitude)")
    ax.set_ylabel("image AUROC (6-category macro)")
    ax.set_xticks(alphas)
    ax.set_ylim(0.45, 0.90)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig5_alpha.png", dpi=170)
    print("fig5 ->", FIGDIR / "fig5_alpha.png")
    print("  official:", [round(v, 3) for v in off])
    print("  head    :", [round(v, 3) for v in head])


if __name__ == "__main__":
    fig2()
    fig5()
