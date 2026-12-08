#!/usr/bin/env python3
"""Compact single-column version of the Part 2 shot curve (Fig. 3)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = [1, 2, 4, 8]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/part2_summary/summary.json"))
OUT = Path("../report/cvpr/fig/fig3_part2_shots.png")

per_cat = {c: [] for c in CATS}
mean, std = [], []
for s in SHOTS:
    seed_means = [np.mean([d[f"{s}-shot_seed{k}"]["image_auroc"][c] for c in CATS]) / 100
                  for k in (0, 1, 2)]
    mean.append(np.mean(seed_means))
    std.append(np.std(seed_means, ddof=1))
    for c in CATS:
        per_cat[c].append(np.mean([d[f"{s}-shot_seed{k}"]["image_auroc"][c] for k in (0, 1, 2)]) / 100)

fig, ax = plt.subplots(figsize=(3.4, 2.35))
for c in CATS:
    ax.plot(SHOTS, per_cat[c], color="0.72", lw=0.7, zorder=1)

# direct labels at the right edge instead of a seven-entry legend: at 3.4 in wide
# a legend would cover the lines it describes, and an unlabelled grey bundle tells
# the reader nothing about which category is which.
ends = sorted(((per_cat[c][-1], c) for c in CATS), reverse=True)
placed = []
for value, c in ends:
    y = value
    for prev in placed:
        if abs(y - prev) < 0.0065:          # push apart, then re-clamp below
            y = prev - 0.0065
    placed.append(y)
    ax.annotate(c.replace("_", r"\_"), xy=(8, value), xytext=(8.18, y),
                fontsize=5.0, va="center", color="0.35",
                annotation_clip=False)
ax.errorbar(SHOTS, mean, yerr=std, fmt="o-", color="#1f4e79", lw=1.6, ms=4,
            capsize=2, zorder=3, label="six-category mean")
ax.set_xticks(SHOTS)
ax.set_xticklabels([str(s_) for s_ in SHOTS])
ax.set_xlabel("references (shots)", fontsize=8)
ax.set_ylabel("image AUROC", fontsize=8)
ax.tick_params(labelsize=7)
ax.set_ylim(0.86, 1.0)
ax.set_xlim(0.7, 10.6)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(fontsize=6.5, loc="lower left", frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT, dpi=300)
print("->", OUT)
print("mean:", [round(v, 4) for v in mean], "std:", [round(v, 4) for v in std])
