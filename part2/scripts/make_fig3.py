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
    ax.plot(SHOTS, per_cat[c], color="0.75", lw=0.7, zorder=1)
ax.errorbar(SHOTS, mean, yerr=std, fmt="o-", color="#1f4e79", lw=1.6, ms=4,
            capsize=2, zorder=3, label="six-category mean")
ax.set_xticks(SHOTS)
ax.set_xlabel("references (shots)", fontsize=8)
ax.set_ylabel("image AUROC", fontsize=8)
ax.tick_params(labelsize=7)
ax.set_ylim(0.86, 1.0)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(fontsize=6.5, loc="lower right", frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT, dpi=300)
print("->", OUT)
print("mean:", [round(v, 4) for v in mean], "std:", [round(v, 4) for v in std])
