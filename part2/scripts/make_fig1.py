#!/usr/bin/env python3
"""Fig. 1: pipeline across the three parts, sized for \\textwidth as a vector PDF."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, RED, GREY = "#1f4e79", "#c0504d", "#5a5a5a"
LIGHT_B, LIGHT_R, LIGHT_G = "#dce6f1", "#f6dedd", "#eeeeee"


def box(ax, x, y, w, h, text, fc, ec, fs):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                linewidth=0.7, facecolor=fc, edgecolor=ec))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=GREY, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.8, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def main():
    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    box(ax, 0.5, 16, 16.5, 66,
        "VisA, 1-class\nsix categories\n\n"
        "20 calibration\nimages (p95)\n\n"
        "reference pool\nsliced per\n(shot, seed)\n\n"
        "same for every\nmethod",
        LIGHT_G, GREY, fs=5.6)
    ax.text(8.7, 88, "shared protocol", ha="center", fontsize=6.0, color=GREY, style="italic")

    rows = [
        (67, "Part 1", "template diff.\n/ AE / SSM", "image score +\npixel map",
         "0.57 / 0.80", LIGHT_B, BLUE),
        (38, "Part 2", "frozen DINOv2\nViT-S/14 @448", "k-NN (k=1) to bank\ntop-1 % mean",
         "0.966 / 0.982", LIGHT_B, BLUE),
        (9, "Part 3", "+ M=20 synthetic\nvariants per ref.", "MLP 384-256-1\nper patch, top-1 %",
         "0.921 / 0.831", LIGHT_R, RED),
    ]

    for y, tag, left, right, res, fc, ec in rows:
        ax.text(17.5, y + 11.5, tag, ha="left", va="center", fontsize=7.2,
                fontweight="bold", color=ec)
        box(ax, 28, y, 24, 23, left, fc, ec, fs=6.2)
        box(ax, 55, y, 28, 23, right, fc, ec, fs=6.2)
        arrow(ax, 17.2, y + 11.5, 27.6, y + 11.5, color=ec)
        arrow(ax, 52.2, y + 11.5, 54.6, y + 11.5, color=ec)
        arrow(ax, 83.2, y + 11.5, 85.6, y + 11.5, color=ec)
        ax.text(86.2, y + 11.5, res, ha="left", va="center", fontsize=6.0, color=ec)

    # Part 2 features reused by Part 3
    arrow(ax, 53.4, 61.5, 53.4, 32.5, color=RED, ls=(0, (2, 1.5)))

    ax.text(86.2, 89, "image / pixel", ha="left", fontsize=5.6, fontweight="bold",
            color=GREY)

    ax.text(28, 3.0,
            "probes: defects injected into normal training images, foreground only, scored by the unmodified Part 2;"
            "\nno test image or test label is read. Same references, preprocessing and evaluator throughout.",
            ha="left", va="center", fontsize=4.6, color=GREY, style="italic")

    fig.tight_layout(pad=0.1)
    fig.savefig("../report/cvpr/fig/pipeline.pdf", bbox_inches="tight")
    fig.savefig("../report/cvpr/fig/pipeline.png", dpi=300, bbox_inches="tight")
    print("-> pipeline.pdf")


if __name__ == "__main__":
    main()
