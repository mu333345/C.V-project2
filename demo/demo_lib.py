"""Scoring core for the demo: the same AnomalyDINO scoring the report uses.

Everything here mirrors the official pipeline rather than approximating it:
the frozen DINOv2 ViT-S/14 at 448 px, the PCA background mask applied to both the
references and the query, eight rotations of every reference (the "agnostic"
preprocessing), 1-NN in L2-normalised feature space with the distance halved
(so it equals cosine distance), and the image score as the mean of the top 1 % of
the masked patch-distance map.

`verify()` checks this against the per-image scores Part 2 already stored.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# the official pipeline runs on --faiss_on_cpu --num_threads 8; the same setting here
faiss.omp_set_num_threads(max(1, min(8, os.cpu_count() or 1)))
AD = REPO / "part2" / "third_party" / "AnomalyDINO" / "src"
sys.path.insert(0, str(AD))
sys.path.insert(0, str(REPO / "part2" / "scripts"))

from backbones import get_model          # noqa: E402
from utils import augment_image, dists2map  # noqa: E402

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
DEFAULT_DATA = Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))
DEFAULT_SPLITS = REPO / "splits"


def top1p_mean(m: np.ndarray, pct: float = 1.0) -> float:
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(round(len(flat) * pct / 100.0)))
    return float(flat[:k].mean())


def load_model(device: str = "cuda", resolution: int = 448):
    return get_model("dinov2_vits14", device, smaller_edge_size=resolution)


def _features(model, rgb: np.ndarray, masking: bool = True):
    with torch.inference_mode():
        tok, grid = model.prepare_image(rgb)
        feats = model.extract_features(tok)
        mask = model.compute_background_mask(feats, grid, threshold=10, masking_type=masking)
    return np.asarray(feats, dtype=np.float32), np.asarray(mask).reshape(grid)


class CategoryBank:
    """Memory bank for one category, built from the frozen 8-shot/seed-0 references."""

    def __init__(self, model, category: str, data_root: Path = DEFAULT_DATA,
                 splits_dir: Path = DEFAULT_SPLITS, shot: int = 8, seed: int = 0):
        self.model = model
        self.category = category
        refs = json.loads((Path(splits_dir) / f"refs_shot{shot}_seed{seed}.json").read_text())[category]
        self.references = refs
        bank = []
        for name in refs:
            path = Path(data_root) / category / "train" / "good" / name
            rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for aug in augment_image(rgb, augmentation="rotate"):
                # references are NOT masked: the official call is
                # masking_type=(mask_ref_images and masking), and mask_ref_images is False
                feats, mask = _features(model, aug, masking=False)
                bank.append(feats[mask.ravel()])
        bank = np.ascontiguousarray(np.concatenate(bank), dtype=np.float32)
        faiss.normalize_L2(bank)
        self.index = faiss.IndexFlatL2(bank.shape[1])
        self.index.add(bank)

    def score(self, image_path) -> dict:
        rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        feats, mask = _features(self.model, rgb)
        query = np.ascontiguousarray(feats[mask.ravel()], dtype=np.float32)
        faiss.normalize_L2(query)
        dist, _ = self.index.search(query, 1)
        # faiss returns squared L2; /2 on unit vectors gives 1 - cos, as the official code does
        dist = dist.squeeze(1) / 2.0
        grid = np.zeros(mask.size, dtype=np.float64)
        grid[mask.ravel()] = dist
        patch_map = grid.reshape(mask.shape)
        return {"image": rgb, "map": patch_map, "score": top1p_mean(patch_map)}


def heatmap_overlay(res: dict, sigma: float = 4.0):
    """Upsample with the official dists2map and blend a jet heatmap onto the image."""
    rgb = res["image"]
    up = dists2map(res["map"], rgb.shape)
    up = (up - up.min()) / (up.max() - up.min() + 1e-9)
    heat = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blend = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
    return blend, up


def verify(model, data_root=DEFAULT_DATA, splits_dir=DEFAULT_SPLITS, n=3):
    """Re-score stored test images and compare with the scores Part 2 recorded."""
    csv_path = REPO / "part2" / "results_VisA" / "dinov2_vits14_448" / \
        "8-shot_preprocess=agnostic" / "measurements_seed=0.csv"
    print(f"reference scores: {csv_path}")
    rows = [r.split(",") for r in csv_path.read_text().splitlines()[1:] if r]
    worst = 0.0
    for cat in CATEGORIES[:2]:
        bank = CategoryBank(model, cat, data_root, splits_dir)
        sub = [r for r in rows if r[0] == cat and r[1].startswith("good/")][:n]
        for obj, sample, score, *_ in sub:
            p = Path(data_root) / obj / "test" / sample
            got = bank.score(p)["score"]
            worst = max(worst, abs(got - float(score)))
            print(f"  {obj}/{sample}: stored {float(score):.5f}  demo {got:.5f}  d={got - float(score):+.2e}")
    print(f"max |difference| over the sampled images: {worst:.2e}")
    return worst
