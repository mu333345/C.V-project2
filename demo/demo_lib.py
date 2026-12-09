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
    """Mean of the top 1 % of the map — the official `mean_top1p` uses int(), not round()."""
    flat = np.sort(np.asarray(m, dtype=np.float64).ravel())[::-1]
    k = max(1, int(len(flat) * pct / 100.0))
    return float(flat[:k].mean())


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device: str | None = None, resolution: int = 448):
    return get_model("dinov2_vits14", pick_device(device), smaller_edge_size=resolution)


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
        data_root = Path(data_root)
        if not (data_root / category / "train" / "good").is_dir():
            raise SystemExit(f"data root not found: {data_root}\n"
                             f"  pass the prepared 1cls split with --data-root, e.g. "
                             f"--data-root ~/aiaa3201/data/VisA_pytorch/1cls")
        refs_file = Path(splits_dir) / f"refs_shot{shot}_seed{seed}.json"
        if not refs_file.exists():
            raise SystemExit(f"reference split not found: {refs_file}")
        refs = json.loads(refs_file.read_text())[category]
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


def annotate_still(res: dict, gt: np.ndarray | None = None, threshold: float | None = None,
                   label: str = "", max_width: int = 1800):
    """input | heatmap | ground truth, with the score, the threshold and the decision drawn on top.

    The header makes the decision visible in the still images that go into `anomaly_demo.zip`;
    a normal image gets a labelled placeholder instead of a black panel.
    """
    blend, _ = heatmap_overlay(res)
    left = cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR)
    mid = cv2.cvtColor(blend, cv2.COLOR_RGB2BGR)
    if gt is not None:
        gt = ((np.asarray(gt) > 0).astype(np.uint8)) * 255
        gt = cv2.resize(gt, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
        right = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
    else:
        right = np.full_like(left, 18)
        cv2.putText(right, "ground truth: none (normal)", (20, left.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (170, 170, 170), 2, cv2.LINE_AA)

    body = np.hstack([left, mid, right])
    header = np.full((64, body.shape[1], 3), 18, np.uint8)
    score = res["score"]
    ok = True if threshold is None else score < threshold
    text = f"{label}   score {score:.3f}"
    if threshold is not None:
        text += f"   threshold {threshold:.3f}"
        text += f"   -> {'OK' if ok else 'NG'}"
    cv2.putText(header, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (90, 200, 90) if ok else (70, 70, 230), 2, cv2.LINE_AA)
    still = np.vstack([header, body])
    if still.shape[1] > max_width:
        k = max_width / still.shape[1]
        still = cv2.resize(still, (int(still.shape[1] * k), int(still.shape[0] * k)),
                           interpolation=cv2.INTER_AREA)
    return still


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
