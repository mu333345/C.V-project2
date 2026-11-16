"""The single evaluation protocol shared by Part 1, Part 2 and Part 3.

Course requirements implemented here:
  * image-level AUROC is the main metric; report every category and the
    unweighted mean over the six categories;
  * pixel-level AUROC uses *all* test images, including normal images whose
    mask is all zero, computed per category and then averaged over categories;
  * scores are never rescaled per test image.

Pixel maps of different methods have different native resolutions (the template
baseline produces 448x448, AnomalyDINO a 32x32 patch grid).  To make them
comparable every map and mask is resized to `EVAL_SIZE` before the AUROC is
computed -- this is the only up-sampling convention in the project.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EVAL_SIZE = 448

_INTERP = None  # resolved lazily so that this module does not require OpenCV


def _resize(arr: np.ndarray, size: int, nearest: bool) -> np.ndarray:
    import cv2

    if arr.shape[:2] == (size, size):
        return arr.astype(np.float32)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(arr.astype(np.float32), (size, size), interpolation=interp)


def resize_map(anomaly_map: np.ndarray, size: int = EVAL_SIZE) -> np.ndarray:
    """Anomaly map -> float32 (size, size) with bilinear interpolation."""
    return _resize(np.asarray(anomaly_map, dtype=np.float32), size, nearest=False)


def resize_mask(mask: np.ndarray, size: int = EVAL_SIZE) -> np.ndarray:
    """Ground-truth mask -> uint8 {0,1} (size, size) with nearest neighbour."""
    return (_resize(np.asarray(mask), size, nearest=True) > 0).astype(np.uint8)


def image_auroc(scores, labels) -> float:
    """AUROC over the whole test set of one category (threshold-free)."""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(maps, masks, size: int = EVAL_SIZE) -> float:
    """AUROC over all pixels of all test images of one category."""
    if len(maps) == 0:
        return float("nan")
    score_parts, label_parts = [], []
    for m, g in zip(maps, masks):
        score_parts.append(resize_map(m, size).ravel())
        label_parts.append(resize_mask(g, size).ravel())
    scores = np.concatenate(score_parts)
    labels = np.concatenate(label_parts)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_ap(maps, masks, size: int = EVAL_SIZE) -> float:
    """Pixel-level average precision (optional extra metric)."""
    if len(maps) == 0:
        return float("nan")
    scores = np.concatenate([resize_map(m, size).ravel() for m in maps])
    labels = np.concatenate([resize_mask(g, size).ravel() for g in masks])
    if labels.min() == labels.max():
        return float("nan")
    return float(average_precision_score(labels, scores))


def threshold_from_normal_scores(scores, percentile: float = 95.0) -> float:
    """OK/NG threshold: the p-th percentile of the normal calibration scores."""
    return float(np.percentile(np.asarray(scores, dtype=np.float64), percentile))


def mean_std(values) -> tuple[float, float]:
    """Unweighted mean and sample std, ignoring NaNs."""
    arr = np.asarray([v for v in values if v == v], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
