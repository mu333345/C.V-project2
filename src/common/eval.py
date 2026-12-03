"""The single evaluation protocol shared by Part 1, Part 2 and Part 3.

Course requirements implemented here:
  * image-level AUROC is the main metric; report every category and the
    unweighted mean over the six categories;
  * pixel-level AUROC uses *all* test images, including normal images whose
    mask is all zero, computed per category and then averaged over categories;
  * scores are never rescaled per test image.

Pixel-level protocol (changed 2026-12-04 to match the public benchmark
convention): the anomaly map is **up-sampled to the resolution of the original
ground-truth mask** and compared against that native mask, per image, before the
pixels of a category are pooled.  Previously everything was squeezed to a
448x448 grid, which erased small defects (VisA masks cover only 0.1-0.4 % of the
image, some defects are a few pixels wide) and systematically under-reported
pixel AUROC.

Memory guard: some VisA images are ~1500x1000, so pooling 200 images at native
resolution would need >1 GB per category.  Images whose long side exceeds
``MAX_EVAL_SIDE`` (default 1024) are evaluated at that size instead -- still
~5x finer than the old 448 grid, and the cap is logged in every result file.

Set ``ANOM_EVAL_SIZE=448`` in the environment to reproduce the old behaviour.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# None -> "native resolution, capped at MAX_EVAL_SIDE"
EVAL_SIZE = None if os.environ.get("ANOM_EVAL_SIZE", "native") == "native" else \
    int(os.environ["ANOM_EVAL_SIZE"])
MAX_EVAL_SIDE = int(os.environ.get("ANOM_MAX_EVAL_SIDE", "1024"))


def _resize(arr: np.ndarray, size: tuple[int, int], nearest: bool) -> np.ndarray:
    import cv2

    if arr.shape[:2] == size:
        return arr.astype(np.float32)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(arr.astype(np.float32), (size[1], size[0]), interpolation=interp)


def eval_size_for(mask: np.ndarray) -> tuple[int, int]:
    """Target (H, W) for one image: the native mask size, capped at MAX_EVAL_SIDE."""
    h, w = mask.shape[:2]
    long_side = max(h, w)
    if long_side <= MAX_EVAL_SIDE:
        return h, w
    s = MAX_EVAL_SIDE / long_side
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def resize_map(anomaly_map: np.ndarray, size) -> np.ndarray:
    """Anomaly map -> float32 at `size` (tuple H,W, or int for a square)."""
    if isinstance(size, int):
        size = (size, size)
    return _resize(np.asarray(anomaly_map, dtype=np.float32), size, nearest=False)


def resize_mask(mask: np.ndarray, size) -> np.ndarray:
    """Ground-truth mask -> uint8 {0,1} at `size` (nearest neighbour, no blur)."""
    if isinstance(size, int):
        size = (size, size)
    return (_resize(np.asarray(mask), size, nearest=True) > 0).astype(np.uint8)


def _pair(m, g, size=None):
    """Bring one (map, mask) pair onto a common grid."""
    g = (np.asarray(g) > 0).astype(np.uint8)
    target = (size, size) if isinstance(size, int) else (size if size is not None
                                                         else eval_size_for(g))
    m = resize_map(m, target)
    if g.shape[:2] != target:
        g = resize_mask(g, target)
    return m, g


def image_auroc(scores, labels) -> float:
    """AUROC over the whole test set of one category (threshold-free)."""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pooled_auc(maps, masks, size=None, bins: int = 1 << 16) -> float:
    """Exact-to-quantisation AUROC over all pixels of a category, streamed.

    Pooling 200 images at ~1000x800 would need >1 GB with `concatenate` plus the
    copies roc_auc_score makes.  Instead every image contributes a histogram of
    its scores (one pass, O(bins) memory) and the trapezoid sum over those
    histograms gives the same pooled AUROC up to a 1/65536 quantisation of the
    score axis (all our scores are >= 0, so the range is [0, max]).

    This lets us keep the *public* protocol (native-resolution masks) without a
    memory blow-up.
    """
    if len(maps) == 0:
        return float("nan")

    hi = 0.0
    for m in maps:
        hi = max(hi, float(np.max(m)))
    if not np.isfinite(hi) or hi <= 0:
        return float("nan")

    pos = np.zeros(bins, dtype=np.float64)
    neg = np.zeros(bins, dtype=np.float64)
    for m, g in zip(maps, masks):
        m2, g2 = _pair(m, g, size)
        idx = np.clip((m2.ravel() / hi * (bins - 1)).astype(np.int64), 0, bins - 1)
        lab = g2.ravel() > 0
        pos += np.bincount(idx[lab], minlength=bins)
        neg += np.bincount(idx[~lab], minlength=bins)

    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # negatives strictly below + half of the ties
    neg_below = np.cumsum(neg) - neg
    return float(((pos * (neg_below + 0.5 * neg)).sum()) / (n_pos * n_neg))


def pixel_auroc(maps, masks, size=EVAL_SIZE, exact_limit: int = 40_000_000) -> float:
    """AUROC over all pixels of all test images of one category.

    `size=None` follows the public protocol: every map is up-sampled to its own
    native mask resolution (capped at MAX_EVAL_SIDE).  Small categories are
    evaluated exactly with sklearn; large ones use the streamed histogram
    estimator above (they agree to ~1e-4).
    """
    if len(maps) == 0:
        return float("nan")
    total = sum(int(np.prod((size, size) if isinstance(size, int)
                            else (size if size is not None else eval_size_for(g))))
                for g in masks)
    if total > exact_limit:
        return pooled_auc(maps, masks, size)

    score_parts, label_parts = [], []
    for m, g in zip(maps, masks):
        m2, g2 = _pair(m, g, size)
        score_parts.append(m2.ravel())
        label_parts.append(g2.ravel())
    scores = np.concatenate(score_parts)
    labels = np.concatenate(label_parts)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_ap(maps, masks, size=EVAL_SIZE) -> float:
    """Pixel-level average precision (optional extra metric)."""
    if len(maps) == 0:
        return float("nan")
    score_parts, label_parts = [], []
    for m, g in zip(maps, masks):
        m2, g2 = _pair(m, g, size)
        score_parts.append(m2.ravel())
        label_parts.append(g2.ravel())
    scores = np.concatenate(score_parts)
    labels = np.concatenate(label_parts)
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
