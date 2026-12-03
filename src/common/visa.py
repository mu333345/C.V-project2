"""Shared helpers for the VisA few-shot anomaly detection project.

Every method (template baseline, AnomalyDINO, improved variant) must use this
module for loading data and `src/common/eval.py` for scoring, so that numbers
are comparable.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Preprocessing resolution used by every method (matches AnomalyDINO's
# `--resolution 448`). Images are resized to a square, aspect ratio is not kept:
# the template difference needs an exact pixel correspondence.
SIZE = 448


def list_images(folder: Path) -> list[str]:
    """Sorted image filenames inside `folder` (deterministic across runs)."""
    folder = Path(folder)
    return sorted(p.name for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS)


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_to(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Resize to (size, size); INTER_AREA when shrinking, INTER_LINEAR otherwise."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    if (h, w) == (size, size):
        return img
    return cv2.resize(img, (size, size), interpolation=interp)


def load_mask(path: Path, size: int | None = None) -> np.ndarray:
    """Load a ground-truth mask as uint8 {0, 1}.

    VisA stores masks with values {0, 1} (not {0, 255}), so the binarisation
    threshold is `> 0`; this also handles the usual {0, 255} masks.
    """
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"cannot read mask: {path}")
    mask = (mask > 0).astype(np.uint8)
    if size is not None and mask.shape[:2] != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return mask


def native_size(path: Path) -> tuple[int, int]:
    """(H, W) of the stored image without decoding the pixels."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    return h, w


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB uint8 -> float32 grayscale in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.float32) / 255.0


def test_items(data_root: Path, category: str, size: int = SIZE):
    """All test images of one category as (name, image, label, mask).

    label 0 = normal, 1 = anomalous; masks of normal images are all zero.
    """
    root = Path(data_root) / category
    items = []
    for label, sub in ((0, "test/good"), (1, "test/bad")):
        folder = root / sub
        for name in list_images(folder):
            path = folder / name
            img = resize_to(load_rgb(path), size)
            if label == 1:
                # native mask: the evaluator up-samples the map to this size
                mask = load_mask(root / "ground_truth" / "bad" / f"{Path(name).stem}.png")
            else:
                mask = np.zeros(native_size(path), np.uint8)
            items.append((name, img, label, mask))
    return items
