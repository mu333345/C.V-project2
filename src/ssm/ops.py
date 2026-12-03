"""Masking / scoring primitives for SSM.

Everything in the "pure numpy" section can be unit-tested without a GPU; the
torch part (the error map) is imported lazily.

Mask convention (important, used everywhere):
    M = 1  ->  masked pixel  (hidden from the network, and later *scored*)
    M = 0  ->  visible pixel (copied from the input)

Paper: Huang et al., arXiv:2205.06568, Sec. III-A (random masking),
       Sec. III-D (progressive mask refinement, Algorithm 1).
"""

from __future__ import annotations

import numpy as np

GRID_SIZES = (4, 8, 16, 32)     # K = {4, 8, 16, 32} in the paper


# ===========================================================================
# 训练用：随机网格掩码
# ===========================================================================
def grid_mask(shape: tuple[int, int], k: int, rng: np.random.Generator,
              p_mask: float = 0.5) -> np.ndarray:
    """Random grid mask: each k x k cell is masked independently with prob p.

    TODO-S1  论文说 "each grid is randomly chosen to be masked or to be kept"，
             没给概率；默认 0.5。可以试 0.3 / 0.5 / 0.7：
               太小 -> 网络学不到"补洞"，退化成普通 AE
               太大 -> 可见上下文太少，重建质量差
    """
    h, w = shape
    if h % k or w % k:
        raise ValueError(f"shape {shape} 不能被网格 {k} 整除")
    cells = rng.random((h // k, w // k)) < p_mask
    return np.repeat(np.repeat(cells, k, axis=0), k, axis=1).astype(np.uint8)


def random_multiscale_mask(shape: tuple[int, int], rng: np.random.Generator,
                           sizes: tuple[int, ...] = GRID_SIZES,
                           p_mask: float = 0.5) -> tuple[np.ndarray, int]:
    """Sample one scale from K and build a mask of that scale (per training image)."""
    k = int(rng.choice(sizes))
    return grid_mask(shape, k, rng, p_mask), k


# ===========================================================================
# 推理用：棋盘格互补初始化（论文 Fig. 5）
# ===========================================================================
def checkerboard_pair(shape: tuple[int, int], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Two complementary checkerboard masks that together cover *every* pixel.

    This is what makes the recall 100 % by construction -- the opposite of our
    previous "top-1% candidate" approach, whose candidate recall on cashew was
    0.02 (median 0.000).
    """
    h, w = shape
    if h % k or w % k:
        raise ValueError(f"shape {shape} 不能被网格 {k} 整除")
    yy, xx = np.meshgrid(np.arange(h // k), np.arange(w // k), indexing="ij")
    pattern = ((yy + xx) % 2).astype(np.uint8)
    a = np.repeat(np.repeat(pattern, k, axis=0), k, axis=1)
    return a, 1 - a


def init_masks(shape: tuple[int, int],
               sizes: tuple[int, ...] = GRID_SIZES) -> list[tuple[np.ndarray, int]]:
    """All initialisation masks: 2 complementary masks per scale (8 in total)."""
    out = []
    for k in sizes:
        a, b = checkerboard_pair(shape, k)
        out.append((a, k))
        out.append((b, k))
    return out


# ===========================================================================
# 精修（Algorithm 1 的核心）
# ===========================================================================
def patch_errors(score_map: np.ndarray, k: int) -> np.ndarray:
    """Mean score inside every k x k patch -> (H/k, W/k)."""
    h, w = score_map.shape
    if h % k or w % k:
        raise ValueError(f"score map {score_map.shape} 不能被 {k} 整除")
    return score_map.reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def refine_mask(score_map: np.ndarray, k: int, theta: float) -> np.ndarray:
    """One refinement step: keep masked where the patch error exceeds theta.

    Algorithm 1, lines 6-9: patches with a *small* error are considered normal
    and are "opened up" (unmasked, M=0); the rest stay masked.  So the mask only
    ever shrinks, converging onto the suspicious region.
    """
    pe = patch_errors(score_map, k)
    keep = (pe > theta).astype(np.uint8)
    return np.repeat(np.repeat(keep, k, axis=0), k, axis=1)


def has_converged(old: np.ndarray, new: np.ndarray) -> bool:
    """The loop in Algorithm 1 stops when the mask stops changing."""
    return np.array_equal(old, new)


# ===========================================================================
# 合成与打分
# ===========================================================================
def composite(image: np.ndarray, recon: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Î = I (1 - M) + Î_rec M  (Eq. 3): visible part copied, masked part predicted."""
    m = mask[..., None] if image.ndim == 3 else mask
    return image * (1.0 - m) + recon * m


def score_masked(score_map: np.ndarray, mask: np.ndarray) -> float:
    """Anomaly score = mean error over the pixels that are still masked.

    Algorithm 1, line 15.  If nothing is masked any more we fall back to the
    global maximum (can happen on very clean images).
    """
    sel = mask > 0
    if not sel.any():
        return float(score_map.max())
    return float(score_map[sel].mean())


def error_map(image, recon) -> np.ndarray:
    """f(I, Î) = L2 + (1 - GMS) + (1 - SSIM)  (Eq. 12), as an (H, W) map.

    Accepts torch tensors of shape (1,3,H,W) / (3,H,W) on CPU or numpy arrays of
    shape (H,W,3).  Returns float32 (H, W).
    """
    import torch

    from .model import gms_map, ssim_map

    def _t(x):
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(x)).float()
            if t.ndim == 3:            # (H,W,3)
                t = t.permute(2, 0, 1)
            return t.unsqueeze(0)
        t = x.detach().float()
        return t if t.ndim == 4 else t.unsqueeze(0)

    a, b = _t(recon), _t(image)
    l2 = ((a - b) ** 2).mean(dim=1, keepdim=True)
    f = l2 + (1.0 - gms_map(a, b)) + (1.0 - ssim_map(a, b))
    return f[0, 0].cpu().numpy().astype(np.float32)
