"""Guided reconstruct-and-compare autoencoder — the pipeline itself.

    train images ──► encoder ──► patch features ──► memory bank
                                                       │
    test image ────► encoder ──► patch features ──► kNN ──► S1  "how unlike
                                                   │          any normal patch"
                                                   ▼
                                          candidates (top-p %)
                                                   │
                                          crop context windows
                                                   │
                                          decode (AE) ──► pixel residual ──► S2
                                                   │
                                          fuse (alpha) ──► final map ──► score

HOW TO USE THIS FILE
--------------------
Every algorithmic decision is isolated in its own function and marked with a
``# TODO-C<n>`` block: what it must do, what the current default does, and how
to verify an alternative.  Replace the body, keep the signature, run

    python -m src.guided_ae.selftest --numpy-only

and the tests below will tell you whether the contract still holds.

Only numpy/scipy are imported at module level; torch and cv2 are imported lazily
inside the functions that need them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import GuidedConfig

# 一次性警告用的开关：predict_one 里用 `global` 写它，所以必须在模块级先定义，
# 否则第一次读取时就是 NameError。
_WARNED_NORMALISE = False

CODE_TODO_CHECKLIST = [
    "TODO-C1  patch_feature_matrix   -- how (B,C,h,w) becomes an (N,C) patch matrix",
    "TODO-C2  subsample_bank         -- bank sampling: random / coreset / k-means",
    "TODO-C3  nearest_neighbor_score -- how many neighbours, how distance -> score",
    "TODO-C4  select_candidates      -- candidate rule: percentile / threshold / min-area",
    "TODO-C5  boxes_to_pixels        -- window size and placement",
    "TODO-C6  residual_from_recon    -- residual: L1 / L2 / SSIM / gradient",
    "TODO-C7  merge_windows          -- combine overlapping windows: max / weighted",
    "TODO-C8  normalize_map          -- normalisation: p99 / max / z-score",
    "TODO-C9  fuse_maps              -- fusion: weighted sum / product / gating",
    "TODO-C10 predict_one            -- orchestration: second pass or not",
]


# ===========================================================================
# torch / AE helpers (lazy imports)
# ===========================================================================
def load_ae(weights: Path, cfg: GuidedConfig):
    """Load the per-category autoencoder trained by src/baseline_ae/run.py."""
    import torch
    from src.baseline_ae.model import ConvAE

    model = ConvAE().to(cfg.device)
    model.load_state_dict(torch.load(weights, map_location=cfg.device))
    model.eval()
    return model


def features_at(model, x, level: int):
    """Run the encoder blocks up to `level` and return the feature map.

    ConvAE.encoder is a Sequential of 4 stride-2 blocks, so at a 256x256 input:
        level 0 -> 128x128x32    level 1 -> 64x64x64
        level 2 -> 32x32x128     level 3 -> 16x16x256
    """
    h = x
    for i, block in enumerate(model.encoder):
        h = block(h)
        if i == level:
            return h
    raise ValueError(f"feature_level={level} but the encoder has fewer blocks")


def _to_tensor(batch_u8: np.ndarray, device: str):
    import torch

    t = torch.from_numpy(batch_u8.astype(np.float32) / 255.0)
    return t.permute(0, 3, 1, 2).contiguous().to(device)


# ===========================================================================
# TODO-C1 — patch 特征矩阵化
# ===========================================================================
def patch_feature_matrix(feat):
    """(B, C, h, w) -> (B*h*w, C) 的 patch 向量矩阵（torch tensor）。

    ------------------------------------------------------------------ TODO-C1
    问题：一个 patch 的"特征"到底取什么？

    当前实现：每个空间位置直接取 C 维通道向量 —— 最简、最快。

    你可以改的方向：
      a) 邻域池化：对每个 patch 取 3x3 邻域的平均/最大池化再展平
         → 特征更平滑，对小的空间错位更宽容，但定位变粗
      b) 多尺度拼接：把 level-1 和 level-2 的特征采样到一起后 concat
         → 兼顾细节与语义，维度变大、记忆库变重
      c) 只取前 K 个主成分（PCA）降维
         → 记忆库和检索都更快，信息有损

    验证：改完后跑 selftest，确认输出形状是 (N, C')；再跑 pilot 看 pixel AUROC。
    ------------------------------------------------------------------------
    """
    b, c, h, w = feat.shape
    return feat.permute(0, 2, 3, 1).reshape(-1, c)


# ===========================================================================
# TODO-C2 — 记忆库抽样
# ===========================================================================
def subsample_bank(flat: np.ndarray, cfg: GuidedConfig, rng: np.random.Generator) -> np.ndarray:
    """从一张（或一批）图的 patch 里挑出一部分放进记忆库。

    ------------------------------------------------------------------ TODO-C2
    问题：记忆库要多大、怎么挑？

    当前实现：均匀随机抽样 `bank_ratio` 比例。简单，但可能漏掉罕见但正常的
    外观（比如某个角度、某种光照）。

    你可以改的方向：
      a) farthest-point / coreset 采样（PatchCore 用的贪心近似）
         → 覆盖度更好，代价是 O(N·K) 的选择时间
      b) k-means 聚类，取每个簇心
         → 记忆库更小更均匀，需要 sklearn 或自己写
      c) 按特征密度筛：只保留"离其他 patch 都远"的（反而不推荐，会丢常见外观）

    验证：selftest 检查输出的行数 = round(N * bank_ratio)；
         跑 pilot 比较不同策略下的 image/pixel AUROC 与耗时。
    ------------------------------------------------------------------------
    """
    keep = max(1, int(round(flat.shape[0] * cfg.bank_ratio)))
    if keep >= flat.shape[0]:
        return flat
    return flat[rng.choice(flat.shape[0], keep, replace=False)]


def l2_normalize(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def build_bank(model, image_paths: list[Path], cfg: GuidedConfig) -> np.ndarray:
    """Collect patch features of normal training images into one (M, C) matrix."""
    import torch
    from src.baseline_ae.run import load_resized

    rng = np.random.default_rng(cfg.bank_seed)
    chunks: list[np.ndarray] = []

    for start in range(0, len(image_paths), 32):
        batch = load_resized(image_paths[start:start + 32], cfg.res)
        x = _to_tensor(batch, cfg.device)
        with torch.inference_mode():
            f = features_at(model, x, cfg.feature_level)
        flat = patch_feature_matrix(f).cpu().numpy().astype(np.float32)   # TODO-C1
        chunks.append(subsample_bank(flat, cfg, rng))                     # TODO-C2

    bank = np.concatenate(chunks, axis=0)
    if cfg.bank_norm == "l2":
        bank = l2_normalize(bank)
    return bank


# ===========================================================================
# TODO-C3 — 相似度 / 最近邻
# ===========================================================================
def nearest_neighbor_score(test_feat, bank: np.ndarray, cfg: GuidedConfig) -> np.ndarray:
    """(B,C,h,w) 特征 vs 记忆库 -> (B,h,w) 的"有多不像"分数。

    ------------------------------------------------------------------ TODO-C3
    问题：用几个邻居？距离怎么变成分数？

    当前实现：1-近邻。cosine 时 score = 1 - max_sim，L2 时 score = min_dist。

    你可以改的方向：
      a) k-近邻平均：取最近的 k 个距离的均值
         → 更稳（单个偶然接近的正常 patch 不会把分数压下去），k=3~5 常见
      b) 加权 kNN：按距离加权，远的不算
      c) 距离 → 分数做单调变换（log、平方）—— 不改变 AUROC，但影响融合时的量纲

    注意：改了这里，融合权重 fuse_alpha 的最优值大概率也要跟着改。

    验证：selftest 里用可控的合成特征检查 kNN 的输出形状与单调性；
         跑 pilot 看 image/pixel AUROC。
    ------------------------------------------------------------------------
    """
    import torch

    b, c, h, w = test_feat.shape
    flat = test_feat.permute(0, 2, 3, 1).reshape(-1, c)
    bank_t = torch.from_numpy(bank).to(cfg.device)

    if cfg.similarity == "cosine":
        flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
        score = 1.0 - (flat @ bank_t.T).max(dim=1).values
    else:
        score = torch.cdist(flat, bank_t).min(dim=1).values

    return score.reshape(b, h, w)


# ===========================================================================
# TODO-C4 — 候选区选择（纯 numpy，可本地测试）
# ===========================================================================
def select_candidates(score_map: np.ndarray, cfg: GuidedConfig):
    """patch 分数图 -> (mask, boxes, threshold)，boxes 为 patch 网格坐标。

    ------------------------------------------------------------------ TODO-C4
    问题：什么算"可疑"？怎么把 patch 变成区域？

    当前实现：
      1) 按配置取百分位阈值（或固定阈值）得到 mask
      2) 用 3x3 膨胀把相邻 patch 连起来（否则一个缺陷会被拆成好几块）
      3) 连通域 -> 包围盒

    你可以改的方向：
      a) 最小面积过滤：面积 < 2 个 patch 的连通域直接丢掉
         → 减少噪声候选（背景上零星的单 patch）
      b) 只保留分数最高的一块（top-1 候选）
         → Stage 2 更快，但多个缺陷时只能救回一个
      c) 用高斯平滑后的分数图找局部极大值（peak local max）而不是阈值
         → 更适合"有明确凸峰"的缺陷，参数换成最小间距
      d) 非极大值抑制（NMS）合并重叠框

    验证：selftest 里已有三个用例（阈值模式 / 百分位模式 / 纯噪声），
         改完必须仍然通过；再跑 pilot 看 cand=xx% 与召回。
    ------------------------------------------------------------------------
    """
    from scipy.ndimage import binary_dilation, label

    if cfg.candidate_mode == "pct":
        thr = float(np.percentile(score_map, 100.0 - cfg.candidate_pct))
    else:
        thr = float(cfg.candidate_threshold)

    mask = score_map >= thr
    if not mask.any():
        return mask, [], thr

    merged = binary_dilation(mask, structure=np.ones((3, 3), dtype=bool))
    lab, n = label(merged)

    boxes = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        boxes.append((int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1))
    return mask, boxes, thr


# ===========================================================================
# TODO-C5 — 候选 -> 重建窗口（纯 numpy）
# ===========================================================================
def boxes_to_pixels(boxes, grid_h: int, cfg: GuidedConfig):
    """patch 网格的包围盒 -> 工作分辨率下的窗口坐标，含上下文。

    ------------------------------------------------------------------ TODO-C5
    问题：重建窗口要多大、放哪里？

    当前实现：以包围盒中心为中心，按 (1 + 2*margin) 倍放大，且不小于 min_window。

    你可以改的方向：
      a) 按连通域形状裁（用 mask 外接矩形，而不是正方形窗口）
         → 更贴合细长缺陷，省算力
      b) 固定窗口大小（比如一律 96px），只移动位置
         → 实现最简单；大缺陷会被截断
      c) 重叠窗口 + 汉宁窗加权拼接
         → 大缺陷跨窗口时不出现接缝，但实现复杂

    验证：selftest 检查窗口不小于 min_window、不越界、且比候选块大。
    ------------------------------------------------------------------------
    """
    scale = cfg.res / grid_h
    out = []
    for (y0, x0, y1, x1) in boxes:
        cy, cx = (y0 + y1) / 2 * scale, (x0 + x1) / 2 * scale
        hh = max(cfg.min_window, (y1 - y0) * scale * (1 + 2 * cfg.window_margin)) / 2
        ww = max(cfg.min_window, (x1 - x0) * scale * (1 + 2 * cfg.window_margin)) / 2
        py0, py1 = int(max(0, cy - hh)), int(min(cfg.res, cy + hh))
        px0, px1 = int(max(0, cx - ww)), int(min(cfg.res, cx + ww))
        if py1 > py0 and px1 > px0:
            out.append((py0, px0, py1, px1))
    return out


# ===========================================================================
# TODO-C6 — 残差怎么算（纯 numpy，可本地测试）
# ===========================================================================
def residual_from_recon(recon_u8: np.ndarray, target_u8: np.ndarray) -> np.ndarray:
    """重建图与原图的差异图，(H,W) float32，范围 [0,1]。

    ------------------------------------------------------------------ TODO-C6
    问题：重建误差该怎么度量？

    当前实现：三通道绝对差的均值 / 255（L1）。

    你可以改的方向：
      a) L2 欧氏距离：对尖锐的变化更敏感，但单个坏像素影响大
      b) 只取最大通道："只要有一个颜色通道不对就算异常"
      c) 结构相似度 SSIM：对光照/对比度变化更鲁棒（RIAD 的 MSGMS 就是这个思路）
      d) 梯度域残差：先求 Sobel 再比，弱化整体亮度漂移

    注意：换度量后，RANGE 会变（SSIM 的 1-SSIM 在 [0,1]，梯度差可能 >1），
         融合前一定要经过 normalize_map。

    验证：selftest 用构造的 recon/target 检查形状与 [0,1] 范围；
         若改成 c)/d)，需要自己更新对应的测试。
    ------------------------------------------------------------------------
    """
    def _unit(x):
        arr = np.asarray(x)
        if np.issubdtype(arr.dtype, np.integer):     # uint8 in 0..255
            return arr.astype(np.float32) / 255.0
        return arr.astype(np.float32)                # already in 0..1

    return np.abs(_unit(recon_u8) - _unit(target_u8)).mean(axis=2)


# ===========================================================================
# TODO-C7 — 多个窗口的残差合并（纯 numpy，可本地测试）
# ===========================================================================
def merge_windows(canvas: np.ndarray, patch: np.ndarray, box, mode: str = "max") -> np.ndarray:
    """把单个窗口的残差写进全图 canvas。

    ------------------------------------------------------------------ TODO-C7
    问题：窗口之间有重叠时怎么合并？

    当前实现：逐像素取 max。

    你可以改的方向：
      a) 直接覆盖（后写的窗口赢）—— 最简单，但顺序敏感
      b) 累加后取平均 —— 重叠区域会被平滑，峰值被削弱
      c) 加权叠加（离窗口中心越远权重越低）—— 减少窗口边界伪影

    验证：selftest 里检查 canvas 形状不变、且结果不小于任一输入（max 模式）。
    ------------------------------------------------------------------------
    """
    y0, x0, y1, x1 = box
    out = canvas.copy()
    region = out[y0:y1, x0:x1]
    if mode == "max":
        out[y0:y1, x0:x1] = np.maximum(region, patch[:y1 - y0, :x1 - x0])
    elif mode == "overwrite":
        out[y0:y1, x0:x1] = patch[:y1 - y0, :x1 - x0]
    else:
        raise ValueError(f"unknown merge mode: {mode}")
    return out


def _pad_to_multiple(img: np.ndarray, m: int = 16) -> tuple[np.ndarray, tuple[int, int]]:
    """ConvAE downsamples 4 times, so both sides must be divisible by 16."""
    h, w = img.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph == 0 and pw == 0:
        return img, (0, 0)
    pad = ((0, ph), (0, pw)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, pad, mode="reflect"), (ph, pw)


def stage2_residual(model, image_u8: np.ndarray, boxes_px, cfg: GuidedConfig,
                    candidate_mask: np.ndarray | None = None) -> np.ndarray:
    """Reconstruct every candidate window and collect the residual map."""
    import cv2
    import torch

    total = np.zeros((cfg.res, cfg.res), np.float32)
    if not boxes_px:
        return total

    for box in boxes_px:
        y0, x0, y1, x1 = box
        crop = image_u8[y0:y1, x0:x1]
        padded, _ = _pad_to_multiple(crop)
        x = _to_tensor(padded[None], cfg.device)

        with torch.inference_mode():
            rec = model(x)

        # 保持 float（0..1），避免量化到 8bit 引入额外噪声
        rec = rec[0].permute(1, 2, 0).cpu().numpy()
        resid = residual_from_recon(rec[:crop.shape[0], :crop.shape[1]],
                                    crop.astype(np.float32) / 255.0)             # TODO-C6
        resid = cv2.resize(resid, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)

        if cfg.mask_outside_candidate and candidate_mask is not None:
            resid = resid * candidate_mask[y0:y1, x0:x1]

        total = merge_windows(total, resid, box)                                  # TODO-C7

    return total


# ===========================================================================
# TODO-C8 / C9 — 归一化与融合（纯 numpy，可本地测试）
# ===========================================================================
def normalize_map(m: np.ndarray, cfg: GuidedConfig, ref=None) -> np.ndarray:
    """把一张分数图压到 [0,1]。

    ------------------------------------------------------------------ TODO-C8
    问题：S1（特征距离）和 S2（像素残差）量纲完全不同，怎么对齐？

    当前实现：除以 99 百分位（或最大值），再 clip。

    你可以改的方向：
      a) max 归一 —— 保留峰值，但对单个离群点敏感
      b) z-score（减均值除标准差）后截断 —— 对分布更稳，但可能出现负值
      c) 用训练集统计量归一（在正常图上算 p99，固定下来）
         → 最稳，也最接近"部署时可用"，强烈推荐作为最终版本

    验证：selftest 检查输出在 [0,1]、且两图的峰都保留。
    ------------------------------------------------------------------------
    """
    # ref 为 None 时保持旧行为
    if ref is None:
        ref = np.percentile(m, 99.0) if cfg.fuse_norm == "p99" else m.max()
        return np.clip(m / (float(ref) + 1e-8), 0.0, 1.0)
        
    return m/(max(float(ref), 1e-6) + 1e-8 )


def fuse_maps(s1: np.ndarray, s2: np.ndarray, cfg: GuidedConfig, refs=None) -> np.ndarray:
    """融合两阶段分数。

    ------------------------------------------------------------------ TODO-C9
    问题：两阶段各信多少？

    当前实现：S = alpha * norm(S1) + (1-alpha) * norm(S2)

    你可以改的方向：
      a) 乘积：S1 * S2 —— 两者都高才算异常，误报更低，但容易漏（任一阶段低就没了）
      b) 门控：S2 只在 S1 高的地方生效：S = S1 * (1 + beta * S2)
      c) 取最大：S = max(S1, S2)
      d) 学一个权重：在正常校准集上拟合 alpha（注意不能碰测试标签）

    验证：selftest 检查 alpha=1 时退化为纯 S1（这是消融对照的锚点）。
    ------------------------------------------------------------------------
    """
    s1_ref, s2_ref = (None, None) if refs is None else refs
    a = cfg.fuse_alpha
    return a * normalize_map(s1, cfg, ref=s1_ref) + (1.0 - a) * normalize_map(s2, cfg, ref=s2_ref)


# ===========================================================================
# TODO-C10 — 图像分数
# ===========================================================================
def image_score_from_map(m: np.ndarray, cfg: GuidedConfig) -> float:
    """整张图 -> 一个分数。

    ------------------------------------------------------------------ TODO-C10
    问题：用哪个统计量代表"这张图有问题"？

    当前实现：max 或 top-k% 均值（由 cfg.image_score 决定）。

    你可以改的方向：
      a) 先平滑再取 max —— 抑制单像素噪声
      b) 取"面积 + 强度"的组合分（比如超过阈值的高分像素占比）
      c) 分位数差：p99 - p50，衡量"离群程度"而不是绝对大小

    注意：纯 AE 上 top-1% 明显优于 max（0.835 vs 0.732），但融合后未必。
    ------------------------------------------------------------------------
    """
    if cfg.image_score == "max":
        return float(m.max())
    flat = m.ravel()
    k = max(1, int(flat.size * cfg.image_topk_pct / 100.0))
    return float(np.partition(flat, -k)[-k:].mean())


# ===========================================================================
# 整条管线（编排）
# ===========================================================================
def predict_one(model, image_u8: np.ndarray, bank: np.ndarray, cfg: GuidedConfig, refs=None) -> dict:
    """一张测试图的完整流程。"""
    import cv2
    import torch
    
    global _WARNED_NORMALISE
    if refs is None and not _WARNED_NORMALISE:
          print("[warn] no calibration refs -> per-image normalisation (scores may saturate)")
          _WARNED_NORMALISE = True

    s1_ref, s2_ref = (None, None) if refs is None else refs

    x = _to_tensor(image_u8[None], cfg.device)
    with torch.inference_mode():
        feat = features_at(model, x, cfg.feature_level)

    s1_patch = nearest_neighbor_score(feat, bank, cfg)[0].cpu().numpy()   # TODO-C3
    s1 = cv2.resize(s1_patch, (cfg.res, cfg.res), interpolation=cv2.INTER_LINEAR)

    mask_patch, boxes, thr = select_candidates(s1_patch, cfg)             # TODO-C4
    boxes_px = boxes_to_pixels(boxes, s1_patch.shape[0], cfg)             # TODO-C5
    cand_mask = cv2.resize(mask_patch.astype(np.uint8), (cfg.res, cfg.res),
                           interpolation=cv2.INTER_NEAREST).astype(np.float32)

    s2 = stage2_residual(model, image_u8, boxes_px, cfg, cand_mask)       # C6/C7
    fused = fuse_maps(s1, s2, cfg, refs)                          # C8/C9

    # ------------------------------------------------------------------ TODO-C10
    # 整体编排也可以改：例如
    #   * 二次迭代：用 S2 重新挑候选，再做一轮重建（更贵）
    #   * 把 S1 和 S2 分别当成"定位"和"确认"，只在 S1 高的区域保留 S2
    #   * 对 boxes 去重 / 按 S1 排序只保留前 N 个，控制耗时
    # ------------------------------------------------------------------------
    return {
        "map": fused,
        "s1": s1,
        "s2": s2,
        "score": image_score_from_map(fused, cfg),
        "score_s1_only": image_score_from_map(normalize_map(s1,cfg ,ref=s1_ref), cfg),
        "n_candidates": len(boxes_px),
        "candidate_ratio": float(mask_patch.mean()),
        "threshold_similarity": thr,
    }
