"""Configuration for the guided-reconstruction autoencoder (Part 1 extension v2).

Every field marked ``TODO(n)`` is a design decision you are expected to make
yourself.  Each one has a default so that the pipeline runs out of the box, but
the defaults are *not* tuned — they are just a starting point.  See README.md for
the reasoning behind each choice and how to validate it.

Two-layer structure of this method
----------------------------------
Stage 1  "where might it be?"   -- patch features vs a memory bank of normal
                                   patches; high dissimilarity = candidate.
Stage 2  "how different is it?" -- reconstruct *only* the candidate windows at
                                   the pixel level and measure the residual.

The whole point is that Stage 1 is cheap and coarse, Stage 2 is expensive but
only runs on a handful of small windows.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields


@dataclass
class GuidedConfig:
    # ------------------------------------------------------------------ stage 1
    #   ConvAE 的四层下采样分别是 128²(32ch) / 64²(64) / 32²(128) / 16²(256)。
    #   层越浅 → patch 越小（定位更细）但语义更弱、记忆库更大；
    #   层越深 → patch 越大（32px@256 即 56px@448），定位粗但更稳。
    #   怎么验：跑 selftest 看候选区能覆盖多少缺陷像素（召回）。
    feature_level: int = 2          # 0 | 1 | 2 | 3

    #   "l2"   : 向量长度被抹平，只比较"方向"，通常更稳（推荐起点）
    #   "none" : 保留幅值信息，亮度/对比度不同会被当成差异
    bank_norm: str = "l2"           # "l2" | "none"

    #   "cosine": 归一化特征的余弦相似度（与 bank_norm="l2" 配套）
    #   "l2"    : 欧氏距离（与 bank_norm="none" 配套）
    #   注意：两者不能混用，否则距离尺度会失去意义。
    similarity: str = "cosine"      # "cosine" | "l2"

    #   全部保留（ratio=1.0）最准但显存/时间吃不消：candle 880 张 × 32² patch
    #   ≈ 90 万条 × 128 维 ≈ 460 MB。随机抽样是最简单的近似。
    #   替代方案：k-means/coreset 选取（更接近 PatchCore 的做法），本骨架没实现。
    bank_ratio: float = 0.1       # 0 < ratio <= 1
    bank_seed: int = 0

    #   "pct"       : 取最不像的前 p% 个 patch（与类别无关，便于跨类比较）
    #   "threshold" : 固定距离阈值（绝对尺度，需按类别调）
    #   比例太小 → 漏掉缺陷；太大 → Stage 2 变慢且引入噪声。
    candidate_mode: str = "pct"     # "pct" | "threshold"
    candidate_pct: float = 1.0      # mode="pct" 时生效，单位：百分比
    candidate_threshold: float = 1.0  # mode="threshold" 时生效

    # ------------------------------------------------------------------ stage 2
    #   只裁候选块本身 → 网络看不到周围 → 重建质量崩。
    #   window = 候选包围盒向外扩张 margin × 边长，并保证至少 min_window 像素。
    window_margin: float = 1.0
    min_window: int = 64            # 单位为 RES（256）

    #   True : 只保留候选区内的残差 → 精度高，但完全依赖 Stage 1 的召回
    #   False: 保留整个窗口的残差 → 有回旋余地，但可能引入背景噪声
    mask_outside_candidate: bool = True

    # ------------------------------------------------------------------- fuse
    #   S = alpha * S1_norm + (1 - alpha) * S2_norm
    #   alpha=1.0 就是"只用 Stage 1"（消融对照的极端点）
    fuse_alpha: float = 0.5
    fuse_norm: str = "p99"          # "p99" | "max"：归一化方式，决定两张图的量纲

    # ------------------------------------------------------------------ scoring
    #   自编码器上我们实测 top-1% 均值 > max（0.835 vs 0.732），
    #   但这是针对纯重建残差；融合后是否仍成立需要你重新验证。
    image_score: str = "topk"       # "max" | "topk"
    image_topk_pct: float = 1.0

    #   False: 直接复用整图训练的 ae60 权重（省时，先跑通）
    #   True : 在正常图上随机裁同样大小的窗口重新训练（重建质量更好，多 1 次训练）
    use_crop_ae: bool = False

    # ------------------------------------------------------------------ runtime
    res: int = 256                  # 工作分辨率，与 baseline_ae 一致
    device: str = "cuda"
    seed: int = 0

    # ------------------------------------------------------------------ sanity
    def validate(self) -> "GuidedConfig":
        problems = []
        if self.feature_level not in (0, 1, 2, 3):
            problems.append("feature_level must be 0..3")
        if self.bank_norm not in ("l2", "none"):
            problems.append("bank_norm must be l2 or none")
        if self.similarity not in ("cosine", "l2"):
            problems.append("similarity must be cosine or l2")
        if (self.bank_norm, self.similarity) in (("l2", "l2"), ("none", "cosine")):
            problems.append("bank_norm and similarity do not match: use "
                            "(l2, cosine) or (none, l2)")
        if not 0 < self.bank_ratio <= 1:
            problems.append("bank_ratio must be in (0, 1]")
        if self.candidate_mode not in ("pct", "threshold"):
            problems.append("candidate_mode must be pct or threshold")
        if not 0 < self.candidate_pct <= 100:
            problems.append("candidate_pct must be in (0, 100]")
        if self.fuse_norm not in ("p99", "max"):
            problems.append("fuse_norm must be p99 or max")
        if self.image_score not in ("max", "topk"):
            problems.append("image_score must be max or topk")
        if problems:
            raise ValueError("invalid config:\n  - " + "\n  - ".join(problems))
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GuidedConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)


# 所有需要你自己拍板的地方，供 grep 用：  grep -n "TODO(" -r src/guided_ae
TODO_CHECKLIST = [
    "TODO(1)  feature_level      -- which encoder level gives the patch features",
    "TODO(2)  bank_norm          -- L2-normalise the memory bank?",
    "TODO(3)  similarity         -- cosine or L2",
    "TODO(4)  bank_ratio         -- fraction of normal patches kept",
    "TODO(5)  candidate_*        -- how candidates are selected",
    "TODO(6)  window_margin/min_window -- context around a candidate",
    "TODO(7)  mask_outside_candidate  -- zero the residual outside candidates?",
    "TODO(8)  fuse_alpha/fuse_norm    -- how the two stages are combined",
    "TODO(9)  image_score        -- image-level statistic",
    "TODO(10) use_crop_ae        -- train a separate AE on crops?",
]
