# Guided reconstruct-and-compare AE（Part 1 的 AE 改进版）

> 一句话：**先用"这张图的 patch 有多不像任何正常 patch"找出可疑区域，再只在这些区域做像素级重建对比。**

这是对 `src/baseline_ae`（纯重建 AE）的改进。原始 AE 的问题是：整张图一起重建，
残差被背景纹理主导（cashew 上 defect/bg = 0.77×），缺陷反而排不到前面。
本方法把"找哪里"和"看多严重"拆成两步。

---

## 一、整体结构

```
训练阶段（只需一次）
  正常训练图 ──► AE 编码器 ──► patch 特征 ──► L2 归一 ──► 随机抽样 ──► 记忆库 (M×C)
                                                                    （每类一个）

测试阶段（每张图）
  测试图 ──► 编码器 ──► patch 特征 ──► 与记忆库最近邻 ──► S1  patch 级"有多不像"
                                            │
                                            ▼
                                   取最不像的前 p% ──► 候选 patch
                                            │
                                   膨胀 + 连通域 ──► 若干包围盒
                                            │
                                   按包围盒裁上下文窗口 ──┐
                                                        ▼
                                             AE 重建这个窗口 ──► 像素残差 ──► S2
                                                        │
                                        S = α·norm(S1) + (1-α)·norm(S2)
                                                        │
                                                  图像分数 = max / top-k
```

**关键点**：如果 Stage 1 认为"这块很像正常"，那就不去重建它 —— 省时间，也避免背景纹理噪声进场。

---

## 二、代码地图

| 文件 | 做什么 | 你要动的地方 |
|---|---|---|
| `config.py` | 所有可调参数 + 校验 | **TODO(1)–(10) 全在这里** |
| `pipeline.py` | 特征、记忆库、两阶段、融合 | 一般不用改，改也在标注处 |
| `run.py` | 在 VisA 上跑，出结果表 | 命令行覆盖参数即可 |
| `selftest.py` | 自测（先跑这个） | — |

**跑之前先自测**：

```bash
python -m src.guided_ae.selftest --numpy-only   # 本地就能跑，验证纯逻辑
python -m src.guided_ae.selftest                # 服务器上跑，验证整条管线
```

自测最后会打印 TODO 清单和当前取值，**你每改一个参数就重跑一次**，能立刻看到影响。

---

## 三、参数级 TODO（都在 `config.py`，10 个）

每个 TODO 都是"一个你必须自己拍板的决策"。默认值只是能跑，**不是调好的**。

### TODO(1) `feature_level` —— 取哪一层特征

| 值 | patch 大小 | 语义强度 | 记忆库大小 |
|---|---|---|---|
| 0 | 2×2 px @256 | 弱（近乎像素） | 16384/图 |
| 2 | 8×8 px @256（默认） | 中 | 1024/图 |
| 3 | 16×16 px @256 | 强 | 256/图 |

**怎么选**：缺陷越小需要越浅的层，但浅层特征区分度差。
**验证**：跑 pilot 时看输出的 `cand=xx%` 和 pixel AUROC。

### TODO(2) `bank_norm` + TODO(3) `similarity` —— 两者必须配套

| 组合 | 含义 |
|---|---|
| `l2` + `cosine`（默认） | 只看方向，忽略幅值 —— 对光照更稳 |
| `none` + `l2` | 保留幅值 —— 对"亮度异常"敏感 |

填错组合自测会直接报错（`config.validate()` 会拦）。

### TODO(4) `bank_ratio` —— 记忆库保留比例

- `1.0`：最准，但 candle 有 90 万个 patch（≈460 MB），检索也慢
- `0.05`（默认）：约 4.5 万个，够用
- 更聪明的做法是 k-means / coreset（PatchCore 的做法），**本骨架没实现**，可以作为你的加分项

### TODO(5) `candidate_mode / candidate_pct` —— 候选区规则

- 太小（1%）：Stage 1 漏掉缺陷 → Stage 2 永远救不回来 → **漏检**
- 太大（20%）：窗口变多 → 慢；且把背景拉进来 → **误报**
- 先跑 1%，看 pixel AUROC，再试 5%

### TODO(6) `window_margin` / `min_window` —— 上下文窗口

只裁候选块本身，网络看不到周围，重建质量会崩。
默认扩 1 倍（即窗口边长 = 3× 候选边长，且至少 64 px）。

### TODO(7) `mask_outside_candidate` —— 窗口外残差清零吗

- `True`（默认）：只在候选区内取残差 → 干净，但**完全依赖 Stage 1 的召回**
- `False`：整个窗口都算 → 有回旋余地，但会把背景纹理带回来

这条和 TODO(5) 是一对：**Stage 1 越保守，这里越应该设 False。**

### TODO(8) `fuse_alpha / fuse_norm` —— 两阶段融合

`S = α·norm(S1) + (1−α)·norm(S2)`

- `α=1`：等价于"只用相似度，不重建"（**消融的对照点**，`--s1-only` 就是这个）
- `α=0`：只用重建残差
- 两张图量纲不同，**必须先归一化**（`fuse_norm` 选 p99 或 max）

### TODO(9) `image_score` —— 图像级统计量

纯 AE 上我们实测 top-1% 均值 > max（0.835 vs 0.732）；
融合之后是否仍成立**需要你重新验证**（这就是一个很好的消融点）。

### TODO(10) `use_crop_ae` —— 要不要单独训练裁剪窗口的 AE

- `False`（默认）：直接复用 `ae60` 的整图权重，先跑通
- `True`：用同样大小的正常裁剪窗口重训 → 重建质量更好，但多一次训练

---

## 四、代码级 TODO（都在 `pipeline.py`，C1–C10）

**每个核心步骤都是一个独立函数**，函数体上方有 `# TODO-C<n>` 块说明：要做什么、
当前默认怎么做、可以换成什么、怎么验证。你直接改函数体、保持签名不变即可。

| 函数 | 你要实现什么 | 当前默认 | 改完怎么验 |
|---|---|---|---|
| `patch_feature_matrix` | patch 怎么变成向量（邻域池化？多尺度拼接？PCA？） | 直接取通道 | selftest 的返回形状 |
| `subsample_bank` | 记忆库抽样（随机 / coreset / k-means） | 随机抽样 | 行数 ≈ `N·bank_ratio` |
| `nearest_neighbor_score` | 用几个邻居、距离怎么变分数（1-NN / kNN / 加权） | 1-近邻 | pilot 的 image/pixel AUROC |
| `select_candidates` | 候选规则（百分位 / 阈值 / 最小面积 / NMS / 局部极大） | 百分位 + 膨胀 + 连通域 | selftest 已有 3 个用例 |
| `boxes_to_pixels` | 窗口大小与位置（固定 / 自适应 / 按形状） | 中心扩张 | 不越界、≥ min_window |
| `residual_from_recon` | 残差度量（L1 / L2 / SSIM / 梯度） | 三通道 L1 | 形状与 [0,1] 范围 |
| `merge_windows` | 重叠窗口怎么合并（max / 覆盖 / 加权） | 逐像素 max | 写入位置与取值 |
| `normalize_map` | 归一化方式（p99 / max / z-score / 训练集统计量） | p99 | 输出在 [0,1] |
| `fuse_maps` | 融合算子（加权和 / 乘积 / 门控 / max） | 加权和 | α=1 必须退化为纯 S1 |
| `predict_one` | 整体编排（要不要二次迭代、要不要限量） | 单次 | 端到端 selftest |

**约定**：

1. 改完**一定**先跑 `python -m src.guided_ae.selftest --numpy-only`；
2. 如果改的是签名（参数/返回值），记得同步改 `run.py` 和 `selftest.py`；
3. 改了 `residual_from_recon` 的量纲（比如换成 SSIM），融合前要确认 `normalize_map` 还能把两张图拉到同一尺度。

> 建议的"理解顺序"：先改 **C4 → C6 → C9** 这三个（候选、残差、融合），
> 它们直接决定最终指标，而且都能在本地用 selftest 立刻看到效果；
> C1/C2/C3 属于记忆库一侧，影响更大但更难调，放到第二步。

## 五、在服务器上跑

```bash
PY=~/aiaa3201/envs/p2/bin/python
cd ~/aiaa3201/p2repo

# 0) 先自测
$PY -m src.guided_ae.selftest

# 1) pilot：只跑 candle 的 40+40 张，几分钟
$PY -m src.guided_ae.run --categories candle --limit 40 --tag pilot

# 2) 全量
$PY -m src.guided_ae.run --tag guided

# 3) 消融：只用 Stage 1
$PY -m src.guided_ae.run --tag s1_only --s1-only
```

结果格式与其他方法一致（`results/guided_ae/<tag>/summary.md`），可以直接和
AE / 模板差分的表放在一起比。

---

## 六、必须做的消融（Part 3 的评分点在这里）

| 实验 | 命令 | 你想证明什么 |
|---|---|---|
| Stage 1 单独 | `--s1-only` | 重建这一阶段到底贡献了多少 |
| 只用 Stage 2 | `--fuse-alpha 0` | 没有相似度引导时表现如何 |
| 候选比例 | `--candidate-pct 1 / 5 / 20` | 召回 vs 成本 |
| 特征层 | `--feature-level 1 / 2 / 3` | patch 粒度的影响 |
| 融合权重 | `--fuse-alpha 0 / 0.3 / 0.5 / 0.7 / 1` | 两阶段的相对价值 |

对照基线（已有结果）：

| 方法 | image AUROC | pixel AUROC |
|---|---|---|
| 纯 AE（整图重建） | 0.835 | 0.740 |
| 纯 AE，cashew 单类 | 0.905 | **0.325** |
| 模板差分 | 0.567 | 0.801 |

**你这次改进的目标应该是**：在 **pixel AUROC** 上超过 0.740（尤其是 cashew），
同时 image AUROC 不要掉太多。

---

## 七、已知风险（写报告时要提）

1. **身份捷径仍然存在**：候选窗口里 AE 仍可能把缺陷重建掉。缓解方式：TODO(10) 的裁剪 AE，
   或借鉴 DRAEM 在训练时合成缺陷。
2. **收益受 Stage 1 上限约束**：Stage 1 没找到，Stage 2 无济于事（TODO(5)/TODO(7) 是一对）。
3. **计算量随候选数线性增长**：候选比例 × 窗口面积 = 额外的重建次数。
4. **记忆库是记忆开销最大的部分**，TODO(4) 直接决定显存/内存。
