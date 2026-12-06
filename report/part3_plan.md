# Part 3 实现方案

**目标**：针对 Part 2（AnomalyDINO）的一个具体失败模式，做一个有文献依据、可消融、符合课程约束的改进。

课程约束（PDF 5.3）：只做一个方向；backbone 冻结；与未改动的 Part 2 同协议对比；若不提升，须用受控实验解释。

---

## 1. 失败模式（全部为我们在六类 VisA 上的实测）

数据：8-shot、seed 0、960 张测试图，`part2/results_VisA/.../anomaly_maps/seed=0` 保存的 32×35 patch 距离图。

### 1.1 缺陷本身"看得见"——不是表征失败

| 类别 | 缺陷最远 patch | 背景 p90 | 比值 | 缺陷是否是全图最远 patch（中位数） |
|---|---|---|---|---|
| candle | 0.272 | 0.058 | **4.97×** | 是（100%） |
| capsules | 0.302 | 0.074 | 4.03× | 是 |
| cashew | 0.261 | 0.056 | 4.81× | 是 |
| chewinggum | 0.485 | 0.070 | 6.41× | 是 |
| fryum | 0.344 | 0.047 | 6.92× | 是 |
| pipe_fryum | 0.401 | 0.065 | 5.87× | 是 |

**图内对比 4–7 倍**，且缺陷 patch 通常就是该图距离最大的 patch。

### 1.2 但 top-1% 聚合把名额给了"背景类高响应"

`mean(top 1%)` 在 1120 个 patch 里只取 11 个。统计这 11 个里有多少落在 GT 上：

| 类别 | 被检出的图（score≥thr） | 被漏检的图 |
|---|---|---|
| candle | 0.718 | **0.277** |
| cashew | 0.693 | **0.425** |
| chewinggum | 0.938 | 0.405 |
| fryum | 0.694 | 0.424 |

即便是**被检出**的图，也有 6–50% 的"最高响应 patch"不在缺陷上。

### 1.3 换任何聚合统计量都救不回来（反证：不是单纯聚合问题）

| 统计量 | 六类均值 image AUROC |
|---|---|
| **top-1%（官方）** | **0.9623** |
| top-0.5% | 0.9644 |
| top-2% | 0.9569 |
| max | 0.9562 |
| peak − median | 0.9537 |
| 面积型 `count>τ` | 0.9095 |

最优也只有 +0.002，max 明显更差。

### 1.4 直接证据：高响应对应"亮的地方"

对**正常图**统计每个 patch 的距离与图像亮度的关系（Spearman）：

| 类别 | corr(距离, HSV-V) | 距离前 1% 的平均亮度 | 全图平均亮度 | 比值 |
|---|---|---|---|---|
| **candle** | **0.73** | 222 | 121 | **1.83×** |
| cashew | 0.33 | 161 | 64 | 2.52× |
| chewinggum | 0.51 | 163 | 71 | 2.29× |
| fryum | 0.33 | 230 | 149 | 1.53× |
| pipe_fryum | 0.27 | 156 | 33 | 4.60× |
| capsules | −0.05 | 133 | 140 | 0.96 |

> 注：进一步用"局部高光强度"（V − 大尺度局部均值）计算时相关性变弱（candle 0.28、cashew −0.21），
> 说明驱动距离的是**绝对亮度/明暗分布**，而不只是"尖锐镜面点"。cashew/chewinggum 的负相关意味着**阴影**同样会触发响应。
> 因此本方案的表述是"**光照（高光与阴影）**"，而不是狭义的"镜面高光"。

### 1.5 失败模式的完整陈述

> **AnomalyDINO 在 VisA 上并不是"找不到缺陷"，而是"正常样本的光照变化会生成与缺陷同量级的响应"。**
> 图内分离良好（4–7×），跨图却重叠：一部分正常图的亮度/阴影 patch 距离与真实缺陷相当。
> 因此既不能靠调聚合统计量解决（实测全部不如 top-1%），也不能只靠"取最大"（max 更差）。

---

## 2. 文献佐证（原文）

### 2.1 光照/高光会污染"正常"表征

**Physics- and Statistics-Guided Normal Subspace Purification**（IET Image Processing, 2026, DOI 10.1049/ipr2.70493）

> "specular reflection regions generally exhibit **higher brightness** values compared with surrounding object regions …
> identify potential highlight regions based on image intensity information and **suppress their corresponding feature
> responses in the deep feature space**."
>
> 摘要："covariance estimation can be affected by imaging disturbances and augmentation artifacts, resulting in an
> inaccurate normal subspace … improvements are particularly evident for industrial categories with **strong specular
> reflections**."

→ 与我们 1.4 的亮度相关性（candle ρ=0.73）**直接吻合**。

**Revisiting Patch-Based Anomaly Detection via Anti-Aliasing Segmentation and Distribution-Aware Memory Refinement**（IEEE Access 2026）

> "even training images manually screened to be defect-free inevitably introduce noise perturbations … giving rise to
> **pseudo-anomalous patches**, which, if indiscriminately incorporated into the memory bank, can **pollute the nominal
> feature distribution**. Such contamination causes an **overlap between normal and anomalous patterns** in the embedding
> space, thereby blurring the decision boundary."

→ 正是我们 1.5 描述的"跨图重叠"。

**TPCR-AD**（IEEE EICARS 2026）

> "they still tend to produce **scattered noise and discontinuous anomaly responses** under complex textures,
> **local specular reflections**, and boundary perturbations."

**Generative AI-Driven Robustness Enhancement …**（ACM AIAAS 2026）

> "anomaly detection models are prone to **misidentifying normal physical shadows or reflections as defects**, leading to
> **high-frequency false positives**."

### 2.2 只用最后一层会丢局部细节（与光照问题叠加）

**SubspaceAD**（CVPR 2026, arXiv 2602.23013）Table 3（4-shot）

| 层聚合 | VisA I-AUROC |
|---|---|
| 只用最后一层 | **89.1** |
| 末 7 层（34–40）平均 | 更好但次优 |
| **中间 7 层（22–28）平均** | **94.7** |

> "Intermediate layers in DINOv2 contain a mix of semantic and structural information, whereas **the deepest layers tend
> to collapse local detail** into category-level abstractions."

### 2.3 关于聚合：我们的实测与原文一致

**AnomalyDINO**（WACV 2025）补充材料 Table 10（VisA，图像级 AUROC）

| q | 1-shot | 2-shot | 4-shot |
|---|---|---|---|
| **mean(H0.01(D))** | **85.6** | **88.3** | **91.3** |
| max(D) | 82.4 | 88.4 | 91.6 |
| max(A) | 80.5 | 86.8 | 90.5 |

→ 原文自己的表也显示 **VisA 上 top-1% 优于 max**，与我们 1.3 的结论一致。**这解释了 max 为什么救不了我们，也说明不必再往这个方向投入。**

### 2.4 旋转增强的双刃性

AnomalyDINO 补充材料 Fig.13 段：

> "**rotations of nominal samples may falsely reduce the distance** between those patches depicting bent connectors and the
> nominal memory bank M … This highlights the importance of carefully designing the pre- and postprocessing pipeline
> **for each object/product** considered."

→ 我们六类里 candle / chewinggum 的朝向固定，8 旋转可能反而有害，作为受控实验。

---

## 3. 方案

### 3.1 主改动（Part 3 贡献）：光照感知的特征抑制（training-free）

**一句话**：在**不训练、不改 backbone** 的前提下，用一个只依赖亮度的"光照先验"把高光/阴影 patch 从"正常记忆库"与"测试打分"中**对称地**抑制掉，从而消除 1.5 中的跨图重叠。

**依据**：IET IP 2026 的 physics-guided specular filtering（SF）；TPCR-AD 对"局部镜面反射产生零散高响应"的诊断。

**具体步骤**（全部在推理阶段，可复现）：

1. **光照图**：对每张图取 HSV 的 V 通道；用 `H = clip(V − GaussianBlur(V, σ_loc), 0)` 得到局部高光强度，
   同时用 `S_ = clip(GaussianBlur(V, σ_loc) − V, 0)` 得到局部阴影强度（覆盖 1.4 中 cashew/chewinggum 的负相关现象）。
2. **投影到 patch 网格**：按官方做法用 **max-pooling**（只要 patch 内有一个像素是强高光/阴影，该 token 就被标记）。
3. **阈值自适应**：`τ` 取**每张图**的 H（或 S_）的某个分位（如 90–95 分位），与 IET 的"按图百分位而非固定阈值"一致。
4. **软抑制**：
   - 建库时：把被标记的 reference patch **从记忆库中剔除**（或对其特征做缩放 `f ← f·(1−β)`）；
   - 测试时：对同一规则标记的 patch，**其对异常分的贡献打折**（距离乘 `(1−β)`，或直接置为 0 不参与 top-1%）。
   - `β ∈ [0,1]` 与分位 `p` 作为两个超参，只在**校准集**（20 张正常图）上选定，**不使用测试标签**。
     *（2026-12-06 更正：这一条是计划时的设想，**实际未这样执行**——校准集是 20 张正常图，没有缺陷标签，
     以 AUROC 为准则的选型在该集合上无法定义；实测时 18 组 (mode×p×β) 都是在 seed 0 测试集上评估的，
     见 `part3_A_lighting_negative.md`。该方案最终整体否决，此项仅作记录。）*
5. 其余完全沿用 Part 2（同一 splits、同一评估、top-1% 聚合）。

**为什么它是"一个"改进**：只有一条新机制（光照先验抑制），其余全部冻结；`β=0` 时严格退化为 Part 2，因此可以给出干净的消融对照。

### 3.2 备选/后续（不作为本次贡献，只作对照或 fallback）

| 备选 | 依据 | 何时启用 |
|---|---|---|
| 中间层分数级融合（ViT-S 的 ~3–9 层） | SubspaceAD CVPR 2026（+5.6 VisA） | 若 3.1 提升 < 0.5 个点 |
| 测试 patch 分数传播 `s ← (1−α)s⁰ + αPs` | TPCR-AD（孤立噪声压制） | 若 3.1 只改善 image 不改善 pixel |
| 记忆库离群剔除（NND/LOF + 偏度峰度门控） | IEEE Access 2026 | 若 3.1 的抑制过度导致漏检 |

---

## 4. 实验设计

### 4.1 对照（同一协议）

| 编号 | 配置 | 目的 |
|---|---|---|
| P2 | 官方 AnomalyDINO（8-shot, seeds 0/1/2） | 基线 |
| **P3** | P2 + 光照抑制（β/p 固定） | 主结果 |
| A1 | β=0（严格退化） | 验证实现等价性 |
| A2 | 只抑制测试端 / 只抑制建库端 / 两端都抑制 | 定位增益来源 |
| A3 | 只抑制高光 / 只抑制阴影 / 两者 | 验证 1.4 的机制分析 |
| A4 | p ∈ {90, 95, 99}，β ∈ {0.5, 1.0} | 超参敏感性 |
| A5 | 关掉旋转增强（`--preprocess informed`） | 与 2.4 对照 |
| A6 | 中间层融合（备选） | 若主方案不足 |

### 4.2 指标（课程要求）

- image AUROC（主）、pixel AUROC、每类 + 六类等权平均
- 每个 (shot, seed) 的 mean ± std；**与 Part 2 使用完全相同的参考图**（`references.jsonl`）
- 效率：单图推理时间、峰值 GPU 显存（同设备、说明分辨率与是否含特征提取）
- 定性：5 个困难样例（输入 / GT / 热图），并说明失败原因

### 4.3 成本

| 项 | 时间 |
|---|---|
| 改造 inference（加光照图与抑制） | 半天 |
| 单配置六类跑完（8-shot, 1 seed） | ~15 min |
| 完整对照 A1–A6（6 配置 × 3 seeds） | 约 4–5 小时（可挂后台） |

---

## 5. 预期效果与判据

| 项目 | 依据 | 预期 |
|---|---|---|
| image AUROC（六类均值） | 文献中高光/记忆库纯化类工作提升 ~1–3 点；我们的六类里 candle（ρ=0.73）受影响最大 | **0.962 → 0.97–0.98**（seed 0）；candle 单类提升最明显 |
| pixel AUROC | 抑制后背景响应下降，缺陷区相对更突出 | 0.978 → 0.98–0.985（较小） |
| 正常图的 FP 数（固定阈值） | 直接作用于 1.4 的机制 | candle 5% FPR 下的误报/漏检结构改善 |
| 风险 | 若高光 patch 与缺陷重叠（如缺陷本身在高光区）→ 抑制会伤及真缺陷 | 需用 A2/A3 检查；若 image 提升但 pixel 下降，说明抑制过度，需降 β |

**判据**：
- **成功**：image AUROC 提升 ≥ 0.005 且 pixel 不下降 → 作为 Part 3 主结果
- **部分成功**：只提升 image → 仍可接受，需在报告中解释（定位未被改善的原因）
- **失败**：无可测量提升 → 按课程要求，用 A2–A5 的受控实验说明"光照抑制在 kNN 记忆库范式下无效"，并给出机制解释

---

## 6. 与 Part 2 的关系（报告叙事）

```
Part 1（从零训练）→ image 0.861 / pixel 0.758
Part 2（冻结 DINOv2）→ image 0.966 / pixel 0.982
Part 3（光照抑制）  → 目标 image ≥ 0.97，并解释"为什么剩下的错误来自光照与聚合的交互"
```

核心论点：**Part 2 的上限不是由"能不能看见缺陷"决定，而是由"正常样本里有多少东西长得像缺陷"决定**；
我们的证据链（图内 4–7× 对比 + 跨图重叠 + 亮度相关 ρ=0.73 + 聚合消融全部失败）完整支撑这一点。

---

## 7. 预注册：选择/报告解耦算子（2026-12-06，写于运行之前）

> **本节在跑任何数据之前写成并单独提交。** 目的是让"这次尝试"可审计：算子、判据、失败时的处理
> 方式全部先定下来，跑完照报，不再在测试集上比较变体。

### 7.1 动机

§3.1 的空间支撑打分同时用平滑图做**选择**和**报值**：

```
S = 3x3mean(D);  q = mean( top-1%(S) )
```

报告 §5 与 §3.3 已定位其代价：3×3 均值会把**真实但孤立**的缺陷幅度压低。实测证据——chewinggum 000
的选择区与 GT 高度重合（100% → 92%），说明**选位没错，是数值被稀释**：0.576 → 0.537 后跨不过阈值。
三个高饱和类别（chewinggum / fryum / pipe_fryum）在四个 shot 档位上全部负增益，来源即此。

### 7.2 算子（唯一候选，不设变体）

```
idx = top-1%( 3x3mean(D) )     # 用支撑选位：孤立高光被排除
q   = mean( D[idx] )           # 用原始距离报值：不做平滑，不稀释
```

超参数与现状完全相同（`pool=3`、`k=1%`），只是把"选择"与"报值"解耦。预测：candle 的选位收益保留，
三个负类别的稀释消失，六类净效应上升且负向来源消失。

### 7.3 判据（跑之前定死）

- **主指标**：8-shot，六类均值 image AUROC 相对官方 top-1% 的 Δ，图级配对 bootstrap 95% CI。
- **成功**＝同时满足：
  1. 95% CI 下界 > 0；
  2. chewinggum / fryum / pipe_fryum 三类在 8-shot 上 Δ ≥ 0（退化机理被移除）。
- **失败**：不满足则视为**负结果**，照原样写入报告（"选择/报告解耦未能回收退化"），
  并以现有 top-1% 支撑算子作为最终方法。
- 无论成败，都补齐四个 shot 档位、bootstrap、FN/FP 计数与定性图，不做二次挑选。

### 7.4 不做的事

- 不试 `pool=5`、不试 `k=0.5%`、不试"只对部分类别启用"、不试加权混合；
- 不因结果不好而回退到未预注册的其他算子；
- 不删改本节；结果写在第 8 节。

## 8. 预注册尝试的结果（2026-12-06，跑于 §7 提交 `6ef472f` 之后）

**结论：失败。** 选择/报告解耦算子在四个 shot 档位上**全部低于官方基线**，没有回收任何退化。

| shots | 官方 top-1% | 现算子 `mean(S[top-1%])` | 预注册算子 `mean(D[top-1%(S)])` |
|---|---|---|---|
| 1 | 0.9454 | 0.9468 | 0.9377（**−0.0077**） |
| 2 | 0.9525 | 0.9574 | 0.9472（**−0.0053**） |
| 4 | 0.9609 | 0.9645 | 0.9569（**−0.0039**） |
| 8 | 0.9659 | 0.9696 | 0.9609（**−0.0050**） |

8-shot 图级配对 bootstrap：Δ = −0.0050，95% CI [−0.0111, +0.0009]，p = 0.099；
**去掉 candle 后 −0.0069，CI [−0.0135, −0.0007]，p = 0.027——显著变差。**

逐类（8-shot）：capsules 0.9813 → 0.9737、fryum 0.9813 → 0.9605——把原本**没有退化**的类别也打下去了；
candle 只到 0.9392（现算子 0.9589）。
FN@5% 误检率：100 → 99（基本不变），与 AUROC 下降并存。

**为什么预测错了**

1. 用 S 选位得到的是"局部有支撑的 patch"，它们的**原始 D 值总体上低于全图 top-k**。
   基线取的是全图最大的 11 个距离；新算子取的是"局部极大"的 11 个——这实际上是一次
   局部的非极大值抑制，天然会丢掉幅度。
2. candle 也没救回来：选位确实把名额挪到了缺陷上，但缺陷 patch 的 D 不是全图最大，
   报出的值低于基线 top-11，分数反而下降。
3. 因此**"用平滑图报值"不仅是稀释，同时也在补偿选位带来的分值下移**。把两者解耦，
   去掉的是补偿，留下的是下移——所以更差。这个方向的假设（稀释是退化主因）**被证伪**。

按 §7.3 的判据，本算子记为负结果，最终方法保持 `q = mean(top-1%(S))`。
数值：`part2/results/part2_summary/part3_{score,bootstrap}_*shot.json`（含该变体）、
`part3_shot_sweep_selectraw.json`、`part3_counts_selectraw.json`；
同一套定性图见 `report/assets/part3_support_cases_selectraw.png`。

## 9. 预注册：候选 F — 校准 + 选择性预测（kill test）

> 写于运行之前，单独 commit。对应 `QA/part3/PART3_MASTER_PLAN.md` §4.3-F。

### 9.1 动机

C 在 dev 上净效应为零（+0.0038，p=0.13），但 §2.1 测得一个稳定的数据结构：
缺陷 patch 有 2.3–4.3 个"同样高分"的邻居，竞争性的非缺陷 patch 只有 0.3–2.3 个。
该统计量作为**排序**信号无效（C 已验证），但可能携带"这条预测是否可信"的信息。
PDF 的 Direction F 明确要求 risk-coverage 曲线与固定 FPR 下的 FNR，正是这个信息的用武之地。

### 9.2 假设（可证伪）

若支撑比 `U2 = mean(top-1% S) / mean(top-1% D)` 携带"预测可信度"信息，
则在 8-shot、seed 0 的**异常图**上，U2 对"是否漏检（FN）"的分类 AUC 应显著高于 0.5，
且优于"离阈值远近"这一平凡基线。

### 9.3 算子（kill test 阶段，零推理，只用已有 maps 与分数）

- **检测器 = 官方 AnomalyDINO top-1%（Part 2）**。C 是诊断，不是检测器。
- 每类阈值 `τ_c` = 该类**正常测试分数**的 95 分位；`IQR_c` 同分布。
  **仅 kill test 分析用**；正式实验必须改用校准集（`splits/calib_indices.json`）。
- **FN 标签**：`q_D < τ_c` 的异常图。
- **不确定性信号**（数值越大越可疑）：
  - `U1 = −|q_D − τ_c| / IQR_c`（平凡基线：离阈值越近越可疑）
  - `U2 = 1 − mean(top-1% S) / mean(top-1% D)`（支撑比；主信号）
  - `U3 = |q_D − q_S| / q_D`（两打分器分歧；次要报告项）
- 评估对象：每类的异常图；`AUC = roc_auc_score(FN_label, signal)`；
  汇总为六类**宏平均**。

### 9.4 判据（跑前定死）

- **主信号 = U2，且只有 U2 参与判据**；U3 仅报告，不参与。理由：U2 是机制的直接推论，
  在两个信号里取最大值又是一次隐性的多看一次（与退回 `top-1%` 同理）。
- **GO**：宏平均 `AUC(U2) ≥ 0.65` **且** `AUC(U2) ≥ AUC(U1) + 0.05`
- **STOP**：否则 → F 终止并写入决策日志；**不试**其他信号、不调 U2 的定义（邻域半径/加权）、
  不换阈值分位、不先看 1/2/4-shot 再决定。

### 9.5 不做的事

- 不把 FP 纳入 kill test 目标（正式实验再讨论复核策略）；
- 不在 dev 的其余 shot/seed 上预先探查；
- 不因结果接近临界而调整判据。

### 9.6 结果（2026-12-06，跑于预注册 commit `3fe854b` 之后）

**判定：STOP。**

| 类别 | n_bad | n_FN | AUC U1 | AUC U2 | AUC U3 |
|---|---|---|---|---|---|
| candle | 100 | 27 | 0.812 | 0.817 | 0.817 |
| capsules | 100 | 17 | 0.946 | 0.653 | 0.653 |
| cashew | 100 | 18 | 0.890 | 0.658 | 0.658 |
| chewinggum | 100 | 4 | 0.979 | 0.979 | 0.979 |
| fryum | 100 | 10 | 0.953 | 0.666 | 0.666 |
| pipe_fryum | 100 | 24 | 0.729 | **0.565** | 0.565 |
| **宏平均** | — | — | **0.885** | **0.723** | 0.723 |

判据：`AUC(U2) ≥ 0.65` ✅（0.723），但 `≥ AUC(U1)+0.05`（0.935）❌ → **STOP**。按 §9.4，不试其他信号、不改定义。

**两个必须记录的观察：**

1. **U2 与 U3 是同一个信号。** 因为平滑只降不升（`q_S ≤ q_D`），
   `U3 = |q_D−q_S|/q_D = 1 − q_S/q_D = U2`，六类逐行相同。预注册里把主信号限定为 U2 的决定因此是对的。
2. **最需要它的类别上完全无效**：pipe_fryum 有 24 张 FN（六类最多），U2 = 0.565。

**设计缺陷（记录，但不用于翻案）**：FN 的定义是 `q_D < τ_c`，而 U1 = `−|q_D−τ|/IQR`，
**U1 是检测器分数的函数、被测标签也是同一分数的截断**，因此 U1 不是公平的"平凡基线"，
"比 U1 高 0.05" 这条对任何独立信号几乎不可达。kill test 设计在这一点上不公平。
若将来重开 F，基线必须换成不依赖 `q_D` 的量（例如基于校准集的风险估计）。

按 §9.4 与主计划 §4.2，F **终止**，不回头。

---

## 10. 冻结清单与 held-out 预注册（2026-12-06，跑之前单独提交）

> 对应 `QA/part3/PART3_MASTER_PLAN.md` §3.3 与 §5。**本节在任何 held-out 运行之前提交。**

### 10.1 被冻结的方法

```
q = mean( top-1%( 3x3mean(D) ) )        # 即候选 C 的最终形态
```

| 项 | 冻结值 |
|---|---|
| 算子 | `S = uniform_filter(D, size=3, mode='nearest')`，`q = mean(top-1%(S))` |
| 超参 | `pool=3`, `pct=1.0`, `resolution=448`, `dinov2_vits14`, `preprocess=agnostic`, `k_neighbors=1`, `faiss_on_cpu` |
| 参考图 | `ref_pool[seed·n:(seed+1)·n]`，前 20 张正常图作校准保留（`PART2_N_CALIB=20`） |
| shots / seeds | **1 / 2 / 4 / 8** × **0 / 1 / 2** |
| 评测 | image AUROC，逐类 + 六类等权均值；**不使用阈值**（因此 held-out 不做 FN/FP 计数） |
| 代码版本 | commit `556d72d`；`spatial_support_score.py` `0c9f66db…`、`run_shots.sh` `5be33853…`、`launch.py` `2644c14f…`、`run_anomalydino.py` `17be5b8a…`、`detection.py` `db4b3e00…` |

### 10.2 held-out 数据

`macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4`（VisA 剩下 6 类），**本项目此前从未在其上运行任何方法**。
原始数据来自共享盘 `/data/disk1/shared/aiaa3201/project2_anomaly/VisA`，按同一 `1cls.csv` 转换。

### 10.3 逐类预测（写死；依据**领域常识**，未查看任何 held-out 图像或 GT）

| 类别 | 预测符号 | 预测幅度 | 理由 |
|---|---|---|---|
| macaroni1 | 0 或 + | 0 ~ +1.0 | 意面缺陷多为裂纹/缺料，成片 |
| macaroni2 | 0 或 + | 0 ~ +1.0 | 同上 |
| pcb1 | 0 或 − | −1.0 ~ 0 | PCB 缺陷（缺铜/短路/划伤）只占 1–3 个 patch，平滑稀释 |
| pcb2 | 0 或 − | −1.0 ~ 0 | 同上 |
| pcb3 | 0 或 − | −1.0 ~ 0 | 同上 |
| pcb4 | 0 或 − | −1.0 ~ 0 | 同上 |
| **总体（六类均值）** | **0 或 −** | **−0.5 ~ +0.3** | 4 个 PCB 拖累 |

### 10.4 判据与失败处理

- **机制边界**：六类中 ≥5 类符号命中 = 预测得到支持；≤3 类 = 预测失败（照报）。
- **成功/失败之后**：不回改方法、不剔除类别、不换 seed、不调 `pool`/`pct`。
- held-out 无论结果如何**只用这一次**。

### 10.5 不做的事

在 held-out 上比较第二个方法、用它调阈值/超参、用它的 GT 挑选定性案例（如需要，须在 10.3 提交之后）、
因某类结果差而删除该类。

### 10.6 修正案：按缺陷面积分层为主检验（2026-12-06，分析之前）

**为什么修正**：§10.3 的六类符号只能回答"方法能否跨类别迁移"，且每个符号都是基于领域常识的粗推断；
它无法回答机制问题——"Δ 是否随缺陷尺寸增大而增大"。后者才是本方法的核心主张（§2.1、§3.3）。

**新主检验**：把 held-out 的异常图按 GT 面积分层，逐层比较 official 与 support 的 image AUROC。

#### 定义（写死）

| 项 | 定义 |
|---|---|
| 面积 | GT mask resize 到 patch 网格（`INTER_AREA`），覆盖度 ≥ 0.2 的格子数；**空 GT 的图剔除并计数** |
| 分层 | 全部异常图按面积分 **4 个四分位**（Q1 最小 … Q4 最大），层边界在**全部类别合并**后确定 |
| 层内 AUROC | 对每个类别 c 与层 s：正样本 = c 中落在 s 的异常图（**≥5 张才计入**，否则跳过并报告），负样本 = c 的**全部**正常图 |
| 汇总 | `Δ_s` = 层 s 中可用类别上的**等权（宏）平均**；seeds 0/1/2 先平均 |
| 主指标 | **8-shot**；1/2/4 shot 为次要（同法计算） |

#### 判据（写死）

- **主统计量**：`ΔQ4 − ΔQ1`，预测 **> 0**
- **区间**：分层配对 bootstrap（B=10000）：每个 (类别, 层) 内对异常图重采样、每个类别内对正常图重采样，
  同一重采样同时喂给两个打分器
- **单调性**：四层 Δ 对面积中位数的 Spearman ρ，预测 **> 0**
- **支持**：`ΔQ4 − ΔQ1 > 0` **且** 95% CI 不含 0
- **不支持**：否则照报；**不**改层数、**不**改分位、**不**剔除类别、**不**换 shot

#### 必须一并报告的事实

1. **各层的类别构成**——若某层被单一类别占满，"面积效应"可能只是"类别效应"；
2. 每类内部的面积分布（若有类别内部跨度足够，另做类内"大 vs 小"分半作为纯类内证据）；
3. 每个 (类别, 层) 的正样本数与是否被跳过。

#### 与 §10.3 的关系

六类符号预测**降为次要**（回答迁移性），面积分层**升为主检验**（回答机制）。两者都报，不做择优。

### 10.6 撤回（2026-12-06）

§10.6 的面积分层检验**撤回**，原始文本保留在 `cc4cc49` 可查。

**理由（在 dev 预检中就发现，与 held-out 无关）**：

1. **天花板效应**：Q4 层里 chewinggum / fryum / pipe_fryum / cashew 四个类别的
   官方与支撑 AUROC **均为 1.0000**，Δ 被结构性地钉死为 0——而假设恰恰预测 Q4 收益最大，
   该层对假设的检验**没有分辨力**；
2. 在未被天花板吃掉的 Q1–Q3 区间内，dev 上的 Δ **并不随面积上升**
   （Q1 −0.0027、Q2 +0.0056、Q3 +0.0048、Q4 −0.0007；ΔQ4−ΔQ1 = +0.0020，CI 跨 0，p=0.71）。

结论：**缺陷面积不是驱动因素**。这一条作为负结果写入报告（"我们检验并放弃了面积假说"），
不再作为 held-out 主检验。

### 10.7 held-out 主检验（修订）：逐类符号预测（2026-12-06）

#### 先验来源

AnomalyDINO 补充材料 **Table 7**（VisA 逐类 image AUROC，**672 px**）。
我们的运行是 **448 px**，故这些数值只用于判断**相对难度与 headroom**，不用于绝对值对齐。

| 类别 | 1-shot | 8-shot | 备注 |
|---|---|---|---|
| macaroni1 | 87.5 ±1.1 | 90.1 ±1.7 | |
| macaroni2 | 62.2 ±4.3 | 74.9 ±0.4 | 全表最难，headroom 最大 |
| pcb1 | 91.5 ±2.0 | 95.5 ±0.5 | |
| pcb2 | 84.8 ±1.2 | 92.6 ±0.3 | |
| pcb3 | 84.9 ±3.3 | 95.6 ±0.2 | |
| pcb4 | 79.9 ±13.7 | 98.0 ±0.3 | 1-shot 方差爆炸 |

#### 预测（写死）

| 类别 | 符号 | 幅度 | 依据（缺陷类型 + 结构） | 置信 |
|---|---|---|---|---|
| pcb1 | − | −0.6 ~ 0 | melt/scratch/bent 为小区域；正常元件/焊点成片 | 中高 |
| pcb2 | − | −0.6 ~ 0 | 同上 | 中高 |
| pcb3 | − | −0.6 ~ 0 | 同上；8-shot 已 95.6 | 中高 |
| pcb4 | − | −0.6 ~ 0 | burnt/dirt/scratch 等小缺陷；8-shot 已 98.0，饱和 | 高 |
| macaroni1 | − | −0.6 ~ 0 | 以 small chip / small cracks / scratches / colour spot 为主 | 中 |
| macaroni2 | −（低置信） | −0.6 ~ +0.5 | 仍以 small 为主，但 headroom 最大，可能翻正 | 低 |
| **总体** | **−** | **−0.5 ~ −0.05** | 等权；macaroni2 需 > +1.7 才能把总体翻正 | 中 |

**推理**：本方法的收益来自"top-1% 名额被孤立峰占据"的情形（§2.1）。上述缺陷均为**小而局部**的
结构异常，支撑池化会稀释其响应，故预测在 held-out 上**不涨或微跌**。

#### 判据（写死）

- **主判定只用前 5 个中高置信类别**（pcb1–4、macaroni1）：**≥4/5 符号命中** → 机制边界被支持；
  **≤2/5** → 预测失败，照报；
- **macaroni2 单独报告**，不进入主判定；
- **只押 8-shot**；1-shot 仅作描述；
- 失败后不改判据、不剔除类别、不换 shot、不调 `pool`/`pct`。

#### 说明

预测全部为负号，其信息量在于"**我们预测它不涨**"。若 held-out 确实不涨，这证明的是方法的
**适用范围边界**，而非 Part 3 取得了正向改进——报告必须这样写。
