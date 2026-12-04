# Part 2 速览（给同伴）

## 一句话

用官方 **AnomalyDINO**（DINOv2 ViT-S/14，448 px，agnostic 预处理）在 VisA 六类上做 1/2/4/8-shot 复现，
参考图和你们 `splits/` 里的**完全一致**，pixel 指标按你们 `src/common/eval.py` 的 native(≤1024) 协议复算过。

## 和 Part 1 放在一起看

| 方法 | image AUROC | pixel AUROC | 说明 |
|---|---|---|---|
| template difference（Part 1） | 0.5665 ± 0.0669 | 0.8011 ± 0.0893 | 1/2/4/8-shot，72 runs |
| conv. autoencoder（可选扩展） | 0.8346 ± 0.0638 | 0.7410 ± 0.2132 | 全量 normal 训练集，非 few-shot |
| SSM（自监督掩码，Part 1 最终版） | 0.8608 ± 0.0554 | 0.7577 ± 0.2750 | 全量 normal 训练集，非 few-shot |
| **AnomalyDINO 1-shot** | **0.946 ± 0.008** | **0.978 ± 0.001** | 1 张参考图 |
| AnomalyDINO 2-shot | 0.953 ± 0.005 | 0.979 ± 0.001 | |
| AnomalyDINO 4-shot | 0.961 ± 0.004 | 0.981 ± 0.000 | |
| **AnomalyDINO 8-shot** | **0.966 ± 0.006** | **0.982 ± 0.000** | |

结论：即使在 1-shot 下，冻结的 DINOv2 patch 特征 + 最近邻距离也比模板差分高约 **38 个点**的 image AUROC，
比全量训练的 AE 高约 **11 个点**；8-shot 再涨 2 个点后饱和。

## 协议一致性（已逐项核对，不是“大概一样”）

| 项目 | 核对结果 |
|---|---|
| 参考图（72 组 = 6 类 × 4 shots × 3 seeds） | 与 `splits/refs_shot*_seed*.json` **72/72 完全相同** |
| 校准图（前 20 张 / 类） | 与 `splits/calib_indices.json` **6/6 完全相同**，且从未被选作参考 |
| image AUROC | 用官方评估代码与 `src/common/eval.py` 复算，**12 个配置的均值逐位相同** |
| pixel AUROC | 用你们的 native(≤1024) 协议复算，**同样逐位相同**（`scripts/eval_shared.py`，结果在 `metrics_shared_seed=*.json`） |
| 阈值 | 不参与 AUROC；demo 用校准图 95 分位，未用测试标签 |

## 最弱的两类（Part 3 的靶子）

* **candle**：1-shot 90.0 ± 2.6，失败集中在边缘/底部磕碰，PCA 前景 mask 把边沿切掉。
* **pipe_fryum**：1-shot 92.2 ± 2.2，缺陷是细裂纹，32×32 的 patch 网格（14 px 步长）分辨不出来。

具体 5 个失败样例（3 漏检 + 2 误报）在 `PART2_RESULTS.md` 的 “Five difficult examples”，
以及 `results/part2_summary/fig_failures.png`。

## 想自己跑

见 `ONBOARDING_CN.md`（30 分钟）。要点：

* 如果服务器上已有 VisA，跳过下载，直接 `--data-root /data/disk1/shared/aiaa3201/project2_anomaly/VisA_pytorch/1cls`；
* 只跑一条配置验证环境：`python scripts/run_part2.py --objects candle --shots 1 --seeds 0 --no-segm`（约 3 分钟）；
* 全量：`run_part2.py` → `eval_pixel.py` → `aggregate_part2.py` → `verify_part2.py`（25 项自检）。

## 文件在哪

| 想知道什么 | 看哪个文件 |
|---|---|
| 完整结果、表格、效率、分析 | `PART2_RESULTS.md` |
| 每个数字的原始证据 | `results_VisA/.../metrics_seed=*.json`、`measurements_seed=*.csv` |
| 用了哪些参考图 | `results_VisA/dinov2_vits14_448/references.jsonl` |
| 改过官方代码哪几行 | `patches/MODIFICATIONS.md`（`.orig` 可 `diff -u`） |
| 图的源数据 | `results/part2_summary/summary.json`、`tables.md`、`efficiency.json` |
