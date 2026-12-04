# 队友上手指南（Part 2 已就绪，准备开工 Part 3）

> 面向：同组同学。目标：**30 分钟内**在你自己的机器上跑通 Part 2 的一条配置，
> 然后按第 6 节分工一起做 Part 3。

## 1. 这是什么

VisA 六类（candle, capsules, cashew, chewinggum, fryum, pipe_fryum）上复现
**AnomalyDINO**（DINOv2 ViT-S/14，448px，agnostic 预处理）：
1/2/4/8 shots × seeds 0/1/2，image AUROC + pixel AUROC + AUPRO + 推理耗时/显存。

主要结论（seed 均值）：

| shots | Image AUROC | Pixel AUROC |
|---|---|---|
| 1 | 94.6 ± 0.8 | 97.8 ± 0.1 |
| 2 | 95.3 ± 0.5 | 97.9 ± 0.1 |
| 4 | 96.1 ± 0.4 | 98.1 ± 0.0 |
| 8 | 96.6 ± 0.6 | 98.2 ± 0.0 |

最弱两类：**candle（1-shot 90.0 ± 2.6）** 和 **pipe_fryum（1-shot 92.2 ± 2.2）** —— Part 3 就打这两个。
细节都在 `PART2_RESULTS.md`（含 5 个困难样例、失败统计、误差分析）。

## 2. 目录速览

```
README.md            项目说明 + 结果表（先看这个）
PART2_RESULTS.md     完整报告：协议 / 表格 / 效率 / 分析 / 5 个失败样例
ONBOARDING_CN.md     本文件
patches/             对官方代码的 4 处改动说明（.orig 备份在 third_party 里，可 diff）
part2/launch.py      启动器（记录峰值显存 + 注入环境变量）
scripts/
  fetch.py                并行分块下载器（单连接会被 CDN 限速）
  fetch_visa_hf.py        VisA parquet 镜像下载
  convert_visa_parquet.py parquet → 官方 1cls 目录结构
  install_simple.py       替代 pip 装 wheel（本机 pip 会卡死）
  run_part2.py            跑 4 shots × 3 seeds
  eval_pixel.py           从保存的 patch map 算 pixel AUROC / AUPRO
  aggregate_part2.py      生成表格 + 效率
  plot_part2.py / make_qual_figure.py / make_failure_figure.py   出图
  verify_part2.py         自检 25 项
third_party/AnomalyDINO/  官方代码 + 补丁
results/part2_summary/    tables.md / summary.json / efficiency.json / 三张图
results_VisA/             12 组 metrics_seed=*.json、measurements、references.jsonl
```

**数据（1.3 GB）和虚拟环境（4.8 GB）不在仓库里**，按第 3 节自己下。

## 3. 30 分钟跑通

```powershell
# 3.1 环境（Windows + Python 3.11；CUDA 轮子按你的显卡选 cu128/cu124）
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
# 如果 pip 能正常用：
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install pandas scikit-learn scikit-image opencv-python-headless `
    faiss-cpu tqdm matplotlib pyyaml threadpoolctl tifffile imageio pytest pyarrow
# 如果 pip 卡住（我们这台机器就是这样）：用脚本装
.venv\Scripts\python scripts\install_simple.py numpy scipy pandas scikit-learn scikit-image `
    opencv-python-headless faiss-cpu matplotlib tifffile imageio pyyaml pytest

# 3.2 数据（官方 S3 单连接被限速到 ~0.15 MB/s，所以走 HF 镜像，676 MB，可断点续传）
.venv\Scripts\python -u scripts\fetch_visa_hf.py --out data/visa_parquet
.venv\Scripts\python -u scripts\convert_visa_parquet.py --src data/visa_parquet --out data/VisA_pytorch
# 期望输出：candle 900/100/100、capsules 542/60/100、其余 450|453|450|450 / 50 / 100

# 3.3 DINOv2 代码（权重会在第一次运行时自动下载 ~85 MB）
.venv\Scripts\python -c "import urllib.request,zipfile,io; zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip').read())).extractall('vendor')"

# 3.4 冒烟测试：candle 1-shot，约 3 分钟
.venv\Scripts\python -u scripts\run_part2.py --objects candle --shots 1 --seeds 0 --no-segm
# 应看到 AUROC (image-level) ≈ 0.90
```

## 4. 完整复现

```powershell
.venv\Scripts\python -u scripts\run_part2.py --shots 1 2 4 8 --seeds 0 1 2 --no-segm  # ~40 分钟（4060）
.venv\Scripts\python -u scripts\eval_pixel.py --shots 1 2 4 8 --seeds 0 1 2           # ~15 分钟
.venv\Scripts\python scripts\aggregate_part2.py --shots 1 2 4 8
.venv\Scripts\python scripts\verify_part2.py                                          # 25/25
```

跑完对照 `results/part2_summary/tables.md`，数值应完全一致（GPU 不同只影响速度，不影响指标）。

## 5. 我们踩过的坑（省你几小时）

1. **官方 S3 限速**：单连接 0.15 MB/s，16 线程分块能到 5 MB/s；`scripts/fetch.py` 就是干这个的，
   带 `.chunks` 断点续传状态文件。
2. **pip 会静默卡死**（连 `pip install numpy` 都不动），但 `pip install pyarrow` 又能装 —— 用
   `scripts/install_simple.py`（PyPI simple index + 自己解压 wheel）绕过。
3. **git 的 schannel 后端在本机报 `SEC_E_NO_CREDENTIALS`**，加 `-c http.sslBackend=openssl` 就好。
4. **tifffile 最新版要求 Python ≥3.12**（用了 `type X = ...` 语法），Python 3.11 要装 `2026.3.3` 或更早。
5. **NTFS 大小写不敏感**导致官方 `read_tiff` 认为 `x.tif` 和 `x.tiff` 同时存在 → 已在
   `third_party/AnomalyDINO/src/post_eval.py` 修掉（补丁 4）。
6. **显存**：448px + ViT-S/14 + batch=1 只要 ~120 MB，8 GB 显卡绰绰有余；瓶颈在 CPU 的
   PCA mask 和 faiss 搜索，所以用 `--faiss_on_cpu` + `--num_threads 8`。

## 6. Part 3 计划（一起做）

Part 2 的失败分析已经指好方向：**细缺陷（pipe_fryum 缺口、candle 边缘磕碰）+ 镜面反光（capsules）**。
候选改进（spec 的 Direction A/B，选一个做深，另一个做消融）：

| 编号 | 改进 | 预期 | 谁做 |
|---|---|---|---|
| A | **多层特征融合**：last block + 中间 block（如 9/11）L2 归一化后拼接/加权 | 提升细缺陷 pixel AUROC | 队友 |
| B | **背景抑制**：PCA mask 阈值自适应 + 形态学膨胀，把不稳定背景 patch 从 bank 里剔除 | 降低 candle 误报 | 我 |
| C | **kNN 聚合**：k=3 的均值距离替代 1-NN（顺带做消融） | 稳定 1-shot 方差 | 一起 |

**公平对比要求（spec）**：同一批参考图（`results_VisA/.../references.jsonl`）、同分辨率、同评估代码。
我们已经有 `--layer`、`--k_neighbors` 两个官方参数，A/C 可以直接跑；B 需要小改 `compute_background_mask`。

分工建议：
* 我：B + 统一评估脚本 + 报告 Method/Experiments 章节；
* 你：A + C 的跑数（用同一份 `references.jsonl`），把结果 `metrics_seed=*.json` 放进
  `results_VisA/<变体名>/`；
* 一起：消融表、失败案例图、结论。

跑变体的命令模板：

```powershell
# 方向 A：多层融合（官方 --layer 支持，负号从最后一块数）
python -u scripts/run_part2.py --shots 1 4 --seeds 0 1 2 --no-segm --tag layers911 `
    --extra-args "--layer 9 11"
# 需要给 run_part2.py 加 --extra-args 透传（我可以先加好）
```

## 7. 提交规矩

* 分支 + PR，不直接推 `main`；
* 不要提交 `data/`、`.venv/`、`wheels/`、`results_VisA/**/anomaly_maps|*.npy|*.tiff`；
* 仓库应保持 ~8 MB；`git status` 干净再提交；
* 提交前跑 `python scripts/verify_part2.py`。
