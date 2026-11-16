# AIAA 3201 — Project 2: Few-Shot Industrial Visual Anomaly Detection

Course: *Introduction to Computer Vision* (AIAA 3201).
Task: given a handful of defect-free reference images of a product, decide whether
a test image is OK or NG and localise the defect.

| part | method | status |
|---|---|---|
| Part 1 | template difference (classical baseline) | ✅ done |
| Part 1 (optional) | convolutional autoencoder | ✅ done |
| Part 2 | AnomalyDINO (DINOv2 patch features + kNN) | in progress |
| Part 3 | one improvement over AnomalyDINO | planned |

## Results so far (VisA, six categories, seeds 0/1/2)

| method | image AUROC | pixel AUROC | setting |
|---|---|---|---|
| template difference | 0.5665 ± 0.0669 | 0.8005 ± 0.0896 | 1/2/4/8-shot, 72 runs |
| conv. autoencoder (top-1% score) | 0.8346 ± 0.0638 | 0.7405 ± 0.2132 | full normal training set |

The autoencoder is *not* a few-shot method — it is trained on 430–880 normal
images per category (see `src/baseline_ae/run.py`). It is reported as a separate
reference point.

The template baseline is a real baseline, not a strawman: pixel AUROC 0.80 shows
the difference map localises defects, while the image-level decision collapses
(0.57) because pose, layout, scale and illumination changes dominate the
response. `report/part1_draft.md` analyses this in detail, with 24 failure-case
panels in `report/assets/cases/`.

## Protocol — shared by every method

All methods must use exactly these artifacts, otherwise the numbers are not
comparable:

- **six VisA categories**: candle, capsules, cashew, chewinggum, fryum, pipe_fryum
- **frozen reference sets**: `splits/refs_shot{1,2,4,8}_seed{0,1,2}.json`
- **frozen calibration images**: `splits/calib_indices.json` (first 20 sorted
  normal training files per category; never used as references)
- **one evaluation module**: `src/common/eval.py`
  - image AUROC per category, unweighted mean over categories
  - pixel AUROC on a fixed 448×448 grid, all test images including the all-zero
    masks of normal images
  - OK/NG threshold = 95th percentile of the calibration scores
  - scores are never rescaled per test image

Note: the official AnomalyDINO sampler is
`list_images(train/good)[seed*n : (seed+1)*n]` and does **not** exclude the
20 calibration images. Part 2 must read `splits/` instead, so that all methods
see identical references.

## Repository layout

```
src/common/            visa.py (data access) + eval.py (metrics)   <- shared
src/baseline_template/ Part 1: template difference
src/baseline_ae/       Part 1 optional: convolutional autoencoder
scripts/               prepare_visa.py, make_splits.py, export_assets.py,
                       run_sweep.sh, run_sweep2.sh, diagnostics
splits/                frozen references + calibration indices
results/               one json per (method, category, shot, seed) + summaries
report/                part1_draft.md, tables, curves, failure-case panels
```

## Setup

```bash
conda create -p ~/aiaa3201/envs/p2 python=3.11 -y --override-channels -c conda-forge
~/aiaa3201/envs/p2/bin/pip install -r requirements.txt
# optional extension only:
~/aiaa3201/envs/p2/bin/pip install torch==2.6.0   # cu124 wheels, works with driver 570
```

`torch>=2.7` ships CUDA 13 wheels that need driver ≥ 580; on the course server
(driver 570) pin `torch==2.6.0`.

## Data preparation

The course data is read-only and lives on the GPU server. Only symlinks are
created in the home directory (~20 MB instead of ~0.9 GB):

```bash
PY=~/aiaa3201/envs/p2/bin/python
$PY scripts/prepare_visa.py \
    --visa-root /data/disk1/shared/aiaa3201/project2_anomaly/VisA \
    --out-root  ~/aiaa3201/data/VisA_pytorch/1cls
$PY scripts/make_splits.py \
    --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
    --out-dir   ./splits
```

## Reproducing Part 1

```bash
$PY -m src.baseline_template.run \
    --data-root ~/aiaa3201/data/VisA_pytorch/1cls --splits ./splits \
    --out ./results/baseline_template --tag primary --align shift --score max
```

All 72 runs plus ablations: `bash scripts/run_sweep2.sh` (≈45 min on one CPU core
of the shared server). Re-running any single configuration reproduces its json
bit-for-bit (verified).

Ablations (one flag change each):

```bash
--align none            # no alignment
--agg mean              # average template instead of nearest template
--metric ssim|grad      # difference operator
--blur-sigma 0          # no smoothing
--score topk --topk 0.1 # percentile mean instead of the max
```

Optional extension (needs PyTorch):

```bash
$PY -m src.baseline_ae.run --mode train --epochs 60 --device cuda \
    --weights ~/aiaa3201/weights/ae60
$PY -m src.baseline_ae.run --mode eval --device cuda \
    --weights ~/aiaa3201/weights/ae60 --score topk --topk 1.0 --tag ae60_top1
```

Report assets (tables, curves, failure panels): `$PY scripts/export_assets.py`.

## Environment notes

- conda `envs/` under `/opt/miniconda3` is not writable — create the environment
  with `-p <your home>`.
- The server cannot reach huggingface.co; use `HF_ENDPOINT=https://hf-mirror.com`
  for DINOv2 weights (needed by Part 2).
- Long jobs must be started with `nohup ... < /dev/null &` — plain SSH sessions
  get dropped on this host.
