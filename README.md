# AIAA 3201 — Project 2: Few-Shot Industrial Visual Anomaly Detection

Course: *Introduction to Computer Vision* (AIAA 3201).
Task: given a handful of defect-free reference images of a product, decide whether
a test image is OK or NG and localise the defect.

| part | method | status |
|---|---|---|
| Part 1 | template difference (classical baseline) | ✅ done |
| Part 1 (optional) | convolutional autoencoder | ✅ done |
| Part 2 | AnomalyDINO (DINOv2 patch features + kNN) | ✅ done (1/2/4/8-shot, seeds 0-2) |
| Part 3 | one improvement: spatial-support image score | ✅ done (1/2/4/8-shot, seeds 0-2; report: `report/part3_results.md`) |

## Results so far (VisA, six categories, seeds 0/1/2)

| method | image AUROC | pixel AUROC | setting |
|---|---|---|---|
| template difference | 0.5665 ± 0.0669 | 0.8011 ± 0.0893 | 1/2/4/8-shot, 72 runs |
| conv. autoencoder (top-1% score) | 0.8346 ± 0.0638 | 0.7410 ± 0.2132 | full normal training set |
| SSM, self-supervised masking | 0.8608 ± 0.0554 | 0.7577 ± 0.2750 | full normal training set |
| AnomalyDINO, 1-shot | 0.9461 ± 0.0081 | 0.9776 ± 0.0006 | 1 reference image |
| **AnomalyDINO, 8-shot** | **0.9662 ± 0.0056** | **0.9820 ± 0.0002** | 8 reference images |
| **+ spatial-support score (Part 3), 8-shot** | **0.9696 ± 0.0059** | 0.9820 (unchanged) | same maps, different aggregation |

The autoencoder is *not* a few-shot method — it is trained on 430–880 normal
images per category (see `src/baseline_ae/run.py`). It is reported as a separate
reference point.

**About the Part 3 row, stated plainly.** The support score raises the six-category
mean by +0.0038, which a paired image-level bootstrap puts at **p = 0.13 — not
significant**. The gain is concentrated: candle +2.43 (p < 0.001, where the official
score's top-1 % slots are stolen by specular peaks), while chewinggum, fryum and
pipe_fryum lose 0.4–0.6 points; dropping candle leaves a net effect of about zero.
Pixel AUROC is unchanged by construction (the anomaly maps are untouched), so it is
reported as identical rather than re-measured. (The support-score numbers are computed
on the raw 32×35 patch grid; the official rows above score the upsampled map, which
shifts them by ≤ 0.0008. See `report/part3_results.md` §3.2.) Two follow-up directions were tested
and rejected — decoupling selection from scoring, and using the support statistic as
an abstention signal — and one hypothesis (defect area) was tested and failed.
`report/part3_results.md` gives the full account, including what we could not explain.

The template baseline is a real baseline, not a strawman: pixel AUROC 0.80 shows
the difference map localises defects, while the image-level decision collapses
(0.57) because pose, layout, scale and illumination changes dominate the
response. `report/part1_draft.md` analyses this in detail, with 24 failure-case
panels in `report/assets/cases/`.


## Part 2 — AnomalyDINO (done)

Official AnomalyDINO (DINOv2 ViT-S/14, 448 px, agnostic preprocessing) on the same six
categories and the same frozen splits, 1/2/4/8 shots x seeds 0/1/2:

| shots | image AUROC | pixel AUROC | inference (s/img) | peak GPU |
|---|---|---|---|---|
| 1 | 0.9461 ± 0.0081 | 0.9776 ± 0.0006 | 0.098 | 121.5 MB |
| 2 | 0.9532 ± 0.0047 | 0.9792 ± 0.0007 | 0.160 | 121.5 MB |
| 4 | 0.9614 ± 0.0040 | 0.9809 ± 0.0003 | 0.212 | 121.5 MB |
| 8 | 0.9662 ± 0.0056 | 0.9820 ± 0.0002 | 0.333 | 121.5 MB |

Protocol checks (not assumptions):

* references identical to splits/refs_shot*_seed*.json — **72/72 selections match**;
* calibration images identical to splits/calib_indices.json — **6/6 categories**, never used as references;
* image AUROC recomputed with src/common/eval.py reproduces the official evaluator bit-for-bit
  (e.g. 4-shot seed 1 cashew: 92.52 = 92.52); pixel AUROC on the native(≤1024) protocol agrees within 0.05 pt;
* scores are never rescaled per test image, no test labels used for tuning.

Where it fails: candle (0.900 at 1-shot) and pipe_fryum (0.922) — thin/edge defects that a 32x32
patch grid cannot resolve; five concrete failure cases (3 missed defects, 2 false alarms) with
heatmaps in part2/PART2_RESULTS.md.

Read next: part2/TEAMMATE_NOTES.md (1-page summary for the team), part2/PART2_RESULTS.md
(full report), part2/ONBOARDING_CN.md (30-minute setup), part2/scripts/verify_part2.py (25 checks).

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


## Reproducing Part 2

`ash
cd part2
python scripts/run_part2.py --shots 1 2 4 8 --seeds 0 1 2 --no-segm   # inference + image AUROC
python scripts/eval_pixel.py --shots 1 2 4 8 --seeds 0 1 2            # pixel AUROC
python scripts/aggregate_part2.py --shots 1 2 4 8                     # tables + efficiency
python scripts/verify_part2.py                                        # 25/25 checks
`

Part 2 uses the same splits/ as Part 1 (it does not resample references), so the numbers above
are directly comparable to the template and autoencoder rows.

## Environment notes

- conda `envs/` under `/opt/miniconda3` is not writable — create the environment
  with `-p <your home>`.
- The server cannot reach huggingface.co; use `HF_ENDPOINT=https://hf-mirror.com`
  for DINOv2 weights (needed by Part 2).
- Long jobs must be started with `nohup ... < /dev/null &` — plain SSH sessions
  get dropped on this host.
