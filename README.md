# AIAA 3201 — Project 2: Few-Shot Industrial Visual Anomaly Detection

Course: *Introduction to Computer Vision* (AIAA 3201).
Task: given a handful of defect-free reference images of a product, decide whether
a test image is OK or NG and localise the defect.

| part | method | status |
|---|---|---|
| Part 1 | template difference (classical baseline) | ✅ done |
| Part 1 (optional) | convolutional autoencoder | ✅ done |
| Part 2 | AnomalyDINO (DINOv2 patch features + kNN) | ✅ done (1/2/4/8-shot, seeds 0-2) |
| Part 3 | one improvement: lightweight discriminator on synthetic defects (Direction C) | ✅ done — negative overall, reported in full in `report/part3_results.md` |

## Results so far (VisA, six categories, seeds 0/1/2)

| method | image AUROC | pixel AUROC | setting |
|---|---|---|---|
| template difference | 0.5665 ± 0.0669 | 0.8011 ± 0.0893 | 1/2/4/8-shot, 72 runs |
| conv. autoencoder (top-1% score) | 0.8346 ± 0.0638 | 0.7410 ± 0.2132 | full normal training set |
| SSM, self-supervised masking | 0.8608 ± 0.0554 | 0.7577 ± 0.2750 | full normal training set |
| AnomalyDINO, 1-shot | 0.9461 ± 0.0099 | 0.9776 ± 0.0007 | 1 reference image |
| **AnomalyDINO, 8-shot** | **0.9662 ± 0.0069** | **0.9820 ± 0.0002** | 8 reference images |
| Part 3 discriminator, 8-shot | 0.9206 ± 0.0061 | 0.8218 ± 0.0095 | same references, same protocol — 4.6 points worse on detection, 16.0 on localisation |

All standard deviations in this README are **sample std (ddof = 1)**; the AnomalyDINO
rows are over seeds 0/1/2 (n = 3), the Part 1 rows are over the 72 (shot, seed,
category) runs of that baseline (n = 72).

## Visual results

| Part 1: one failure case per category | Part 3: official map vs discriminator |
|---|---|
| ![Part 1 cases](report/cvpr/fig/fig2_part1_cases.png) | ![Part 3 cases](report/assets/part3_cases.png) |

Part 1 (left, input / ground truth / difference map): the strongest residuals sit
on highlights and edges rather than on the annotated defect, which is why the
template model localises (0.80 pixel AUROC) but cannot decide (0.57 image AUROC).

Part 3 (right): the official score puts 91 % and 55 % of its top-1 % cells on the
defect, the discriminator 36 % and 0 %. It detects, but does not localise.

![Part 2 vs shot count](report/cvpr/fig/fig3_part2_shots.png)

Part 2: six-category mean image AUROC against the number of references.

The full write-up is in [`report/cvpr/main.pdf`](report/cvpr/main.pdf)
(LaTeX sources in `report/cvpr/`).

The autoencoder is *not* a few-shot method — it is trained on 430–880 normal
images per category (see `src/baseline_ae/run.py`). It is reported as a separate
reference point.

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
| 1 | 0.9461 ± 0.0099 | 0.9776 ± 0.0007 | 0.098 | 121.5 MB |
| 2 | 0.9532 ± 0.0058 | 0.9792 ± 0.0008 | 0.160 | 121.5 MB |
| 4 | 0.9614 ± 0.0049 | 0.9809 ± 0.0003 | 0.212 | 121.5 MB |
| 8 | 0.9662 ± 0.0069 | 0.9820 ± 0.0002 | 0.333 | 121.5 MB |

The times and peak memory in this table are from an RTX 4060 Laptop (`results/part2_summary/efficiency.json`) and are the numbers behind every other Part 2 result. The paper's cost comparison does not use them: it measures both methods on the server's RTX A6000, where the official pipeline runs at 0.51 s per image (median) with 120 MB peak against the discriminator's 0.65 ms and 148 MB (`demo/timing_a6000.json`, reproducible with `demo/time_part2.py`).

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

## Part 3 — one improvement (done)

The improvement targets one measured failure mode, and it is reported as measured:
it loses. Both facts are the point of the part.

**Failure mode** (measured with training data only — synthetic defects injected into
normal training images, no test image or label read): the official score separates
strong defects (0.994), texture swaps (1.000) and thin high-contrast scratches
(0.983) from normal images, but smooth, boundary-free colour blobs score **0.503**,
i.e. chance. The hit rate says it plainer: of the eleven patches the top-1 % average
covers, 0.013–0.153 land on the blob against 0.427–0.680 on a strong defect. The
cause is in the representation, not the aggregation — the injected patch moves the
frozen DINOv2 feature by 1−cos **0.030**, against 0.588–0.718 for the other families.

**Improvement**: replace the nearest-neighbour distance with a two-layer MLP
(384-256-1, 98,817 parameters) trained on M=20 synthetic variants of *the same*
references, aggregated by the same top-1 % rule. Nothing else changes.

| shots | official AnomalyDINO | discriminator | delta |
|---|---|---|---|
| 1 | 0.9461 | 0.8188 | −0.1273 |
| 2 | 0.9532 | 0.8515 | −0.1017 |
| 4 | 0.9614 | 0.9002 | −0.0612 |
| 8 | 0.9662 | 0.9206 | −0.0455 |
| pixel (8-shot) | 0.9820 | 0.8218 ± 0.0095 | −0.1602 |

The discriminator learns its own task (patch AUC 0.768 on held-out synthetic
samples) and still loses on real data, and it loses three times more on localisation
than on detection. Two categories where it gains on image AUROC (cashew +0.65,
pipe_fryum +0.63) are the two where it loses most on pixel AUROC (−23.7, −35.6; three-seed means); a
score that ranks the image right and puts the defect in the wrong place is not a
partial success. On the probe difficulty axis the advantage exists only where the
baseline itself has no signal.

Four further directions were run and rejected (lighting suppression, colour-cue
fusion, a colour cue alone, colour cue under illumination shift); two numbers were
withdrawn because they did not survive re-implementation. Full analysis in
`report/part3_results.md`, every number traceable to a json in
`part2/results/part2_summary/`, pre-registrations in `report/part3_plan.md`.

## Protocol — shared by every method

All methods must use exactly these artifacts, otherwise the numbers are not
comparable:

- **six VisA categories**: candle, capsules, cashew, chewinggum, fryum, pipe_fryum
- **frozen reference sets**: `splits/refs_shot{1,2,4,8}_seed{0,1,2}.json`
- **frozen calibration images**: `splits/calib_indices.json` (first 20 sorted
  normal training files per category; never used as references)
- **one evaluation module**: `src/common/eval.py`
  - image AUROC per category, unweighted mean over categories
  - pixel AUROC at the masks' native resolution (capped at 1024 px on the long
    side for memory; `ANOM_EVAL_SIZE=448` reproduces the old 448 grid), all test
    images including the all-zero masks of normal images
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

**Model weights.** DINOv2 ViT-S/14 is fetched automatically by the AnomalyDINO
loader (`HF_ENDPOINT=https://hf-mirror.com` if huggingface.co is unreachable; on a
network that blocks the PyTorch hub, `part2/scripts/convert_dinov2_weights.py`
converts the HuggingFace safetensors into the official hub state dict). **No trained
weights are distributed with this repository**: the autoencoder and SSM checkpoints
used in Part 1 are produced by the training commands under *Reproducing Part 1*, and
Part 2 and Part 3 are training-free apart from the 98,817-parameter discriminator,
which is trained in under a second by the command below.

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
    --out ./results/baseline_template --tag primary_v2 --align shift --score max
```

All 72 runs plus ablations: `bash scripts/run_sweep2.sh` (≈45 min on four CPU
threads of the shared server — the sweep scripts set `OMP_NUM_THREADS=4`).

**Reproducibility, with its one qualification.** Re-running a configuration
reproduces its json bit-for-bit under the current evaluator. It does not reproduce
the files from before 2026-12-04: `src/common/eval.py` moved pixel scoring from a
448 grid to the masks' native resolution (capped at 1024 px), so
`results/baseline_template/primary` (0.8005 pixel AUROC) and `primary_v2` (0.8011)
are the same configuration under two evaluators. Tables 1–2 and the paper report
`primary_v2`; `primary` is kept only as the record of the older protocol.

Ablations (one flag change each):

```bash
--align none            # no alignment
--agg mean              # average template instead of nearest template
--metric ssim|grad      # difference operator
--blur-sigma 0          # no smoothing
--score topk --topk 0.1 # percentile mean instead of the max
```

Optional extension, and the two trained models of Part 1 (need PyTorch):

```bash
# autoencoder, trained on the full normal set of each category
$PY -m src.baseline_ae.run --mode train --epochs 60 --device cuda --weights ./weights/ae60
$PY -m src.baseline_ae.run --mode eval  --device cuda \
    --weights ./weights/ae60 --score topk --topk 1.0 --tag ae60_top1

# SSM (self-supervised masking): train, then infer
$PY -m src.ssm.train --data-root ~/aiaa3201/data/VisA_pytorch/1cls --splits ./splits \
    --out ./weights/ssm --epochs 100
$PY -m src.ssm.infer --data-root ~/aiaa3201/data/VisA_pytorch/1cls --splits ./splits \
    --weights ./weights/ssm --out ./results/ssm --tag ssm --categories candle capsules cashew chewinggum fryum pipe_fryum
```

Both write their checkpoints under `./weights/`; nothing is committed, so a fresh
clone trains them (≈30 min each on one GPU) before it can reproduce the Part 1 rows.

Report assets (tables, curves, failure panels): `$PY scripts/export_assets.py`.


## Reproducing Part 2

```bash
cd part2
python scripts/run_part2.py --shots 1 2 4 8 --seeds 0 1 2 --no-segm   # inference + image AUROC
python scripts/eval_pixel.py --shots 1 2 4 8 --seeds 0 1 2            # pixel AUROC
python scripts/aggregate_part2.py --shots 1 2 4 8                     # tables + efficiency
python scripts/verify_part2.py                                        # 25/25 checks
```

Part 2 uses the same splits/ as Part 1 (it does not resample references), so the numbers above
are directly comparable to the template and autoencoder rows.

## Reproducing Part 3

Part 3 is one improvement: a lightweight discriminator trained on synthetic defect
variants of the same references, with everything else unchanged. The failure mode it
targets is measured with training data alone — the probe protocol injects defects
into normal training images and reads no test image.

```bash
cd part2
VISA=~/aiaa3201/data/VisA_pytorch/1cls      # prepared in the section above

# main result: 4 shots x 3 seeds x 6 categories (GPU, ~1.5 h)
python scripts/synth_head.py --data-root $VISA --shots 1 2 4 8 --seeds 0 1 2

# pixel AUROC of the discriminator: save its per-patch maps, then score them
# with the same evaluator Part 2 uses
python scripts/head_maps.py --data-root $VISA maps
python scripts/head_maps.py --data-root $VISA pixel

# probe protocol: build the shadow dataset in a scratch directory, score it
# with the unmodified Part 2 method, then analyse per family
python scripts/synth_probe.py --data-root $VISA build --out probe_shadow
python -u part2/launch.py --shot 8 --seed 0 --memfile /tmp/m.json -- \
    --dataset VisA --data_root probe_shadow/1cls --model_name dinov2_vits14 \
    --resolution 448 --preprocess agnostic --shots 8 --num_seeds 1 --just_seed 0 \
    --faiss_on_cpu --no-eval_segm --eval_clf --no-save_examples --tag probe
python scripts/synth_probe.py --data-root $VISA analyze     --maps-root results_VisA/dinov2_vits14_448/8-shot_preprocess=agnostic_probe/anomaly_maps     --shadow probe_shadow

# paired bootstrap for the per-category deltas, and the qualitative figure
python scripts/paired_bootstrap_head.py
python scripts/make_part3_cases.py --data-root $VISA --out ../report/assets/part3_cases.png
```

All three scripts take `--data-root`; none of them assumes the paths of the machine
this was developed on.

The probes, the discriminator, the amplitude control and the alpha sweep are each
pre-registered in `report/part3_plan.md`; every number in
`report/part3_results.md` points at a json under `results/part2_summary/` (relative to `part2/`).

## Demo

`demo/` scores one image and returns a score, an OK/NG decision and a heatmap:

```bash
python demo/demo.py --image /path/to/094.JPG --category candle
python demo/demo.py --image ... --category candle --gt .../000.png
```

The OK/NG threshold is the 95th percentile of the 20 calibration images in
`splits/calib_indices.json`; no test image is used to set it (`demo/calib_scores.py`
reproduces `demo/thresholds.json`). The scoring core reproduces the Part 2 pipeline
to 3.5e-6 against the stored scores, so the demo and the report cannot disagree.

`demo/demo.mp4` (22 s, script-rendered, not screen-captured) walks through four
cases: a detected defect, a **missed** one, a correctly cleared normal image, and a
**false alarm**. Two of the four are failures, deliberately — see `demo/README.md`.

## Environment notes

- conda `envs/` under `/opt/miniconda3` is not writable — create the environment
  with `-p <your home>`.
- The server cannot reach huggingface.co; use `HF_ENDPOINT=https://hf-mirror.com`
  for DINOv2 weights (needed by Part 2).
- Long jobs must be started with `nohup ... < /dev/null &` — plain SSH sessions
  get dropped on this host.
