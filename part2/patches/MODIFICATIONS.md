# Modifications to the official AnomalyDINO code

Everything in `third_party/AnomalyDINO` is the official code from
<https://github.com/dammsi/AnomalyDINO> (branch `main`, fetched 2026-12-02), with the
minimal changes below. Backups of the two edited files are kept as `*.py.orig`, so

```bash
cd third_party/AnomalyDINO && diff -u src/utils.py.orig src/utils.py
```

reproduces the patch. Nothing else (model, detection rule, evaluation) was touched:
`run_anomalydino.py`, `src/detection.py` scoring, `src/post_eval.py` metrics are used as published.

## 1. `src/utils.py` — six VisA categories only

The assignment restricts VisA to `candle, capsules, cashew, chewinggum, fryum, pipe_fryum`.
`get_dataset_info()` now filters its VisA object list by the env var `VISAVIEW_OBJECTS`
(comma separated), and filters the three per-object dicts accordingly.

## 2. `src/detection.py` — calibration reserve + reference manifest

The assignment reserves the **first 20 normal training files in sorted order** of each
category for demo threshold calibration and requires them to be excluded from every
reference selection. The official code picked references as
`list_images(folder)[seed*n : (seed+1)*n]` over the whole training folder.

The patched selection is

```python
calib = all_train_imgs[:PART2_N_CALIB]      # 20 by default, never used as reference
pool  = all_train_imgs[PART2_N_CALIB:]
refs  = pool[seed*n : (seed+1)*n]           # non-overlapping across seeds 0,1,2
```

This keeps the official "seed selects a contiguous slice" logic while honouring the
calibration hold-out, and makes the three seeds disjoint (up to 24 images for 8-shot).
Every selection is appended to `references.jsonl` so the baseline and any improvement
reuse exactly the same files. `PART2_N_CALIB=0` restores the official behaviour.

## 3. `src/backbones.py` — local DINOv2 hub checkout

`torch.hub.load("facebookresearch/dinov2", ...)` needs `git clone`, which fails on this
machine (schannel TLS). If `PART2_DINOV2_HUB` points to a local checkout of
`facebookresearch/dinov2` containing `hubconf.py`, the model is loaded with `source="local"`.
Weights still come from the official `dl.fbaipublicfiles.com` URL inside the hub entry point.

## 4. `src/post_eval.py` — Windows case-insensitive TIFF lookup

`read_tiff` probes `x.tif`, `x.tiff`, `x.TIF`, `x.TIFF` with `os.path.exists`. NTFS is
case-insensitive, so `x.TIF` resolves to the existing `x.tiff` and the function raised
"Found multiple files with a TIFF extension". The candidate list is now de-duplicated by
`normcase(realpath(...))`. No behaviour change on case-sensitive filesystems.

## Fidelity notes

* backbone `dinov2_vits14`, smaller edge 448, patch 14 → 32×32 patch grid;
* `--preprocess agnostic` → rotation augmentation of the references (8 angles) and
  PCA-based background masking for VisA;
* image score = mean of the top 1 % patch distances (`mean_top1p`), no test-time score rescaling;
* pixel maps = 1-NN cosine distances, bilinearly upsampled to the image and Gaussian smoothed (σ=4)
  by the official `dists2map`;
* `--faiss_on_cpu` runs only the neighbour search on CPU (the official recommendation when
  `faiss-gpu` is unavailable); feature extraction stays on the GPU.
