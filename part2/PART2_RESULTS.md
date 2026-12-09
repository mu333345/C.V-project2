# Part 2 — AnomalyDINO reproduction on six VisA categories

*AIAA 3201 term project, Part 2 ("SOTA reproduction: foundation features & prompt learning").
GPU: RTX 4060 Laptop (8 GB), torch 2.11.0+cu128, faiss on CPU.*

## 1. Protocol actually executed

| item | value |
|---|---|
| method | official **AnomalyDINO** (`third_party/AnomalyDINO`, `main@2026-12-02`) |
| backbone | `dinov2_vits14`, smaller edge **448** px, patch 14 → 32×32 patch grid |
| preprocessing | `agnostic` (8 rotation augmentations of references + PCA background masking) |
| categories | candle, capsules, cashew, chewinggum, fryum, pipe_fryum |
| shots | 1, 2, 4, 8 |
| seeds | 0, 1, 2 (non-overlapping reference selections) |
| calibration hold-out | first **20** normal training files per category, excluded from all reference selections |
| image score | mean of top 1 % patch distances (`mean_top1p`), no per-image rescaling, no thresholding |
| pixel map | 1-NN cosine distance, bilinear upsample, Gaussian σ=4 (official `dists2map`) |
| kNN | `faiss.IndexFlatL2` on L2-normalised features, `--faiss_on_cpu` |
| test-time refinements | 8-angle rotation augmentation of the **references**, PCA background masking of test patches; no test-image augmentation, no per-image score rescaling, no threshold tuning on test labels |

Reproduce:

```bash
python -u scripts/run_part2.py --shots 1 2 4 8 --seeds 0 1 2 --no-segm   # inference + image AUROC
python -u scripts/eval_pixel.py --shots 1 2 4 8 --seeds 0 1 2            # pixel AUROC from saved maps
python scripts/aggregate_part2.py --shots 1 2 4 8                        # tables + efficiency
python scripts/plot_part2.py                                             # figure
python scripts/make_qual_figure.py --shot 8 --seed 0                     # qualitative figure
```

The exact reference files per (category, shot, seed) and the reserved calibration files are in
`results_VisA/dinov2_vits14_448/references.jsonl`, so the Part 1 baseline and the Part 3
improvement can reuse identical references.

## 2. Results

### Image-level AUROC (%) — mean ± std over seeds 0,1,2

> **Std convention.** The ± in the Part 2 tables is the population std (ddof = 0) over the three
> seeds, i.e. the spread of the per-seed six-category means. The root README and the CVPR paper
> report the sample std (ddof = 1), which is larger by a factor √(3/2) ≈ 1.22 (e.g. 8-shot:
> ±0.0056 here vs ±0.0069 there). The means are identical; only the convention differs.

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 90.0 ± 2.6 | 91.9 ± 1.0 | 92.8 ± 0.8 | 93.5 ± 0.3 |
| capsules | 97.7 ± 0.8 | 97.7 ± 0.6 | 98.1 ± 0.6 | 98.1 ± 0.7 |
| cashew | 93.5 ± 0.5 | 93.4 ± 0.2 | 93.3 ± 1.1 | 94.6 ± 0.6 |
| chewinggum | 98.5 ± 0.4 | 98.6 ± 0.2 | 98.9 ± 0.2 | 98.9 ± 0.3 |
| fryum | 95.7 ± 1.3 | 97.0 ± 0.8 | 97.4 ± 0.8 | 98.1 ± 0.8 |
| pipe_fryum | 92.2 ± 2.2 | 93.2 ± 1.8 | 96.4 ± 1.3 | 96.5 ± 1.7 |
| **Mean** | **94.6 ± 0.8** | **95.3 ± 0.5** | **96.1 ± 0.4** | **96.6 ± 0.6** |

### Pixel-level AUROC (%) — all test images, normal images contribute all-zero masks

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 98.1 ± 0.1 | 98.3 ± 0.0 | 98.4 ± 0.0 | 98.4 ± 0.1 |
| capsules | 94.8 ± 0.2 | 95.0 ± 0.2 | 95.3 ± 0.1 | 95.6 ± 0.1 |
| cashew | 98.8 ± 0.1 | 99.1 ± 0.1 | 99.2 ± 0.1 | 99.3 ± 0.0 |
| chewinggum | 99.5 ± 0.0 | 99.5 ± 0.0 | 99.6 ± 0.0 | 99.5 ± 0.0 |
| fryum | 96.3 ± 0.1 | 96.6 ± 0.2 | 96.9 ± 0.2 | 97.2 ± 0.0 |
| pipe_fryum | 99.0 ± 0.0 | 99.0 ± 0.1 | 99.1 ± 0.0 | 99.2 ± 0.0 |
| **Mean** | **97.8 ± 0.1** | **97.9 ± 0.1** | **98.1 ± 0.0** | **98.2 ± 0.0** |

### AUPRO @ FPR ≤ 0.30 (%) — optional metric, 8-shot (three seeds)

| candle | capsules | cashew | chewinggum | fryum | pipe_fryum | **mean** |
|---|---|---|---|---|---|---|
| 96.2 ± 0.1 | 95.6 ± 0.4 | 95.7 ± 0.1 | 92.7 ± 0.2 | 93.7 ± 0.2 | 96.9 ± 0.5 | **95.1 ± 0.1** |

### Efficiency (same device, feature extraction included, faiss on CPU)

| shots | images | mean inference (s/img) | throughput (img/s) | peak GPU memory (MB) |
|---|---|---|---|---|
| 1 | 2880 | 0.098 | 10.2 | 121.5 |
| 2 | 2880 | 0.160 | 6.3 | 121.5 |
| 4 | 2880 | 0.212 | 4.7 | 121.5 |
| 8 | 2880 | 0.333 | 3.0 | 121.5 |

Memory bank construction (reference features, 8 rotations each) is excluded from the per-image
time; it is measured separately per category in `measurements_seed=*.csv` and takes 1-4 s.

![AUROC vs shots](fig_auroc_vs_shots.png)

![Qualitative](fig_qualitative.png)

### Five difficult examples (8-shot, seed 0)

Selected automatically as the three anomalous images with the smallest score/threshold ratio (missed
defects) and the two normal images with the largest ratio (false alarms), one per category.
The threshold shown is the 95th percentile of that category's **normal test** scores, used for
display only — the real demo threshold must come from the reserved calibration images.

![Failures](fig_failures.png)

| # | case | score / threshold | what goes wrong |
|---|---|---|---|
| 1 | `pipe_fryum/027.JPG` (FN) | 0.159 / 0.246 | the defect is a thin notch on the right edge, only a few patches wide; the heatmap fires on that edge but the rest of the object is stable, so the top-1 % mean stays below threshold |
| 2 | `candle/035.JPG` (FN) | 0.119 / 0.177 | GT marks a small chip at the rim of the lower-left candle. The PCA foreground mask keeps the candle tops but the rim is background-adjacent, and the 14 px grid smooths the chip into the normal rim gradient; the heatmap instead fires on specular spots on all four candles |
| 3 | `chewinggum/033.JPG` (FN) | 0.124 / 0.165 | two specks of ~10 px, below the 32×32 patch grid sampling density; the whole gum body gets an unremarkable response |
| 4 | `cashew/367.JPG` (FP) | 0.185 / 0.144 | a *normal* cashew with an unusual shading gradient on the inner curve; the 8 references do not cover this lighting, so the inner bump looks like a dent |
| 5 | `capsules/427.JPG` (FP) | 0.154 / 0.139 | a normal capsule pile with strong specular highlights and partial occlusion; highlights are far from every reference patch and produce a diffuse response |

Failure counts at a fixed 5 % false-positive operating point (8-shot, seed 0):

| | candle | capsules | cashew | chewinggum | fryum | pipe_fryum |
|---|---|---|---|---|---|---|
| missed defects (FN / 100) | 27 | 17 | 18 | 4 | 10 | 23 |
| false alarms (FP / normal) | 5 / 100 | 3 / 60 | 3 / 50 | 3 / 50 | 3 / 50 | 3 / 50 |

The ordering matches the AUROC table: chewinggum/fryum/capsules are the reliable categories, while
candle and pipe_fryum lose a quarter of the defects at this operating point — the report's Part 3
should attack exactly these two.

## 3. Analysis

**Why frozen semantic features localise unseen defects.** DINOv2 patch tokens are trained with a
self-distillation objective that makes them stable to illumination, pose and background nuisance
while remaining discriminative for material and local texture. AnomalyDINO never learns what a
defect looks like: it only stores the patch descriptors of the normal references and scores a test
patch by its cosine distance to the closest normal patch. A scratch or a dent produces a local
texture that no normal reference contains, so its nearest-neighbour distance is large even though
the defect class was never seen. The same property explains why the method needs no
task-specific training and why it degrades gracefully with one reference.

**What more references buy.** The mean image AUROC rises 94.6 → 96.6 and pixel AUROC
97.8 → 98.2 from 1 to 8 shots. The gain is largest where the normal appearance varies across
instances: candle (+3.5) and pipe_fryum (+4.3) are the categories whose single reference is a poor
cover of pose/lighting, while chewinggum (+0.4) and capsules (+0.4) are already saturated at one
shot. The variance across seeds shrinks in parallel (candle ±2.6 → ±0.3), i.e. the second and third
seeds mostly help by stabilising reference selection rather than by adding new information.

**Where coarse patch resolution fails.** At 448 px the grid is 32×32, so one token covers a
14×14 px stride and a receptive field of roughly 30-40 px. Thin scratches, small dents and
translucent reflections smaller than that are averaged with surrounding normal texture. This is
visible in the weakest pixel numbers — capsules 95.6 and fryum 97.2 vs chewinggum 99.5 — and in
the 8-shot qualitative figure, where the chewinggum heatmap bleeds over the whole object while the
candle heatmap is well localised. It also explains why the image-level score saturates earlier than
the pixel-level score: `mean_top1p` only needs a few patches to be far from the memory bank.

**Failure cases observed (not manufactured).**
1. *candle, 1-shot*: with a single reference the candles at the image border are partly masked by
   the PCA foreground mask, so their defects are scored with fewer valid patches (AUROC 90.0 ± 2.6).
2. *capsules*: specular highlights on the transparent capsules are legal appearance variation but
   are far from every normal patch, producing false-positive heatmap blobs (pixel AUROC 95.6).
3. *cashew*: the only category with two non-monotone steps (93.5 → 93.4 → 93.3 → 94.6) — extra
   references add pose/lighting variety that also raises the score of correctly oriented test
   cashews, until 8 shots cover the space well enough.
4. *pipe_fryum*: the defect is a thin crack along the pipe edge; the 14 px patch blurs it into the
   background, so the 1-NN distance separates images but not pixels (AUPRO 96.9 vs pixel 99.2).

## 4. Reproducibility notes and deviations

* **Data.** The official S3 archive is throttled to ~0.15 MB/s on this machine, so the identical
  VisA 1-class split was reconstructed from the Hugging Face parquet mirror
  (`BrachioLab/visa`, 676 MB) with `scripts/convert_visa_parquet.py`. Counts match the official
  split exactly (candle 900/100/100, capsules 542/60/100, cashew|chewinggum|fryum|pipe_fryum
  450|453|450|450 / 50 / 100, 100 masks per category).
* **Code patches.** Three minimal patches to the official code are documented in
  `patches/MODIFICATIONS.md`: six-category filter, calibration hold-out + reference manifest, local
  DINOv2 hub (no `git clone` through the sandbox TLS stack), plus a Windows-only fix in
  `read_tiff` (NTFS is case-insensitive, so `x.TIF` and `x.tiff` resolve to the same file).
* **Pixel metrics.** The official `eval_segmentation` dumps full-resolution float64 TIFFs and
  computes AUPRO + pixel AUROC + pixel F1 per category (~2 min and ~8 GB RAM per category here).
  I reproduce the *same* pixel AUROC and AUPRO from the stored patch maps with the official
  `dists2map` / `compute_pro` / `trapezoid` helpers in float32 (`scripts/eval_pixel.py`); pixel F1 is
  omitted. A control run of the official evaluator on candle 1-shot gave 98.2 px-AUROC versus 98.19
  here, i.e. the two paths agree.
* **Comparability with the paper.** The paper reports 85.6 image AUROC (1-shot) averaged over all
  twelve VisA classes, which include the much harder PCB and macaroni categories; the six
  categories required by the assignment are easier, so the absolute numbers here are higher and
  are not directly comparable to the 12-class table.
* **Audit.** `python scripts/verify_part2.py` re-checks every item of this section (references,
  12 configurations, per-category metrics, table cells vs raw metrics, efficiency fields,
  figures, patches) and currently reports 25/25 checks passed.
* **Cross-check with the course evaluator.** `scripts/eval_shared.py` re-scores the stored maps
  with the shared `src/common/eval.py` (native masks, ≤1024 px). All 12 configurations reproduce
  the official numbers **exactly** (max |difference| of the per-shot means = 0.0000 for both image
  and pixel AUROC); the per-configuration results are in `metrics_shared_seed=*.json`.

## 5. Sources used (for the report's citations)

* AnomalyDINO — Damm, Laszkiewicz, Lederer, Fischer, WACV 2025 (official code `dammsi/AnomalyDINO`).
* DINOv2 — Oquab et al., TMLR 2024 (weights `dinov2_vits14` from `dl.fbaipublicfiles.com`).
* VisA + SPot-the-Difference — Zou et al., ECCV 2022 (official 1-class split, `amazon-science/spot-diff`).
* VisA image mirror used for the download: `huggingface.co/datasets/BrachioLab/visa` (content
  verified against the official split counts; no train/test duplicates).
