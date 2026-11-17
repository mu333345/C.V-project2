# Part 1 — Classical baseline: template difference

Draft for the CVPR report. Numbers come from `results/baseline_template/` on the
course server (`primary` = translation-aligned, `noalign` = alignment ablation).

## 1. Method

Given `k ∈ {1,2,4,8}` normal reference images and a test image, we build the
simplest possible "normal-only" inspection system.

1. **References** are the frozen reference sets of `splits/refs_shot{k}_seed{s}.json`.
   They are a deterministic slice of the sorted normal-training list *after*
   removing the first 20 images, which are reserved for threshold calibration.
2. **Resize** every image to 448×448, matching the resolution of the Part 2
   backbone so that all methods see the same input.
3. **Alignment (optional, as the brief allows).** The reference is translated by
   the dominant shift estimated with phase correlation
   (`cv2.phaseCorrelate` on a Hann-windowed grayscale image). We prefer it over
   ECC because a euclidean ECC on this data diverges — it moves 93 % of the
   pixels and degrades every metric.
4. **Difference map.** Against every reference `r` we compute the absolute
   grayscale difference `|I_t − I_r|` and aggregate over references with a
   pixel-wise **min**, i.e. "the closest template". The map is smoothed with a
   Gaussian (σ = 3).
5. **Image score** = the maximum of the smoothed map. A small defect is a single
   peak; averaging the top-k % of the map dilutes it (see the ablation).
   No per-image rescaling is applied, so scores stay comparable across images.
6. **OK/NG threshold** = 95th percentile of the scores of the 20 calibration
   images; the threshold is only used for the demo, never inside AUROC.

## 2. Setup

* **Data.** VisA `1cls` split restricted to the six required categories
  (candle, capsules, cashew, chewinggum, fryum, pipe_fryum):
  960 test images (200 / 160 / 150 / 150 / 150 / 150) and 3 245 normal training
  images in total.
* **Protocol.** shots 1/2/4/8 × seeds 0/1/2 × six categories = 72 runs; every run
  is scored by `src/common/eval.py`, the same code Part 2 and Part 3 use.
* **Metrics.** image AUROC (main), pixel AUROC on a fixed 448×448 evaluation grid
  including the all-zero masks of normal test images.
* **Runtime.** 5–10 ms per image (CPU, one core) without alignment, ~20–55 ms
  with phase-correlation alignment.

## 3. Results

| refs | image AUROC | pixel AUROC |
|---|---|---|
| 1 | 0.5552 ± 0.0819 | 0.7795 ± 0.0900 |
| 2 | 0.5633 ± 0.0742 | 0.8025 ± 0.0838 |
| 4 | 0.5665 ± 0.0606 | 0.8081 ± 0.0921 |
| 8 | 0.5809 ± 0.0496 | 0.8120 ± 0.0960 |
| **all** | **0.5665 ± 0.0669** | **0.8005 ± 0.0896** |

Per category (image AUROC, mean over three seeds):

| category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 0.5804 | 0.6276 | 0.6339 | 0.6374 |
| capsules | 0.4890 | 0.4997 | 0.5007 | 0.5447 |
| cashew | 0.6531 | 0.6481 | 0.5967 | 0.6032 |
| chewinggum | 0.4619 | 0.4963 | 0.5325 | 0.5781 |
| fryum | 0.5815 | 0.5634 | 0.5831 | 0.5861 |
| pipe_fryum | 0.5655 | 0.5447 | 0.5517 | 0.5361 |

## 4. Analysis

### 4.1 Pixel localisation works far better than image decisions

Pixel AUROC is ≈ 0.80 while image AUROC is ≈ 0.57. The difference map does put
the highest responses on defects, but the *decision* aggregates the map over the
whole image, where pose, layout and shading changes dominate. This is the
central weakness of a pixel-wise template model.

### 4.2 The baseline is dominated by the choice of references

Within a single (category, shot) cell the three seeds differ by up to 0.25 AUROC
(e.g. candle 4-shot: 0.46 / 0.71 / 0.67). Adding references helps on average
(0.555 → 0.581) but does not stabilise the result; the per-shot standard
deviation only drops from 0.082 to 0.050.

### 4.3 Where it fails — four failure modes

| mode | example | what the map reacts to |
|---|---|---|
| illumination / shading | `cases/candle_FP1_0011.png` | the specular crescent on every candle, not a defect |
| pose & layout | `cases/capsules_FP1_552.png` | a capsule at a different position in the scatter |
| scale / perspective | `cases/chewinggum_FP1_013.png` | the left edge of an object rendered slightly larger |
| sub-visual defects | `cases/candle_FN1_043.png` | the annotated defect is a few pixels, below the shading noise |

The first three are *false positives on normal images*; they push normal scores
up and destroy the image-level ranking even though the pixel-level ranking is
still reasonable.

### 4.4 Diagnostic: the bottleneck is the train→test domain gap

Re-running the same pipeline with references taken from the **test** normal
images raises the candle 8-shot image AUROC from 0.55 to 0.78. The template
model is therefore not broken — it is defeated by the appearance gap between the
normal training references and the test sessions. This is precisely the gap that
frozen semantic features (Part 2) are expected to absorb, and it is the reason
Part 3 improves the feature-based method rather than this baseline.

### 4.5 Ablation: translation alignment

| variant | image AUROC | pixel AUROC |
|---|---|---|
| no alignment | 0.5487 ± 0.0887 | 0.7970 ± 0.0952 |
| phase-correlation alignment | **0.5665 ± 0.0669** | 0.8005 ± 0.0896 |

Alignment buys +0.018 image AUROC and, more importantly, cuts the seed variance
by a quarter. The gain is concentrated in the low-shot regime and in categories
with strong lateral pose variation (cashew: 0.54 → 0.65 at 1 shot); with eight
references the min-over-references aggregation already finds a well-matched
template, so alignment becomes redundant and occasionally harmful (candle
8-shot: 0.652 → 0.637).

### 4.6 Ablation: difference operator, aggregation, smoothing, scoring rule

All rows use the aligned template, shots {1, 8}, three seeds and all six
categories (36 runs per row).

| variant | image AUROC | pixel AUROC |
|---|---|---|
| **full method** (abs-gray, min, σ=3, max) | 0.5681 | 0.7958 |
| no alignment | 0.5564 | 0.7939 |
| mean instead of min | 0.5688 | **0.8073** |
| no smoothing (σ=0) | **0.5791** | 0.7449 |
| gradient difference | **0.5892** | 0.6607 |
| SSIM difference | 0.5802 | 0.6480 |
| top-0.1 % instead of max | 0.5728 | 0.7958 |

Two readings:

* The aggregation and scoring choices are cheap and mostly neutral — averaging
  the references is a free +0.011 on pixel AUROC, and `max` beats a percentile
  average on the image level, as expected for point-like defects.
* Every change that improves the **image** decision (gradients, SSIM, removing
  the smoothing) costs 5–15 points of **pixel** AUROC. Smoothing and intensity
  differencing keep the response centred on the defect region, while edge-based
  responses concentrate on object boundaries — the very structures that change
  with pose. The tension between "decide well" and "localise well" is intrinsic
  to a pixel-wise template and is not resolvable by tuning it; it requires a
  representation that separates appearance from geometry, i.e. Part 2.

## 5. Optional extension — convolutional autoencoder

The brief offers a second, optional Part 1 baseline: train a compact
autoencoder on normal images and use the reconstruction error as the anomaly
map. Following the brief this is **not** a few-shot comparison, and we report
the training-set size explicitly.

**Setup.** One network per category, trained only on the normal training images
with the 20 calibration images removed: candle 880, capsules 522, cashew 430,
chewinggum 433, fryum 430, pipe_fryum 430. Architecture: four stride-2 conv
blocks (32/64/128/256 channels) and a mirrored decoder, input 256×256, L1 loss,
Adam with cosine schedule, batch 16, 60 epochs, seed 0. The anomaly map is the
channel-averaged absolute residual `|x − x̂|`, resized by the shared evaluator
to the same 448×448 grid as every other method.

| variant | image AUROC | pixel AUROC |
|---|---|---|
| template baseline (headline) | 0.5665 ± 0.0669 | 0.8005 ± 0.0896 |
| AE, 30 epochs, score = max | 0.7108 ± 0.0720 | 0.7194 ± 0.2134 |
| AE, 60 epochs, score = max | 0.7316 ± 0.0707 | 0.7405 ± 0.2132 |
| AE, 60 epochs, score = top-0.01 % | 0.7860 ± 0.0709 | 0.7405 |
| AE, 60 epochs, score = top-0.1 % | 0.8250 ± 0.0835 | 0.7405 ± 0.2132 |
| AE, 60 epochs, score = top-1 % | **0.8346 ± 0.0638** | 0.7405 ± 0.2132 |

Per category with the best variant (top-1 %): candle 0.7600, capsules 0.7792,
cashew 0.9054, chewinggum 0.8744, fryum 0.8940, pipe_fryum 0.7944.

**What it shows.**

1. *Learning normal appearance beats copying a template.* +0.26 image AUROC over
   the template baseline on the identical data and evaluation code — even though
   the AE is a small, heavily under-parameterised network trained from scratch.
   This is a strong argument for the direction taken in Part 2 (learned
   representations), before any foundation model is involved.
2. *The scoring rule matters more here than for the template.* `max` is noisy for
   a reconstruction residual: averaging the top 1 % of the map adds +0.10 over
   `max` (0.7316 → 0.8346). The template baseline, by contrast, preferred `max`
   — the two methods have opposite peak statistics, so the scoring rule must be
   chosen per method and reported.
3. *Localisation does not improve with the learned model.* Pixel AUROC stays
   below the template (0.74 vs 0.80) and has a much larger spread (±0.21). On
   **cashew** it collapses below chance (0.32): the residual is dominated by the
   textured cloth background, so background pixels receive higher errors than
   the smooth defect region. This is a systematic reconstruction-AE failure, not
   noise, and it is the same "decide well vs localise well" tension observed in
   §4.6.

**Caveat.** The AE sees 430–880 normal images per category, so it must not be
compared head-to-head with the 1/2/4/8-shot columns; it is reported as a
separate reference point that quantifies how much a learned model buys over an
unsupervised template.

## 6. What this baseline teaches

1. A pixel-wise template is **not** insufficient in *localisation* — pixel AUROC
   0.80 is respectable — it is insufficient in *decision making*.
2. The failure is invariance: pose, layout, scale and illumination are all
   treated as defects.
3. The baseline is extremely sensitive to reference choice, which makes the
   "few-shot" setting inherently unstable for this family of methods.

These three observations motivate Part 2 (frozen DINOv2 features provide
invariance without any training) and constrain Part 3 (an improvement must fix a
failure that survives the feature change, e.g. coarse patch resolution).
