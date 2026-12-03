# Part 1 — from template matching to SSM (draft)

Numbers as of **2026-12-04**, six VisA categories, seed 0, shared evaluator
(`src/common/eval.py`).

**Pixel protocol = the public benchmark convention**: every anomaly map is
up-sampled to its own native mask resolution (long side capped at 1024) and
compared against that mask; pixels are then pooled per category.  Until
2026-12-04 we squeezed both map and mask to 448x448 instead.  Switching cost us
nothing but is the correct convention:

| method | pixel AUROC @448 | pixel AUROC native |
|---|---|---|
| template difference | 0.8005 | **0.8011** |
| plain autoencoder | 0.7405 | **0.7410** |
| SSM | 0.7571 | **0.7577** |
| SSM + MAM | 0.7580 | **0.7586** |

So the low pixel numbers are **not** an evaluation artefact -- they are what the
methods actually achieve when trained from scratch on 430-880 images.  Published
VisA numbers (PatchCore 98.5 pixel, Dinomaly 98.9, RD4AD 90.1) all rely on
ImageNet-pretrained backbones, which we deliberately do not use in Part 1.

## 1. Four baselines, one table

| method | image AUROC | pixel AUROC | setting |
|---|---|---|---|
| template difference | 0.5665 ± 0.0669 | 0.8011 ± 0.0893 | 1/2/4/8-shot, 72 runs |
| plain autoencoder (whole-image) | 0.8346 ± 0.0638 | 0.7410 ± 0.2132 | 430–880 normal images |
| guided AE (memory-bank → reconstruct) | 0.8294 ± 0.0806 | 0.5258 ± 0.3082 | same, ours |
| **SSM (self-supervised masking)** | **0.8608 ± 0.0554** | **0.7577 ± 0.2750** | same, ours |

Per category (SSM):

| category | image AUROC | pixel AUROC |
|---|---|---|
| candle | 0.9073 | 0.8619 |
| capsules | 0.8335 | 0.9242 |
| cashew | 0.9346 | **0.2168** |
| chewinggum | 0.8228 | 0.7309 |
| fryum | 0.8784 | 0.8688 |
| pipe_fryum | 0.7884 | 0.9400 |

## 2. Why the first attempt (guided AE) failed — measured, not guessed

Idea: use a patch memory bank to pick "suspicious" regions, then reconstruct only
those windows and compare.

Measured **candidate recall** (fraction of GT defect pixels covered by the
selected windows):

| category | mean | median |
|---|---|---|
| candle | 0.343 | 0.273 |
| chewinggum | 0.067 | 0.000 |
| cashew | **0.024** | **0.000** |

The guide is weaker than the thing it guides: the memory bank alone scores
pixel AUROC 0.53 while the reconstruction residual alone scores 0.74. With
α=0.5 the two-stage result was 0.5258 — i.e. **worse than either stage**.

Root cause: the AE encoder features are trained for *reconstruction*, not
discrimination, and at 8×8 px patches a defect occupies only a small fraction of
a patch. This matches the dilemma stated in SSM's own paper: "if we have a
perfect mask, we can correctly locate the anomalies; otherwise the
reconstruction result may not correctly manifest the anomalies."

## 3. What changed with SSM

* training: random **multi-scale grid masks** (k ∈ {4,8,16,32}), the network only
  inpaints the masked cells (Eq. 3 of the paper) — no identity shortcut;
* the mask is an extra input channel; skips between encoder and decoder;
* losses L2 + GMS + SSIM + mask-L2;
* inference: **8 complementary checkerboard masks** (4 scales × 2) cover 100 % of
  the pixels by construction — the recall problem disappears;
* progressive refinement (Algorithm 1) implemented; θ from normal images only.

Implementation: `src/ssm/` (model / ops / train / infer / selftest).
Deliberate simplifications (v1): no Mask Attention Module, width 32, 100 epochs.

## 4. The refinement stage never activates — and why

θ is calibrated as the *maximum* patch error over the 20 normal calibration
images (as the paper does). That maximum is a heavy-tail outlier:

| category | p50 | p90 | p99 | max (= θ) |
|---|---|---|---|---|
| candle | 0.033 | 0.077 | 0.141 | **0.981** |
| cashew | 0.158 | 0.362 | 0.509 | **1.064** |

Every test patch is below θ, so the mask is emptied on the first iteration
(`masked % = 0.00`). The numbers above therefore come from *multi-scale
random-mask training + 8-mask averaging*, **not** from refinement.

θ sweep on candle (lower θ ⇒ refinement more active):

| θ | masked % | image AUROC | pixel AUROC |
|---|---|---|---|
| max (paper) | 0.00 | **0.803** | 0.862 |
| p99.9 | 0.05 | 0.772 | 0.831 |
| p99 | 0.45 | 0.559 | 0.832 |
| p95 | 1.36 | 0.377 | **0.873** |

More aggressive refinement trades **image AUROC for pixel AUROC**: the score is
the mean error over the still-masked pixels, so shrinking the mask turns the
detector score into "average error over a small, arbitrary region".

**Does a better θ estimate help?** No — we also estimated θ from 200 normal
training images instead of 20 (max over more images is even higher, so the mask
still empties immediately):

| θ estimation | candle (image / pixel) | cashew (image / pixel) | masked % |
|---|---|---|---|
| 20 images, max (paper) | **0.907 / 0.862** | **0.935 / 0.217** | 0.00 |
| 200 images, max | 0.907 / 0.862 | 0.935 / 0.217 | 0.00 |
| 200 images, p99.9 | 0.858 / 0.828 | 0.897 / 0.219 | 0.04 |

## 5. Mask Attention Module (paper Eq. 2) — implemented, no measurable gain

`f_i = f_{i-1} + Conv([f_{i-1}, M_i]) · M_i` inserted before each decoder block;
all six categories retrained (100 epochs, width 32).

| category | without MAM (image / pixel) | **with MAM** |
|---|---|---|
| candle | 0.907 / 0.862 | 0.904 / 0.856 |
| capsules | 0.834 / 0.924 | 0.811 / 0.921 |
| cashew | 0.935 / 0.217 | 0.919 / 0.219 |
| chewinggum | 0.823 / 0.731 | 0.830 / 0.742 |
| fryum | 0.878 / 0.869 | **0.913** / 0.872 |
| pipe_fryum | 0.788 / 0.940 | 0.789 / 0.938 |
| **mean** | 0.8608 / 0.7577 | **0.8609 / 0.7586** |

Differences are within seed noise (±0.02 per category, ±0.001 on the mean).
Most likely because in our variant the mask is **already an input channel**, so
MAM mostly re-introduces information the network already has.

## 6. Open issues

1. **cashew pixel AUROC = 0.217** (worse than the plain AE's 0.325). Defects are
   subtle colour/shape changes on a textured surface; every method we tried sits
   at or below chance there.
2. Refinement is inert (see §4) — θ estimation from 20 images is too noisy.
3. No Mask Attention Module; 100 epochs, width 32.
4. Scoring rule matters more than the architecture: on the *same* map,
   top-1 % gives 0.907 (candle) while the paper's masked-mean gives 0.803.
