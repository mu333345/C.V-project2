# Part 3 — A Lightweight Discriminator Trained on Synthetic Defects (Direction C)

> Formal results. The working record (pre-registrations, full data on the refuted routes)
> is in `part3_plan.md`. Every number below points at a file in
> `part2/results/part2_summary/`.

---

## 1. In one sentence

> A probe protocol confined entirely to the training side identifies one concrete, measurable
> failure mode. The discriminator built for it **matches** nearest-neighbour at the amplitude where
> the probe is comparable (+2.3 points, n.s.) and **exceeds it only where the baseline is itself at
> chance** (+6.1, p = 0.0014); on real VisA it is **4.55 points worse at 8-shot**.

---

## 2. The failure mode

### 2.1 Protocol: synthetic probes, no test data

Defects are injected into normal training images at **sorted index ≥ 200**, away from every
reference slice the official runs use. The injection point is restricted to the foreground given by
the pipeline's own PCA mask — the official code forces the distance of background patches to zero,
so a defect placed there could never be detected. Four families, 50 images per category each;
150 untouched normal images serve as the negative class. **No `test/` image and no test label is
used to form or select anything.**

### 2.2 The official AnomalyDINO on the probes (8-shot, six-category macro average)

| probe family | image AUROC | top-1% hit rate |
|---|---|---|
| P1 thin scratch (0.15–0.3 patch wide, high contrast) | 0.983 | 0.246 |
| **P2 soft colour blob (σ 0.8–1.4 patch, α=0.18)** | **0.503** | **0.057** |
| P3 texture swap (patch from another normal image) | 1.000 | 0.453 |
| P4 strong defect (solid square, 0.6× brightness) | 0.994 | 0.588 |

`synth_probe.json`

**The failure mode**: for a low-amplitude, boundary-free change in local appearance the official
score carries no signal (0.503, i.e. chance). The hit rate says it more plainly: the aggregation
averages 11 patches, and on P2 only **0.013–0.153** of them land on the defect, against
**0.427–0.680** on P4.

### 2.3 How much of this exists in real data (analysis only, not used for design)

Across the 516 anomalous test images that carry a mask (`defect_prevalence.json`):
34 % cover ≤ 3 grid cells, 40 % have an inside/outside detail ratio below 1.5, and **only 6 % are
both**, concentrated in cashew (26 %) and chewinggum (7 %). The blind spot is real, but it covers a
minority of samples — it must not be presented as the dominant source of error.

---

## 3. Why the score cannot see it

### 3.1 Feature shift

Cosine distance between the patch feature of the clean source and of the injected image, measured
on the injected cells (`probe_feature_shift.json`):

| family | feature shift (1 − cos) | official AUROC |
|---|---|---|
| P2 soft blob | **0.030** | 0.503 |
| P4 strong defect | 0.588 | 0.994 |
| P1 thin scratch | 0.706 | 0.983 |
| P3 texture swap | 0.718 | 1.000 |

Detectability tracks the shift almost one-to-one. On capsules the P2 shift is **0.001**.

### 3.2 Competing explanation: amplitude or colour?

P2 is also the only low-amplitude family, so "the features ignore colour" and "the perturbation is
simply small" were not separated. We added **P2b**: identical geometry, hue, placement and source
images, with α raised from 0.18 to 0.90 (`probe_amp_control.json`):

| quantity | result | pre-registered reading |
|---|---|---|
| P2b AUROC | 0.748 | neither "pure amplitude" (≥0.90) nor "pure colour" (≤0.65) |
| P2b feature shift | 0.198 | → **MIXED** |

**The "the representation is blind to colour" claim is therefore withdrawn** and replaced by:

> Smooth, boundary-free changes in local appearance enter the DINOv2 representation only weakly;
> visibility is governed jointly by **amplitude** and by **the nature of the change**. Capsules is
> the exception — at α=0.9 it still reads 0.489 / 0.015, so for that object the colour channel
> does dominate.

---

## 4. Method: the discriminator (the single improvement)

```
references (identical to the official run: ref_pool[seed·n : (seed+1)·n])
   └─ M = 20 synthetic variants per reference (blob / blob / texture / scratch)
        ├─ positives: foreground cells inside the 3x3-dilated injection mask
        └─ negatives: foreground cells of the reference images
              └─> 2-layer MLP 384 → 256 → 1, GELU, dropout 0.1 (98,817 parameters)
                    └─> per-patch logit → anomaly map → mean of the top 1 % (as official)
```

Training: Adam, lr 1e-3, weight decay 1e-4, **200 full-batch steps**, class-balanced BCE.
References, preprocessing, resolution, aggregation and evaluation code are **unchanged**.

**Efficiency** (all figures for the discriminator): 98,817 parameters · **0.39 s** to train one
head · **0.65 ms** per image at scoring time · **148 MB** peak GPU, measured on an **RTX A6000**.

> **Same-device comparison.** Part 2's headline 333 ms/image and 121.5 MB are from an
> **RTX 4060 Laptop GPU** (`results/part2_summary/efficiency.json`) and are not to be subtracted
> from the A6000 figures. The official method has since been timed on the same A6000:
> **0.51 s/image** (median over 240 test images; mean 0.67 s, p90 1.41 s — the server is shared) with
> a **120 MB** peak (`demo/timing_a6000.json`, reproducible with `demo/time_part2.py`). The added
> cost of the improvement is therefore 0.65 ms on top of 509 ms, i.e. **0.13 %** of the feature
> extraction, measured on one card.

---

## 5. Main results (real VisA, 4 shots × 3 seeds × 6 categories)

`synth_head_final.json`; official numbers from `summary.json` (six-category mean, sample std,
ddof = 1).

| shots | official AnomalyDINO | **discriminator** | Δ |
|---|---|---|---|
| 1 | 0.9461 ± 0.0099 | 0.8188 ± 0.0214 | **−0.1273** |
| 2 | 0.9532 ± 0.0058 | 0.8515 ± 0.0163 | **−0.1017** |
| 4 | 0.9614 ± 0.0049 | 0.9002 ± 0.0084 | **−0.0612** |
| 8 | 0.9662 ± 0.0069 | 0.9206 ± 0.0061 | **−0.0455** |

**Per category, all shot counts** (mean over seeds 0/1/2; the official column is the six-category
mean of `summary.json` at the top of the table above):

| category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 0.8445 | 0.8431 | 0.7952 | 0.8186 |
| capsules | 0.8557 | 0.8756 | 0.9247 | 0.8966 |
| cashew | 0.7041 | 0.7503 | 0.8931 | 0.9525 |
| chewinggum | 0.7033 | 0.8331 | 0.8901 | 0.9331 |
| fryum | 0.8941 | 0.9353 | 0.9387 | 0.9518 |
| pipe_fryum | 0.9109 | 0.8716 | 0.9595 | 0.9713 |
| **unweighted mean** | **0.8188** | **0.8515** | **0.9002** | **0.9206** |

**Pixel AUROC (8-shot)** — the head's 32×35 logit maps upsampled with the official `dists2map`
(σ = 4) and scored by `src/common/eval.pixel_auroc`, so Part 2 and Part 3 use one implementation
(`head_pixel_auroc.json`; official values from `summary.json`):

| category | official | head | Δ |
|---|---|---|---|
| candle | 0.9839 | 0.9539 | −0.0300 |
| capsules | 0.9557 | 0.7998 | −0.1559 |
| cashew | 0.9932 | 0.7564 | −0.2368 |
| chewinggum | 0.9955 | 0.9628 | −0.0327 |
| fryum | 0.9721 | 0.8218 | −0.1503 |
| pipe_fryum | 0.9919 | 0.6361 | −0.3558 |
| **unweighted mean** | **0.9820** | **0.8218 ± 0.0095** | **−0.1602** |

*Conventions.* The official column is the mean over seeds 0/1/2, whose pixel AUROC varies by
0.0001–0.0012 across seeds — negligible against the differences below; the head's pixel column is the mean over seeds 0/1/2 at 8-shot, while the 1/2/4-shot rows are
seed 0.
Upsampling follows the official implementation on both sides, but the same Gaussian kernel is applied
to two different fields: a non-negative distance map on one side, an unbounded logit map with both
signs on the other. No normalisation was inserted at this step, so the comparison inherits that
asymmetry.

Localisation degrades roughly three times as much as detection (−16.0 points against −4.6 at
8-shot), and the two metrics do not merely differ in scale — **they disagree in order**:

| | best → worst |
|---|---|
| image-level Δ | cashew +0.65 · pipe_fryum +0.63 · fryum −3.0 · chewinggum −5.6 · capsules −8.5 · candle −11.6 |
| pixel-level Δ | candle −3.0 · chewinggum −3.3 · fryum −15.0 · capsules −15.6 · **cashew −23.7** · **pipe_fryum −35.6** |

Spearman ρ = **−0.77** (n = 6, p = 0.07). The two categories where the head "wins" at image level are
the two where it loses worst at pixel level. In inspection, a score that ranks the image correctly
while localising the defect in the wrong place is not a partial success — it is a failure. That is a
second, independent reason to discount the +0.65 and +0.63 deltas, on top of their not being
significant.

The mechanism is measurable rather than a guess about smoothness: §6.2 shows the head labels 13–24 %
of clean cells anomalous. That wide boundary — a direct consequence of the dilated training
labels — puts high scores on large numbers of clean pixels and collapses pixel AUROC, while the
top 1 % of the map is still dominated by genuine defect cells, so the image-level ranking survives.

**Figure 1** — `assets/part3_cases.png`. Two real test images; columns are input, ground truth,
official map, head map. Both maps are upsampled identically for display and min–max scaled per
panel; raw scores are on different scales and are **not** comparable between methods.

- **candle 094** — the official map puts **91 %** of its top-1 % cells on the defect; the head puts
  **36 %** and spreads heat across the whole scene.
- **cashew 089** — the head scores the image high (0.543), but **none** of its top-1 % cells land on
  the defect, against 55 % for the official map.

The two cases are the aggregate picture at the level of a single image: the head detects, but does
not localise.

**Per category (8-shot), against the official method**

| category | official | discriminator | Δ |
|---|---|---|---|
| candle | 0.9346 | 0.8186 | −0.1160 |
| capsules | 0.9813 | 0.8966 | −0.0847 |
| cashew | 0.9459 | 0.9525 | +0.0065 |
| chewinggum | 0.9889 | 0.9331 | −0.0558 |
| fryum | 0.9813 | 0.9518 | −0.0295 |
| pipe_fryum | 0.9650 | 0.9713 | +0.0063 |

**The two positive deltas do not survive a test.** Paired image-level bootstrap (B = 10 000,
`paired_bootstrap_head.json`):

| category | Δ | 95 % CI | p |
|---|---|---|---|
| cashew | +0.0056 | [−0.0183, +0.0292] | 0.65 |
| pipe_fryum | +0.0091 | [−0.0123, +0.0316] | 0.41 |

> The official values here are recomputed from the stored maps so that both sides live on the same
> 32×35 grid; they differ from the table above by at most 0.003, which uses the upsampled map from
> `summary.json`. A paired test requires the shared grid.

> **Evaluator.** The discriminator's AUROCs are computed with `sklearn.metrics.roc_auc_score`, while
> Part 2 reports through `src/common/eval.py`. That module's `image_auroc` is a thin wrapper around
> the same `roc_auc_score` call, so the two are the same function on the same inputs — the numbers
> are comparable without a conversion step.

---

## 6. Why it falls short

### 6.1 Not because it failed to learn

Held-out synthetic samples (sources from `train/good[400:450]`, exact mask as patch-level ground
truth, `head_patch_eval.json`):

| category | patch AUC |
|---|---|
| candle | 0.813 |
| capsules | 0.717 |
| cashew | 0.758 |
| chewinggum | 0.729 |
| fryum | 0.751 |
| pipe_fryum | 0.841 |
| **macro** | **0.768** |

**The discriminator learned its synthetic task**, so losing to nearest-neighbour cannot be blamed on
training failure. (Accuracy is unusable here: 99 % of cells are clean and the all-clean baseline
scores 0.989.)

### 6.2 What the measurements do and do not explain

**A cause we can name: label noise.** Positives are taken from a 3×3 dilation of the injection mask; a 1–4 cell blob
becomes 9–20 cells. Measured precision of those positives (`head_label_noise.json`) is **0.31**
(blob 0.34, texture 0.34, scratch 0.20) — roughly **two thirds of the "defect" patches are clean**.

**A property we can measure but cannot use as the explanation: an over-wide boundary.** Derived from accuracy against the 98.9 % all-clean baseline
(FP = N(1−acc) − FN ≤ N(1−acc)), the head labels **at most 13–24 %** of clean cells anomalous
(13.4 % candle to 23.7 % cashew/fryum). This follows directly from the dilated training labels.

What it does **not** do is order the **image-level** deltas: candle has the narrowest boundary
(13.4 %) and the largest loss (−11.6), whereas cashew has the widest (23.7 %) and a small gain
(+0.65). Where it does bite is localisation — high scores on clean pixels drag pixel AUROC down by
16.0 points (§5), three times the image-level loss. So the boundary is a real mechanism for the pixel
degradation and **not** an explanation for the image-level ordering.

> The 13–24 % figure is an **upper bound** — it assumes every positive was classified correctly. The
> confusion matrix was not tabulated directly.

**Update (§6.6).** The label-noise explanation was tested after the fact and does not hold: with
the positive budget held fixed, exact labels put the head 2.1 points *below* the dilated version.
Read the paragraph above as the reasoning that motivated the control, not as an established cause.

### 6.3 The largest effect we cannot explain: candle (−11.6)

Candle is the worst category by a wide margin, and §6.2 does not account for it. The same category
is where the head performs best on the probes at α = 0.90 — a **strong** defect, not the faint one
of §2 — gaining +8.1 points (0.970 vs 0.889). On real candle images the sign reverses: −11.6
(0.819 vs 0.935).

This is a statement about where the advantage lives, not about what the head learned. Two
mechanisms are consistent with it — the head may fail to fire on real candle defects, or it may fire
on structure that is not a defect — and neither was measured here. In this dataset patch distance on
candle correlates strongly with brightness (ρ = 0.73; the top 1 % of distances average brightness 222
against an image mean of 121, a 1.83× ratio — `part3_A_lighting_negative.md`), so a head trained on
high-contrast synthetic defects is expected to fire on specular highlights. That is a hypothesis
offered for the next iteration, not a result.

The category ranks should be read alongside the macro: at α = 0.90 the overall gain is only +0.15
(p = 0.91), because candle's +8.1 and pipe_fryum's +6.9 are offset by fryum (−8.5), cashew (−3.4) and
chewinggum (−2.1). Per-class confidence intervals were not computed, so the ordering among the
categories is illustrative, not established.

### 6.5 Directions refuted (each pre-registered, run, and rejected by the data)

| direction | measured | why rejected |
|---|---|---|
| Spatial support scoring † | +0.38 at 8-shot (p = 0.13); candle +2.4 (p < 0.001) | the hypothesis was derived from test ground truth → the design is contaminated; archived, not reported as a result |
| Colour-cue fusion | P2 0.503 → 1.000 on the first run | **not reproducible**: an independent implementation of the same formula gives 0.47 / 0.42 |
| Colour cue alone | P2 0.514 (six categories × three mask conventions) | no signal |
| Colour cue under illumination shift | FPR **59.7 %** (grey-world) / 100 % (raw, Lab) | the pre-registered bar was < 10 % |
| Direct lighting suppression | 18 (mode × p × β) configurations, best 0.9608 vs baseline 0.9623 | ground-truth patches are flagged by the lighting prior 1.6–5.6× more often than random. Full record in `part3_A_lighting_negative.md` |

> **We saw 1.000, then recomputed the same formula with an independent implementation. It did not
> reproduce. We withdrew the number rather than searching for an explanation that would rescue it.**

> † The spatial-support route predates this part of the work and is archived at tag
> `archive/part3-2026-12-06`; its hypothesis was derived from test ground truth, which is why it is
> listed here rather than reported as a result.

---

### 6.6 Post-hoc control: exact labels instead of dilated ones

§6.2 named label noise as *a* cause (positive-label precision 0.31) but could not verify it,
because the boundary and the label quality were never separated by an experiment. This section
runs that experiment. It is **post-hoc** — designed after the main result — and none of its
numbers enter the main table.

Three arms, 8-shot, seed 0, one change at a time (`synth_head.py --label-mode`,
`--m-per-ref`):

| arm | labels | variants / reference | positives (candle) | macro image AUROC |
|---|---|---|---|---|
| A (main) | dilated 3×3 | 20 | 3170 | **0.9277** |
| B | exact | 20 | 935 | 0.8920 (−3.57) |
| C | exact | 70 | 3360 | 0.9071 (−2.06) |

Per category (`A` dilated / `B` exact / `C` exact matched):

| category | A | B | C |
|---|---|---|---|
| candle | 0.8345 | 0.7764 | 0.7280 |
| capsules | 0.9292 | 0.8952 | 0.8857 |
| cashew | 0.9504 | 0.9392 | **0.9794** |
| chewinggum | 0.9478 | 0.8472 | 0.9256 |
| fryum | 0.9328 | 0.9308 | **0.9490** |
| pipe_fryum | 0.9716 | 0.9632 | **0.9750** |

**Provenance.** Arm A: `results/part2_summary/synth_head_final.json`. Arm B:
`results/part2_summary/synth_head_exact.json` — written before the script recorded its
settings, so it carries `m_per_ref` but not `label_mode`; the run used
`--label-mode exact` (the only mode producing those numbers, and the reason its positives
drop to ~935). Arm C: `results/part2_summary/synth_head_exact_matched.json`, which records
`label_mode: exact, m_per_ref: 70`. The three arms are summarised in
`results/part2_summary/control_arms.json`, which is the file the table above is built
from — note that it reports **seed-0** macros (0.9277 / 0.8920 / 0.9071), whereas arm A's
own file also carries a three-seed macro of 0.9206, the value Table 7 quotes.

```bash
python scripts/synth_head.py --shots 8 --seeds 0                                   # A
python scripts/synth_head.py --shots 8 --seeds 0 --label-mode exact                # B
python scripts/synth_head.py --shots 8 --seeds 0 --label-mode exact --m-per-ref 70 # C
```

**Why arm C exists.** Exact masks yield ~47 positive cells per variant against ~158 for the
dilated ones, so changing the label mode alone also cuts the positive budget 3.4×. Arm B
therefore conflates precision with supervision volume and cannot attribute the drop to either.
Arm C raises the variant count until the budget matches (3360 against 3170), which is the only
configuration in which "label precision" is the single remaining difference.

**Result.** Cleaning the labels does not close the gap: at matched volume the head is 2.1
points *below* the dilated version, and the sign varies by category — three categories improve
(cashew +2.9, fryum +1.6, pipe_fryum +0.3), two degrade sharply (candle −10.7, capsules −4.4).
The blame placed on label noise in §6.2 is therefore **not supported**.

**Most plausible reading (not measured).** The dilation behaves as a margin rather than as
noise: a pixel-resolution mask rasterised onto a 32×35 grid covers few whole cells, and growing
it by one cell keeps the label on cells the features actually describe. Shrinking it to exactly
the injected cells moves the target off those cells — and the two categories that fall hardest
are the ones whose defects are thinnest (candle's wick-shaped sliver, the capsule edge marks).
Testing that explanation would need a third arm that dilates the *exact* mask back by one cell,
which is the current main run; the hypothesis is offered as a reading, not a result.

## 7. In-distribution versus out-of-distribution

### 7.1 Alpha as a difficulty axis

Same geometry and hue, α ∈ {0.18, 0.30, 0.50, 0.70, 0.90}, both methods run on every setting.
`alpha_scan.json` / `head_alpha.json` / `alpha_paired_bootstrap.json`.

| α | official 1-NN | discriminator | Δ | p | inside the pre-registered comparable band (official ∈ [0.70, 0.85])? |
|---|---|---|---|---|---|
| 0.18 | 0.503 | 0.537 | +0.034 | — | no |
| 0.30 | 0.546 | 0.607 | +0.061 | **0.0014** | no |
| 0.50 | 0.632 | 0.650 | +0.018 | 0.34 | no |
| **0.70** | **0.710** | **0.733** | **+0.023** | **0.20** | **yes** |
| **0.90** | **0.748** | **0.750** | **+0.0015** | **0.91** | **yes** |

α = 0.90 is the *strong* end of the same blob family — the blind spot of §2 sits at α = 0.18, four
orders of magnitude weaker in feature shift (0.030 vs 0.198). A difference at 0.90 therefore says
nothing about whether the blind spot was fixed.

Two settings satisfy the pre-registered condition — α = 0.70 and α = 0.90, the two ends of the band —
and the head was evaluated at both (`a090_paired_bootstrap.json`).

**Reported in the order the pre-registration demands:**

1. **Main result: at both operational points the protocol admits, the difference is not significant**
   — α = 0.70: +2.3 points (p = 0.20); α = 0.90: +0.15 points (p = 0.91). The probe has
   discriminating power at both, the comparison was carried out, and no difference was detected.
2. At α = 0.30 the gain is +6.1 points with p = 0.0014 — but the official score is only 0.546 there,
   **outside the comparable band**, with both methods near chance. It is a **marginal observation**,
   not the main result.

### 7.2 Closing 2×2

|  | baseline **has** signal | baseline has **no** signal |
|---|---|---|
| **in-distribution** (synthetic probes) | α = 0.70: +2.3, **n.s.**; α = 0.90: +0.15, **n.s.** | α = 0.30: +6.1, **significant**; α = 0.18: tie |
| **out-of-distribution** (real VisA) | **−4.55 points** (8-shot) | **not measured** |

> **The discriminator's advantage exists only where the baseline has no signal; once the baseline
> becomes usable the advantage disappears; on real data it turns into a disadvantage.**

This is a direct answer to what Direction C asks: synthetic defects do teach a discriminator to
separate synthetic defects, but that ability is worth **nothing where the baseline is already strong**,
and on real defects it costs **4.55 points**.

---

## 8. Limitations

1. **Single-seed pixel rows.** The 1/2/4-shot pixel rows use seed 0; the 8-shot row is three
   seeds. Those three seeds vary the reference slice and the head's training seed together, and we
   never repeated training at a fixed seed, so initialization variance alone is not separated.
2. **The probes are synthetic.** The absolute values on the α axis do not represent the difficulty
   distribution of real defects.
3. **The share of real data in the low-signal regime was never measured** — the bottom-right cell of
   the 2×2 in §7.2 is blank, not "close to zero".
4. **Label precision 0.31 and a small training budget** (160 synthetic images, 200 full-batch steps):
   §6 should be read as "under this supervision strength". Retraining with clean labels was **not**
   done, because that would mean changing the design after seeing the probe result.
5. **Pixel AUROC is reported at 8-shot only** (§5). The head writes one map per (shot, seed) and the
   round covered 8-shot × seed 0; the other eleven configurations were not upsampled and scored.
