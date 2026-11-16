# Baseline results -- template difference

config: `{"metric": "ssim", "agg": "min", "align": "shift", "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5802 ± 0.0684
- pixel AUROC: 0.6480 ± 0.1995

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5665 ± 0.0769 | 0.6282 ± 0.2022 |
| 8 | 0.5939 ± 0.0577 | 0.6678 ± 0.2006 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 8-shot |
|---|---|---|
| candle | 0.4486 | 0.6520 |
| capsules | 0.5680 | 0.6023 |
| cashew | 0.5907 | 0.6203 |
| chewinggum | 0.5675 | 0.5607 |
| fryum | 0.5999 | 0.6116 |
| pipe_fryum | 0.6244 | 0.5165 |
