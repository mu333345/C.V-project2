# Baseline results -- template difference

config: `{"metric": "abs_gray", "agg": "min", "align": "shift", "blur_sigma": 0.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5791 ± 0.0867
- pixel AUROC: 0.7449 ± 0.0887

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5581 ± 0.0896 | 0.7442 ± 0.0918 |
| 8 | 0.6002 ± 0.0805 | 0.7455 ± 0.0882 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 8-shot |
|---|---|---|
| candle | 0.6048 | 0.6246 |
| capsules | 0.4897 | 0.5122 |
| cashew | 0.6184 | 0.7259 |
| chewinggum | 0.4614 | 0.6271 |
| fryum | 0.5847 | 0.5956 |
| pipe_fryum | 0.5895 | 0.5156 |
