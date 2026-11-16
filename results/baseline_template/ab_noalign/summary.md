# Baseline results -- template difference

config: `{"metric": "abs_gray", "agg": "min", "align": "none", "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5487 ± 0.0887
- pixel AUROC: 0.7970 ± 0.0952

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5401 ± 0.0593 | 0.7750 ± 0.1053 |
| 2 | 0.5368 ± 0.0927 | 0.7976 ± 0.0872 |
| 4 | 0.5452 ± 0.0943 | 0.8027 ± 0.0970 |
| 8 | 0.5727 ± 0.1048 | 0.8127 ± 0.0944 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 0.5176 | 0.5692 | 0.6137 | 0.6520 |
| capsules | 0.4793 | 0.4979 | 0.4590 | 0.5068 |
| cashew | 0.5429 | 0.5115 | 0.4888 | 0.4565 |
| chewinggum | 0.5492 | 0.5175 | 0.5401 | 0.6318 |
| fryum | 0.6078 | 0.6278 | 0.6647 | 0.6739 |
| pipe_fryum | 0.5440 | 0.4971 | 0.5051 | 0.5152 |
