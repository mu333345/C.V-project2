# Baseline results -- template difference

config: `{"metric": "grad", "agg": "min", "align": "shift", "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5892 ± 0.1039
- pixel AUROC: 0.6607 ± 0.2221

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5750 ± 0.1059 | 0.6413 ± 0.2147 |
| 8 | 0.6034 ± 0.1028 | 0.6801 ± 0.2337 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 8-shot |
|---|---|---|
| candle | 0.4358 | 0.6199 |
| capsules | 0.6873 | 0.7619 |
| cashew | 0.7033 | 0.6146 |
| chewinggum | 0.5817 | 0.4973 |
| fryum | 0.5632 | 0.6469 |
| pipe_fryum | 0.4790 | 0.4795 |
