# Baseline results -- template difference

config: `{"metric": "abs_gray", "agg": "min", "align": "shift", "blur_sigma": 3.0, "morph": 0, "score": "topk", "topk": 0.1, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5728 ± 0.0650
- pixel AUROC: 0.7958 ± 0.0932

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5585 ± 0.0749 | 0.7795 ± 0.0900 |
| 8 | 0.5872 ± 0.0515 | 0.8120 ± 0.0960 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 8-shot |
|---|---|---|
| candle | 0.5684 | 0.6379 |
| capsules | 0.4847 | 0.5764 |
| cashew | 0.6529 | 0.5978 |
| chewinggum | 0.4787 | 0.5737 |
| fryum | 0.5940 | 0.6009 |
| pipe_fryum | 0.5721 | 0.5363 |
