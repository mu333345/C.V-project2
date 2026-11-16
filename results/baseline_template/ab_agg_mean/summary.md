# Baseline results -- template difference

config: `{"metric": "abs_gray", "agg": "mean", "align": "shift", "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5688 ± 0.0748
- pixel AUROC: 0.8073 ± 0.0957

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5552 ± 0.0819 | 0.7795 ± 0.0900 |
| 8 | 0.5824 ± 0.0664 | 0.8350 ± 0.0955 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 8-shot |
|---|---|---|
| candle | 0.5804 | 0.6179 |
| capsules | 0.4890 | 0.5206 |
| cashew | 0.6531 | 0.6536 |
| chewinggum | 0.4619 | 0.5837 |
| fryum | 0.5815 | 0.6113 |
| pipe_fryum | 0.5655 | 0.5075 |
