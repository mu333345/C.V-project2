# Baseline results -- template difference

config: `{"metric": "abs_gray", "agg": "min", "align": "shift", "blur_sigma": 3.0, "morph": 0, "score": "max", "topk": 1.0, "calib_pct": 95.0}`

## All categories and seeds

- image AUROC: 0.5665 ± 0.0669
- pixel AUROC: 0.8005 ± 0.0896

## Per shot

| shot | image AUROC (mean±std) | pixel AUROC (mean±std) |
|---|---|---|
| 1 | 0.5552 ± 0.0819 | 0.7795 ± 0.0900 |
| 2 | 0.5633 ± 0.0742 | 0.8025 ± 0.0838 |
| 4 | 0.5665 ± 0.0606 | 0.8081 ± 0.0921 |
| 8 | 0.5809 ± 0.0496 | 0.8120 ± 0.0960 |

## Per category (image AUROC, mean over seeds)

| category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 0.5804 | 0.6276 | 0.6339 | 0.6374 |
| capsules | 0.4890 | 0.4997 | 0.5007 | 0.5447 |
| cashew | 0.6531 | 0.6481 | 0.5967 | 0.6032 |
| chewinggum | 0.4619 | 0.4963 | 0.5325 | 0.5781 |
| fryum | 0.5815 | 0.5634 | 0.5831 | 0.5861 |
| pipe_fryum | 0.5655 | 0.5447 | 0.5517 | 0.5361 |
