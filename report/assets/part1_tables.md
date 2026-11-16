# Part 1 -- template difference

## primary

- image AUROC 0.5665 ± 0.0669
- pixel AUROC 0.8005 ± 0.0896

### per shot

| refs | image AUROC | pixel AUROC |
|---|---|---|
| 1 | 0.5552 ± 0.0819 | 0.7795 ± 0.0900 |
| 2 | 0.5633 ± 0.0742 | 0.8025 ± 0.0838 |
| 4 | 0.5665 ± 0.0606 | 0.8081 ± 0.0921 |
| 8 | 0.5809 ± 0.0496 | 0.8120 ± 0.0960 |

### per category (image AUROC)

| category | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---|---|---|---|
| candle | 0.5804 | 0.6276 | 0.6339 | 0.6374 |
| capsules | 0.4890 | 0.4997 | 0.5007 | 0.5447 |
| cashew | 0.6531 | 0.6481 | 0.5967 | 0.6032 |
| chewinggum | 0.4619 | 0.4963 | 0.5325 | 0.5781 |
| fryum | 0.5815 | 0.5634 | 0.5831 | 0.5861 |
| pipe_fryum | 0.5655 | 0.5447 | 0.5517 | 0.5361 |

## Ablations (shots 1 and 8, mean over six categories and seeds)

| ablation | image AUROC | pixel AUROC |
|---|---|---|
| full method | 0.5681 ± 0.0680 | 0.7958 ± 0.0932 |
| ab_agg_mean | 0.5688 ± 0.0748 | 0.8073 ± 0.0957 |
| ab_blur0 | 0.5791 ± 0.0867 | 0.7449 ± 0.0887 |
| ab_metric_grad | 0.5892 ± 0.1039 | 0.6607 ± 0.2221 |
| ab_metric_ssim | 0.5802 ± 0.0684 | 0.6480 ± 0.1995 |
| ab_noalign | 0.5564 ± 0.0855 | 0.7939 ± 0.1004 |
| ab_score_topk | 0.5728 ± 0.0650 | 0.7958 ± 0.0932 |

