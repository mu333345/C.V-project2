# Guided AE — alpha_0.7

config: `{"feature_level": 2, "bank_norm": "l2", "similarity": "cosine", "bank_ratio": 0.1, "bank_seed": 0, "candidate_mode": "pct", "candidate_pct": 1.0, "candidate_threshold": 1.0, "window_margin": 1.0, "min_window": 64, "mask_outside_candidate": true, "fuse_alpha": 0.7, "fuse_norm": "p99", "image_score": "topk", "image_topk_pct": 1.0, "use_crop_ae": false, "res": 256, "device": "cuda", "seed": 0}`

| metric | value |
|---|---|
| image AUROC | 0.8400 ± 0.0898 |
| pixel AUROC | 0.5258 ± 0.3084 |

| category | image AUROC | pixel AUROC | candidates | ms/img |
|---|---|---|---|---|
| candle | 0.7650 | 0.8426 | 1.07% | 34 |
| capsules | 0.7755 | 0.9412 | 1.07% | 21 |
| cashew | 0.9798 | 0.1225 | 1.07% | 28 |
| chewinggum | 0.7932 | 0.3696 | 1.07% | 27 |
| fryum | 0.9254 | 0.4210 | 1.07% | 20 |
| pipe_fryum | 0.8010 | 0.4582 | 1.07% | 23 |
