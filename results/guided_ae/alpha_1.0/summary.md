# Guided AE — alpha_1.0

config: `{"feature_level": 2, "bank_norm": "l2", "similarity": "cosine", "bank_ratio": 0.1, "bank_seed": 0, "candidate_mode": "pct", "candidate_pct": 1.0, "candidate_threshold": 1.0, "window_margin": 1.0, "min_window": 64, "mask_outside_candidate": true, "fuse_alpha": 1.0, "fuse_norm": "p99", "image_score": "topk", "image_topk_pct": 1.0, "use_crop_ae": false, "res": 256, "device": "cuda", "seed": 0}`

| metric | value |
|---|---|
| image AUROC | 0.8366 ± 0.0942 |
| pixel AUROC | 0.5256 ± 0.3086 |

| category | image AUROC | pixel AUROC | candidates | ms/img |
|---|---|---|---|---|
| candle | 0.7620 | 0.8424 | 1.07% | 29 |
| capsules | 0.7733 | 0.9415 | 1.07% | 30 |
| cashew | 0.9816 | 0.1223 | 1.07% | 20 |
| chewinggum | 0.7800 | 0.3685 | 1.07% | 27 |
| fryum | 0.9296 | 0.4209 | 1.07% | 17 |
| pipe_fryum | 0.7928 | 0.4582 | 1.07% | 17 |
