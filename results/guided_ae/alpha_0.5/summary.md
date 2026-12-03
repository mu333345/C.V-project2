# Guided AE — alpha_0.5

config: `{"feature_level": 2, "bank_norm": "l2", "similarity": "cosine", "bank_ratio": 0.1, "bank_seed": 0, "candidate_mode": "pct", "candidate_pct": 1.0, "candidate_threshold": 1.0, "window_margin": 1.0, "min_window": 64, "mask_outside_candidate": true, "fuse_alpha": 0.5, "fuse_norm": "p99", "image_score": "topk", "image_topk_pct": 1.0, "use_crop_ae": false, "res": 256, "device": "cuda", "seed": 0}`

| metric | value |
|---|---|
| image AUROC | 0.8294 ± 0.0806 |
| pixel AUROC | 0.5258 ± 0.3082 |

| category | image AUROC | pixel AUROC | candidates | ms/img |
|---|---|---|---|---|
| candle | 0.7706 | 0.8426 | 1.07% | 28 |
| capsules | 0.7677 | 0.9407 | 1.07% | 26 |
| cashew | 0.9768 | 0.1226 | 1.07% | 27 |
| chewinggum | 0.7998 | 0.3699 | 1.07% | 26 |
| fryum | 0.8668 | 0.4209 | 1.07% | 15 |
| pipe_fryum | 0.7950 | 0.4581 | 1.07% | 23 |
