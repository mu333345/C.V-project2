# Guided AE — alpha_0

config: `{"feature_level": 2, "bank_norm": "l2", "similarity": "cosine", "bank_ratio": 0.1, "bank_seed": 0, "candidate_mode": "pct", "candidate_pct": 1.0, "candidate_threshold": 1.0, "window_margin": 1.0, "min_window": 64, "mask_outside_candidate": true, "fuse_alpha": 0.0, "fuse_norm": "p99", "image_score": "topk", "image_topk_pct": 1.0, "use_crop_ae": false, "res": 256, "device": "cuda", "seed": 0}`

| metric | value |
|---|---|
| image AUROC | 0.7157 ± 0.1240 |
| pixel AUROC | 0.5605 ± 0.0749 |

| category | image AUROC | pixel AUROC | candidates | ms/img |
|---|---|---|---|---|
| candle | 0.7293 | 0.6959 | 1.07% | 23 |
| capsules | 0.6617 | 0.5982 | 1.07% | 30 |
| cashew | 0.8876 | 0.4992 | 1.07% | 31 |
| chewinggum | 0.8122 | 0.5364 | 1.07% | 35 |
| fryum | 0.5350 | 0.5100 | 1.07% | 22 |
| pipe_fryum | 0.6686 | 0.5234 | 1.07% | 22 |
