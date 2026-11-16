#!/usr/bin/env bash
# Part 1 sweep with the shift-aligned template (headline result) + ablations.
# Ablations use shots {1, 8} to keep the runtime manageable.
set -u
cd "$HOME/aiaa3201/p2repo" || exit 1
PY="$HOME/aiaa3201/envs/p2/bin/python"
DATA="$HOME/aiaa3201/data/VisA_pytorch/1cls"
COMMON="--data-root $DATA --splits ./splits --out ./results/baseline_template --align shift"

run() { echo; echo "########## $1 ##########"; shift; \
        OMP_NUM_THREADS=4 "$PY" -m src.baseline_template.run $COMMON "$@"; }

run primary     --tag primary --score max
run ab_agg_mean --tag ab_agg_mean --score max --agg mean --shots 1 8
run ab_metric_ssim --tag ab_metric_ssim --score max --metric ssim --shots 1 8
run ab_metric_grad --tag ab_metric_grad --score max --metric grad --shots 1 8
run ab_blur0    --tag ab_blur0 --score max --blur-sigma 0 --shots 1 8
run ab_score_topk --tag ab_score_topk --score topk --topk 0.1 --shots 1 8

echo; echo "SWEEP2_DONE"
