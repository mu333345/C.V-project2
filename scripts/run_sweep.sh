#!/usr/bin/env bash
# Full Part 1 sweep + ablations.
#   primary : all six categories, 1/2/4/8 shots, seeds 0/1/2
#   ablations: same protocol but only shots {1, 8} to keep the runtime sane
set -u
cd "$HOME/aiaa3201/p2repo" || exit 1
PY="$HOME/aiaa3201/envs/p2/bin/python"
DATA="$HOME/aiaa3201/data/VisA_pytorch/1cls"
COMMON="--data-root $DATA --splits ./splits --out ./results/baseline_template"

run() { echo; echo "########## $1 ##########"; shift; \
        OMP_NUM_THREADS=4 "$PY" -m src.baseline_template.run $COMMON "$@"; }

run primary        --tag primary --score max
run agg_mean       --tag agg_mean --score max --agg mean --shots 1 8
run metric_ssim    --tag metric_ssim --score max --metric ssim --shots 1 8
run metric_grad    --tag metric_grad --score max --metric grad --shots 1 8
run blur0          --tag blur0 --score max --blur-sigma 0 --shots 1 8
run score_topk     --tag score_topk --score topk --topk 0.1 --shots 1 8

echo; echo "SWEEP_DONE"
