#!/usr/bin/env bash
# Ad-hoc grid over the template-baseline knobs on a single category.
# Used to pick defensible defaults before the full sweep.
set -u
cd "$HOME/aiaa3201/p2repo" || exit 1
PY="$HOME/aiaa3201/envs/p2/bin/python"
DATA="$HOME/aiaa3201/data/VisA_pytorch/1cls"

run() {
  local tag="$1"; shift
  echo "=== $tag : $* ==="
  OMP_NUM_THREADS=4 "$PY" -m src.baseline_template.run \
    --data-root "$DATA" --splits ./splits --out ./results/grid --tag "$tag" \
    --categories candle --shots 8 --seeds 0 "$@" 2>&1 \
    | grep -E "^candle|Error|Traceback"
}

run abs_gray_min_t1      --metric abs_gray --agg min  --blur-sigma 3 --topk 1
run abs_gray_min_t01     --metric abs_gray --agg min  --blur-sigma 3 --topk 0.1
run abs_gray_mean_t1     --metric abs_gray --agg mean --blur-sigma 3 --topk 1
run abs_gray_noblur_t01  --metric abs_gray --agg min  --blur-sigma 0 --topk 0.1
run ssim_min_t1          --metric ssim     --agg min  --blur-sigma 3 --topk 1
run ssim_min_t01         --metric ssim     --agg min  --blur-sigma 3 --topk 0.1
run grad_min_t1          --metric grad     --agg min  --blur-sigma 3 --topk 1
run abs_gray_ecc_t1      --metric abs_gray --agg min  --blur-sigma 3 --topk 1 --align ecc
echo "GRID_DONE"
