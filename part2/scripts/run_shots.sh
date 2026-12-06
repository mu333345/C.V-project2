#!/bin/bash
# Generate anomaly maps for one shot count, seeds 0/1/2.
#
# Maps only: --eval_clf saves the .npy patch-distance maps, --no-eval_segm omits the
# full-resolution TIFFs (one shot count of TIFFs is ~11 GB, the .npy maps are ~65 MB).
#
#   cd part2 && bash scripts/run_shots.sh 4
#
# Env overrides (all optional):
#   DATA_ROOT        dataset root (default ~/aiaa3201/data/VisA_pytorch/1cls)
#   VISAVIEW_OBJECTS comma separated category list (default the six dev categories)
#   TAG              suffix for the results dir, e.g. TAG=heldout writes to
#                    8-shot_preprocess=agnostic_heldout   <- use this for held-out runs
#   PY, THREADS
set -u
cd "$(dirname "$0")/.." || exit 1

export VISAVIEW_OBJECTS=${VISAVIEW_OBJECTS:-candle,capsules,cashew,chewinggum,fryum,pipe_fryum}
export PART2_DINOV2_HUB=$PWD/vendor/dinov2-main
export TORCH_HOME=$PWD/cache/torch
export PART2_N_CALIB=20

PY=${PY:-$HOME/aiaa3201/envs/p2/bin/python}
DATA_ROOT=${DATA_ROOT:-$HOME/aiaa3201/data/VisA_pytorch/1cls}
THREADS=${THREADS:-4}
TAG=${TAG:-}

SHOT=$1
SUFFIX=""
[ -n "$TAG" ] && SUFFIX="_$TAG"
D=results_VisA/dinov2_vits14_448/${SHOT}-shot_preprocess=agnostic${SUFFIX}
mkdir -p "$D"

TAG_ARG=()
[ -n "$TAG" ] && TAG_ARG=(--tag "$TAG")

for s in 0 1 2; do
  if [ -f "$D/metrics_seed=$s.json" ]; then
    echo "[skip] shot=$SHOT seed=$s (metrics exist)"
    continue
  fi
  echo "[start] shot=$SHOT seed=$s $(date '+%H:%M:%S')"
  "$PY" -u part2/launch.py \
    --shot "$SHOT" --seed "$s" --memfile "$D/memory_seed=$s.json" -- \
    --dataset VisA --data_root "$DATA_ROOT" \
    --model_name dinov2_vits14 --resolution 448 --preprocess agnostic \
    --shots "$SHOT" --num_seeds 1 --just_seed "$s" --faiss_on_cpu \
    --no-eval_segm --eval_clf --save_examples \
    --warmup_iters 5 --num_threads "$THREADS" --device cuda:0 \
    "${TAG_ARG[@]+"${TAG_ARG[@]}"}"
  rc=$?
  echo "[done] shot=$SHOT seed=$s $(date '+%H:%M:%S') rc=$rc"
done
echo "[all done] shot=$SHOT"
