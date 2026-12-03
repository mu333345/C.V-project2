#!/usr/bin/env bash
# α 消融：只改 fuse_alpha，其余配置一律不动。
#
# 为什么要跑这几个值：
#   α = 1.0  只用 Stage 1（patch 记忆库），是"没有重建"的对照锚点
#   α = 0.7  Stage 1 主导、Stage 2 微调
#   α = 0.5  Stage 1 与 Stage 2 等权（当前默认）
#   α = 0.0  只用 Stage 2（纯重建），是另一个端点
#
# 用法：
#   bash scripts/run_guided_alpha.sh                    # 全量 6 类
#   CATS="candle" bash scripts/run_guided_alpha.sh      # 只跑一类（调试用）
#   ALPHAS="0.5 1.0" bash scripts/run_guided_alpha.sh   # 自定义 α 列表
#
# 每一项都会写进 results/guided_ae/alpha_<值>/ ；汇总用 scripts/summarize_guided.py
set -u
cd ~/aiaa3201/p2repo || exit 1
PY=~/aiaa3201/envs/p2/bin/python

CATS="${CATS:-candle capsules cashew chewinggum fryum pipe_fryum}"
ALPHAS="${ALPHAS:-0 0.5 0.7 1.0}"

for a in $ALPHAS; do
  tag="alpha_${a}"
  echo
  echo "########## fuse_alpha = ${a}  (tag=${tag}) ##########"
  # 注意：这里不传 --categories 以外的任何覆盖项，
  # 保证除 α 之外的所有参数都来自 config.py（也就是你填的 TODO）
  OMP_NUM_THREADS=4 "$PY" -m src.guided_ae.run \
      --categories $CATS \
      --fuse-alpha "$a" \
      --tag "$tag" 2>&1 \
    | grep -E "calib refs|AUROC=|bank:|Error|Traceback"
done

echo
echo "ALPHA_SWEEP_DONE"
