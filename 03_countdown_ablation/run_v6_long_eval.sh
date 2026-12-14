#!/usr/bin/env bash
# Guarded V6 300-update long-run + 1,024-question held-out evaluation launcher.
# Exact apples-to-apples protocol with BF16 baseline 35b-loop-jk_40zjd:
#   --steps 1024 --updates 300 --eval-every 100 --evaluate 1024 --prefill shared --lr 2e-7 --seed 2026
#
# Optional env overrides:
#   UPDATES=300         (default 300)
#   EVAL_EVERY=100      (default 100)
#   EVALUATE=1024       (default 1024)
#   USE_TIS=0           (set 1 to add --tis importance clipping for NVFP4 sampler)
#   DECODE_REDUCE=fused_mc (or fused_uc for zero-alias unicast control)
#   PURE_BF16=0         (set 1 to disable --ep-nvfp4/--compact-ipc for pure-BF16 V6 control)
set -euo pipefail

ROOT="/workspace/b300-feature-lab/main-lab"
bash "${ROOT}/03_countdown_ablation/gpu_guard.sh"

UPDATES="${UPDATES:-300}"
EVAL_EVERY="${EVAL_EVERY:-100}"
EVALUATE="${EVALUATE:-1024}"
STEPS="${STEPS:-1024}"
USE_TIS="${USE_TIS:-0}"
DECODE_REDUCE="${DECODE_REDUCE:-fused_mc}"
PURE_BF16="${PURE_BF16:-0}"

EXTRA=()
if [ "${PURE_BF16}" = "0" ]; then
  EXTRA+=(--ep-nvfp4 --compact-ipc pipelined --ipc-chunk 8)
fi
if [ "${USE_TIS}" = "1" ]; then
  EXTRA+=(--tis)
fi

cd "${ROOT}"
exec ./03_countdown_ablation/run_local.sh python3 -u 03_countdown_ablation/watch_mesh.py \
  --model Qwen/Qwen3.5-35B-A3B-Base \
  --steps "${STEPS}" --updates "${UPDATES}" \
  --eval-every "${EVAL_EVERY}" --evaluate "${EVALUATE}" \
  --prefill shared --lr 2e-7 --seed 2026 \
  --direct-ipc --fusion all --train-norm --parallel-shared \
  --decode-reduce "${DECODE_REDUCE}" --fast-optim --fast-moe \
  --decode-delta conv_l2 --decode-attn split2 --decode-ab-fuse \
  --decode-route-dsmem --decode-route-gemm --decode-shared-fuse \
  --fast-grpo-head --train-allreduce direct \
  "${EXTRA[@]}"
