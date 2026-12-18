#!/usr/bin/env bash
# Fair horizontal comparison launcher: slime 0.4.0 (Megatron-LM + SGLang 0.5.21)
# on Qwen/Qwen3.5-35B-A3B-Base Countdown GRPO (8x B300, identical data/prompt/reward/LR).
#
# Modes (MODE env var):
#   disagg44  (default): 4 actor GPUs (TP2/EP4/DP2) + 4 SGLang GPUs (TP4/EP4), exact 4+4 match to whitebox
#   colocate8          : 8 colocated GPUs (Megatron TP2/EP8/DP4 + 2x SGLang TP4/EP4), slime's native mode
#
# Fair speed settings for slime (zero handicapping):
#   - Direct HF safetensors load into Megatron (no separate torch_dist conversion)
#   - DeepEP (--moe-token-dispatcher-type flex --moe-enable-deepep) + FlashAttention
#   - Full GPU-resident Adam (NO --optimizer-cpu-offload) & NO activation recomputation (275 GiB B300!)
#   - SGLang CUDA graphs (bs 1..64) + early stop at </answer> (no_stop_trim=True)
#   - 2 GiB weight sync buffer (--update-weight-buffer-size 2147483648)
#
# Optional env overrides:
#   MODE=disagg44|colocate8  (default disagg44)
#   NUM_ROLLOUT=32           (32 for throughput showdown; 350 for 300-update convergence showdown)
#   EVAL_INTERVAL=0          (0 disables eval for pure 32-step timing; set 100 for held-out 1024 eval)
#   SGLANG_MOE_BACKEND=flashinfer_cutlass (canonical BF16 layout for exact hot weight updates on B300)
#   SGLANG_QUANT=""          (set nvfp4_online for Blackwell online BF16->NVFP4 MoE rollout comparison)
set -euo pipefail

ROOT="/workspace/b300-feature-lab/main-lab"
bash "${ROOT}/03_countdown_ablation/gpu_guard.sh"

MODE="${MODE:-disagg44}"
NUM_ROLLOUT="${NUM_ROLLOUT:-32}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"
SEED="${SEED:-2026}"
SGLANG_MOE_BACKEND="${SGLANG_MOE_BACKEND:-flashinfer_cutlass}"
SGLANG_QUANT="${SGLANG_QUANT:-}"
NO_OFFLOAD="${NO_OFFLOAD:-1}"
DATA_DIR="${ROOT}/.lab/tmp/slime_countdown"
MODEL_DIR="${ROOT}/.lab/models/Qwen3.5-35B-A3B-Base"
TRAIN_JSONL="${DATA_DIR}/countdown_train_1024b_seed${SEED}.jsonl"
TEST_JSONL="${DATA_DIR}/countdown_test_1024.jsonl"

if [ ! -f "${TRAIN_JSONL}" ] || [ ! -f "${TEST_JSONL}" ]; then
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="${ROOT}/01_kernels_cute_ptx:${ROOT}/02_whitebox_engine:${ROOT}/03_countdown_ablation" \
    python3 "${ROOT}/03_countdown_ablation/prepare_slime_countdown.py" --seed "${SEED}"
fi

TAG="${MODE}"
if [ "${MODE}" = "colocate8" ] && [ "${NO_OFFLOAD}" = "1" ]; then
  TAG="${TAG}-nooffload"
fi
if [ -n "${SGLANG_QUANT}" ]; then
  TAG="${TAG}-${SGLANG_QUANT}"
fi
OUT_DIR=$(mktemp -d -p "${ROOT}/.lab/runs" "slime-${TAG}-XXXXXX")
echo "[SLIME_BENCH] Output directory: ${OUT_DIR}"

# 20 Hz NVML monitor matching watch_mesh.py
NVML_PID=""
cleanup() {
  if [ -n "${NVML_PID}" ]; then
    kill "${NVML_PID}" 2>/dev/null || true
    wait "${NVML_PID}" 2>/dev/null || true
  fi
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

python3 -u - "${OUT_DIR}/devices.csv" <<'PY' &
import csv, sys, time
import pynvml as nv
nv.nvmlInit()
handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ns", "gpu", "mj", "mw", "c", "memory_bytes", "sm_mhz"])
    while True:
        for i, h in enumerate(handles):
            w.writerow([time.monotonic_ns(), i, nv.nvmlDeviceGetTotalEnergyConsumption(h),
                        nv.nvmlDeviceGetPowerUsage(h), nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                        nv.nvmlDeviceGetMemoryInfo(h).used, nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)])
        f.flush()
        time.sleep(0.05)
PY
NVML_PID=$!

export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="localhost,127.0.0.1,0.0.0.0"

# Load official slime Qwen3.5-35B-A3B model args
source /root/slime/scripts/models/qwen3.5-35B-A3B.sh

CKPT_ARGS=(
  --hf-checkpoint "${MODEL_DIR}"
  --load "${MODEL_DIR}"
)

ROLLOUT_ARGS=(
  --prompt-data "${TRAIN_JSONL}"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --data-source-path slime_countdown_rm.text_only_data_source
  --custom-rm-path slime_countdown_rm.countdown_rm
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size 8
  --n-samples-per-prompt 8
  --rollout-max-response-len 32
  --rollout-temperature 1.0
  --rollout-top-p 1.0
  --rollout-stop "</answer>"
  --global-batch-size 64
  --rollout-seed "${SEED}"
  --seed "${SEED}"
)

EVAL_ARGS=()
if [ "${EVAL_INTERVAL}" -gt 0 ]; then
  EVAL_ARGS=(
    --eval-interval "${EVAL_INTERVAL}"
    --eval-prompt-data countdown "${TEST_JSONL}"
    --eval-input-key prompt
    --eval-label-key label
    --n-samples-per-eval-prompt 1
    --eval-max-response-len 32
    --eval-temperature 0.0
    --eval-top-p 1.0
  )
fi

GRPO_ARGS=(
  --advantage-estimator grpo
  --pg-loss-type reinforce
  --kl-loss-coef 0.0
  --kl-coef 0.0
  --entropy-coef 0.0
  --calculate-per-token-loss
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 2e-7
  --lr-decay-style constant
  --weight-decay 0.0
  --adam-beta1 0.9
  --adam-beta2 0.999
  --use-distributed-optimizer
)

if [ "${MODE}" = "disagg44" ]; then
  TOPO_ARGS=(
    --actor-num-nodes 1
    --actor-num-gpus-per-node 4
    --rollout-num-gpus 4
    --rollout-num-gpus-per-engine 4
  )
  # 4-GPU EP=4 has 40*64*2=5120 local expert params (x4=20480 > TE 20321 NVTETensor cap);
  # offload 10% with overlapped D2H/H2D so GPU FusedAdam stays safely below 20321.
  OPTIMIZER_ARGS+=(
    --optimizer-cpu-offload
    --optimizer-offload-fraction 0.1
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
  )
  PERF_ARGS=(
    --tensor-model-parallel-size 2
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 4
    --expert-tensor-parallel-size 1
    --use-dynamic-batch-size
    --log-probs-chunk-size 1024
    --max-tokens-per-gpu 16384
  )
  SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.75}"
elif [ "${MODE}" = "colocate8" ]; then
  TOPO_ARGS=(
    --actor-num-nodes 1
    --actor-num-gpus-per-node 8
    --colocate
    --rollout-num-gpus-per-engine 4
  )
  if [ "${NO_OFFLOAD}" = "1" ]; then
    # B300 has 275 GiB HBM3e: keep both Megatron (~84 GiB) and SGLang (~94 GiB) GPU-resident
    # to eliminate slime's ~48 s/step default CPU sleep/wake_up tax!
    TOPO_ARGS+=(--no-offload-train --no-offload-rollout)
    SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.35}"
  else
    SGLANG_MEM_FRAC="${SGLANG_MEM_FRAC:-0.55}"
  fi
  PERF_ARGS=(
    --tensor-model-parallel-size 2
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --use-dynamic-batch-size
    --log-probs-chunk-size 1024
    --max-tokens-per-gpu 16384
  )
else
  echo "Unknown MODE=${MODE} (expected disagg44 or colocate8)" >&2
  exit 1
fi

SGLANG_ARGS=(
  --sglang-mem-fraction-static "${SGLANG_MEM_FRAC}"
  --sglang-ep-size 4
  --sglang-moe-runner-backend "${SGLANG_MOE_BACKEND}"
  --sglang-cuda-graph-bs 1 2 4 8 16 32 64
  --sglang-max-running-requests 128
)
if [ -n "${SGLANG_QUANT}" ]; then
  SGLANG_ARGS+=(--sglang-quantization "${SGLANG_QUANT}")
fi

MISC_ARGS=(
  --update-weight-buffer-size 2147483648
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --moe-token-dispatcher-type flex
  --moe-enable-deepep
)

ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats \
  --dashboard-host=127.0.0.1 --dashboard-port=8265

RUNTIME_ENV_JSON=$(cat <<EOF_JSON
{
  "env_vars": {
    "no_proxy": "localhost,127.0.0.1,0.0.0.0",
    "MASTER_ADDR": "127.0.0.1",
    "PYTHONPATH": "/root/Megatron-LM:/root/slime:${ROOT}/03_countdown_ablation:${ROOT}/02_whitebox_engine",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "NCCL_NVLS_ENABLE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
  }
}
EOF_JSON
)

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  --working-dir /root/slime \
  -- python3 /root/slime/train.py \
  "${TOPO_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PERF_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  2>&1 | tee "${OUT_DIR}/slime.log"
