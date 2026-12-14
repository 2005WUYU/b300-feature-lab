#!/usr/bin/env bash
# Strict multi-container GPU courtesy guard.
# Checks BOTH compute apps (same PID namespace) AND physical memory.used / utilization.gpu
# (catches other containers on the same physical B300 host!).
set -euo pipefail

MAX_IDLE_MIB=${MAX_IDLE_MIB:-50}

apps=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory,name --format=csv,noheader 2>/dev/null || true)
if [ -n "${apps}" ]; then
  echo "[GPU_GUARD] ABORT: active compute app(s) detected:" >&2
  echo "${apps}" >&2
  exit 2
fi

busy=0
while IFS=, read -r idx util mem; do
  idx=$(echo "${idx}" | xargs)
  util=$(echo "${util}" | xargs | tr -d ' %')
  mem=$(echo "${mem}" | xargs | sed 's/ MiB//')
  if [ "${mem}" -gt "${MAX_IDLE_MIB}" ] || [ "${util}" -gt 0 ]; then
    echo "[GPU_GUARD] ABORT: GPU ${idx} busy (util=${util}%, mem=${mem} MiB > ${MAX_IDLE_MIB} MiB)" >&2
    busy=1
  fi
done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader)

if [ "${busy}" -ne 0 ]; then
  echo "[GPU_GUARD] Refusing to launch GPU workload to avoid disturbing other users." >&2
  exit 2
fi

echo "[GPU_GUARD] All 8 GPUs verified idle (<= ${MAX_IDLE_MIB} MiB, 0% util)."
