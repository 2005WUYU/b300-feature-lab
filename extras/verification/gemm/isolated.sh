#!/bin/bash
set -euo pipefail
set -o noclobber
here=$(realpath "$(dirname "$0")")
mkdir "$1"
dst=$(realpath "$1")
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_ARCH=sm_103a OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for gpu in 4 5; do
    (
      if [[ "$gpu" == 4 ]]; then order=(32 16);else order=(16 32); fi
      mkdir "$dst/gpu$gpu"
      for vec in "${order[@]}"; do
          CUDA_VISIBLE_DEVICES=$gpu python3 -B "$here/isolated.py" "$dst/gpu$gpu/v$vec" "$vec" >"$dst/gpu$gpu/v$vec.log" 2>&1
          test -s "$dst/gpu$gpu/v$vec/COMPLETE"
      done
    ) &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" == 0
