#!/bin/bash
set -euo pipefail
set -o noclobber
here=$(realpath "$(dirname "$0")")
mkdir "$1"
dst=$(realpath "$1")
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_ARCH=sm_103a OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for gpu in 4 5; do
    CUDA_VISIBLE_DEVICES=$gpu python3 -B "$here/challenge.py" "$dst/gpu$gpu" >"$dst/gpu$gpu.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" == 0
test -f "$dst/gpu4/COMPLETE" && test -f "$dst/gpu5/COMPLETE"
