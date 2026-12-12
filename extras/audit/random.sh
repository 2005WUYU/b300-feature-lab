#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/nccl_common.sh"

dst=$(realpath "${1:?specify a new output directory}")
build_probe random "$dst"
if [[ ${2:-} == build ]]; then exit; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
for mode in auto ring; do
    dir=$dst/$mode
    configure_run "$dir" "${mode/ring/Ring}"
    timeout 150 "$dst/random" "$dir" > "$dir/run.log" 2>&1
done
