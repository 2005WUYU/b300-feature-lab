#!/usr/bin/env bash
# Complete the remaining six sequential full-suite runs after eight_card.sh.
set -euo pipefail
set -o noclobber
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
existing_run "$@"
[[ -d $out/full ]] || die "missing $out/full"
devices=(4 3 5 6 2 1)
for gpu in "${devices[@]}"; do
    require_fresh "$out/full/gpu${gpu}_all".{json,log,exit,samples.csv} "$out/full/gpu${gpu}_model.json"
done
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv > "$out/full/before_remaining.csv"
for gpu in "${devices[@]}"; do
    run_full "$gpu"
done
