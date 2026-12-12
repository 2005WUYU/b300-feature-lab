#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
d=$1
start=$(python3 -c 'import time;print(time.time_ns()+19000000000)')
pids=()
for g in {0..7};do
 CUDA_VISIBLE_DEVICES=$g timeout 185 "$d/long" "$g" 30 "$start" > "$d/gpu$g.csv" 2> "$d/gpu$g.log" &
 pids+=($!)
done
failed=0
for p in "${pids[@]}";do wait "$p" || failed=1;done
exit $failed
