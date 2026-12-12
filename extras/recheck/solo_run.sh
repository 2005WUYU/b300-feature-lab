#!/bin/bash
set -eu -o pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
p=$(realpath "$1");d=$p/solo
cp "$p/n8/input.bin" "$d/input.bin"
timeout 90 "$d/solo" "$d" > "$d/trace.csv" 2> "$d/trace.log"
cmp "$d/input.bin" "$d/readback.bin"
