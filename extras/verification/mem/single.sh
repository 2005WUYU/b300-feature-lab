#!/bin/bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
i=$1
mkdir "$dir/class_gpu$i"
cd "$dir/class_gpu$i"
date -u > run.log
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i timeout 35 "$dir/classify" "$i" >>run.log 2>&1
date -u >>run.log
