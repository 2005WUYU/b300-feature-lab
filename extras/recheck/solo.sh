#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
d=$(realpath "$1");path="$d/solo"
python3 "$(dirname "$0")/solo.py" "$d"
cd "$path"
nvcc -O3 -DMEMBERS=8 -lineinfo -gencode arch=compute_103a,code=sm_103a -std=c++17 solo.cu -lcuda -o solo
cuobjdump -sass solo >solo.sass
