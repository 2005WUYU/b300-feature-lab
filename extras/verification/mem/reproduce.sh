#!/bin/bash
# Run only on an idle B300 node with GPUs 0 through 7 assigned to this run.
set -euo pipefail
out=$1
mkdir "$out"
src=$(cd "$(dirname "$0")" && pwd)
cp "$src"/{analyze.py,classify.py,single.sh,proof.sh,steady.sh,independent.sh,common.cuh,classify.cu,proof.cu,reproduce.sh,README.md} "$out/"
cd "$out"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvcc -O3 -std=c++17 -arch=sm_103a -lineinfo classify.cu -lcuda -Xptxas=-v -o classify > classify.log 2>&1
nvcc -O3 -std=c++17 -arch=sm_103a -lineinfo proof.cu -lcuda -l:libnvidia-ml.so.1 -Xptxas=-v -o proof > proof.log 2>&1
for p in classify proof; do cuobjdump -sass "$p" >"$p.sass";done
for gpu in {0..7};do bash single.sh "$gpu";done
python3 classify.py . |tee group_check.log
bash proof.sh 0
bash independent.sh
bash steady.sh
python3 analyze.py .
