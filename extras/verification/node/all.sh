#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
v=$1
n=extras/verification/node
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > "$v/env/joint_before.csv"
date -u
timeout 120 "$v/link/fabric" "$v/link" > "$v/link/fabric.csv" 2> "$v/logs/fabric.log"
OPENBLAS_NUM_THREADS=1 python3 "$n/numerics.py" "$v/link" > "$v/logs/numerics.log"
date -u
bash "$n/round.sh" "$v/link"
cp "$v/sustain/long" "$v/sustain/full/"
bash "$n/long.sh" "$v/sustain/full"
date -u
