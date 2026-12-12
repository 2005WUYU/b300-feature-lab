#!/bin/bash
set -euo pipefail
n=extras/verification/node
d=$1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6,7
nvcc -std=c++17 -O3 -arch=sm_103a -lineinfo -Iinclude "$n/peer_unique.cu" -lcuda -lcublas -l:libnvidia-ml.so.1 -o "$d/peer"
cuobjdump -sass "$d/peer" > "$d/peer.sass"
timeout 100 "$d/peer" > "$d/peer.csv"
