#!/bin/bash
set -euo pipefail
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -std=c++17 -lineinfo extras/verification/node/fabric.cu -lcuda -l:libnvidia-ml.so.1 -Xcompiler=-pthread -o "$1/fabric"
cuobjdump -sass "$1/fabric" > "$1/fabric.sass"
