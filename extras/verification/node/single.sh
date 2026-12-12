#!/bin/bash
set -euo pipefail
d=$1
mkdir "$d/single"
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -std=c++17 -lineinfo extras/verification/node/single.cu -lcuda -Xcompiler=-pthread -o "$d/single/probe"
cuobjdump -sass "$d/round" >"$d/round.sass"
cuobjdump -sass "$d/single/probe" > "$d/single/probe.sass"
"$d/single/probe" "$d" > "$d/single/verify.csv"
