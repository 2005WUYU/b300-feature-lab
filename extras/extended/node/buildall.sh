#!/bin/bash
set -euo pipefail
for name in matrix ring;do
 nvcc -std=c++17 -gencode arch=compute_103a,code=sm_103a -lineinfo -O3 -Iinclude -Xcompiler=-pthread "extras/extended/node/$name.cu" -o "$1/build/$name" -lcuda -lcublas -l:libnvidia-ml.so.1 > "$1/logs/${name}_build.log" 2>&1
 cuobjdump -sass "$1/build/$name" > "$1/features/$name.sass"
done
