#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$1
mkdir -p "$out"
cp "$src"/*.cuh "$src"/*.cu "$src"/*.sh "$out/"
cd "$out"
nvcc --version > nvcc.txt
include="$src/../../../include"
if [[ ! -f "$include/hal/hal_common.cuh" ]]; then include="$src/../src/include";fi
nvcc -I"$include" -std=c++17 -O3 -lineinfo -arch=sm_103a -Xptxas=-v locality.cu -lcuda -l:libnvidia-ml.so.1 -o locality > build.log 2>&1 || { cat build.log; exit 1; }
cuobjdump -sass locality > locality.sass
