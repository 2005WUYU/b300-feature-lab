#!/bin/bash
# Compile a named source, retain SASS, and run on an explicit CUDA visibility list.
set -eu
D=$(realpath "$1"); src=$2; dev=$3; out=$4; shift 4
mkdir -p "$D"/{build,logs,features,system,comm,framework}
dir=$(dirname "$0")
nvcc -Iinclude -std=c++17 -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a -Xptxas=-v "$dir/$src.cu" -o "$D/build/$src" -lcuda -lcublas -Xcompiler=-pthread > "$D/logs/${src}_build.log" 2>&1
cuobjdump --dump-sass "$D/build/$src" > "$D/features/$src.sass"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$dev" timeout 220 "$D/build/$src" "$@" > "$D/$out" 2> "$D/logs/${src}_run.log"
