#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=$(realpath "$1")
name="$2"
root=${ROOT:-$(realpath ../../..)}
mkdir -p "$dir"
nvcc -std=c++17 -O3 -lineinfo --expt-relaxed-constexpr -gencode arch=compute_103a,code=sm_103a -I"$root/include" -Xptxas=-v "$name.cu" -o "$dir/$name" > "$dir/$name.build.log" 2>&1
cuobjdump -sass "$dir/$name" > "$dir/$name.sass"
sha256sum "$dir/$name" > "$dir/$name.sha256"
