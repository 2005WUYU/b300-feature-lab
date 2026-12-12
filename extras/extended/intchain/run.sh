#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?please specify a NEW output directory}
mkdir "$out"
out=$(realpath "$out")
cd "$here"
inc="$here/include"
if [[ ! -d "$inc" ]]; then inc="$here/../../../include"; fi
nvcc -std=c++17 -O3 -lineinfo --expt-relaxed-constexpr -gencode arch=compute_103a,code=sm_103a -I"$inc" -Xptxas=-v chain.cu -o "$out/chain" >"$out/build.log" 2>&1
cuobjdump -sass "$out/chain" > "$out/chain.sass"
for g in 0 1; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g timeout 85 "$out/chain" 31 >"$out/gpu$g.csv" 2>"$out/gpu$g.log" &
  pid[$g]=$!
done
wait "${pid[0]}"
wait "${pid[1]}"
python3 analyze.py "$out"
