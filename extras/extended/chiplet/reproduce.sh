#!/bin/bash
# Run from the full repository on the original server with GPU 2 and 3 idle.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
mkdir "$out"
dest=$out/chiplet
mkdir "$out/env" "$dest" "$dest/tensor"
cp "$src/"*.py "$src/"*.md "$dest/"
cp "$src"/{tensor_ops.cuh,pure.cu,pure_run.sh} "$dest/tensor"
include="$src/../../../include"
if [[ ! -f "$include/hal/hal_common.cuh" ]]; then include="$src/../src/include";fi
nvcc -I"$include" -std=c++17 -arch=sm_103a -lineinfo -O3 "$src/pure.cu" -o "$dest/tensor/pure" -l:libnvidia-ml.so.1 -Xptxas=-v > "$dest/tensor/pure_build.log" 2>&1
cuobjdump -sass "$dest/tensor/pure" > "$dest/tensor/pure.sass"
for mode in stream power mixed cache focused line64;do
    bash "$src/build.sh" "$dest/$mode"
done
python3 "$src/telemetry.py" "$out/env/telemetry.csv" &
meter=$!
trap 'kill "$meter" 2>/dev/null || true' EXIT
for mode in stream power;do
    bash "$dest/$mode/run.sh" 2 "$mode" & a=$!
    bash "$dest/$mode/run.sh" 3 "$mode" & b=$!
    wait "$a";wait "$b"
done
(
    bash "$src/pure_run.sh" "$dest/tensor"
    bash "$dest/mixed/run.sh" 2 mixed
) & a=$!
(
    for mode in cache focused line64;do bash "$dest/$mode/run.sh" 3 "$mode";done
) & b=$!
wait "$a";wait "$b"
kill "$meter";wait "$meter"
trap - EXIT
python3 "$src/analyze.py" "$dest" > "$dest/validation.log"
python3 "$src/figure.py" "$dest"
python3 "$src/verify_sass.py" "$dest"
