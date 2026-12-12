#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir "$1"
cp window.cu run.sh "$1/"
cd "$1"
nvcc -O3 -std=c++17 -arch=sm_103a -lineinfo window.cu -lcuda -o window -Xptxas=-v >build.log 2>&1 || { cat build.log;exit 1; }
cuobjdump -sass window > window.sass
for i in 2 3;do
    mkdir gpu$i
    (cd gpu$i;date -u >run.log; CUDA_VISIBLE_DEVICES=$i timeout 90 ../window "$i" >>run.log 2>&1;date -u >>run.log) &
    pid[$i]=$!
done
wait "${pid[2]}";wait "${pid[3]}"
