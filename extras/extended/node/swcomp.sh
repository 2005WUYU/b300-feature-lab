#!/bin/bash
set -eu
D=$1
# The package can be installed into a dedicated directory with
# python3 -m pip install --no-deps -t "$D/../b300_deps_0939" nvidia-libnvcomp-cu13==6.1.0.15
p=${NVCOMP_ROOT:-$D/../b300_deps_0939/nvidia/libnvcomp}
nvcc -std=c++17 -O3 -arch=sm_103a -lineinfo -I"$p/include" -L"$p/lib64" -Xlinker=-rpath -Xlinker="$p/lib64" extras/extended/node/swcomp.cu -lcublas -lcuda -l:libnvcomp.so.6 -lz -l:liblz4.so.1 -l:libsnappy.so.1 -o "$D/build/swcomp" > "$D/logs/sw_build.log" 2>&1
for a in 1 2 4;do
 CUDA_VISIBLE_DEVICES=7 timeout 100 "$D/build/swcomp" "$a" > "$D/system/sw_$a.csv" 2> "$D/logs/sw_$a.log" || echo "failed $a"
done
