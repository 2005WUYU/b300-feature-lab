#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
d=$1
if [[ $2 == build ]];then
    sed -e 's/int main(/int original_probe(/' -e '$i return 0;' extras/cas128.cu >"$d/included.cuh"
    nvcc -I"$d" -O3 -std=c++17 -lineinfo -gencode arch=compute_103a,code=sm_103a extras/recheck/atomic.cu -o "$d/atomic"
    nvcc -O3 -std=c++17 -lineinfo -gencode arch=compute_103a,code=sm_103a extras/hbm.cu -o "$d/hbm"
    for a in atomic hbm;do cuobjdump -sass "$d/$a" >"$d/$a.sass";done
else
    for a in atomic hbm;do
        ids=()
        for i in {0..7};do
          timeout 90 "$d/$a" "$i" >"$d/$a$i.csv" 2>"$d/$a$i.log" &
          ids+=($!)
        done
        for pid in "${ids[@]}";do wait "$pid";done
    done
fi
