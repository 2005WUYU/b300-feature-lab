#!/bin/bash
set -eu -o pipefail
d=$1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a extras/recheck/casmap.cu -o "$d/casmap"
cuobjdump -sass "$d/casmap" >"$d/casmap.sass"
ids=()
for i in {0..7};do
   timeout 90 "$d/casmap" "$i" > "$d/map$i.csv" 2> "$d/map$i.log" &
   ids+=($!)
done
for pid in "${ids[@]}";do wait "$pid";done
