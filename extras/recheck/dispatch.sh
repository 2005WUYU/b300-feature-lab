#!/bin/bash
set -euo pipefail
d=$(realpath "$1")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_MODULE_LOADING=EAGER
if [[ "$2" == build ]];then
   sed -e '/^    result\["transfer/d' extras/dispatch.cu > "$d/launch.cu"
   nvcc -Iextras -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a -std=c++17 "$d/launch.cu" -o "$d/launch"
   cuobjdump -sass "$d/launch" > "$d/launch.sass"
else
   nvidia-smi topo -m > "$d/topo.txt"
   for run in 0 1 2;do
       order=(0 4 1 5 2 6 3 7)
       if [[ $run == 1 ]];then order=(7 3 6 2 5 1 4 0);fi
       if [[ $run == 2 ]];then order=(5 2 7 0 6 3 4 1);fi
       for gpu in "${order[@]}";do
           cpu=$((8+64*(gpu/4)))
           echo "$run $gpu $cpu"
           CUDA_VISIBLE_DEVICES=$gpu timeout 40 taskset --cpu-list "$cpu" "$d/launch" 0 "$d/$gpu.$run.json" 2>"$d/$gpu.$run.log"
       done
   done
fi
