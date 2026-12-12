#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir dram
(
 cd dram
 date -u > run.log
 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 timeout 32 ncu --clock-control none --cache-control none --kernel-name-base function --kernel-name 'regex:transfer.*' --metrics dram__bytes_read.sum,dram__bytes_write.sum --page raw --print-units base --csv ../proof 2 2 > counters.csv 2>>run.log
 date -u >> run.log
)
