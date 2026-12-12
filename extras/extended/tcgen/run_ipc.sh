#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
D=$(realpath "$1")/ipc
mkdir -p "$D"
./build_one.sh "$D" hot_ipc
cd "$D"
for i in 0 1;do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 timeout 45 ./hot_ipc "$i" 21 > writer$i.csv 2> writer$i.log
done
