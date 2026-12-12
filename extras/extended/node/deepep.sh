#!/bin/bash
set -eu
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
n=$2
CUDA_VISIBLE_DEVICES="$3" timeout 170 torchrun --master_addr=127.0.0.1 --master_port="$((25761+n))" --nproc-per-node "$n" extras/extended/node/deepep.py > "$1/comm/ep$n.raw" 2>"$1/logs/ep$n.log"
grep -E "^(ranks,|$n,)" "$1/comm/ep$n.raw" > "$1/comm/ep$n.csv"
test "$(wc -l < "$1/comm/ep$n.csv")" = 441
