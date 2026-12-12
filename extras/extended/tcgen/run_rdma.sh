#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
D=$(realpath "$1")/rdma
mkdir -p "$D"
g++ -O3 -std=c++17 -I/usr/local/cuda/include local_rdma.cpp -libverbs -L/usr/local/cuda/lib64 -lcudart -lcuda -Wl,-rpath,/usr/local/cuda/lib64 -o "$D/local_rdma" >"$D/build.log" 2>&1
cd "$D"
for f in /sys/class/infiniband/*;do echo "$(basename "$f") $(basename "$(realpath "$f/device")") $(cat "$f"/ports/1/{state,link_layer,rate}|xargs)";done > inventory.txt
for g in 0 1; do (
  card=mlx5_1$g
  for i in 1 0;do
    if CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g timeout 65 ./local_rdma "$card" "$i" 15 > gpu$g.gid$i.csv 2>gpu$g.gid$i.log; then break;fi
  done
) & done
wait
