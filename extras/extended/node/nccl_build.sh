#!/bin/bash
set -eu
N=$(python3 -c 'import nvidia.nccl;print(next(iter(nvidia.nccl.__path__)))')
nvcc -std=c++17 -O3 -arch=sm_103a -lineinfo -Xcompiler=-pthread -I"$N/include" -L"$N/lib" -Xlinker=-rpath -Xlinker="$N/lib" extras/extended/node/nccl.cu -lcublas -l:libnccl.so.2 -o "$1/build/ext_nccl"
