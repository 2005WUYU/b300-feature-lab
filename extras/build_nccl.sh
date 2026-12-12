#!/bin/bash
set -euo pipefail
nccl_dir=$(python3 -c 'import nvidia.nccl as n; print(next(iter(n.__path__)))')
nvcc -arch=sm_103a -O3 -lineinfo "$(dirname "$0")/collectives.cu" -I"$nccl_dir/include" -L"$nccl_dir/lib" -l:libnccl.so.2 -Xlinker -rpath -Xlinker "$nccl_dir/lib" -o "$1"
