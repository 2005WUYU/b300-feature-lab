#!/usr/bin/env bash
# Common build and per-process NCCL settings for both input distributions.
audit_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID

build_probe() {
    local program=$1 output=$2 nccl cuda
    cuda=${CUDA_HOME:-/usr/local/cuda}
    nccl=${NCCL_HOME:-$(python3 -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')}
    mkdir -p -- "$output"
    "${CXX:-g++}" -O3 -std=c++17 -I"$nccl/include" -I"$cuda/include" \
        -L"$nccl/lib" "-Wl,-rpath,$nccl/lib" -L"$cuda/lib64" "-Wl,-rpath,$cuda/lib64" \
        "$audit_dir/$program.cpp" -l:libnccl.so.2 -lcudart -lcupti -o "$output/$program"
    ldd "$output/$program" > "$output/ldd.txt"
}

configure_run() {
    local dir=$1 algorithm=$2
    unset NCCL_ALGO NCCL_PROTO NCCL_NVLS_ENABLE
    case $algorithm in
        auto) ;;
        no_nvls) export NCCL_NVLS_ENABLE=0 ;;
        *) export NCCL_ALGO=$algorithm NCCL_PROTO=Simple ;;
    esac
    mkdir -- "$dir"
    export NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=TUNING,COLL NCCL_DEBUG_FILE="$dir/debug.%p"
}
