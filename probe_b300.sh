#!/usr/bin/env bash
# Inventory only. Optional packages and profiling tools are reported separately.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

show_hardware() {
    nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total,compute_cap --format=csv
    nvidia-smi topo -m
    ls -ld /dev/nvidia-caps* 2>/dev/null || echo "未发现 nvidia-caps 设备节点"
}

show_tools() {
    nvcc --version
    for tool in ncu nsys cuobjdump; do
        command -v "$tool" || echo "$tool 未安装"
    done
}

check_native_isa() (
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cat > "$work/probe.cu" <<'CU'
#include <cuda_runtime.h>
__global__ void exponent(float* out, float value) { out[threadIdx.x] = exp2f(value); }
CU
    nvcc -gencode arch=compute_103a,code=sm_103a -O3 -cubin "$work/probe.cu" -o "$work/probe.cubin"
    cuobjdump --dump-sass "$work/probe.cubin" > "$work/probe.sass"
    grep -F MUFU.EX2 "$work/probe.sass" || { echo 'Missing MUFU.EX2' >&2; exit 1; }
)

show_hardware
show_tools
check_native_isa
python3 scripts/probe_environment.py
