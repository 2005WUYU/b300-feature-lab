#!/bin/bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6
d=$1
nvcc -Iinclude -std=c++17 -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a extras/verification/node/counters.cu -o "$d/measure"
cuobjdump -sass "$d/measure" > "$d/measure.sass"
"$d/measure" > "$d/expected.csv"
metrics=sm__ops_path_tensor_op_utcomma_src_fp4_dst_fp32.sum,sm__ops_path_tensor_op_utcomma_src_fp4_dst_fp32_sparsity_off.sum,sm__mem_tensor_writes_op_utcmma.sum,sm__mem_tensor_reads_op_utcmma_matrix_a_sp_sf.sum,sm__inst_executed_pipe_tensor.sum,sm__ctas_launched.sum
timeout 120 ncu --metrics "$metrics" --clock-control none --cache-control none --export "$d/ops" "$d/measure" > "$d/profile.log" 2>&1
ncu --import "$d/ops.ncu-rep" --csv --page raw --print-units base > "$d/cta.csv"
