#!/usr/bin/env bash
# Reproduce accepted stream experiments on the same two B300 devices.
# Usage: bash extras/extended/stream/run.sh NEW_DIRECTORY
# Expects the local NVFP4 checkpoint for the real-weight experiment.
set -Eeuo pipefail
set -o noclobber
[[ $# == 1 ]] || { echo "usage: $0 NEW_DIRECTORY" >&2;exit 2; }
S=$(realpath "$(dirname "$0")")
R=$(realpath "$S/../../..")
mkdir -- "$1"
D=$(realpath -- "$1")
cd "$D"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 CUTE_DSL_ARCH=sm_103a FA_CLC=0
export CUDA_VISIBLE_DEVICES=4
mkdir verified dual_pair
flags=(-O3 -lineinfo -gencode arch=compute_103a,code=sm_103a -std=c++17 "-I$R/include")
nvcc "${flags[@]}" "$S/pipeline.cu" -lcuda -o verified/pipeline > verified/build.log 2>&1
nvcc "${flags[@]}" "$S/split.cu" -lcuda -o dual_pair/split > dual_pair/build.log 2>&1
cuobjdump -sass verified/pipeline > verified/pipeline.sass
cuobjdump -sass dual_pair/split > dual_pair/split.sass
py() {
    local gpu=$1 script=$2 out=$3
    shift 3
    printf '%s GPU %s %s\n' "$(date -u +%T)" "$gpu" "$out"
    CUDA_VISIBLE_DEVICES="$gpu" timeout -k 5 1200 python3 -B "$S/$script.py" "$out" "$@" > "$out.log" 2>&1
    test -s "$out/COMPLETE"
}
# Run sequentially for reproducibility of the per-card results. In the first
# measurement the other card sometimes ran a different experimental family.
py 4 sweep nv16 16 full
py 5 sweep mx 32 full
py 5 sweep nv16_gpu5 16 full
py 4 sweep mx_gpu4 32 full
py 4 sweep nv_edge 16 edge
py 5 sweep mx_edge 32 edge
py 5 fa fa_bf16 bf16
FA_CLC=1 py 5 fa fa_clc bf16
py 4 clc clc_aligned
(
    cd verified
    CUDA_VISIBLE_DEVICES=4 timeout -k 5 150 ./pipeline roof > roof.log 2>&1
    CUDA_VISIBLE_DEVICES=5 timeout -k 5 150 ./pipeline panel > panel.log 2>&1
)
(
    cd dual_pair
    CUDA_VISIBLE_DEVICES=4 timeout -k 5 150 ./split nv > nv.csv 2> nv.log
    CUDA_VISIBLE_DEVICES=5 timeout -k 5 150 ./split mx > mx.csv 2> mx.log
)
py 5 expert expert_static cute-dsl static
py 5 expert expert_dynamic cute-dsl dynamic
python3 -B "$S/summarize.py" "$D" summary > summary.log 2>&1
python3 -B "$S/overview.py" "$D"
if [[ -n ${S1_ARCHIVE:-} ]]; then python3 -B "$S/compare_s1.py" "$D" "$S1_ARCHIVE" > compare.log 2>&1; fi
date -u +%FT%TZ > COMPLETE
