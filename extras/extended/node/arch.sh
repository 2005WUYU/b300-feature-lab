#!/bin/bash
set -eu
d=$1/features/arch
mkdir -p "$d"
for arch in sm_103a sm_103f sm_103 sm_100f sm_100a;do
(
 nvcc -Iinclude -std=c++17 -arch=$arch -O3 -cubin extras/ultra_fp4.cu -o "$d/$arch.cubin" > "$d/$arch.log" 2>&1 && cuobjdump -sass "$d/$arch.cubin" > "$d/$arch.sass"
 for mode in mma quant;do
  f="$d/${arch}_$mode"
  opts=
  if [[ $mode == quant ]];then opts=-DQUANT;fi
  nvcc -std=c++17 -O3 -gencode arch=compute_${arch#sm_},code=$arch $opts extras/extended/node/arch.cu -o "$f" > "$f.build.log" 2>&1 && cuobjdump -sass "$f" > "$f.sass"
 done
)&
done
wait
for arch in sm_103a sm_103f sm_103 sm_100f sm_100a;do
 for mode in mma quant;do
  f="$d/${arch}_$mode"
  rc=0; CUDA_VISIBLE_DEVICES=7 timeout 25 "$f" > "$f.csv" 2> "$f.run.log" || rc=$?
  echo "$arch,$mode,$rc"
 done
done
