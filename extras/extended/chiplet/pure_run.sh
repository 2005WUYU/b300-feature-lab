#!/bin/bash
set -euo pipefail
dir=$1
mkdir "$dir/gpu2"
cd "$dir/gpu2"
for k in 96 32 16; do
  CUDA_VISIBLE_DEVICES=2 ../pure 0.02 "$k" > "check_$k.csv" 2>>run.log
done
for k in 16 32 96; do
  date -u >>run.log
  CUDA_VISIBLE_DEVICES=2 ../pure 30 "$k" > "pure_$k.csv" 2>>run.log
done
date -u >>run.log
