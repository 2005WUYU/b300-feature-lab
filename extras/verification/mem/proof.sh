#!/bin/bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
for g in 2 3;do
  mkdir "$dir/proof_${1}_gpu$g"
  (cd "$dir/proof_${1}_gpu$g"; date -u >run.log;CUDA_VISIBLE_DEVICES=$g timeout 125 "$dir/proof" "$g" "$1" >>run.log 2>&1; date -u >>run.log) &
  p[$g]=$!
done
wait "${p[2]}";wait "${p[3]}"
