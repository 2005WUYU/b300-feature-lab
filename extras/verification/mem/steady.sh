#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for g in 2 3;do
 mkdir "steady_gpu$g"
 (cd "steady_gpu$g"; date -u > run.log; CUDA_VISIBLE_DEVICES=$g timeout 110 ../proof "$g" 1 >> run.log 2>&1;date -u >>run.log) &
 p[$g]=$!
done
wait "${p[2]}";wait "${p[3]}"
