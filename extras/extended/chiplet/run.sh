#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
g=$1
mode=$2
[[ "$g" == 2 || "$g" == 3 ]]
mkdir "$src/gpu$g"
cd "$src/gpu$g"
date -u > run.log
CUDA_VISIBLE_DEVICES=$g "$src/locality" "$g" "$mode" >> run.log 2>&1
date -u >>run.log
