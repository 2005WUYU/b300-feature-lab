#!/bin/bash
set -euo pipefail
n=extras/verification/node
d=$1
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -std=c++17 -lineinfo "$n/round.cu" -lcuda -Xcompiler=-pthread -o "$d/round"
mkdir "$d/exact"
python3 "$n/round.py" "$d" prepare
"$d/round" "$d"
python3 "$n/round.py" "$d" analyze
python3 "$n/round_extended.py" "$d/exact" prepare
"$d/round" "$d/exact"
python3 "$n/round_extended.py" "$d/exact" analyze
bash "$n/lanes.sh" "$d"
mkdir "$d/packed"
python3 "$n/packed.py" "$d/packed" prepare
"$d/round" "$d/packed"
python3 "$n/packed.py" "$d/packed" analyze
bash "$n/single.sh" "$d"
