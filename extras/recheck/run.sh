#!/bin/bash
set -eu -o pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
p=$(realpath "$1")
src=$(dirname "$0")
n=$2
export CUDA_VISIBLE_DEVICES=$3
d="$p/n$n"
mkdir "$d"
python3 "$src/paired.py" "$d" "$n" prepare
timeout 90 "$p/probe$n" "$d" > "$d/trace.csv" 2> "$d/trace.log"
python3 "$src/paired.py" "$d" "$n" analyze
