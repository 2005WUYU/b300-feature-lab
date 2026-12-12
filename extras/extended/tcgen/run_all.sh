#!/bin/bash
set -euo pipefail
# Usage: run_all.sh NEW_OUTPUT_DIRECTORY
cd "$(dirname "$0")"
if [[ -d include/hal ]]; then export ROOT=$PWD;else export ROOT=$(realpath ../../..);fi
mkdir "$1"
D=$(realpath "$1")
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvcc --version > "$D/toolchain.txt"
python3 gen_vector.py
python3 probe_forms.py "$D" > "$D/forms.log"
for p in curves width latency transfer matrix regs;do ./build_one.sh "$D" "$p";done
python3 cases.py > "$D/cases.txt"
for p in curves width latency transfer matrix regs;do
  jobs=()
  for g in 0 1;do
    (
      export CUDA_VISIBLE_DEVICES=$g
      cd "$D"
      case "$p" in
        curves) timeout 220 ./curves < cases.txt;;
        width) timeout 60 ./width 31;;
        latency) timeout 60 ./latency 257;;
        transfer) timeout 60 ./transfer 63 "gpu$g.transfer_words.csv";;
        matrix) timeout 60 ./matrix 31 "gpu$g.matrix_words.csv";;
        regs) timeout 60 ./regs 31;;
      esac
    ) > "$D/gpu$g.$p.csv" 2> "$D/gpu$g.$p.log" &
    jobs+=($!)
  done
  for job in "${jobs[@]}";do wait "$job";done
done
./run_rdma.sh "$D"
./run_ipc.sh "$D"
python3 check_sass.py "$D"
python3 analyze.py "$D"
python3 tidy.py "$D"
