#!/usr/bin/env bash
set -euo pipefail

out=$(realpath -- "${1:?provide verification package directory}")
cd -- "$(dirname -- "$0")"
p=$out/confirm
mkdir -p "$p"
python3 confirm.py "$p" prep
for g in 0 1; do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g \
        timeout 55 "$out/verify" 41 21 "$p/inputs.bin" "$p/gpu$g.bin" \
        <"$p/cases.txt" >"$p/gpu$g.csv" 2>"$p/gpu$g.log" &
    pid[$g]=$!
done
for g in 0 1; do
    wait "${pid[$g]}"
    python3 confirm.py "$p" "$g" full
done
python3 confirm_summary.py "$out"
