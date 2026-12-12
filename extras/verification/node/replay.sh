#!/bin/bash
# Run from the repository root, on an idle node. Never write into an existing result tree.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONDONTWRITEBYTECODE=1
mkdir "$1"
v=$(realpath "$1")
n=extras/verification/node
mkdir "$v"/{env,counters,link,sustain,logs} "$v/sustain/full"
nvidia-smi -q > "$v/env/before.txt"
nvidia-smi nvlink -e > "$v/env/link_errors_before.txt"
python3 scripts/monitor_b300.py "$v/env/telemetry.csv" .05 &
monitor=$!
trap 'touch "$v/env/telemetry.stop"; wait "$monitor"' EXIT
python3 "$n/ptx_gate.py" "$v/gate"
bash "$n/counters.sh" "$v/counters"
bash "$n/peer.sh" "$v/link"
bash "$n/build_fabric.sh" "$v/link"
python3 "$n/long_test.py" "$v/sustain"
bash "$n/all.sh" "$v"
nvidia-smi nvlink -e > "$v/env/link_errors_complete.txt"
nvidia-smi -q > "$v/env/complete.txt"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total --format=csv > "$v/env/complete.csv"
