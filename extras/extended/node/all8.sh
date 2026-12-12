#!/bin/bash
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
D=$1
report(){ echo "$(date -u +%T) $*"; }
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv > "$D/env/all8_before.csv"
report "NCCL8 start"
NCCL_DEBUG=WARN NCCL_DEBUG_FILE="$D/logs/nccl8.debug" timeout 150 "$D/build/ext_nccl" 8 > "$D/comm/nccl8.csv" 2> "$D/logs/nccl8.log"
report "NCCL8 exit $?"
bash extras/extended/node/deepep.sh "$D" 8 "$CUDA_VISIBLE_DEVICES"
report "DeepEP8 exit $?"
timeout 100 "$D/build/matrix" > "$D/comm/matrix.csv" 2> "$D/logs/matrix_run.log"
report "Matrix exit $?"
timeout 155 "$D/build/ring" 30 > "$D/system/ring.csv" 2> "$D/logs/ring_run.log"
report "Ring exit $?"
mkdir "$D/framework/eight"
pids=()
for g in {0..7};do
 CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 timeout 170 python3 -u extras/extended/node/layers.py "$D/framework/eight" qwen3 ds_v3 > "$D/framework/eight/layers$g.csv" 2> "$D/logs/eight_layers$g.log" &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";report "layer PID $pid exit $?";done
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv > "$D/env/all8_after.csv"
