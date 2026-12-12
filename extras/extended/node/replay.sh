#!/bin/bash
# Reproduce the node experiments on an idle matching B300 node. Use a new absolute output path.
# This is a serial replay of the individual commands. It does not stop services or change clocks.
set -euo pipefail
test "$#" = 1
D=$(realpath -m "$1")
mkdir "$D"
mkdir "$D"/{system,features,comm,build,framework,env,logs}
cd "$(dirname "$0")/../../.."
n=extras/extended/node
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi -q > "$D/env/start.txt"
nvidia-smi topo -m > "$D/env/topo.txt"
nvcc --version > "$D/env/nvcc.txt"
python3 "$n/inventory.py" "$D"
python3 scripts/monitor_b300.py "$D/env/telemetry.csv" .05 & pid=$!
trap 'touch "$D/env/telemetry.stop"; wait "$pid"' EXIT
bash "$n/arch.sh" "$D" > "$D/features/arch_status.csv"
bash "$n/clusters.sh" "$D"
bash "$n/run.sh" "$D" cluster 7 logs/cluster.stdout "$D/features"
bash "$n/run.sh" "$D" reggrid 0 features/reggrid.csv
bash "$n/run.sh" "$D" dispatch2 7 logs/dispatch2.stdout "$D/system"
bash "$n/run.sh" "$D" peer 6,7 comm/peer.csv
for task in cache tma4;do bash "$n/run.sh" "$D" "$task" 7 "features/$task.csv";done
for task in dma staged;do bash "$n/run.sh" "$D" "$task" 7 "system/$task.csv";done
bash "$n/run.sh" "$D" slices 6 features/slices.csv
nvcc -O3 -std=c++17 -arch=sm_103a "$n/ozaki.cu" -lcublas -o "$D/build/ozaki"
CUDA_VISIBLE_DEVICES=6 timeout 180 "$D/build/ozaki" > "$D/features/ozaki.csv" 2> "$D/logs/ozaki.log"
CUDA_VISIBLE_DEVICES=6 nsys profile -t cuda,osrt -o "$D/features/oz_trace" "$D/build/ozaki" 1024 > "$D/logs/oz_trace.log" 2>&1
nsys stats --report cuda_gpu_kern_sum --format csv "$D/features/oz_trace.nsys-rep" > "$D/features/oz_kernels.txt"
nvcc -O3 -std=c++17 -arch=sm_103a "$n/de.cu" -lcuda -lcublas -lz -l:liblz4.so.1 -l:libsnappy.so.1 -o "$D/build/de_raw"
for a in 1 2 4;do CUDA_VISIBLE_DEVICES=7 "$D/build/de_raw" "$a" > "$D/system/de_$a.csv" 2> "$D/logs/de_$a.log";done
bash "$n/swcomp.sh" "$D"
for a in 1 2 4;do test "$(wc -l < "$D/system/sw_$a.csv")" = 67;done
CUDA_VISIBLE_DEVICES=4 python3 "$n/icache_grid.py" "$D/icache_grid" 0000:9A:00.0
CUDA_VISIBLE_DEVICES=5 python3 "$n/fa_check.py" "$D/fa_diagnosis" > "$D/logs/fa_check.log" 2>&1
CUDA_VISIBLE_DEVICES=5 python3 "$n/fa_recheck.py" "$D/fa_paired" diag > "$D/logs/fa_paired.log" 2>&1
CUDA_VISIBLE_DEVICES=6 python3 "$n/fa_recheck.py" "$D/fa_rescale0" e4m3 > "$D/logs/fa_rescale0.log" 2>&1
CUDA_VISIBLE_DEVICES=6 python3 "$n/layers.py" "$D/framework" qwen3 ds_v3 > "$D/framework/layers6.csv" 2> "$D/logs/layers6.log"
CUDA_VISIBLE_DEVICES=7 python3 "$n/layers.py" "$D/framework" sgl > "$D/framework/layers7.csv" 2> "$D/logs/layers7.log"
bash "$n/nccl_build.sh" "$D"
bash "$n/buildall.sh" "$D"
for count in 2 4;do
  cards=6,7
  if test "$count" = 4;then cards=0,1,2,3;fi
  CUDA_VISIBLE_DEVICES="$cards" timeout 170 "$D/build/ext_nccl" "$count" > "$D/comm/nccl$count.csv" 2> "$D/logs/nccl$count.log"
  bash "$n/deepep.sh" "$D" "$count" "$cards"
done
bash "$n/all8.sh" "$D" > "$D/logs/all8.log"
if grep -E 'exit [1-9]' "$D/logs/all8.log";then exit 8;fi
python3 scripts/monitor_b300.py "$D/env/repeat.csv" .05 & repeat=$!
trap 'touch "$D/env/telemetry.stop" "$D/env/repeat.stop"; wait "$pid" "$repeat"' EXIT
timeout 155 "$D/build/ring" 30 > "$D/system/ring_repeat.csv" 2> "$D/logs/ring_repeat.log"
mkdir "$D/framework/repeat"
jobs=()
for g in {0..7};do
  CUDA_VISIBLE_DEVICES=$g timeout 180 python3 -u "$n/layers.py" "$D/framework/repeat" qwen3 ds_v3 > "$D/framework/repeat/layers$g.csv" 2> "$D/logs/repeat_layers$g.log" &
  jobs+=($!)
done
for j in "${jobs[@]}";do wait "$j";done
nvidia-smi -q > "$D/env/after.txt"
